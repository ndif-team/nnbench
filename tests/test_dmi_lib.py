"""DMI-Lib's backend (backends/dmi-lib): the capture plan a case's layers map to, the worker's
layer-range attach, the cell's ClickHouse readback, session splitting and the catalog. DMI, vLLM and
ClickHouse are fakes. No GPU."""
import importlib
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from isb.jobs import contract, layout, session
from isb.perf.core import Exported, materialize
from isb.sweep.spec import BaselineSpec, CellConfig, ExecutionRegime, TaskSpec

backend = importlib.import_module("backends.dmi-lib.backend")


@pytest.mark.parametrize("layers,n,plan", [
    ([15], 32, {"hooks": "resid_pre", "layers": [16, 16]}),
    ([31], 32, {"hooks": "resid_final", "layers": None}),            # the last layer: resid_final
    ([0, 15, 31], 32, {"hooks": "resid_pre,resid_final", "layers": [1, 16]}),
    (list(range(80)), 80, {"hooks": "resid_pre,resid_final", "layers": [1, 79]}),
    ([39, 2], 80, {"hooks": "resid_pre", "layers": [3, 40]}),
    ([], 32, None),
])
def test_capture_plan_reads_after_layer_l_at_resid_pre_l_plus_one(layers, n, plan):
    assert backend.capture_plan(layers, n) == plan


def _spec(name, methodology, params, n_layers=12, baseline=None):
    return CellConfig(name, methodology, "llama", "repo", [ExecutionRegime("offline", ["u"])],
                      [TaskSpec(f"r{i}", p) for i, p in enumerate(params)], BaselineSpec(baseline or {}),
                      warmup=0, n_trials=1, n_layers=n_layers)


def test_harvest_layers_skip_the_baseline_and_wrap_negative_indices(tmp_path):
    harvest = _spec("h", "activation_harvest",
                    [{"layer": 6, "export": True}, {"layers": (-1, 2), "export": True},
                     {"layer": 9, "export": False}])
    assert session.spec_harvest_layers(harvest) == [2, 6, 11]
    lens = _spec("l", "logit_lens", [{"layers": (0, 5)}])
    other = _spec("h2", "activation_harvest", [{"layer": 3}])
    assert session.spec_harvest_layers(lens) == []
    jobs = [(tmp_path / f"j{i}", contract.prepare(s, tmp_path / f"j{i}"), s)
            for i, s in enumerate((harvest, lens, other))]
    plans = session.plan_sessions(jobs, ["dmi-lib/1-2-0"])
    # each harvested layer set builds its own engine; a non-harvest case loads the null-mode one
    assert sorted(len(p.items) for p in plans) == [1, 1, 1]


class _Reader:
    """DMI's reader over an in-memory table of `(model_id, request_id, act_name, layer_no, start,
    tensor)` rows: the cell's token-count query, its row query, and `torch_decode`. A row lands
    in the table only after `lag` count queries, as persistence lags the generate."""
    database, table = "default", "offload"

    def __init__(self, rows, lag=2):
        self.rows, self.lag, self.queries = rows, lag, []

    def custom_select(self, query, params):
        self.queries.append(query)
        landed = [r for r in self.rows if r[0] == params["model_id"]
                  and r[1] in params["request_ids"] and r[2] in params["acts"]]
        if query.startswith("SELECT request_id, act_name, layer_no, sum("):
            if len(self.queries) <= self.lag:              # still persisting: one token short
                landed = [r[:5] + (r[5][:-1],) for r in landed]
            counts = {}
            for m, rid, act, layer, start, t in landed:
                key = (rid.encode(), act.encode(), layer)
                counts[key] = counts.get(key, 0) + t.shape[0]
            return [(*key, n) for key, n in counts.items()]
        assert query.startswith("SELECT request_id, act_name, layer_no, start_token_idx, dtype")
        return [(rid.encode(), act.encode(), layer, start, t.dtype, list(t.shape), t)
                for m, rid, act, layer, start, t in reversed(landed)]   # any row order

    @staticmethod
    def torch_decode(dtype, shape, payload):
        assert payload.dtype == dtype and list(payload.shape) == shape
        return payload


@pytest.fixture
def cells(monkeypatch):
    from isb.methodologies import registry
    monkeypatch.setattr(registry, "CELLS", dict(registry.CELLS))
    sys.modules.pop("backends.dmi-lib.cells", None)
    return importlib.import_module("backends.dmi-lib.cells")


class _Be:
    """Generates one output per unit, request ids in order, and records the capture switch."""

    def __init__(self, lengths):
        self.lengths, self.capture = lengths, []

    def set_capture(self, model, enabled):
        self.capture.append(enabled)

    def generate(self, model, units):
        return [SimpleNamespace(request_id=f"req{i}", prompt_token_ids=list(range(self.lengths[u])),
                                outputs=[SimpleNamespace(token_ids=[100 + i])])
                for i, u in enumerate(units)]


N, D = 6, 3


def _stream(request, after_layer, tokens):
    return torch.full((tokens, D), 100.0 * request + after_layer) + torch.arange(tokens)[:, None]


def _table(lengths, plan, model_id="isb-x"):
    """The engine's rows for requests req0.. as DMI writes them: `resid_pre` at layer L (the
    stream after layer L - 1) and the global `resid_final`, each prompt in two chunks, plus an
    earlier call's request and another engine's rows."""
    start, end = plan["layers"] or (None, None)
    rows = [(model_id, "earlier", "blocks.hook_resid_pre", 1, 0, _stream(9, 0, 2)),
            ("other-engine", "req0", "hook_resid_final", -1, 0, _stream(9, N - 1, 2))]
    for r, tokens in enumerate(lengths):
        sites = [("hook_resid_final", -1, N - 1)]
        if start is not None:
            sites += [("blocks.hook_resid_pre", L, L - 1) for L in range(start, end + 1)]
        for act, layer_no, after in sites:
            full, cut = _stream(r, after, tokens), tokens // 2
            rows += [(model_id, f"req{r}", act, layer_no, 0, full[:cut]),
                     (model_id, f"req{r}", act, layer_no, cut, full[cut:])]
    return [row for row in rows if row[5].shape[0]]


def _model(plan, rows, lag=2):
    return SimpleNamespace(plan=plan, n_layers=N, model_id="isb-x", reader=_Reader(rows, lag),
                           dirty=False)


@pytest.mark.parametrize("params,read", [
    ({"layer": 2}, [2]),
    ({"layer": -1}, [N - 1]),
    ({"layers": (N - 1, 0, 3)}, [N - 1, 0, 3]),
])
def test_harvest_waits_for_the_rows_in_the_call_and_reads_them_back_on_materialize(cells, params,
                                                                                    read):
    lengths = {"a": 4, "bb": 7, "c": 1}
    plan = backend.capture_plan(read, N)
    model = _model(plan, _table(list(lengths.values()), plan))
    be = _Be(lengths)
    out = cells.activation_harvest(be, model, list(lengths), **params)
    kinds = lambda: [q.split(",")[3].strip()[:3] for q in model.reader.queries]   # noqa: E731
    # the call polls counts until every request holds its tokens (lag 2) and reads no row
    assert isinstance(out, Exported) and kinds() == ["sum"] * 3
    assert be.capture == [True] and model.dirty
    full = torch.stack([torch.cat([_stream(r, i, t) for r, t in enumerate(lengths.values())])
                        for i in read])
    expected = full if "layers" in params else full[0]
    # one row query, naming this call's requests, so an earlier call's rows are never read
    assert out.nbytes == expected.numel() * expected.element_size() and kinds() == ["sum"] * 3 + ["sta"]
    assert torch.equal(materialize(out), expected) and kinds() == ["sum"] * 3 + ["sta"]
    check = materialize(cells.activation_harvest(be, model, list(lengths), layer=read[0], check=True))
    assert check.dtype == torch.float32 and torch.equal(check, full[0].float())


def test_harvest_refuses_a_layer_the_engine_does_not_capture(cells):
    model = _model(backend.capture_plan([2], N), [])
    with pytest.raises(RuntimeError, match=r"not the stream after layers \[4\]"):
        cells.activation_harvest(_Be({"a": 2}), model, ["a"], layer=4)


def test_harvest_times_out_when_rows_never_complete(cells, monkeypatch):
    plan = backend.capture_plan([2], N)
    model = _model(plan, _table([3], plan), lag=10**9)
    monkeypatch.setattr(cells, "READBACK_S", 0.01)
    with pytest.raises(RuntimeError, match=r"holds 1 rows of .* for request 'req0', a 3-token"):
        cells.activation_harvest(_Be({"a": 3}), model, ["a"], layer=2)


def test_harvest_refuses_tokens_captured_twice(cells):
    plan = backend.capture_plan([2], N)
    rows = _table([3], plan)
    rows.append(("isb-x", "req0", "blocks.hook_resid_pre", 3, 0, _stream(0, 2, 3)))
    with pytest.raises(RuntimeError, match="more rows than the prompt has tokens"):
        cells.activation_harvest(_Be({"a": 3}), _model(plan, rows, lag=0), ["a"], layer=2)


def test_backend_truncates_only_on_discard_after_a_capture_and_times_no_plain_request_in_null_mode():
    executed, exists = [], [0]

    def execute(query):
        executed.append(query)
        return [(exists[0],)] if query.startswith("EXISTS") else None

    server = SimpleNamespace(client=lambda: SimpleNamespace(execute=execute))
    model = SimpleNamespace(plan=backend.capture_plan([2], N), server=server, dirty=False,
                            cleanup_tuned=False)
    be = backend.DMILibBackend(plan=model.plan)
    be.discard_exports(model)
    assert executed == []
    model.dirty = True
    be.between_calls(model)             # a call is prepared while another's rows are unread
    assert executed == []
    be.discard_exports(model)           # DMI has not created the table: nothing to tune yet
    truncate = "TRUNCATE TABLE IF EXISTS default.offload"
    assert executed == ["EXISTS TABLE default.offload", truncate]
    assert not model.dirty and not model.cleanup_tuned
    del executed[:]
    exists[0] = 1
    for _ in range(2):                  # the settings are lowered once, before the first truncate
        model.dirty = True
        be.discard_exports(model)
        be.discard_exports(model)
    tune = ("ALTER TABLE default.offload MODIFY SETTING old_parts_lifetime = 1, "
            "cleanup_delay_period = 1, cleanup_delay_period_random_add = 0")
    assert executed == ["EXISTS TABLE default.offload", tune, truncate, truncate]
    assert not model.dirty and model.cleanup_tuned
    with pytest.raises(NotImplementedError, match="null mode"):
        backend.DMILibBackend(plan=None).plain(SimpleNamespace(plan=None), ["a"])


def test_clickhouse_data_goes_to_the_named_scratch_then_output_then_shm(tmp_path, monkeypatch):
    monkeypatch.setenv("ISB_DMI_SCRATCH", str(tmp_path))
    assert backend.clickhouse_scratch() == str(tmp_path)
    monkeypatch.delenv("ISB_DMI_SCRATCH")
    writable = {"/output": True}
    monkeypatch.setattr(backend.os.path, "isdir", lambda path: path in writable)
    monkeypatch.setattr(backend.os, "access", lambda path, mode: writable[path])
    assert backend.clickhouse_scratch() == "/output"             # the container's job mount
    writable["/output"] = False
    assert backend.clickhouse_scratch() == "/dev/shm"            # a read-only mount
    del writable["/output"]
    assert backend.clickhouse_scratch() == "/dev/shm"            # a host with no /output


def test_export_off_baseline_generates_with_capture_off(cells):
    be = _Be({"a": 2, "b": 3})
    out = cells.activation_harvest(be, SimpleNamespace(n_layers=N), ["a", "b"], layer=2,
                                   export=False)
    assert torch.equal(out, torch.tensor([[100], [101]])) and be.capture == [False]


def test_worker_suppresses_self_attach_then_attaches_the_layer_range(monkeypatch):
    attached = []

    class DMXGPUWorker:
        def load_model(self):
            if self.adaptor is not None:
                attached.append("self-attach")

    class LayerSelection:
        def __init__(self, start, end):
            self.start, self.end = start, end

    configuration = ModuleType("dmi.configuration")
    configuration.LayerSelection = LayerSelection
    configuration.ObservationConfig = lambda **kw: kw                      # noqa: E731
    configuration.DMIConfig = lambda observations: observations            # noqa: E731
    configuration.attach_config = lambda adaptor, model, config: attached.append(  # noqa: E731
        (adaptor, model, config["hooks"], config["layers"] and
         (config["layers"].start, config["layers"].end)))
    adapter = ModuleType("dmi_vllm_integration.adapter")
    adapter.DMXGPUWorker = DMXGPUWorker
    for name, module in (("dmi", ModuleType("dmi")), ("dmi.configuration", configuration),
                         ("dmi_vllm_integration", ModuleType("dmi_vllm_integration")),
                         ("dmi_vllm_integration.adapter", adapter)):
        monkeypatch.setitem(sys.modules, name, module)
    sys.modules.pop("backends.dmi-lib.worker", None)
    worker_cls = importlib.import_module("backends.dmi-lib.worker").LayerRangeWorker

    plan = backend.capture_plan([3, 7], 8)
    w = worker_cls()
    w.adaptor, w.model_runner = "adaptor", SimpleNamespace(model="model")
    w.vllm_config = SimpleNamespace(additional_config={"dmx_hook_selection": plan["hooks"],
                                                       "isb_dmi_layers": plan["layers"]})
    w.load_model()
    assert attached == [("adaptor", "model", ["resid_pre", "resid_final"], (4, 4))]
    assert w.adaptor == "adaptor"


def test_configs_match_their_vllm_floor():
    for tp in ("", "/tp4"):
        dmi, plain = layout.config(f"dmi-lib/1-2-0{tp}"), layout.config(f"vllm-plain/0-27-1{tp}")
        options = dict(dmi.options)
        compilation = options.pop("compilation_config", None)
        assert options == plain.options and dmi.gpus == plain.gpus
        # under TP, rank 0 alone runs DMI's unsharded hooks, so the all-reduce fusion would pair
        # different collectives across ranks; one GPU has no all-reduce to fuse
        assert compilation == (None if not tp else {"pass_config": {"fuse_allreduce_rms": False}})
    assert layout.config("dmi-lib/1-2-0").build_args["DMI_REF"].startswith("86e937b")


def test_eq1_suites_run_dmi_beside_its_floor_where_configs_exist(cells):
    from isb.methodologies.registry import get_cell
    from isb.suites import SUITES, cases

    for size, tp in (("8b", ""), ("70b", "/tp4")):
        suite = SUITES[f"somna-eq1-offline-{size}"]
        assert {f"dmi-lib/1-2-0{tp}", f"vllm-plain/0-27-1{tp}",
                f"vllm-plain/0-27-1/eager{tp}"} <= set(suite.backends)
        specs, _ = cases(suite.entries, suite.realizations)
        harvest = [s for s in specs if s.methodology == "activation_harvest"]
        assert harvest
        for spec in harvest:
            assert get_cell(spec.methodology, spec.family, "dmi_lib") is cells.activation_harvest
            # the four adjacent mid layers: one inclusive resid_pre range of exactly four layers
            layers = session.spec_harvest_layers(spec)
            start = spec.n_layers // 2 - 2
            assert layers == [start, start + 1, start + 2, start + 3]
            assert backend.capture_plan(layers, spec.n_layers) == {
                "hooks": "resid_pre", "layers": [start + 1, start + 4]}
    assert not any("dmi-lib" in b for b in SUITES["somna-eq1-offline-405b"].backends)
