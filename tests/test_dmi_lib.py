"""DMI-Lib's backend (backends/dmi-lib): the capture plan a case's layers map to, the worker's
layer-range attach, the cell's ClickHouse readback, session splitting and the catalog. DMI, vLLM and
ClickHouse are fakes. No GPU."""
import importlib
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from isb.jobs import contract, layout, session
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


class _Handle:
    """A request's lazy view whose rows land in ClickHouse over `lag` reads."""

    def __init__(self, store, lag):
        self.store, self.lag, self.reads = store, lag, 0

    def _view(self, field):
        value = self.store[field]
        if self.reads < self.lag:            # still persisting: one token short
            return tuple(t[:, :-1] for t in value) if isinstance(value, tuple) else value[:, :-1]
        return value

    @property
    def hidden_states(self):
        self.reads += 1
        return self._view("hidden_states")

    @property
    def final_residual(self):
        self.reads += 1
        return self._view("final_residual")

    def clear_cache(self, field):
        pass


def _install_dmi(monkeypatch, stores, lag=2):
    api = ModuleType("dmi.api.v1")
    calls = []

    class InternalRequirements:
        def __init__(self):
            self.fields = {}

        def require(self, field, *, count, **kwargs):
            self.fields[field] = count

    def make_lazy_internal(model_id, reader, requirements, *, request_ids):
        calls.append((model_id, dict(requirements.fields), request_ids))
        return _Handle(stores[request_ids[0]], lag)

    api.InternalRequirements, api.make_lazy_internal = InternalRequirements, make_lazy_internal
    for name in ("dmi", "dmi.api"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    monkeypatch.setitem(sys.modules, "dmi.api.v1", api)
    return calls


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
    return torch.full((1, tokens, D), 100.0 * request + after_layer) + torch.arange(tokens)[:, None]


def _stores(lengths, plan):
    start, end = plan["layers"] or (None, None)
    stores = {}
    for r, tokens in enumerate(lengths):
        stores[f"req{r}"] = {"final_residual": _stream(r, N - 1, tokens)}
        if start is not None:   # resid_pre at layer L is the stream after layer L - 1
            stores[f"req{r}"]["hidden_states"] = tuple(_stream(r, L - 1, tokens)
                                                       for L in range(start, end + 1))
    return stores


@pytest.mark.parametrize("params,read", [
    ({"layer": 2}, [2]),
    ({"layer": -1}, [N - 1]),
    ({"layers": (N - 1, 0, 3)}, [N - 1, 0, 3]),
])
def test_harvest_reads_each_request_once_complete_in_request_order(cells, monkeypatch, params,
                                                                   read):
    lengths = {"a": 4, "bb": 7, "c": 1}
    plan = backend.capture_plan(read, N)
    calls = _install_dmi(monkeypatch, _stores(list(lengths.values()), plan))
    model = SimpleNamespace(plan=plan, n_layers=N, model_id="isb-x", reader=object())
    be = _Be(lengths)
    out = cells.activation_harvest(be, model, list(lengths), **params)
    expected = torch.stack([torch.cat([_stream(r, i, t)[0] for r, t in enumerate(lengths.values())])
                            for i in read])
    assert torch.equal(out, expected if "layers" in params else expected[0])
    assert be.capture == [True]
    assert [c[2] for c in calls] == [["req0"], ["req1"], ["req2"]]
    if plan["layers"]:
        assert calls[0][1]["hidden_states"] == plan["layers"][1] - plan["layers"][0] + 1
    check = cells.activation_harvest(be, model, list(lengths), layer=read[0], check=True)
    assert check.dtype == torch.float32 and torch.equal(check, expected[0].float())


def test_harvest_refuses_a_layer_the_engine_does_not_capture(cells, monkeypatch):
    _install_dmi(monkeypatch, {})
    model = SimpleNamespace(plan=backend.capture_plan([2], N), n_layers=N, model_id="m",
                            reader=object())
    with pytest.raises(RuntimeError, match=r"not the stream after layers \[4\]"):
        cells.activation_harvest(_Be({"a": 2}), model, ["a"], layer=4)


def test_harvest_times_out_when_rows_never_complete(cells, monkeypatch):
    plan = backend.capture_plan([2], N)
    _install_dmi(monkeypatch, _stores([3], plan), lag=10**9)
    monkeypatch.setattr(cells, "READBACK_S", 0.01)
    model = SimpleNamespace(plan=plan, n_layers=N, model_id="m", reader=object())
    with pytest.raises(RuntimeError, match=r"holds \[2\] rows of hidden_states for a 3-token"):
        cells.activation_harvest(_Be({"a": 3}), model, ["a"], layer=2)


def test_export_off_baseline_generates_with_capture_off(cells, monkeypatch):
    _install_dmi(monkeypatch, {})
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
        assert dmi.options == plain.options and dmi.gpus == plain.gpus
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
            (layer,) = session.spec_harvest_layers(spec)
            assert backend.capture_plan([layer], spec.n_layers)["hooks"] == "resid_pre"
    assert not any("dmi-lib" in b for b in SUITES["somna-eq1-offline-405b"].backends)
