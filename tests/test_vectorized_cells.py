"""The opt cells on a backend with `vectorized`: each listed cell installs its block with
`model.edit(vectorized=True)`, attaches no module, and computes what its inline per-request block
computes. The engine is a stand-in that runs a block once on one request's tensors, so the tests
say nothing about what nnsight's vectorized form accepts. No GPU."""
import asyncio
import importlib
import sys
from types import SimpleNamespace

import pytest
import torch

D, VOCAB, TOKENS, LAYERS = 8, 11, 5, 4


class _Block:
    def __init__(self, seed):
        generator = torch.Generator().manual_seed(seed)
        self.output = (torch.randn(TOKENS, D, generator=generator),
                       torch.randn(TOKENS, D, generator=generator))


class _Edit:
    def __init__(self, model, kwargs):
        model.edits.append(kwargs)

    def __enter__(self):
        return SimpleNamespace(all=lambda: [0]), object()       # one step: the prefill

    def __exit__(self, *error):
        return False


class _Model:
    """A module tree whose `edit` records its keywords and lets the block run in place."""

    def __init__(self):
        self.edits = []
        self.model = SimpleNamespace(layers=[_Block(seed) for seed in range(LAYERS)],
                                     norm=lambda rows: rows)
        weight = torch.randn(VOCAB, D, generator=torch.Generator().manual_seed(99))
        self.lm_head = SimpleNamespace(weight=weight)
        self.logits = torch.randn(1, VOCAB, generator=torch.Generator().manual_seed(98))
        self.tokenizer = None

    def edit(self, **kwargs):
        return _Edit(self, kwargs)

    def logits_processor(self, head, rows):
        return rows @ head.weight.T


class _Backend:
    """The installed-edit state the cells drive; `run_edit` hands every unit the block's save."""
    attach = False
    export_dir = None

    def __init__(self, vectorized, saved):
        self.vectorized, self.saved, self.cleared = vectorized, saved, 0

    def edit_installed(self, key):
        return False

    def clear_edit(self):
        self.cleared += 1

    def remember_edit(self, key, handle):
        pass

    def ensure_attached(self, *args, **kwargs):
        raise AssertionError("a vectorized cell attaches no module")

    def run_edit(self, model, units, *, max_tokens=1, tokens=False):
        if tokens:
            return torch.zeros(len(units), max_tokens, dtype=torch.long)
        return [{"saved": self.saved[-1]} for _ in units]


class _Saves(dict):
    """`saves[name]` for any name: the stand-in engine keeps the one value the block saved."""

    def __missing__(self, name):
        return self["saved"]


@pytest.fixture
def cells(monkeypatch):
    """cells_opt with the checkpoint and tokenizer lookups replaced, and `saved`, every value a
    block saved in order (`x.save()` and `nnsight.save(x)`; nnsight is not installed on the host)."""
    saved = []

    def save(value):
        saved.append(value)
        return value

    monkeypatch.setitem(sys.modules, "nnsight", SimpleNamespace(save=save))
    monkeypatch.setattr(torch.Tensor, "save", save, raising=False)
    module = importlib.import_module("backends.nnsight-vllm.cells_opt")
    unit = torch.nn.functional.normalize(
        torch.randn(D, generator=torch.Generator().manual_seed(7)), dim=0)
    monkeypatch.setattr(module, "checkpoint_of", lambda model: None)
    monkeypatch.setattr(module, "checkpoint_direction", lambda checkpoint, token: unit)
    monkeypatch.setattr(module, "resolve_token", lambda tokenizer, target: 3)
    return module, saved


def _run(cells, name, vectorized, **params):
    module, saved = cells
    be, model = _Backend(vectorized, saved), _Model()
    run_edit = be.run_edit
    be.run_edit = lambda *args, **kwargs: (
        out if isinstance(out := run_edit(*args, **kwargs), torch.Tensor)
        else [_Saves(s) for s in out])
    out = getattr(module, name)(be, model, ["a", "b"], **params)
    return out, model


@pytest.mark.parametrize("name,params", [
    ("logit_lens", {"layers": [0, 2, 3]}),
    ("logit_lens", {"layers": [0, 2, 3], "check": True}),
    ("activation_harvest", {"layer": 1}),
    ("activation_harvest", {"layers": [0, 2]}),
    ("gen_capture", {"new_tokens": 1, "layers": [1, 3]}),
    ("gen_steering", {"layer": 1, "new_tokens": 1, "check": True}),
    ("gen_steering", {"layers": [0, 2], "new_tokens": 1, "scale_by": "norm", "check": True}),
])
def test_a_vectorized_cell_installs_a_vectorized_edit_and_matches_its_inline_block(cells, name,
                                                                                   params):
    vectorized, model = _run(cells, name, True, **params)
    inline, plain_model = _run(cells, name, False, **params)
    assert model.edits == [{"name": "isb-cell", "vectorized": True}]
    assert plain_model.edits == [{"name": "isb-cell"}]       # the keyword only where it is set
    # the lens unembeds its layers in one call where the inline block makes one per layer
    assert vectorized.shape == inline.shape
    assert torch.allclose(vectorized.float(), inline.float(), atol=1e-5)
    for block, plain_block in zip(model.model.layers, plain_model.model.layers):
        assert torch.equal(block.output[0], plain_block.output[0])      # the same in-place writes


def test_a_multi_layer_harvest_saves_one_tensor_per_layer_and_stacks_after_the_edit(cells):
    out, model = _run(cells, "activation_harvest", True, layers=[0, 2])
    saved = cells[1][-1]
    assert isinstance(saved, list) and [tuple(rows.shape) for rows in saved] == [(TOKENS, D)] * 2
    streams = [sum(model.model.layers[i].output) for i in (0, 2)]
    assert torch.equal(out, torch.cat([torch.stack(streams)] * 2, dim=1))   # [K, B * tokens, d]


@pytest.mark.parametrize("fires", [True, False])
@pytest.mark.parametrize("condition", ["probe", "lens"])
def test_the_vectorized_monitor_steers_exactly_the_requests_its_inline_branch_steers(
        cells, monkeypatch, fires, condition):
    module = cells[0]
    tau = float("-inf") if fires else float("inf")
    monkeypatch.setattr(module, "calibrated_threshold", lambda *args, **kwargs: tau)
    params = dict(probe_layer=1, layer=2, new_tokens=1, condition=condition, check=True)
    _, model = _run(cells, "conditional_gen_monitor", True, **params)
    _, plain_model = _run(cells, "conditional_gen_monitor", False, **params)
    assert model.edits == [{"name": "isb-cell", "vectorized": True}]
    late, plain_late, untouched = (m.model.layers[2].output[0]
                                   for m in (model, plain_model, _Model()))
    assert torch.equal(late, plain_late)
    assert torch.equal(late, untouched) is not fires          # only the newest row, only when fired
    assert torch.equal(late[:-1], untouched[:-1])


def _profile(model):
    view = SimpleNamespace(default_residual=lambda backend: "fused",
                           blocks=lambda m: m.model.layers, head=lambda m: m.lm_head)
    return SimpleNamespace(for_backend=lambda backend: view)


@pytest.mark.parametrize("operator,width", [("none", 2), ("linear", 2), ("sae", 16)])
def test_a_token_wise_probe_is_a_vectorized_edit_on_the_last_tokens_stream(cells, operator, width):
    from isb.methodologies.probe_readout import seeded_rows

    module, saved = cells
    be, model = _Backend(True, saved), _Model()
    be.run_edit = lambda model, units: [{"probe": saved[-1]} for _ in units]
    out = module.probe_readout(be, model, _profile(model), ["a", "b"], layer=-2,
                               operator=operator, width=width)
    assert model.edits == [{"name": "isb-cell", "vectorized": True}]
    row = sum(model.model.layers[-2].output)[-1:]
    want = row if operator == "none" else row @ seeded_rows(D, width).T
    want = torch.relu(want) if operator == "sae" else want
    assert torch.equal(out, torch.cat([want, want]))


@pytest.mark.parametrize("vectorized,operator", [(True, "ema"), (True, "attention_pool"),
                                                 (False, "linear")])
def test_span_probes_and_unvectorized_backends_run_the_trace_cell(cells, monkeypatch, vectorized,
                                                                  operator):
    import isb.methodologies.probe_readout as traced

    module, saved = cells
    calls = []
    monkeypatch.setattr(traced, "probe_readout_vllm",
                        lambda be, model, m, units, **params: calls.append(params) or "traced")
    be, model = _Backend(vectorized, saved), _Model()
    assert module.probe_readout(be, model, None, ["a"], layer=1, operator=operator) == "traced"
    assert calls[0]["operator"] == operator and model.edits == []
    assert be.cleared == (1 if vectorized else 0)     # no installed edit rides the trace's requests


def test_an_async_vectorized_edits_trial_run_is_awaited_on_the_engine_loop():
    backend_opt = importlib.import_module("backends.nnsight-vllm.backend_opt")
    ran = []

    class Registration:
        async def ainstall(self, payload):
            ran.append("install")

        async def auninstall(self):
            ran.append("uninstall")

        async def acheck(self):
            ran.append("check")

        def check(self):
            raise AssertionError("the sync check would call the async engine's generate unawaited")

    model = SimpleNamespace(edit=lambda **kwargs: SimpleNamespace(_handle=Registration),
                            aattach=None)
    backend_opt.NnsightAsyncOptBackend._install_on_loop(SimpleNamespace(_run_coro=asyncio.run),
                                                        model)
    registration = model.edit(name="isb-cell", vectorized=True)._handle()
    registration.install(b"")
    registration.check()
    assert ran == ["install", "check"]
