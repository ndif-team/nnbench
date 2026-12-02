"""Case descriptors agree with explicit cell branches, using CPU tensors and backend spies."""
import inspect
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from isb.backends.base import Backend, FormError  # noqa: E402
from isb.methodologies.registry import get_cell  # noqa: E402
from isb.methodologies.requirements import (  # noqa: E402
    CASE_DESCRIPTIONS, case_description, describe_case,
)
from isb.protocol import PROTOCOLS, InterventionSpec  # noqa: E402


class OutputSpy:
    def __init__(self, output):
        self._output = output
        self.reads = self.writes = 0

    @property
    def output(self):
        self.reads += 1
        return self._output

    @output.setter
    def output(self, value):
        self.writes += 1
        self._output = value


class Tokenizer:
    def __call__(self, text, **kwargs):
        return {"input_ids": [1]}

    def encode(self, text, add_special_tokens=True):
        return [1]


class LoadedModel(SimpleNamespace):
    """A subclass, so the per-model caches can hold it by weak reference as they hold a real one."""


def model_fixture():
    blocks = [OutputSpy(torch.ones(2, 3)) for _ in range(2)]
    for block in blocks:
        block.mlp = OutputSpy(torch.ones(2, 3))
        block.attn = OutputSpy(torch.ones(2, 3))
    return LoadedModel(
        transformer=SimpleNamespace(h=blocks, ln_f=lambda x: x),
        lm_head=SimpleNamespace(weight=torch.eye(3), output=torch.ones(1, 2, 3)),
        logits=torch.ones(2, 3), samples=torch.zeros(1, 1, dtype=torch.long),
        tokenizer=Tokenizer(), config=SimpleNamespace(n_embd=3),
        repo_id="repo", inputs=((), {"attention_mask": torch.ones(1, 2, dtype=torch.long)}),
    )


class GradientObserved(Exception):
    pass


class BackendSpy(Backend):
    """Records which primitive a cell called and the unit lists it passed. Inherits the form
    checks (`many()`, `paired()`), so a cell that hands a primitive something other than the unit
    lists it takes fails here, with no GPU, as it would on an engine."""
    name = "hf"
    export_dir = None               # a vLLM engine here has no export store: the reply path

    def __init__(self):
        self.calls, self.units = [], []

    def last(self, value):
        return value[-1:, :]

    def run(self, model, prompts, build, *, keep_dtype=False):
        self.calls.append("run")
        self.units.append(self.many(prompts, "run"))
        return build(list(range(len(prompts))))

    def patch(self, model, clean, corrupted, *, capture, patch, keep_dtype=False):
        self.calls.append("patch")
        self.units.append(self.paired(clean, corrupted, "patch"))
        return patch(capture())

    def generate(self, model, prompts, step, *, new_tokens, bounded, keep_dtype=False,
                 tokens=False):
        self.calls.append("generate")
        self.units.append(self.many(prompts, "generate"))
        rows = [None if step is None else step(index) for index in range(new_tokens)]
        return torch.stack([model.samples if tokens else row for row in rows])

    def generate_patch(self, model, clean, corrupted, capture, inject, step, *, new_tokens,
                       bounded, keep_dtype=False, tokens=False):
        self.calls.append("generate_patch")
        self.units.append(self.paired(clean, corrupted, "generate_patch"))
        inject(capture())
        rows = [None if step is None else step(index) for index in range(new_tokens)]
        return torch.stack([model.samples if tokens else row for row in rows])

    def session(self, model, build):
        self.calls.append("session")
        return build()

    def train_patch(self, *args, **kwargs):
        self.calls.append("train_patch")
        raise GradientObserved

    def attribute(self, *args, **kwargs):
        self.calls.append("attribute")
        raise GradientObserved

    def vjp_batch(self, *args, **kwargs):
        self.calls.append("vjp_batch")
        raise GradientObserved


@pytest.mark.parametrize("backend_module, cls", [
    ("isb.backends.hf", "HFBackend"), ("isb.backends.vllm_async", "VLLMAsyncBackend"),
    ("isb.backends.vllm_sync", "VLLMSyncBackend")])
@pytest.mark.parametrize("primitive", ["run", "patch", "generate", "generate_patch", "attribute"])
def test_primitives_refuse_a_bare_unit_and_unequal_sides_before_touching_the_engine(
        backend_module, cls, primitive):
    """Every backend checks the form first: a bare prompt where a unit list is due, or two sources
    against one base, raise the harness FormError with no model and no engine, instead of the
    engine's own refusal (or a silently batched string) on one backend only."""
    import importlib

    backend_cls = getattr(importlib.import_module(backend_module), cls)
    be = backend_cls.__new__(backend_cls)              # no engine construction
    be.name = cls
    fn = getattr(be, primitive)
    if fn.__func__ is getattr(Backend, primitive):
        pytest.skip(f"{cls} has no {primitive}")
    bare, two, one = "one prompt", ["one prompt", "another prompt"], ["base"]
    kwargs = {"generate": {"new_tokens": 2}, "generate_patch": {"new_tokens": 2}}.get(primitive, {})
    args = {"run": (None, bare, None), "patch": (None, bare, one, None, None),
            "generate": (None, bare, None), "generate_patch": (None, bare, one, None, None, None),
            "attribute": (None, bare, one, None, None, 1)}
    with pytest.raises(FormError, match=f"{cls}.{primitive} takes a nonempty list of units, got str"):
        fn(*args[primitive], **kwargs)
    with pytest.raises(FormError, match="takes a nonempty list of units, got list"):
        fn(*tuple([] if a is bare else a for a in args[primitive]), **kwargs)
    if primitive != "run" and primitive != "generate":
        unequal = tuple(two if a is bare else a for a in args[primitive])
        with pytest.raises(FormError, match=f"{cls}.{primitive} takes one base per source; the cell "
                                            f"passed 2 source and 1 base prompts"):
            fn(*unequal, **kwargs)


@pytest.mark.parametrize("backend_module, cls", [
    ("isb.backends.hf", "HFBackend"), ("isb.backends.vllm_async", "VLLMAsyncBackend")])
def test_train_patch_refuses_unequal_sides_before_touching_the_engine(backend_module, cls):
    """Two sources against one base would give HF a row with no base and lose a source to
    `zip` on the async engine; the form check refuses both first."""
    import importlib

    backend_cls = getattr(importlib.import_module(backend_module), cls)
    be = backend_cls.__new__(backend_cls)              # no engine construction
    be.name = cls
    with pytest.raises(FormError, match=f"{cls}.train_patch takes one base per source; the cell "
                                        f"passed 2 source and 1 base prompts"):
        be.train_patch(None, ["source one", "source two"], ["base"], None, None)


def test_a_cell_hands_the_primitive_every_unit_of_the_call():
    """A cell passes its whole unit list through: the primitive sees both units, never the first
    alone, and the per-step rows come back with the unit axis in place."""
    be = BackendSpy()
    out = get_cell("gen_steering", "gpt2", "hf")(be, model_fixture(), ["p one", "p two"], layer=0,
                                                 target="x", alpha=1.0, new_tokens=2)
    assert be.units == [["p one", "p two"]]
    assert out.shape[0] == 2                              # one row per decode step


def bound_case(methodology, *, backend="hf", family="gpt2", **overrides):
    fn = get_cell(methodology, family, backend)
    # Take every default from the actual cell signature. Branch assertions below execute this cell.
    params = {name: p.default for name, p in inspect.signature(fn).parameters.items()
              if p.kind == inspect.Parameter.KEYWORD_ONLY and p.default is not inspect.Parameter.empty}
    params.update(overrides)
    record = describe_case(methodology, params, template=PROTOCOLS[methodology], family=family)
    assert record["protocol_scope"] == "case"
    return fn, params, record["protocol"]


@pytest.mark.parametrize("alpha", [0, 1])
def test_steering_requirements_follow_actual_replacement_write(alpha):
    fn, params, protocol = bound_case("steering", alpha=alpha, layer=0, mode="replace")
    model = model_fixture()
    fn(BackendSpy(), model, ["prompt"], **params)
    wrote = model.transformer.h[0].writes > 0
    assert wrote == ("write" in protocol["operations"]) == (alpha != 0)
    assert protocol["write_components"] == (["block_output"] if wrote else [])


@pytest.mark.parametrize("backend", ["hf", "vllm_async"])
@pytest.mark.parametrize("alpha", [0, 1])
def test_generation_steering_requirements_follow_public_cell_alpha_branch(backend, alpha,
                                                                         monkeypatch):
    # the vLLM cell reads the direction from the checkpoint (readout.checkpoint_direction)
    monkeypatch.setattr("isb.methodologies.gen_steering.checkpoint_direction",
                        lambda repo, token_id: torch.eye(3)[token_id % 3])
    fn, params, protocol = bound_case("gen_steering", backend=backend, alpha=alpha,
                                      layer=0, new_tokens=2)
    model = model_fixture()
    fn(BackendSpy(), model, ["prompt"], **params)
    writes = model.transformer.h[0].writes
    assert writes == (2 if alpha else 0)
    assert ("write" in protocol["operations"]) == bool(writes)
    assert ("decode_step_write" in protocol["extensions"]) == bool(writes)
    if not writes:
        assert protocol["components"] == ["lm_head"]


@pytest.mark.parametrize("methodology", ["activation_patching", "gen_patching"])
@pytest.mark.parametrize("patch", [False, True])
def test_patch_requirements_follow_single_and_paired_execution(methodology, patch):
    overrides = {"patch": patch, "layer": 0}
    if methodology == "gen_patching":
        overrides["new_tokens"] = 2
    fn, params, protocol = bound_case(methodology, **overrides)
    model, backend = model_fixture(), BackendSpy()
    fn(backend, model, [("clean", "corrupted")], **params)
    wrote = model.transformer.h[0].writes > 0
    assert wrote == patch == ("write" in protocol["operations"])
    assert ("paired_forward" in protocol["capabilities"]) == patch
    assert protocol["data_roles"] == ["base", "counterfactual"]
    assert any("patch" in call for call in backend.calls) == patch
    if not patch and methodology == "gen_patching":
        assert protocol["components"] == ["lm_head"]


@pytest.mark.parametrize("target,component", [
    ("none", None), ("mlp", "mlp_output"), ("attn", "attention_output"),
])
def test_ablation_requirements_follow_actual_target_write(target, component):
    fn, params, protocol = bound_case("ablation", target=target, layer=0)
    model = model_fixture()
    fn(BackendSpy(), model, ["prompt"], **params)
    block = model.transformer.h[0]
    assert block.mlp.writes == int(target == "mlp")
    assert block.attn.writes == int(target == "attn")
    assert protocol["write_components"] == ([component] if component else [])
    assert ("write" in protocol["operations"]) == (component is not None)


def test_hybrid_ablation_keeps_unresolved_component_explicit():
    _, params, protocol = bound_case("ablation", family="nemotron")
    assert params["target"] == "mixer"
    assert protocol["write_components"] is None
    assert protocol["required_capabilities"] is None


@pytest.mark.parametrize("train", [0, 1])
def test_das_requirements_follow_training_backend_call(train):
    fn, params, protocol = bound_case("das", train=train, layer=0, heldout=1, k=1)
    backend = BackendSpy()
    prompts = [("clean", "corrupted", ("a", "b"))] * 2
    if train:
        with pytest.raises(GradientObserved):
            fn(backend, model_fixture(), prompts, **params)
    else:
        fn(backend, model_fixture(), prompts, **params)
    trained = "train_patch" in backend.calls
    assert trained == bool(train) == ("grad" in protocol["operations"])
    assert ("grad" in protocol["capabilities"]) == trained
    assert "write" in protocol["operations"]


def test_das_seeded_guard_runs_in_check_calls_only():
    """A timed DAS call trains, then evaluates the held-out units once and returns their tokens; a
    check call also evaluates the seeded rotation before training, and raises when the trained
    rotation's interchange accuracy does not beat it (the spy's logits never change)."""
    fn, params, _ = bound_case("das", train=1, layer=0, heldout=1, k=1)

    class Trains(BackendSpy):
        def train_patch(self, *args, **kwargs):
            self.calls.append("train_patch")
            return torch.zeros(())

    prompts = [("clean", "corrupted", ("a", "b"))] * 2
    timed = Trains()
    out = fn(timed, model_fixture(), prompts, **params)
    assert timed.calls == ["session", "train_patch", "patch"]
    assert out.dtype == torch.long and out.shape == (1, 1)
    checked = Trains()
    with pytest.raises(RuntimeError, match="DAS guard"):
        fn(checked, model_fixture(), prompts, **{**params, "check": True})
    assert checked.calls == ["session", "patch", "train_patch", "patch"]


@pytest.mark.parametrize("methodology", ["attribution_patching", "jacobian_collect"])
@pytest.mark.parametrize("grad", [False, True])
def test_gradient_requirements_follow_backend_gradient_entrypoints(methodology, grad):
    fn, params, protocol = bound_case(methodology, grad=grad)
    backend = BackendSpy()
    prompts = ([("clean", "corrupted", ("a", "b"))] if methodology == "attribution_patching"
               else ["prompt"])
    if grad:
        with pytest.raises(GradientObserved):
            fn(backend, model_fixture(), prompts, **params)
    else:
        fn(backend, model_fixture(), prompts, **params)
    observed_grad = any(call in {"attribute", "vjp_batch"} for call in backend.calls)
    assert observed_grad == grad == ("grad" in protocol["operations"])
    assert ("grad" in protocol["capabilities"]) == grad


def test_answer_ids_skip_the_tokenizers_special_prefix():
    """A Llama-3 tokenizer prepends BOS when special tokens are on; the answer id is the content
    token either way."""
    from isb.methodologies.attribution_patching import _answer_ids

    class BosTokenizer:
        def encode(self, text, add_special_tokens=True):
            ids = {" Phil": [1234], " Mary": [5678]}[text]
            return [128000] + ids if add_special_tokens else ids

    model = SimpleNamespace(tokenizer=BosTokenizer())
    assert _answer_ids(model, [("clean", "corrupt", (" Phil", " Mary"))]) == [(1234, 5678)]


@pytest.mark.parametrize("methodology", ["activation_harvest", "gen_capture"])
@pytest.mark.parametrize("export", [False, True])
def test_export_requirements_follow_the_site_the_cell_reads(methodology, export):
    overrides = {"export": export, "layer": 0}
    if methodology == "gen_capture":
        overrides["new_tokens"] = 2
    fn, params, protocol = bound_case(methodology, backend="vllm_async", **overrides)
    model = model_fixture()
    fn(BackendSpy(), model, ["prompt"], **params)
    read_block = model.transformer.h[0].reads > 0
    assert read_block == export == ("activation_export" in protocol["extensions"])
    assert protocol["components"] == (["block_output"] if export else ["lm_head"])
    assert ("full_logits" in protocol["capabilities"]) == (not export)


def test_missing_bound_values_retain_template_scope_without_guessing_defaults():
    template = PROTOCOLS["steering"]
    assert describe_case("steering", {}, template=template, family="gpt2") == {
        "protocol": template.coordinate(), "protocol_scope": "template",
    }


def test_saved_custom_template_is_preserved_for_builtin_method():
    template = replace(PROTOCOLS["steering"], semantic_params=("strength",))
    record = describe_case("steering", {"strength": 0}, template=template, family="gpt2")
    assert record == {"protocol": template.coordinate(), "protocol_scope": "template"}


def test_custom_hook_scope_and_parameter_isolation(monkeypatch):
    monkeypatch.setitem(CASE_DESCRIPTIONS, "custom", (lambda *a, **k: None, None))
    template = InterventionSpec(components=("block_output",), semantic_params=("layers",))

    @case_description("custom", override=True)
    def custom(params, *, template, family):
        assert family == "gpt2"
        params["layers"].append(9)
        return replace(template, operations=("read", "grad"), capabilities=("grad",))

    params = {"layers": [1]}
    record = describe_case("custom", params, template=template, family="gpt2")
    assert params == {"layers": [1]}
    assert record["protocol_scope"] == "case"
    assert "grad" in record["protocol"]["operations"]
    with pytest.raises(ValueError, match="already registered"):
        case_description("custom")(custom)


def test_explicitly_absent_template_stays_absent(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("an absent template must not invoke a specialization hook")

    monkeypatch.setitem(CASE_DESCRIPTIONS, "steering", (forbidden, None))
    assert describe_case("steering", {"alpha": 0}, template=None, family="gpt2") == {
        "protocol": None, "protocol_scope": "template",
    }


def test_missing_hook_retains_explicit_template_scope():
    template = InterventionSpec(components=("block_output",))
    assert describe_case("no_hook", {}, template=template, family="gpt2") == {
        "protocol": template.coordinate(), "protocol_scope": "template",
    }


def test_bad_custom_hook_result_is_loud(monkeypatch):
    monkeypatch.setitem(CASE_DESCRIPTIONS, "bad_hook", (lambda *a, **k: {}, None))
    with pytest.raises(TypeError, match="InterventionSpec or None"):
        describe_case("bad_hook", {}, template=InterventionSpec(), family="gpt2")


def test_protocol_import_remains_torch_free():
    result = subprocess.run(
        [sys.executable, "-c", "import sys; import isb.protocol; assert 'torch' not in sys.modules"],
        cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
