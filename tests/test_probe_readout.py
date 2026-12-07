"""Probe readout (isb/methodologies/probe_readout.py): what each operator computes over the stream
each engine serves, on a family whose module names differ from every bundled one. No GPU."""
import importlib

import pytest
import torch

import isb.methodologies  # noqa: F401  (registers the cells)
import isb.methodologies.probe_readout as probe_mod
from isb.backends.base import Backend, FormError
from isb.methodologies.probe_readout import (apply_operator, host_operator, seeded_rows,
                                             split_spans)
from isb.methodologies.registry import CELLS
from isb.profiles import ModelProfile
from isb.suites import SUITES, suite_cases
from isb.sweep.spec import instantiate
from isb.workloads import WORKLOADS

PROFILE = ModelProfile("probe", "trunk.decoder_blocks", "trunk.final_norm",
                       head_path="output_projection",
                       residual_denotation={"hf": "plain", "vllm": "fused"})
D = 5


def _stream(tokens, seed):
    return torch.randn(tokens, D, generator=torch.Generator().manual_seed(seed))


def _ema(stream, weights, decay):
    """The recurrence itself, one token at a time."""
    e = torch.zeros(weights.shape[0])
    for row in stream:
        e = decay * e + (1 - decay) * (weights @ row)
    return e


def _vllm_last(t):
    return t[-1:, :]


def _hf_last(t):
    return t[:, -1, :]


def test_seeded_rows_are_unit_rows_and_the_same_object_on_every_call():
    rows = seeded_rows(D, 3)
    assert rows is seeded_rows(D, 3) and rows.shape == (3, D)
    assert torch.allclose(rows.norm(dim=-1), torch.ones(3))
    assert not torch.equal(rows, seeded_rows(D, 3, seed=1))


def test_row_independent_operators_read_the_last_token():
    stream, weights = _stream(4, 0), seeded_rows(D, 3)
    kw = dict(decay=0.9, last=_vllm_last)
    assert torch.equal(apply_operator(stream, None, operator="none", **kw), stream[-1:])
    linear = apply_operator(stream, weights, operator="linear", **kw)
    assert torch.allclose(linear, (weights @ stream[-1])[None])
    sae = apply_operator(stream, weights, operator="sae", **kw)
    assert torch.equal(sae, linear.clamp_min(0)) and (linear < 0).any()
    pool = apply_operator(stream, weights, operator="attention_pool", **kw)
    assert pool.shape == (1, 3)
    with pytest.raises(ValueError, match="unknown probe operator"):
        apply_operator(stream, weights, operator="structural_unknown", **kw)


def test_span_operator_is_the_ema_recurrence_over_one_requests_tokens():
    stream, weights = _stream(6, 1), seeded_rows(D, 2)
    out = apply_operator(stream, weights, operator="ema", decay=0.8, last=_vllm_last)
    assert out.shape == (1, 2) and torch.allclose(out[0], _ema(stream, weights, 0.8), atol=1e-6)


def test_span_operator_on_a_left_padded_batch_matches_each_unit_alone():
    weights = seeded_rows(D, 2)
    short, long = _stream(2, 2), _stream(5, 3)
    padded = torch.stack([torch.cat([torch.full((3, D), 7.0), short]), long])   # pad rows are junk
    mask = torch.tensor([[0, 0, 0, 1, 1], [1, 1, 1, 1, 1]])
    out = apply_operator(padded, weights, operator="ema", decay=0.8, last=_hf_last, mask=mask)
    assert torch.allclose(out[0], _ema(short, weights, 0.8), atol=1e-6)        # pads contribute 0
    assert torch.allclose(out[1], _ema(long, weights, 0.8), atol=1e-6)
    unmasked = apply_operator(padded, weights, operator="ema", decay=0.8, last=_hf_last)
    assert not torch.allclose(unmasked[0], out[0])                              # what the mask prevents


class _Run(Backend):
    def __init__(self, name):
        self.name, self.units = name, []

    def last(self, t):
        return t[:, -1, :] if self.name == "hf" else t[-1:, :]

    def run(self, model, prompts, build, *, keep_dtype=False):
        self.units.append(self.many(prompts, "run"))
        return build(list(range(len(prompts))))


class _Model:
    def __init__(self, block_output, mask=None):
        self.trunk = type("Trunk", (), {})()
        self.trunk.decoder_blocks = [None, type("Block", (), {"output": block_output})()]
        self.output_projection = type("Head", (), {"in_features": D})()
        self.inputs = ((), {} if mask is None else {"attention_mask": mask})


def test_hf_cell_reads_the_block_output_and_masks_the_span_by_the_attention_mask():
    short, long = _stream(2, 4), _stream(4, 5)
    padded = torch.stack([torch.cat([torch.zeros(2, D), short]), long])
    mask = torch.tensor([[0, 0, 1, 1], [1, 1, 1, 1]])
    be, model = _Run("hf"), _Model((padded, "attention weights"), mask)
    fn = CELLS[("probe_readout", "*", "hf")]
    weights = seeded_rows(D, 2)
    out = fn(be, model, PROFILE, ["a", "b"], layer=1, operator="ema", width=2, decay=0.7)
    assert torch.allclose(out[0], _ema(short, weights, 0.7), atol=1e-6)
    assert torch.allclose(out[1], _ema(long, weights, 0.7), atol=1e-6)
    sae = fn(be, model, PROFILE, ["a", "b"], layer=1, operator="sae", width=2)
    assert torch.allclose(sae, torch.relu(padded[:, -1] @ weights.T))
    assert torch.equal(fn(be, model, PROFILE, ["a", "b"], layer=1, operator="none"), padded[:, -1])
    assert be.units == [["a", "b"]] * 3


def test_vllm_cell_applies_the_operator_to_hidden_plus_residual(monkeypatch):
    def direction(repo, token_id):
        return torch.zeros(D)

    def repo_of(model):
        return "repo://probe"

    monkeypatch.setattr(probe_mod, "checkpoint_direction", direction)
    monkeypatch.setattr(probe_mod, "checkpoint_of", repo_of)
    hidden, residual = _stream(3, 6), _stream(3, 7)                 # the two elements differ
    be, model = _Run("vllm_async"), _Model((hidden, residual))
    fn = CELLS[("probe_readout", "*", "vllm_async")]
    weights = seeded_rows(D, 2)
    linear = fn(be, model, PROFILE, ["a"], layer=1, operator="linear", width=2)
    assert torch.allclose(linear, ((hidden + residual)[-1] @ weights.T)[None])
    assert not torch.allclose(linear, (hidden[-1] @ weights.T)[None])          # the plain reading
    ema = fn(be, model, PROFILE, ["a"], layer=1, operator="ema", width=2, decay=0.6)
    assert torch.allclose(ema[0], _ema(hidden + residual, weights, 0.6), atol=1e-6)
    none = fn(be, model, PROFILE, ["a"], layer=1, operator="none")
    assert torch.equal(none, (hidden + residual)[-1:])


@pytest.mark.parametrize("backend", ["hf", "vllm_async"])
def test_a_bare_prompt_is_a_form_error(backend):
    with pytest.raises(FormError, match="run takes a nonempty list of units"):
        CELLS[("probe_readout", "*", backend)](_Run(backend), _Model(torch.zeros(1, 1, D)),
                                               PROFILE, "a bare prompt", layer=1, operator="none")


def test_host_operator_runs_user_code_on_captured_rows():
    spans = [_stream(3, 8), _stream(5, 9)]
    weights = seeded_rows(D, 2)

    def last_rows():
        return torch.stack([span[-1] for span in spans])

    def all_rows():
        return split_spans(torch.cat(spans), [3, 5])

    kw = dict(last_rows=last_rows, spans=all_rows)
    assert torch.equal(host_operator("none", 2, 0.9, **kw), last_rows())
    assert torch.allclose(host_operator("sae", 2, 0.9, **kw), torch.relu(last_rows() @ weights.T))
    ema = host_operator("ema", 2, 0.5, **kw)
    assert torch.allclose(ema, torch.stack([_ema(span, weights, 0.5) for span in spans]), atol=1e-6)
    with pytest.raises(RuntimeError, match="captured rows"):
        split_spans(torch.cat(spans), [3, 4])


def test_workload_holds_the_layer_and_varies_the_operator():
    spec, skipped = instantiate(WORKLOADS["probe_readout"], "qwen2.5-7b")
    assert not skipped and {t.params["layer"] for t in spec.tasks} == {14}
    assert [(t.params["operator"], t.params["width"]) for t in spec.tasks] == [
        ("linear", 2), ("sae", 16384), ("ema", 2), ("attention_pool", 2)]
    assert spec.baseline.params == {"layer": 14, "operator": "none"} and spec.effect is None


def test_attached_probes_coalesce_with_token_and_span_modes_and_match_hf(monkeypatch):
    def direction(repo, token_id):
        return torch.zeros(D)

    def repo_of(model):
        return "repo://probe"

    monkeypatch.setattr(probe_mod, "checkpoint_direction", direction)
    monkeypatch.setattr(probe_mod, "checkpoint_of", repo_of)

    short, long = _stream(2, 11), _stream(5, 12)
    padded = torch.stack([torch.cat([torch.full((3, D), 9.0), short]), long])
    mask = torch.tensor([[0, 0, 0, 1, 1], [1, 1, 1, 1, 1]])
    hf_be, hf_model = _Run("hf"), _Model((padded, "attn"), mask)
    hf_fn = CELLS[("probe_readout", "*", "hf")]
    vllm_fn = CELLS[("probe_readout", "*", "vllm_async")]

    class _AttachableModel(_Model):
        def __init__(self, block_output):
            super().__init__(block_output)
            self.attached_modes = {}

        def attach(self, name, module, rows=None):
            self.attached_modes[name] = rows
            if rows == "span":
                setattr(self, name, lambda x: module(x, sizes=[x.shape[0]]))
            else:
                setattr(self, name, module)

    vllm_be = _Run("vllm_async")
    vllm_model = _AttachableModel((0.4 * long, 0.6 * long))
    for op, expected_rows in (("linear", "token"), ("sae", "token"),
                              ("ema", "span"), ("attention_pool", "span")):
        hf_out = hf_fn(hf_be, hf_model, PROFILE, ["short", "long"], layer=1, operator=op, width=2)
        vllm_out = vllm_fn(vllm_be, vllm_model, PROFILE, ["long"], layer=1, operator=op, width=2)
        assert torch.allclose(vllm_out[0], hf_out[1], atol=1e-5), op
    assert sorted(vllm_model.attached_modes.values()) == ["span", "span", "token", "token"]


def test_all_somna_suites_instantiate_and_resolve_backend_configs():
    from isb.jobs.layout import config

    somna_suites = [
        "somna_osdi", "somna-smoke", "somna-eq1-offline-8b", "somna-eq1-offline-70b",
        "somna-eq1-offline-405b", "somna-eq1-online", "somna-eq2-coalesce",
        "somna-eq3-distributed-tp", "somna-eq3-distributed-pp", "somna-eq3-distributed-ep",
        "somna-eq4-kernels", "somna-eq5-taps",
    ]
    for sname in somna_suites:
        suite = SUITES[sname]
        specs = suite_cases(sname)
        assert specs, sname
        assert all(s.protocol is not None for s in specs), sname
        for b in suite.backends:
            cfg = config(b)
            assert cfg.tag, (sname, b)
        if suite.reference is not None:
            assert suite.reference in suite.backends, sname


def test_residual_readout_and_its_suites_keep_their_rows():
    # the probe operators are their own workload: the layer-count sweeps still run six rows
    assert len(WORKLOADS["residual_readout"].rows) == 6
    assert len(suite_cases("layer-count-readout")) == 6
    volume = [s.name for s in suite_cases("transfer-volume")]
    assert volume.count("residual_readout/qwen2.5-7b") == 6 and not any(
        name.startswith("probe_readout") for name in volume)


def test_somna_suite_bundles_the_workload_set():
    names = {s.name for s in suite_cases("somna_osdi")}
    assert names >= {f"{w}/qwen2.5-7b" for w in (
        "gen_steering", "activation_harvest", "gen_capture", "logit_lens", "residual_readout",
        "probe_readout", "activation_patching", "gen_patching", "conditional_gen_monitor",
        "attention_slice", "ablation")}
    assert {"recurrent_state_slice/qwen3.5-4b", "moe_expert_slice/nemotron3-nano-30b"} <= names
    suite = SUITES["somna_osdi"]
    assert suite.reference in suite.backends
    assert all(s.protocol is not None for s in suite_cases("somna_osdi"))


def test_opt_taps_are_the_one_layer_the_probe_reads():
    # baseline and rows all read the half-depth layer, so a tapped engine keeps its CUDA graphs
    spec_taps = importlib.import_module("backends.nnsight-vllm.backend_opt").spec_taps
    spec, _ = instantiate(WORKLOADS["probe_readout"], "qwen2.5-7b")
    assert spec_taps(spec) == ["model.layers.14.output"]
    spec, _ = instantiate(WORKLOADS["probe_readout"], "gpt2")
    assert spec_taps(spec) == ["transformer.h.6.output"]


def test_an_engine_without_coalescing_runs_span_probes_inline_and_attaches_public_names(
        monkeypatch):
    # VLLM._attachable refuses a leading underscore, and a rows="span" module needs the coalescer:
    # with coalescing off only the row-independent probes are attached, and the span ones still
    # compute the operator inline with the same weights
    monkeypatch.setattr(probe_mod, "checkpoint_direction", lambda repo, token_id: torch.zeros(D))
    monkeypatch.setattr(probe_mod, "checkpoint_of", lambda model: "repo://probe")
    stream = _stream(4, 21)

    class _AttachableModel(_Model):
        def __init__(self, block_output):
            super().__init__(block_output)
            self.attached_modes = {}

        def attach(self, name, module, rows=None):
            assert not name.startswith("_"), name
            self.attached_modes[name] = rows
            setattr(self, name, module)

    fn = CELLS[("probe_readout", "*", "vllm_async")]
    for coalesce, modes in ((False, ["token"]), (True, ["span", "token"])):
        be, model = _Run("vllm_async"), _AttachableModel((0.3 * stream, 0.7 * stream))
        be.coalesce = coalesce
        for op in ("linear", "ema"):
            out = fn(be, model, PROFILE, ["prompt"], layer=1, operator=op, width=2)
            if op == "ema":
                assert torch.allclose(out[0], _ema(stream, seeded_rows(D, 2), 0.9), atol=1e-5)
        assert sorted(model.attached_modes.values()) == modes, coalesce
