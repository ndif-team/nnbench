"""Kernel slice cells (isb/methodologies/kernel_slice_inspect.py): which values each slice
denotes, and which slices a system declares unsupported. No GPU; fakes serve what each engine's
module returns."""
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import isb.methodologies  # noqa: F401  (registers the cells)
import isb.methodologies.kernel_slice_inspect as slice_mod
from isb.backends.base import Backend, FormError
from isb.methodologies.attention_pattern import _kernel_input_pattern
from isb.methodologies.kernel_slice_inspect import (_eager_slice, _first_with, _is_moe,
                                                    _kernel_input_slice, window_slice)
from isb.methodologies.registry import CELLS, Unsupported, get_cell
from isb.methodologies.requirements import describe_case
from isb.protocol import PROTOCOLS
from isb.sweep.spec import NotApplicable, instantiate
from isb.workloads import WORKLOADS

ROOT = Path(__file__).resolve().parents[1]


class _Run(Backend):
    """Fake `be.run`: the form check, then the closure over every unit of the call."""
    name = "hf"
    attn_implementation = "eager"

    def __init__(self):
        self.units = []

    def run(self, model, prompts, build, *, keep_dtype=False):
        self.units.append(self.many(prompts, "run"))
        return build(list(range(len(prompts))))


# ---- attention_slice --------------------------------------------------------------------------

def test_eager_slice_is_one_heads_last_query_over_the_last_keys():
    weights = torch.arange(2 * 3 * 4 * 5, dtype=torch.float).reshape(2, 3, 4, 5)   # [B, heads, q, k]
    out = _eager_slice(weights, head=1, window=2)
    assert out.shape == (2, 2) and torch.equal(out, weights[:, 1, -1, -2:])
    with pytest.raises(ValueError, match="no 6-key window"):
        _eager_slice(weights, head=1, window=6)


def test_window_slice_is_the_one_length_check_every_systems_cell_shares():
    row = torch.arange(5.0)
    assert torch.equal(window_slice(row, 3), row[-3:]) and torch.equal(window_slice(row, 5), row)
    with pytest.raises(ValueError, match="a prompt of 5 tokens has no 6-key window"):
        window_slice(row, 6)
    for system in ("vllm-lens", "vllm-hook", "interp-engine-vllm"):
        source = (ROOT / "backends" / system / "cells.py").read_text()
        cell_body = source.split('@cell("attention_slice"')[1].split("\n\n\n")[0]
        assert "window_slice(" in cell_body and "-window:" not in cell_body, system


def _kernel_block(tokens=7, n_heads=4, n_kv=2, size=3, seed=0):
    """A vLLM attention module whose kernel received a post-RoPE query and a grouped key."""
    generator = torch.Generator().manual_seed(seed)
    q = torch.randn(tokens, n_heads * size, generator=generator)
    k = torch.randn(tokens, n_kv * size, generator=generator)
    kernel = SimpleNamespace(sliding_window=None, head_size=size, inputs=((q, k, None), {}))
    return SimpleNamespace(self_attn=SimpleNamespace(attn=kernel, scaling=size ** -0.5))


@pytest.mark.parametrize("head", [0, 1, 2, 3])
def test_kernel_input_slice_matches_the_whole_pattern_for_every_grouped_head(head):
    block = _kernel_block()
    whole = _kernel_input_pattern([block], layers=[0], log=False)        # [1, 1, heads, keys]
    out = _kernel_input_slice(block, head=head, window=3)
    assert out.shape == (1, 3)
    assert torch.allclose(out[0], whole[0, 0, head, -3:], atol=1e-6)


def test_kernel_input_slice_refuses_a_sliding_window_kernel():
    block = _kernel_block()
    block.self_attn.attn.sliding_window = 4
    with pytest.raises(ValueError, match="sliding-window"):
        _kernel_input_slice(block, head=0, window=2)


def _llama_model(weights, logits):
    layer = SimpleNamespace(self_attn=SimpleNamespace(output=("attention output", weights)))
    return SimpleNamespace(model=SimpleNamespace(layers=[None, layer]),
                           lm_head=SimpleNamespace(output=logits))


def test_llama_hf_cell_reads_the_weights_element_and_the_baseline_reads_the_token():
    weights = torch.rand(2, 3, 4, 6)
    logits = torch.zeros(2, 4, 5)
    logits[0, -1, 3] = logits[1, -1, 1] = 1.0
    be, model = _Run(), _llama_model(weights, logits)
    fn = get_cell("attention_slice", "llama", "hf")
    out = fn(be, model, ["a", "b"], layer=1, head=2, window=4)
    assert torch.equal(out, weights[:, 2, -1, -4:]) and be.units == [["a", "b"]]
    assert fn(be, model, ["a", "b"], layer=1, export=False).tolist() == [[3], [1]]


def test_llama_hf_cell_needs_eager_attention_and_a_unit_list():
    be, model = _Run(), _llama_model(torch.rand(1, 2, 3, 4), torch.zeros(1, 3, 5))
    fn = get_cell("attention_slice", "llama", "hf")
    with pytest.raises(FormError, match="run takes a nonempty list of units"):
        fn(be, model, "a bare prompt", layer=1)
    be.attn_implementation = "sdpa"
    with pytest.raises(Unsupported, match="returns no attention weights"):
        fn(be, model, ["a"], layer=1)


def test_attention_slice_runs_only_on_families_with_an_attention_sublayer():
    spec, _ = instantiate(WORKLOADS["attention_slice"], "qwen2.5-7b")
    assert spec.tasks[0].params == {"layer": 14, "head": 0, "window": 16, "export": True}
    assert [r.kind for r in spec.regimes] == ["interactive", "batched"]
    with pytest.raises(NotApplicable, match="attn"):
        instantiate(WORKLOADS["attention_slice"], "nemotron3-nano-4b")
    off = describe_case("attention_slice", {"export": False},
                        template=PROTOCOLS["attention_slice"], family="x")["protocol"]
    assert off["components"] == ["lm_head"]


# ---- recurrent_state_slice --------------------------------------------------------------------

def _chunk_state_tree(state, dispatched):
    """A `linear_attn` envoy whose `.source` holds the chunk loop's state under one transformers
    release's labels, and nothing under the other's."""
    op = SimpleNamespace(output=state)
    if dispatched:
        kernel = SimpleNamespace(last_recurrent_state_2=op)
        call = SimpleNamespace(source=SimpleNamespace(
            implementation_0=SimpleNamespace(source=kernel)))
        return SimpleNamespace(source=SimpleNamespace(torch_chunk_gated_delta_rule_0=call))
    call = SimpleNamespace(source=SimpleNamespace(last_recurrent_state_1=op))
    return SimpleNamespace(source=SimpleNamespace(self_chunk_gated_delta_rule_0=call))


@pytest.mark.parametrize("dispatched", [True, False])
def test_qwen35_hf_reads_one_heads_state_from_the_first_recurrent_layer_at_or_after_the_depth(
        dispatched, monkeypatch):
    def installed():
        return dispatched

    monkeypatch.setattr(slice_mod, "_hub_kernel_dispatch", installed)
    state = torch.arange(1 * 3 * 2 * 4, dtype=torch.float).reshape(1, 3, 2, 4)   # [1, heads, k, v]
    layers = [SimpleNamespace(self_attn=None), SimpleNamespace(self_attn=None),
              SimpleNamespace(linear_attn=_chunk_state_tree(state, dispatched))]
    model = SimpleNamespace(model=SimpleNamespace(layers=layers))
    fn = get_cell("recurrent_state_slice", "qwen3_5", "hf")
    out = fn(_Run(), model, ["one prompt"], layer=1, head=2)
    assert out.shape == (1, 8) and torch.equal(out[0], state[0, 2].flatten())
    with pytest.raises(ValueError, match="no such block"):
        fn(_Run(), SimpleNamespace(model=SimpleNamespace(layers=layers[:2])), ["p"], layer=0)


@pytest.mark.parametrize("position,reason", [("interior", "never formed"),
                                             ("decode", "single-token kernel")])
def test_qwen35_hf_declares_the_states_the_chunked_prefill_does_not_form(position, reason):
    fn = get_cell("recurrent_state_slice", "qwen3_5", "hf")
    with pytest.raises(Unsupported, match=reason):
        fn(_Run(), None, ["p"], layer=0, position=position)
    with pytest.raises(ValueError, match="one unit per call"):
        fn(_Run(), None, ["p", "q"], layer=0)


@pytest.mark.parametrize("family", ["qwen3_5", "nemotron"])
@pytest.mark.parametrize("backend", ["vllm_async", "vllm_sync"])
def test_nnsight_on_vllm_declares_every_recurrent_state_unsupported(family, backend):
    with pytest.raises(Unsupported, match="state cache, not in any module output"):
        get_cell("recurrent_state_slice", family, backend)(None, None, ["p"], layer=3)


# ---- moe_expert_slice -------------------------------------------------------------------------

def _mixer_blocks(gate_output):
    """Single-op blocks: two without a router, then a routed-expert block."""
    plain = SimpleNamespace(mixer=SimpleNamespace(out_proj=None))
    routed = SimpleNamespace(mixer=SimpleNamespace(gate=SimpleNamespace(output=gate_output)))
    return [plain, plain, routed, plain]


def test_first_routed_block_is_found_from_the_module_tree():
    blocks = _mixer_blocks(None)
    assert _first_with(blocks, 0, _is_moe) is blocks[2] and _first_with(blocks, 2, _is_moe) is blocks[2]
    with pytest.raises(ValueError, match="no such block"):
        _first_with(blocks, 3, _is_moe)


@pytest.mark.parametrize("as_tuple", [False, True])
def test_hf_router_logits_are_each_units_last_position_of_the_flattened_rows(as_tuple):
    # transformers flattens the router's input to [B * seq, d]: 2 units x 3 positions x 5 experts
    logits = torch.arange(2 * 3 * 5, dtype=torch.float).reshape(6, 5)
    gate_output = (logits, "weights", "indices") if as_tuple else logits
    model = SimpleNamespace(model=SimpleNamespace(layers=_mixer_blocks(gate_output)))
    fn = get_cell("moe_expert_slice", "nemotron", "hf")
    out = fn(_Run(), model, ["a", "b"], layer=1, experts=[4, 0])
    assert torch.equal(out, logits.reshape(2, 3, 5)[:, -1][:, [4, 0]])


def test_vllm_router_logits_are_the_last_token_of_the_requests_rows():
    logits = torch.arange(4 * 5, dtype=torch.float).reshape(4, 5)             # [tokens, experts]
    model = SimpleNamespace(model=SimpleNamespace(layers=_mixer_blocks((logits, "bias"))))
    out = get_cell("moe_expert_slice", "nemotron", "vllm_async")(_Run(), model, ["a"], layer=0,
                                                                experts=[1, 3])
    assert torch.equal(out, logits[-1:, [1, 3]])


@pytest.mark.parametrize("backend,reason", [("hf", "experts interface"),
                                            ("vllm_async", "not addressable as submodules")])
def test_per_expert_outputs_are_declared_unsupported_on_both_engines(backend, reason):
    fn = get_cell("moe_expert_slice", "nemotron", backend)
    with pytest.raises(Unsupported, match=reason):
        fn(_Run(), None, ["a"], layer=0, site="expert_output")
    with pytest.raises(ValueError, match="unknown expert site"):
        fn(_Run(), None, ["a"], layer=0, site="gate")


def test_recurrent_and_expert_rows_bind_only_to_checkpoints_that_have_the_component():
    for model in ("gpt2", "qwen2.5-7b"):
        for workload in ("recurrent_state_slice", "moe_expert_slice"):
            with pytest.raises(NotApplicable):
                instantiate(WORKLOADS[workload], model)
    assert len(instantiate(WORKLOADS["recurrent_state_slice"], "qwen3.5-4b")[0].tasks) == 3
    assert len(instantiate(WORKLOADS["recurrent_state_slice"], "nemotron3-nano-4b")[0].tasks) == 3
    with pytest.raises(NotApplicable, match="moe"):                  # the 4B is dense
        instantiate(WORKLOADS["moe_expert_slice"], "nemotron3-nano-4b")
    spec, _ = instantiate(WORKLOADS["moe_expert_slice"], "nemotron3-nano-30b")
    assert [t.params["site"] for t in spec.tasks] == [
        "router_logits", "expert_output", "expert_activation"]
    site = describe_case("moe_expert_slice", spec.tasks[0].params,
                         template=PROTOCOLS["moe_expert_slice"], family="nemotron")["protocol"]
    assert site["components"] == ["router_logits"]


def test_somna_kernel_site_readers_and_spec_taps_cover_all_three_kernel_families():
    import importlib

    spec_taps = importlib.import_module("backends.nnsight-vllm.backend_opt").spec_taps

    # 1. W6a: attention_slice via `.kernel.probs` on SDPA HF (no eager fallback) + DeepSeek MLA vLLM
    probs_row = torch.linspace(0.1, 0.6, 6)
    hf_attn = SimpleNamespace(kernel=SimpleNamespace(
        probs=lambda *, heads, query, key: probs_row[key].unsqueeze(0).expand(2, -1)))
    hf_model = SimpleNamespace(model=SimpleNamespace(layers=[None, SimpleNamespace(self_attn=hf_attn)]),
                               lm_head=SimpleNamespace(output=torch.zeros(2, 4, 5)))
    be_sdpa = _Run()
    be_sdpa.attn_implementation = "sdpa"
    out_hf = get_cell("attention_slice", "llama", "hf")(
        be_sdpa, hf_model, ["a", "b"], layer=1, head=0, window=4)
    assert out_hf.shape == (2, 4) and torch.allclose(out_hf[0], probs_row[-4:])

    mla_attn = SimpleNamespace(kernel=SimpleNamespace(probs=lambda *, heads, query, key: probs_row[key]))
    ds_layer = SimpleNamespace(self_attn=SimpleNamespace(mla_attn=SimpleNamespace(mla_attn=mla_attn)))
    ds_model = SimpleNamespace(model=SimpleNamespace(layers=[ds_layer]))
    out_mla = get_cell("attention_slice", "deepseek", "vllm_async")(
        _Run(), ds_model, ["a"], layer=0, head=0, window=3)
    assert out_mla.shape == (1, 3) and torch.allclose(out_mla[0], probs_row[-3:])

    # 2. W6b: recurrent_state_slice via `.kernel` across chunk_boundary, interior, and decode
    chunk_s = torch.arange(6.0).reshape(2, 3)
    inter_s = torch.arange(10.0, 16.0).reshape(2, 3)
    dec_s = torch.arange(20.0, 26.0).reshape(2, 3)

    class _RecDecode(_Run):
        def generate(self, model, prompts, build_step, *, new_tokens, bounded=True, keep_dtype=False,
                     tokens=False):
            return torch.stack([build_step(0), build_step(1)])

    rec_kernel = SimpleNamespace(
        chunk_states=lambda *, chunks, heads: chunk_s,
        states=lambda *, tokens, heads: dec_s if tokens == -1 else inter_s,
    )
    vllm_q35 = SimpleNamespace(language_model=SimpleNamespace(model=SimpleNamespace(
        layers=[SimpleNamespace(linear_attn=SimpleNamespace(kernel=rec_kernel))])))
    rec_fn = get_cell("recurrent_state_slice", "qwen3_5", "vllm_async")
    assert torch.equal(rec_fn(_RecDecode(), vllm_q35, ["p"], layer=0, position="chunk_boundary"),
                       chunk_s.reshape(1, 6))
    assert torch.equal(rec_fn(_RecDecode(), vllm_q35, ["p"], layer=0, position="interior"),
                       inter_s.reshape(1, 6))
    assert torch.equal(rec_fn(_RecDecode(), vllm_q35, ["p"], layer=0, position="decode"),
                       dec_s.reshape(1, 6))

    # 3. W6c: moe_expert_slice via `.kernel.expert_output` & `.kernel.expert_activation`
    exp_kernel = SimpleNamespace(
        expert_output=lambda *, tokens, expert: torch.full((4,), float(expert + 1)),
        expert_activation=lambda *, tokens, slot: torch.full((7,), 3.5),
    )
    ds_moe_layer = SimpleNamespace(mlp=SimpleNamespace(
        gate=SimpleNamespace(output=(torch.arange(16.0).reshape(2, 8), None)),
        experts=SimpleNamespace(kernel=exp_kernel),
    ))
    ds_moe_model = SimpleNamespace(model=SimpleNamespace(layers=[ds_moe_layer]))
    moe_fn = get_cell("moe_expert_slice", "deepseek", "vllm_async")
    out_exp = moe_fn(_Run(), ds_moe_model, ["p"], layer=0, site="expert_output", experts=[0, 2])
    assert out_exp.shape == (1, 8) and out_exp[0, :4].tolist() == [1.0] * 4 and out_exp[0, 4:].tolist() == [3.0] * 4
    act_exp = moe_fn(_Run(), ds_moe_model, ["p"], layer=0, site="expert_activation", slot=0)
    assert act_exp.shape == (1, 7) and torch.all(act_exp == 3.5)

    # 4. Verify `spec_taps` emits `.kernel` taps for W6a/b/c
    s_attn, _ = instantiate(WORKLOADS["attention_slice"], "deepseek-v2-lite")
    assert spec_taps(s_attn) == ["model.layers.14.self_attn.mla_attn.mla_attn.kernel"]
    s_rec_q, _ = instantiate(WORKLOADS["recurrent_state_slice"], "qwen3.5-4b")
    assert spec_taps(s_rec_q) == ["language_model.model.layers.*.linear_attn.kernel"]
    s_rec_n, _ = instantiate(WORKLOADS["recurrent_state_slice"], "nemotron3-nano-4b")
    assert spec_taps(s_rec_n) == ["model.layers.*.mixer.kernel"]
    s_moe, _ = instantiate(WORKLOADS["moe_expert_slice"], "deepseek-v2-lite")
    assert spec_taps(s_moe) == [
        "model.layers.*.mlp.experts.kernel",
        "model.layers.*.mlp.gate.output",
    ]


def test_every_slice_cell_is_registered_for_both_nnsight_engines():
    for key in (("attention_slice", "gpt2"), ("attention_slice", "llama"),
                ("moe_expert_slice", "nemotron")):
        assert (*key, "hf") in CELLS and (*key, "vllm_async") in CELLS
    assert ("recurrent_state_slice", "qwen3_5", "hf") in CELLS
    assert ("recurrent_state_slice", "*", "vllm_async") in CELLS


class _Kernel:
    """`.kernel` as nnsight's paper branch exposes it on every envoy; `probs` serves the last
    `key` entries of a `keys`-long row and records what it was asked for."""

    def __init__(self, keys):
        self.row, self.calls = torch.arange(float(keys)), []

    def probs(self, **spec):
        self.calls.append(spec)
        return self.row[spec["key"]]


def test_kernel_probs_reconstructs_only_the_window_and_a_short_prompt_still_raises():
    inner = SimpleNamespace(kernel=_Kernel(keys=10))
    out = slice_mod._vllm_kernel_probs_slice(inner, head=2, window=4)
    assert inner.kernel.calls == [{"heads": 2, "query": -1, "key": slice(-4, None)}]
    assert out.tolist() == [[6.0, 7.0, 8.0, 9.0]]
    with pytest.raises(ValueError, match="no 4-key window"):
        slice_mod._vllm_kernel_probs_slice(SimpleNamespace(kernel=_Kernel(keys=3)), head=0, window=4)


def test_a_kernel_accessor_alone_does_not_make_a_hybrid_block_recurrent():
    # every envoy has `.kernel`, so a NemotronH attention or MLP block's mixer must not count
    def block(block_type, **mixer):
        return SimpleNamespace(block_type=block_type,
                               mixer=SimpleNamespace(kernel=_Kernel(1), **mixer))

    assert slice_mod._recurrent_submodule(block("attention")) is None
    assert slice_mod._recurrent_submodule(block("mlp")) is None
    assert slice_mod._recurrent_submodule(block("moe", gate="router")) is None
    mamba = block("mamba", A_log=torch.zeros(1))
    assert slice_mod._recurrent_submodule(mamba) is mamba.mixer
    unlabelled = SimpleNamespace(mixer=SimpleNamespace(kernel=_Kernel(1), dt_bias=torch.zeros(1)))
    assert slice_mod._recurrent_submodule(unlabelled) is unlabelled.mixer
