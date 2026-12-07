"""Kernel slice reads: a small, fixed-shape slice of a value an inference kernel computes inside a
block, for three kernel kinds (`Table 1` of SOMNA: FlashAttention/MLA, Gated DeltaNet / Mamba-2
chunked recurrence, and grouped / Triton fused MoE). Each cell uses `module.kernel` on runtimes
that expose SOMNA's boundary-statistic site readers (`nnsight` paper branch) and falls back to the
engine's older public interface or raises `Unsupported` with the source reason when `.kernel` is
absent (`nnsight 0.8.1`).

attention_slice: one head's last-query attention probabilities over the last `window` keys,
`[B, window]`.
- With `.kernel` (`nnsight` paper branch): on HF (`sdpa`, `flash_attention_2`, or `eager`),
  `attn.kernel.probs(heads=head, query=-1, key=slice(-window, None))` reconstructs the exact
  fp32 slice from `lse` without switching to eager; on vLLM (FlashAttention `self_attn.attn.kernel`
  and Triton MLA `self_attn.mla_attn.mla_attn.kernel`, including under `taps` and TP),
  `inner.kernel.probs(heads=head, query=-1, key=slice(-window, None))` reconstructs from `lse` and
  paged KV block tables.
- Without `.kernel` (`nnsight 0.8.1`): HF requires `attn_implementation="eager"` (`output[1]`), and
  vLLM recomputes the single query row from `attn.inputs` (`source="inputs"` realization).

recurrent_state_slice: one head's recurrent state of the first recurrent layer at or after `layer`,
flattened to `[B, key_dim * value_dim]`, at `position`:
- With `.kernel` (`nnsight` paper branch, `linear_attn.kernel` on `qwen3_5`, `mixer.kernel` on
  `nemotron` Mamba-2, across HF and vLLM eager / `taps` / TP):
  - "chunk_boundary": `kernel.chunk_states(chunks=1, heads=head)` (`exact export`).
  - "interior": `kernel.states(tokens=interior_token, heads=head)` (`derived` intra-chunk step).
  - "decode": step 1 of a 2-step greedy `generate` reading `kernel.states(tokens=-1, heads=head)`.
- Without `.kernel` (`nnsight 0.8.1`): HF reads `chunk_boundary` via `.source` on `qwen3_5` and
  raises `Unsupported` on `interior`, `decode`, and all vLLM recurrent layers.

moe_expert_slice: the first routed-expert block at or after `layer`, at the last token:
- "router_logits": `holder.gate.output` for `experts`, `[B, len(experts)]`.
- "expert_output": with `holder.experts.kernel` (`grouped_mm`/`batched_mm` on HF, `TritonExperts`
  on vLLM under TP, EP, and `taps`), each expert `e`'s unscaled down-projection at `tokens=-1`
  concatenated to `[B, len(experts) * hidden]`; without `.kernel`, raises `Unsupported`.
- "expert_activation": `holder.experts.kernel.expert_activation(tokens=-1, slot=slot)`, `[B, d_ff]`.
"""
from __future__ import annotations

import torch

from ..oracle.checks import check_of, tensor_check
from .readout import next_token
from .registry import Unsupported, cell

check_of("recurrent_state_slice")(tensor_check)
check_of("moe_expert_slice")(tensor_check)

INTERIOR_STATE = ("the chunked Gated DeltaNet kernel updates the recurrent state once per chunk "
                  "(transformers torch_chunk_gated_delta_rule: `last_recurrent_state = "
                  "last_recurrent_state * ... + ...` inside `for i in range(num_chunks)`); a state "
                  "at a token between chunk boundaries is never formed without `.kernel.states`")
DECODE_STATE = ("the state after a decode step is formed by the single-token kernel of a cached "
                "generation step (transformers torch_recurrent_gated_delta_rule), which a "
                "one-forward `.source` read without `.kernel` does not run")
VLLM_STATE = ("nnsight 0.8 on vLLM serves no recurrent state without `.kernel`: \"The recurrent "
              "state lives in vLLM's state cache, not in any module output\" "
              "(nnsight docs/models/vllm-parallelism.md); vLLM's Gated DeltaNet and Mamba-2 "
              "layers write the state into `kv_cache` tensors in place")
VLLM_EXPERTS = ("nnsight 0.8 on vLLM serves no per-expert value without `.kernel`: \"Individual "
                "experts are not addressable as submodules: vLLM stacks all local experts into "
                "fused weight tensors consumed by one grouped kernel\" "
                "(nnsight docs/models/vllm-parallelism.md)")
HF_EXPERTS = ("transformers runs MoE experts through its grouped experts interface over stacked "
              "`[experts, ...]` parameters, so no per-expert output is formed without `.kernel` "
              "(nnsight docs/usage/source.md, \"Decorated forwards and dispatchers\")")

INTERIOR_TOKEN = 5


def _has_kernel(module) -> bool:
    return getattr(module, "kernel", None) is not None


def window_slice(row, window):
    """The last `window` entries of a per-key row `[.., keys]`; a row with fewer keys raises, on
    every system's cell."""
    if row.shape[-1] < window:
        raise ValueError(f"a prompt of {row.shape[-1]} tokens has no {window}-key window")
    return row[..., -window:]


def _eager_slice(weights, *, head, window):
    """Eager attention weights `[B, heads, q, k]` -> head `head`'s last query over the last
    `window` keys, `[B, window]`."""
    return window_slice(weights[:, head, -1, :], window)


def _hf_kernel_probs_slice(attn_module, *, head, window):
    """Read `[B, window]` from `attn_module.kernel.probs(...)` on HF, reconstructing only the last
    `window` keys; a prompt shorter than `window` returns fewer and `window_slice` raises."""
    probs = attn_module.kernel.probs(heads=head, query=-1, key=slice(-window, None))
    return window_slice(probs, window)


def _vllm_kernel_probs_slice(inner_attn, *, head, window):
    """Read `[1, window]` from `inner_attn.kernel.probs(...)` on vLLM, reconstructing only the last
    `window` keys (`[window]` -> `[1, window]`); a shorter prompt raises in `window_slice`."""
    probs = inner_attn.kernel.probs(heads=head, query=-1, key=slice(-window, None))
    return window_slice(probs, window).unsqueeze(0)


@cell("attention_slice", family="gpt2", backend="hf")
def attention_slice_gpt2_hf(be, model, units, *, layer, head=0, window=4, export=True):
    attn = model.transformer.h[layer].attn if model is not None else None
    use_kernel = export and _has_kernel(attn)

    def build(rows):
        with torch.no_grad():
            if not export:
                return next_token(model, model.lm_head, "head")
            block = model.transformer.h[layer]
            if use_kernel:
                return _hf_kernel_probs_slice(block.attn, head=head, window=window)
            return _eager_slice(block.attn.source.attention_interface_1.output[1], head=head,
                                window=window)

    return be.run(model, units, build, keep_dtype=True)


@cell("attention_slice", family="gpt2", backend="vllm_async")
def attention_slice_gpt2_vllm(be, model, units, *, layer, head=0, window=4, export=True):
    block = model.transformer.h[layer] if model is not None else None
    inner = getattr(getattr(block, "attn", None), "attn", None)
    use_kernel = export and _has_kernel(inner)

    def build(rows):
        with torch.no_grad():
            if not export:
                return next_token(model, None, "engine")
            blk = model.transformer.h[layer]
            if use_kernel:
                return _vllm_kernel_probs_slice(blk.attn.attn, head=head, window=window)
            return _eager_slice(blk.attn.source.attention_interface_1.output[1], head=head,
                                window=window)

    return be.run(model, units, build, keep_dtype=True)


@cell("attention_slice", family="llama", backend="hf")
@cell("attention_slice", family="deepseek", backend="hf")
def attention_slice_llama_hf(be, model, units, *, layer, head=0, window=4, export=True,
                             source="auto"):
    attn = (model.model.layers[layer].self_attn
            if model is not None and getattr(model, "model", None) is not None
            and model.model.layers[layer] is not None else None)
    use_kernel = export and source != "eager" and _has_kernel(attn)
    if export and not use_kernel and be.attn_implementation != "eager":
        raise Unsupported(
            f"attn_implementation={be.attn_implementation!r} returns no attention weights without "
            "`.kernel`: transformers 5.12.1 sdpa_attention_forward returns (attn_output, None) "
            "(integrations/sdpa_attention.py:104); only eager materializes them")

    def build(rows):
        with torch.no_grad():
            if not export:
                return next_token(model, model.lm_head, "head")
            sa = model.model.layers[layer].self_attn
            if use_kernel:
                return _hf_kernel_probs_slice(sa, head=head, window=window)
            return _eager_slice(sa.output[1], head=head, window=window)

    return be.run(model, units, build, keep_dtype=True)


def _kernel_input_slice(block, *, head, window):
    """Head `head`'s last-query attention probabilities over the last `window` keys, `[1, window]`,
    from the inputs of vLLM's attention kernel: the post-RoPE query `[tokens, heads * size]` and
    key `[tokens, kv_heads * size]` (the pre-`.kernel` fallback / ablation)."""
    attn = block.self_attn
    kernel = attn.attn
    if kernel.sliding_window is not None:
        raise ValueError("sliding-window attention; the last query does not attend to every key")
    args, _ = kernel.inputs
    q, k = args[0], args[1]
    size = kernel.head_size
    n_heads, n_kv = q.shape[-1] // size, k.shape[-1] // size
    query = q[-1].reshape(n_heads, size)[head].float()                           # [size]
    keys = k.reshape(k.shape[0], n_kv, size)[:, head // (n_heads // n_kv)].float()   # [tokens, size]
    probs = torch.softmax((keys @ query) * attn.scaling, dim=-1)                 # [tokens]
    return window_slice(probs, window).unsqueeze(0)


@cell("attention_slice", family="llama", backend="vllm_async",
      realizations=[{"source": "inputs"}])
def attention_slice_llama_vllm(be, model, units, *, layer, head=0, window=4, export=True,
                               source="auto"):
    block = model.model.layers[layer] if model is not None else None
    inner = getattr(getattr(block, "self_attn", None), "attn", None)
    use_kernel = export and source != "inputs" and _has_kernel(inner)

    def build(rows):
        with torch.no_grad():
            if not export:
                return next_token(model, None, "engine")
            if use_kernel:
                return _vllm_kernel_probs_slice(inner, head=head, window=window)
            return _kernel_input_slice(block, head=head, window=window)

    return be.run(model, units, build, keep_dtype=True)


@cell("attention_slice", family="deepseek", backend="vllm_async")
def attention_slice_deepseek_vllm(be, model, units, *, layer, head=0, window=4, export=True):
    block = model.model.layers[layer] if model is not None else None
    mla = getattr(getattr(getattr(block, "self_attn", None), "mla_attn", None), "mla_attn", None)
    if export and not _has_kernel(mla):
        raise Unsupported("DeepSeek multi-head latent attention (`mla_attn`) requires SOMNA's "
                          "`mla_attn.kernel` site reader (`nnsight.modeling.vllm.mla`)")

    def build(rows):
        with torch.no_grad():
            if not export:
                return next_token(model, None, "engine")
            return _vllm_kernel_probs_slice(mla, head=head, window=window)

    return be.run(model, units, build, keep_dtype=True)


def _first_with(blocks, layer, has):
    """The first block at or after `layer` for which `has(block)` holds, read off the module tree
    of the loaded model."""
    for i in range(layer, len(blocks)):
        if blocks[i] is not None and has(blocks[i]):
            return blocks[i]
    raise ValueError(f"no such block at or after layer {layer} of {len(blocks)}")


def _recurrent_submodule(block):
    """Return a block's recurrent submodule (`linear_attn` on Qwen3.5 GDN, `mixer` on NemotronH
    Mamba-2 when it has no `gate` and no `self_attn`/MLP split), or `None`."""
    if getattr(block, "linear_attn", None) is not None:
        return block.linear_attn
    mixer = getattr(block, "mixer", None)
    # structural Mamba-2 markers only: every envoy has a `.kernel` accessor
    if mixer is not None and getattr(mixer, "gate", None) is None and (
            getattr(block, "block_type", None) == "mamba"
            or getattr(mixer, "A_log", None) is not None
            or getattr(mixer, "dt_bias", None) is not None):
        return mixer
    return None


def _is_recurrent(block):
    return _recurrent_submodule(block) is not None


def _hub_kernel_dispatch():
    """Whether the installed transformers wraps the Gated DeltaNet kernel in its hub-kernel
    dispatcher (`@use_kernel_func_from_hub_with_fallback`: 5.19.0 does, 5.12.1 does not)."""
    from transformers.models.qwen3_5 import modeling_qwen3_5 as source

    return hasattr(source, "use_kernel_func_from_hub_with_fallback")


def _chunk_state(linear_attn, dispatched):
    """Legacy `.source` fallback for `chunk_boundary` on Qwen3.5 HF when `.kernel` is absent."""
    if dispatched:
        call = linear_attn.source.torch_chunk_gated_delta_rule_0
        return call.source.implementation_0.source.last_recurrent_state_2
    return linear_attn.source.self_chunk_gated_delta_rule_0.source.last_recurrent_state_1


def _run_recurrent_kernel(be, model, rec_mod, units, *, position: str, head: int, batched: bool):
    """Read `rec_mod.kernel` for `position` in `("chunk_boundary", "interior", "decode")`."""
    def _flat(state):
        return state.flatten(1).clone() if batched else state.reshape(1, -1).clone()

    if position == "chunk_boundary":
        def build(rows):
            with torch.no_grad():
                return _flat(rec_mod.kernel.chunk_states(chunks=1, heads=head))
        return be.run(model, units, build, keep_dtype=True)
    if position == "interior":
        def build(rows):
            with torch.no_grad():
                return _flat(rec_mod.kernel.states(tokens=INTERIOR_TOKEN, heads=head))
        return be.run(model, units, build, keep_dtype=True)
    if position == "decode":
        def step(index):
            with torch.no_grad():
                return _flat(rec_mod.kernel.states(tokens=-1, heads=head))
        steps = be.generate(model, units, step, new_tokens=2, bounded=True, keep_dtype=True)
        return steps[1]                                                 # [B, key_dim * value_dim]
    raise ValueError(f"unknown state position {position!r}")


@cell("recurrent_state_slice", family="qwen3_5", backend="hf")
@cell("recurrent_state_slice", family="nemotron", backend="hf")
def recurrent_state_slice_hf(be, model, units, *, layer, position="chunk_boundary", head=0):
    if position not in ("chunk_boundary", "interior", "decode"):
        raise ValueError(f"unknown state position {position!r}")
    if len(units) != 1:
        # a padded batch's pad tokens pass through the recurrence ahead of the prompt's
        raise ValueError(f"recurrent_state_slice on HF takes one unit per call, got {len(units)}")
    blocks = model.model.layers if model is not None else None
    rec_mod = (_recurrent_submodule(_first_with(blocks, layer, _is_recurrent))
               if blocks is not None else None)
    if _has_kernel(rec_mod):
        return _run_recurrent_kernel(be, model, rec_mod, units, position=position, head=head,
                                     batched=True)
    if position == "interior":
        raise Unsupported(INTERIOR_STATE)
    if position == "decode":
        raise Unsupported(DECODE_STATE)
    if model is not None and not any(getattr(b, "linear_attn", None) is not None
                                     for b in blocks[layer:] if b is not None):
        raise Unsupported("Mamba-2 recurrent states on HF require `.kernel` (`nnsight` paper "
                          "branch `modeling/kernels/recurrent.py`)")
    dispatched = _hub_kernel_dispatch()

    def build(rows):
        with torch.no_grad():
            block = _first_with(model.model.layers, layer,
                                lambda b: getattr(b, "linear_attn", None) is not None)
            state = _chunk_state(block.linear_attn, dispatched).output   # [1, heads, key, value]
            return state[:, head].flatten(1).clone()

    return be.run(model, units, build, keep_dtype=True)


@cell("recurrent_state_slice", family="*", backend="vllm_async")
def recurrent_state_slice_vllm(be, model, m, units, *, layer, position="chunk_boundary", head=0):
    if position not in ("chunk_boundary", "interior", "decode"):
        raise ValueError(f"unknown state position {position!r}")
    if model is None:
        raise Unsupported(VLLM_STATE)
    blocks = m.blocks(model)
    try:
        block = _first_with(blocks, layer, _is_recurrent)
    except ValueError as err:
        raise Unsupported(VLLM_STATE) from err
    rec_mod = _recurrent_submodule(block)
    if not _has_kernel(rec_mod):
        raise Unsupported(VLLM_STATE)
    return _run_recurrent_kernel(be, model, rec_mod, units, position=position, head=head,
                                 batched=False)


def _moe_holder(block):
    """Return the submodule holding `.gate` (and `.experts` when present), or `None`."""
    for attr in ("mixer", "mlp"):
        sub = getattr(block, attr, None)
        if sub is not None and hasattr(sub, "gate"):
            return sub
    return None


def _is_moe(block):
    return _moe_holder(block) is not None


def _check_site(site):
    if site not in ("router_logits", "expert_output", "expert_activation"):
        raise ValueError(f"unknown expert site {site!r}")


@cell("moe_expert_slice", family="nemotron", backend="hf")
@cell("moe_expert_slice", family="deepseek", backend="hf")
@cell("moe_expert_slice", family="qwen3_5", backend="hf")
def moe_expert_slice_hf(be, model, units, *, layer, site="router_logits", experts=(0,), slot=0):
    _check_site(site)
    holder = (_moe_holder(_first_with(model.model.layers, layer, _is_moe))
              if model is not None else None)
    exp_mod = getattr(holder, "experts", None)
    if site in ("expert_output", "expert_activation") and not _has_kernel(exp_mod):
        raise Unsupported(HF_EXPERTS)

    def build(rows):
        with torch.no_grad():
            h = _moe_holder(_first_with(model.model.layers, layer, _is_moe))
            if site == "router_logits":
                out = h.gate.output
                logits = out[0] if isinstance(out, tuple) else out
                last = logits.reshape(len(rows), -1, logits.shape[-1])[:, -1]   # [B, num_experts]
                return last[:, list(experts)]
            if site == "expert_activation":
                return h.experts.kernel.expert_activation(tokens=-1, slot=slot).clone()
            parts = [h.experts.kernel.expert_output(tokens=-1, expert=int(e)) for e in experts]
            return torch.cat(parts, dim=-1).clone()                             # [B, |E| * hidden]

    return be.run(model, units, build, keep_dtype=True)


@cell("moe_expert_slice", family="nemotron", backend="vllm_async")
@cell("moe_expert_slice", family="deepseek", backend="vllm_async")
@cell("moe_expert_slice", family="qwen3_5", backend="vllm_async")
@cell("moe_expert_slice", family="qwen3_5", backend="nnsight_opt")
def moe_expert_slice_vllm(be, model, units, *, layer, site="router_logits", experts=(0,), slot=0):
    _check_site(site)
    if hasattr(be, "clear_edit"):
        be.clear_edit()
    blocks = (model.language_model.model.layers
              if model is not None and hasattr(model, "language_model")
              else model.model.layers if model is not None else None)
    holder = _moe_holder(_first_with(blocks, layer, _is_moe)) if blocks is not None else None
    exp_mod = getattr(holder, "experts", None)
    if site in ("expert_output", "expert_activation") and not _has_kernel(exp_mod):
        raise Unsupported(VLLM_EXPERTS)

    def build(rows):
        with torch.no_grad():
            if site == "router_logits":
                out = holder.gate.output
                logits = out[0] if isinstance(out, tuple) else out              # [tokens, experts]
                return logits[-1:, list(experts)].clone()
            if site == "expert_activation":
                return exp_mod.kernel.expert_activation(tokens=-1, slot=slot).unsqueeze(0).clone()
            parts = [exp_mod.kernel.expert_output(tokens=-1, expert=int(e)) for e in experts]
            return torch.cat(parts, dim=-1).unsqueeze(0).clone()                # [1, |E| * hidden]

    return be.run(model, units, build, keep_dtype=True)
