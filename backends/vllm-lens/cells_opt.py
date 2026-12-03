"""vLLM-Lens cells in the fastest documented realization (backend `vllm_lens_opt`).

Extends `backends/vllm-lens/cells.py` wherever vLLM-Lens (1.2.1 and 1.3.0) offers a faster
documented path:
- Persistent worker hooks (`LLM.register_hooks` / `LLM.collect_hook_results`,
  `_activations_plugin.py`) on offline `vllm.LLM` eliminate per-request `set_hook_data` /
  `get_hook_results` / `clear_hook_contexts` RPCs (`2B + 2` RPCs -> `0` on write-only timed calls
  and `2` batch RPCs on readouts) and keep closure state (such as Jacobian-lens transport maps)
  resident on the worker GPU across requests. On `AsyncLLM` (`opt/async`) write-only timed calls
  register the hook the way vLLM-Lens's server does (`POST /v1/hooks/register`), removing four RPCs
  per request; readouts keep per-request `apply_hooks`, since a bulk collect drains the results of
  every request in flight.
- `logit_lens` stacks every layer's last row on the GPU and runs one unembedding pass at the
  deepest read layer instead of one full-vocab projection per layer.
- `jacobian_lens` deduplicates closures across prompts sharing a readout index, caches transport
  maps on the worker GPU (`on_device`), and applies a single batched matmul + unembedding at the
  deepest read layer.
- `ablation` zeroes MLP or attention outputs through hooks, using persistent hooks on `vllm.LLM`.
- `steering` and `gen_steering` use persistent hooks on `vllm.LLM` when `scale_by="mean_norm"`
  requires a `Hook` (while `token_norm` and `calibrated_mean_norm` keep `SteeringVector`).
- `gen_capture` records only `h[-1:]` per step on the GPU and copies `[new_tokens, d]` once at the
  final decode step instead of streaming the full prompt + decode prefix via
  `output_residual_stream`.
"""
import sys

import cloudpickle
import torch
import torch.nn.functional as F

from isb.methodologies.jacobian_lens import load_fitted, orthogonal
from isb.methodologies.registry import Unsupported, cell
from isb.methodologies.steering import resolve_token
from isb.data import locate

from .backend import clear_persistent_hooks
from .cells import (
    _autograd_unsupported, _direction, _generated_tokens, _in_order, _logits, _monitor, _read_last,
    _rows, _steer_args, _steps, activation_harvest, activation_patching, attention_pattern,
    conditional_gen_monitor as _monitor_base, das, gen_patching,
    gen_steering as _gen_steering_base, steering as _steering_base,
)

# The hook closures travel to the engine-core process by value; this module is not on its path.
cloudpickle.register_pickle_by_value(sys.modules[__name__])

_GREEDY = {"temperature": 0.0, "top_p": 1.0}


def _rank0():
    """Whether this worker is tensor-parallel rank 0, the one rank that computes and keeps a
    request's readouts."""
    from vllm.distributed.parallel_state import get_tensor_model_parallel_rank

    return get_tensor_model_parallel_rank() == 0


def _unembed(ctx, x):
    """Logits of the rows `x`: final norm, then the unembedding, in the engine's dtype on the GPU."""
    return F.linear(ctx.model.model.norm(x), ctx.get_parameter("lm_head.weight"))


def _can_persist(model) -> bool:
    """Whether `model.llm` collects persistent hooks' results in bulk (offline `vllm.LLM`): the
    readouts' persistent form."""
    return hasattr(model.llm, "collect_hook_results")


def _can_persist_write(model) -> bool:
    """Whether `model.llm` registers persistent hooks: offline `vllm.LLM`, and the serving engine
    through the server's register RPCs (`backend.AsyncRequests.register_hooks`). The write-only
    timed calls' form."""
    return hasattr(model.llm, "register_hooks")


def _ensure_persistent(model, key, build_hooks):
    """Register `build_hooks()` persistently under `key` when not already active; concurrent
    clients of one engine register it once (`register_hooks` appends)."""
    with model.persist_lock:
        if model.persistent_key != key:
            if model.persistent_key is not None:
                model.llm.clear_hooks()
            model.llm.register_hooks(build_hooks())
            model.persistent_key = key


def _persistent_write(model, prompts, key, build_hooks, *, new_tokens=1):
    """Run a write-only hooked generation with persistent hooks registered once on `model.llm`."""
    _ensure_persistent(model, key, build_hooks)
    return _generated_tokens(model, prompts, new_tokens=new_tokens, keep_persistent=True)


def _persistent_read(model, prompts, key, build_hooks, *, max_tokens=1, extra=None, read_index=0,
                     with_outputs=False):
    """Run a hooked readout generation with persistent hooks on `model.llm`, collecting all
    requests' `ctx.saved` dicts in one batch RPC and clearing accumulated contexts afterwards."""
    from vllm import SamplingParams

    _ensure_persistent(model, key, build_hooks)
    params = SamplingParams(max_tokens=max_tokens, min_tokens=max_tokens, **_GREEDY,
                            extra_args=dict(extra) if extra else None)
    try:
        outs = model.llm.generate(list(prompts), params, use_tqdm=False)
        raw = model.llm.collect_hook_results()
    finally:
        model.llm.collective_rpc("clear_persistent_hook_results")
    idx_key = str(read_index)
    by_prefix = {rid.rsplit("-", 1)[0]: ctxs for rid, ctxs in raw.items() if "-" in rid}
    saved = []
    for out in outs:
        req_id = out.request_id
        ctxs = raw.get(req_id)
        if ctxs is None:
            ctxs = by_prefix.get(req_id)
        if ctxs is None:
            prefix = f"{req_id}-"
            ctxs = next((v for k, v in raw.items() if k.startswith(prefix)), {})
        saved.append(ctxs.get(idx_key, {}))
    return (outs, saved) if with_outputs else saved


def _hooked(model, prompts, fns, layers, *, max_tokens=1, extra=None, with_outputs=False):
    """Per-request `apply_hooks` fallback (used on `AsyncLLM` and per-prompt closures)."""
    from vllm import SamplingParams
    from vllm_lens import Hook

    clear_persistent_hooks(model)

    def params(fn):
        return SamplingParams(max_tokens=max_tokens, min_tokens=max_tokens, **_GREEDY, extra_args={
            **(extra or {}), "apply_hooks": [Hook(fn=fn, layer_indices=sorted(set(layers)))]})

    sampling = params(fns[0]) if all(fn is fns[0] for fn in fns) else [params(fn) for fn in fns]
    outs = model.llm.generate(list(prompts), sampling, use_tqdm=False)
    saved = [out.hook_results["0"] for out in outs]
    return (outs, saved) if with_outputs else saved


def _hooks_request(model, prompts, hooks, *, read_index):
    """One `generate` over `prompts` with the same list of per-request hooks."""
    from vllm import SamplingParams

    clear_persistent_hooks(model)
    params = SamplingParams(max_tokens=1, min_tokens=1, **_GREEDY, extra_args={"apply_hooks": hooks})
    outs = model.llm.generate(list(prompts), params, use_tqdm=False)
    return [out.hook_results[str(read_index)] for out in outs]


@cell("logit_lens", family="llama", backend="vllm_lens_opt")
def logit_lens(be, model, units, *, layers="all", check=False):
    """The logit lens with one unembedding pass per request: each layer's top-1 token id
    `[n_layers, B, 1]` for a timed call (via persistent hooks on `vllm.LLM`), the logits
    `[n_layers, B, vocab]` in fp32 for an untimed check call (fetched per request so large batches
    never exceed `msgspec`'s 4 GiB single-message limit on `get_all_hook_results`)."""
    n = model.n_layers
    idx = list(range(n)) if layers == "all" else [i % n for i in layers]
    hooked = sorted(set(idx))
    last = hooked[-1]

    def lens(ctx, h):
        if not _rank0():
            return
        # h is a view into the layer's clone of the whole batch (`_worker_ext.py`: hook_hidden is
        # cloned once per layer, each request gets hook_hidden[start:end]); a kept view would hold
        # every layer's [total_tokens, d] clone until the last layer, so the row is copied
        ctx.saved.setdefault("_rows", []).append(h[-1:].clone())
        if ctx.layer_idx == last:
            stacked = torch.cat(ctx.saved.pop("_rows"))
            logits = _unembed(ctx, stacked)
            ctx.saved["lens"] = (logits.float() if check else logits.argmax(-1, keepdim=True)).cpu()

    if _can_persist(model) and not check:
        from vllm_lens import Hook

        key = ("logit_lens", tuple(hooked))
        saved = _persistent_read(model, units, key,
                                 lambda: [Hook(fn=lens, layer_indices=hooked)])
    else:
        saved = _hooked(model, units, [lens] * len(units), hooked)
    stacked = torch.stack([s["lens"] for s in saved], dim=1)
    return _in_order(stacked, hooked, idx)


def _transport(model, transport, layers):
    """The J-lens transport for the read `layers` in the engine's dtype on the host."""
    if transport is None:
        return None
    key = (transport, tuple(layers)) if isinstance(transport, (int, str)) else None
    if key in model.transports:
        return model.transports[key]
    if isinstance(transport, int):
        maps = orthogonal(model.config.hidden_size, transport)
    elif isinstance(transport, torch.Tensor):
        maps = transport
    else:
        per_layer = load_fitted(transport) if isinstance(transport, str) else transport
        maps = torch.stack([per_layer[i] for i in layers])
    maps = maps.to(model.dtype)
    if key is not None:
        model.transports[key] = maps
    return maps


def _jlens_opt_fn(maps, last, pos, check):
    """Stacked J-lens closure keeping `maps` cached on the worker GPU (`on_device`) across calls."""
    on_device = []

    def lens(ctx, h):
        if not _rank0():
            return
        ctx.saved.setdefault("_rows", []).append(h[pos].unsqueeze(0).clone())   # a copy, not a view
        if ctx.layer_idx == last:
            x = torch.cat(ctx.saved.pop("_rows"))                           # [n_layers, d]
            if maps is not None:
                if not on_device:
                    on_device.append(maps.to(h.device))
                J = on_device[0]
                x = x @ J.T if J.dim() == 2 else torch.bmm(J, x.unsqueeze(-1)).squeeze(-1)
            if check and "lens" in ctx.saved:     # a chunked prefill reached the last layer twice
                ctx.saved["chunked"] = True
            ctx.saved["lens"] = _unembed(ctx, x).cpu()

    return lens


@cell("jacobian_lens", family="llama", backend="vllm_lens_opt")
def jacobian_lens(be, model, units, *, layers="all", position="last", transport=None,
                  check=False):
    """Stacked J-lens readout: deduplicates closures by resolved position, caches `maps` on the
    worker GPU (`on_device`), and uses persistent hooks on offline `vllm.LLM` when all prompts
    share one readout index (such as `position='last'`). Output `[n_layers, B, vocab]`."""
    n = model.n_layers
    idx = list(range(n)) if layers == "all" else [i % n for i in layers]
    hooked = sorted(set(idx))
    maps = _transport(model, transport, hooked)
    last = hooked[-1]
    positions = [locate(model.tokenizer, unit, position) for unit in units]
    unique_pos = set(positions)
    est_bytes = len(units) * len(hooked) * int(model.config.vocab_size) * 4
    if (_can_persist(model) and not check and len(unique_pos) == 1
            and isinstance(transport, (type(None), int, str)) and est_bytes < (1 << 30)):
        from vllm_lens import Hook

        pos0 = positions[0]
        key = ("jacobian_lens", tuple(hooked), pos0, transport)
        saved = _persistent_read(
            model, units, key,
            lambda: [Hook(fn=_jlens_opt_fn(maps, last, pos0, False), layer_indices=hooked)])
    else:
        by_pos = {pos: _jlens_opt_fn(maps, last, pos, check) for pos in unique_pos}
        saved = _hooked(model, units, [by_pos[pos] for pos in positions], hooked)
    if check and any(s.get("chunked") for s in saved):
        raise RuntimeError("a prefill was chunked; the readout position is not in one forward")
    stacked = torch.stack([s["lens"] for s in saved], dim=1)                    # [n_hooked, B, vocab]
    return _in_order(stacked, hooked, idx)                                      # [n_layers, B, vocab]


def _ablation_hooks(layer, last, target):
    from vllm_lens import Hook

    if target == "mlp":
        if layer + 1 > last:
            raise Unsupported("zeroing the last layer's MLP needs a pre-hook on the layer after it")

        def zero_mlp(ctx, h):
            return torch.zeros_like(h)          # layer+1's hidden input is layer's MLP output

        return [Hook(fn=zero_mlp, layer_indices=[layer + 1], pre=True)]
    if target == "attn":
        if layer == 0:
            raise Unsupported("the stream before layer 0 is not a decoder-layer output")

        def drop_attn(ctx, h):
            if ctx.layer_idx == layer - 1:
                ctx.saved["_before"] = h                 # the stream entering `layer`
                return None
            before = ctx.saved.pop("_before")
            block = ctx.model.model.layers[layer]
            return before + block.mlp(block.post_attention_layernorm(before))

        return [Hook(fn=drop_attn, layer_indices=[layer - 1, layer])]
    if target != "none":
        raise ValueError(f"unknown ablation target {target!r}")
    return []


@cell("ablation", family="llama", backend="vllm_lens_opt")
def ablation(be, model, units, *, layer=6, target="mlp", check=False):
    """Zero `target` at `layer` through hooks (`target="none"`: none). On offline `vllm.LLM` a
    timed call registers the ablation hook persistently so timed batches run with zero per-call RPCs."""
    from vllm_lens import Hook

    layer = layer % model.n_layers
    last = model.n_layers - 1
    hooks = _ablation_hooks(layer, last, target)
    if not check:
        if not hooks:
            return _generated_tokens(model, units)                                  # [B, 1]
        if _can_persist_write(model):
            return _persistent_write(model, units, ("ablation", layer, target), lambda: hooks)
        return _generated_tokens(model, units, {"apply_hooks": hooks})              # [B, 1]
    readout = Hook(fn=_read_last(last), layer_indices=[last])
    return _logits(_hooks_request(model, units, [*hooks, readout], read_index=len(hooks)))


@cell("steering", family="llama", backend="vllm_lens_opt")
def steering(be, model, units, *, layer=8, layers=None, target=" Rome", alpha=6.0,
             scale_by="mean_norm", check=False):
    """`cells.py`'s steering, using persistent hooks on offline `vllm.LLM` when `scale_by="mean_norm"`
    requires a `Hook` (while `token_norm` and `calibrated_mean_norm` use `SteeringVector`)."""
    last = model.n_layers - 1
    steered = [i % model.n_layers for i in (layers if layers is not None else [layer])]
    if alpha != 0 and last in steered:
        raise ValueError(f"steer layers {steered} include the read-out layer; pick layers < {last}")
    if not (_can_persist_write(model) and alpha != 0 and not check):
        return _steering_base(be, model, units, layer=layer, layers=layers, target=target,
                              alpha=alpha, scale_by=scale_by, check=check)
    steer = _steer_args(be, model, units, steered, target, alpha, scale_by)
    if "apply_hooks" not in steer:
        return _steering_base(be, model, units, layer=layer, layers=layers, target=target,
                              alpha=alpha, scale_by=scale_by, check=check)
    key = ("steering_mean_norm", target, tuple(steered), alpha)
    return _persistent_write(model, units, key, lambda: steer["apply_hooks"])


def _token_norm_fn(layers, direction, alpha):
    """Per-token norm-scaled steer at each of `layers` as a persistent Hook, avoiding per-request
    `SteeringVector` RPCs on `AsyncLLM` (matches `_monitor_fn` and
    `SteeringVector(norm_match=True)`)."""
    layers = frozenset(layers)
    moved = []

    def steer(ctx, h):
        if ctx.layer_idx in layers:
            if not moved:
                moved.append(direction.to(device=h.device, dtype=h.dtype))
            return h + (alpha * h.norm(dim=-1, keepdim=True)) * moved[0]
        return None
    return steer


@cell("gen_steering", family="llama", backend="vllm_lens_opt")
def gen_steering(be, model, units, *, layer=8, target=" Rome", alpha=6.0, new_tokens=8,
                 scale_by="mean_norm", layers=None, check=False):
    """`cells.py`'s decode steering, using persistent hooks on both offline `vllm.LLM` and
    online `AsyncLLM` for `scale_by="mean_norm"` and `scale_by="token_norm"`. `layers` replaces
    `layer`: every listed layer is steered, `alpha / len(layers)` each."""
    steered = [i % model.n_layers for i in (layers if layers is not None else [layer])]
    scale = scale_by
    if not (_can_persist_write(model) and alpha != 0 and scale in ("mean_norm", "token_norm") and not check):
        return _gen_steering_base(be, model, units, layer=layer, layers=layers, target=target,
                                  alpha=alpha, new_tokens=new_tokens, scale_by=scale_by,
                                  check=check)
    if scale == "token_norm":
        from vllm_lens import Hook

        direction = _direction(model, resolve_token(model.tokenizer, target))
        key = ("gen_steering_token_norm", target, tuple(steered), alpha)
        share = alpha / len(steered)
        tokens = _persistent_write(
            model, units, key,
            lambda: [Hook(fn=_token_norm_fn(steered, direction, share),
                          layer_indices=sorted(set(steered)))],
            new_tokens=new_tokens,
        )
        return tokens.t().unsqueeze(-1)
    steer = _steer_args(be, model, units, steered, target, alpha, scale)
    key = ("gen_steering_mean_norm", target, tuple(steered), alpha)
    tokens = _persistent_write(model, units, key, lambda: steer["apply_hooks"],
                               new_tokens=new_tokens)
    return tokens.t().unsqueeze(-1)


def _last_row_stack(last):
    """Keep a copy of the request's last row at each hooked layer on the GPU and copy the stack to
    the host once."""
    def read(ctx, h):
        if not _rank0():
            return
        ctx.saved.setdefault("_rows", []).append(h[-1:].clone())
        if ctx.layer_idx == last:
            ctx.saved["stream"] = torch.cat(ctx.saved.pop("_rows")).cpu()
    return read


@cell("residual_readout", family="llama", backend="vllm_lens_opt")
def residual_readout(be, model, units, *, layers):
    """Last-token residual readout at `layers`, using persistent hooks on offline `vllm.LLM`."""
    n = model.n_layers
    read = [i % n for i in layers]
    hooked = sorted(set(read))
    last = hooked[-1]
    if _can_persist(model):
        from vllm_lens import Hook

        key = ("residual_readout", tuple(hooked))
        saved = _persistent_read(model, units, key,
                                 lambda: [Hook(fn=_last_row_stack(last), layer_indices=hooked)])
    else:
        saved = _hooked(model, units, [_last_row_stack(last)] * len(units), hooked)
    stacked = torch.stack([s["stream"] for s in saved], dim=1)                  # [n_hooked, B, d]
    return _in_order(stacked, hooked, read)                                     # [len(layers), B, d]


@cell("gen_capture", family="llama", backend="vllm_lens_opt")
def gen_capture(be, model, units, *, new_tokens, layer=None, layers=None, export=True,
                check=False):
    """Per-step residual capture over a greedy decode: keeps only `h[-1:].cpu()` and the running
    token count `seen` per forward, then selects `[prompt_len .. prompt_len + new_tokens - 1]` so
    neither intermediate prefill chunks nor post-EOS steps shift the decode rows, while avoiding
    copying the full prompt prefix via `output_residual_stream`. `layers` replaces `layer`: one
    Hook reads every listed layer, `[new_tokens, len(layers), B, d]`."""
    if not export:
        return _generated_tokens(model, units, new_tokens=new_tokens).t().unsqueeze(-1)
    read = [i % model.n_layers for i in (layers if layers is not None else [layer])]
    hooked = sorted(set(read))
    first = hooked[0]

    def step_hook(ctx, h):
        # a forward calls the hooked layers in ascending order: the first counts the forward's
        # tokens, and every layer appends its newest row
        if not _rank0():
            return
        if ctx.layer_idx == first:
            seen = ctx.saved.get("_seen", 0) + h.shape[0]
            ctx.saved["_seen"] = seen
            ctx.saved.setdefault("ends", []).append(seen)
        ctx.saved.setdefault("rows", []).append(h[-1:].cpu())

    if _can_persist(model):
        from vllm_lens import Hook

        key = ("gen_capture", tuple(hooked), new_tokens)
        outs, saved = _persistent_read(model, units, key,
                                       lambda: [Hook(fn=step_hook, layer_indices=hooked)],
                                       max_tokens=new_tokens, with_outputs=True)
    else:
        outs, saved = _hooked(model, units, [step_hook] * len(units), hooked,
                              max_tokens=new_tokens, with_outputs=True)
    return step_rows(outs, saved, hooked, read, new_tokens, layered=layers is not None)


def step_rows(outs, saved, hooked, read, new_tokens, *, layered):
    """`gen_capture`'s result from each request's saved forwards: `ends[j]` is the token count
    after forward `j` and `rows` holds that forward's newest row at each of `hooked`, ascending.
    Keeps the forwards that end on a decode position and returns `[new_tokens, len(read), B, d]`
    in the `read` order, or `[new_tokens, B, d]` without `layered`."""
    k = len(hooked)
    rows = []
    for out, s in zip(outs, saved):
        prompt_len = len(out.prompt_token_ids)
        kept = s.get("rows", ())
        by_end = {end: torch.cat(kept[j * k:(j + 1) * k]) for j, end in enumerate(s.get("ends", ()))}
        picked = [by_end[prompt_len + t] for t in range(new_tokens) if (prompt_len + t) in by_end]
        if len(picked) != new_tokens:
            raise RuntimeError(f"collected {len(picked)} per-step rows, expected {new_tokens}")
        rows.append(_in_order(torch.stack(picked, dim=1), hooked, read).transpose(0, 1))
    out = torch.stack(rows, dim=2)                                       # [new_tokens, K, B, d]
    return out if layered else out[:, 0]                                 # or [new_tokens, B, d]


@cell("conditional_gen_monitor", family="llama", backend="vllm_lens_opt")
def conditional_gen_monitor(be, model, units, *, probe_layer, layer, new_tokens, target=" Rome",
                            alpha=6.0, monitor=True, trigger_rate=0.5,
                            calibrate_on="counterfact:32", condition="probe", check=False):
    """`cells.py`'s monitor, its timed calls registering the monitor Hook persistently."""
    if not _can_persist_write(model):
        return _monitor_base(be, model, units, probe_layer=probe_layer, layer=layer,
                             new_tokens=new_tokens, target=target, alpha=alpha, monitor=monitor,
                             trigger_rate=trigger_rate, calibrate_on=calibrate_on,
                             condition=condition, check=check)

    def write(prompts, hooks, n):
        key = ("conditional_gen_monitor", probe_layer, layer, condition, target, alpha,
               trigger_rate, n, calibrate_on)
        return _persistent_write(model, prompts, key, lambda: hooks, new_tokens=n)

    return _monitor(be, model, units, probe_layer=probe_layer, layer=layer,
                    new_tokens=new_tokens, target=target, alpha=alpha, monitor=monitor,
                    trigger_rate=trigger_rate, calibrate_on=calibrate_on, condition=condition,
                    check=check, write=write)


cell("activation_patching", family="llama", backend="vllm_lens_opt")(activation_patching)
cell("gen_patching", family="llama", backend="vllm_lens_opt")(gen_patching)
cell("attention_pattern", family="llama", backend="vllm_lens_opt")(attention_pattern)
cell("activation_harvest", family="llama", backend="vllm_lens_opt")(activation_harvest)
cell("das", family="*", backend="vllm_lens_opt")(das)
cell("attribution_patching", family="*", backend="vllm_lens_opt")(_autograd_unsupported)
cell("jacobian_collect", family="*", backend="vllm_lens_opt")(_autograd_unsupported)
