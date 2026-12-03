"""vLLM-Lens cells for the cross-system workloads.

Each cell expresses the workload row's semantics with vLLM-Lens's own mechanisms, the same in
1.2.1 and 1.3.0: `Hook` functions on decoder layers (post-hooks see the summed residual stream,
and a returned tensor replaces it) and `output_residual_stream` capture. A call's units go out as
one `generate` over all their prompts, each request carrying its own hook or capture: the worker
runs a request's hook on that request's token slice with that request's own `ctx.saved`
(`_worker_ext.py`, `_hook_inner`: per-request `query_start_loc` slices and `store[req_id]`
contexts) and returns `hook_results` and `activations` per request, in prompt order. Readouts run
on the worker inside a hook, as in vLLM-Lens's logit-lens example: the model's final norm, then
the unembedding weight from `ctx.get_parameter`. A timed call (`check=False`) runs only the
methodology: an intervention sends no readout and returns the tokens its requests generated
(`RequestOutput.outputs[0].token_ids`), a read returns its rows in the dtype the worker hands
back; a check call adds the readouts, fp32 casts and guards that scoring needs. Outputs carry the
unit axis at dim -2, attention patterns at dim -3 (before heads and keys). Under tensor
parallelism every rank runs each hook on the replicated stream and the plugin merges the ranks'
`ctx.saved` dicts, so readouts are computed and kept on rank 0 only (`_rank0`).

Registered for family "llama" (vLLM module paths `model.norm`, `lm_head`; vLLM-Lens 1.2.1 finds
decoder layers only under `model.layers`-style trees, `_get_layers`, and 1.3.0 from the attention
modules vLLM registers, `_discover_layer_modules`).

1.3.0 adds a capture of the attention kernel's query and key (`output_qk`), which the
attention-pattern cell reads when that release is installed (`_QK`).
"""
import functools
import sys
from importlib import metadata

import cloudpickle
import torch
import torch.nn.functional as F

from isb.methodologies.conditional_gen_monitor import (calibrated_threshold, check_monitor,
                                                       probe_vector)
from isb.methodologies.jacobian_lens import load_fitted, orthogonal
from isb.methodologies.kernel_slice_inspect import window_slice
from isb.methodologies.registry import Unsupported, cell
from isb.methodologies.steering import CALIBRATED, resolve_token, calibrated_strengths
from isb.data import locate

from .backend import clear_persistent_hooks

# The hook closures travel to the engine-core process by value; this module is not on its path.
cloudpickle.register_pickle_by_value(sys.modules[__name__])

_GREEDY = {"temperature": 0.0, "top_p": 1.0}

# Whether the installed release captures the attention kernel's query and key (`output_qk`).
_QK = tuple(map(int, metadata.version("vllm-lens").split(".")[:2])) >= (1, 3)
_NO_QK = ("vLLM-Lens 1.2.1 hooks only decoder layers (`_worker_ext.py`, `install_hooks`: "
          "register_forward_pre_hook/register_forward_hook on each layer of `_get_layers`) and "
          "hands a hook the layer's hidden-state slice; it has no capture of the attention "
          "module's query and key (Q/K capture, `output_qk` and `vllm_lens/attention.py`, arrives "
          "in 1.3.0)")


def _rank0():
    """Whether this worker is tensor-parallel rank 0, the one rank that computes and keeps a
    request's readouts. Every TP rank runs each hook on the same replicated stream, and the plugin
    merges the ranks' `ctx.saved` dicts (`_activations_plugin.py`, `_merge_hook_results`: list
    values concatenated, any other value overwritten by a later rank's, a key a rank lacks left
    as the others set it), so a value kept on rank 0 alone arrives once and is computed once.
    Under TP the backend prefetches `lm_head.weight`, so `ctx.get_parameter` on rank 0 alone runs
    no collective (`_helpers/types.py`, `HookContext.get_parameter`)."""
    from vllm.distributed.parallel_state import get_tensor_model_parallel_rank

    return get_tensor_model_parallel_rank() == 0


def _append(ctx, key, value):
    """Append to a per-request list in `ctx.saved` (callers keep readouts on `_rank0` only)."""
    ctx.saved.setdefault(key, []).append(value)


def _unembed(ctx, x):
    """Logits of the rows `x`: final norm, then the unembedding, in the engine's dtype on the GPU."""
    return F.linear(ctx.model.model.norm(x), ctx.get_parameter("lm_head.weight"))


def _readout(ctx, h):
    """Next-token logits of the last row: final norm, then the unembedding. Runs on the worker."""
    return _unembed(ctx, h[-1:]).float().cpu()


def _hooked(model, prompts, fns, layers, *, max_tokens=1, extra=None):
    """One `generate` over `prompts`, request i carrying `fns[i]` as its Hook on `layers`; returns
    each request's saved dict, in prompt order. Requests that carry the same function share one
    SamplingParams, as a user's batch does: the plugin ships one hook payload per SamplingParams
    and keeps each request's results apart (`_hook_contexts`, keyed by request)."""
    from vllm import SamplingParams
    from vllm_lens import Hook

    clear_persistent_hooks(model)

    def params(fn):
        return SamplingParams(max_tokens=max_tokens, min_tokens=max_tokens, **_GREEDY, extra_args={
            **(extra or {}), "apply_hooks": [Hook(fn=fn, layer_indices=sorted(set(layers)))]})

    sampling = params(fns[0]) if all(fn is fns[0] for fn in fns) else [params(fn) for fn in fns]
    outs = model.llm.generate(list(prompts), sampling, use_tqdm=False)
    return [out.hook_results["0"] for out in outs]


def _rows(saved, expected=None):
    """A request's readout rows; with `expected`, the check call's guard that it collected that
    many (a chunked prefill or an early EOS would change the count)."""
    rows = saved.get("rows", [])
    if expected is not None and len(rows) != expected:
        raise RuntimeError(f"collected {len(rows)} readout rows, expected {expected}")
    return rows


def _logits(saved_dicts):
    """Each request's one readout row -> `[B, vocab]`."""
    return torch.cat([_rows(saved, 1)[0] for saved in saved_dicts])


def _steps(saved_dicts, new_tokens):
    """Each request's first `new_tokens` per-step readout rows -> `[new_tokens, B, vocab]`. Under
    pipeline parallelism vLLM V1 can run a request's hook on forwards past its last token (two
    surplus rows at pp4-tp2); those trail the real steps and are dropped. Fewer rows (an early
    EOS, a chunked prefill) still raise."""
    per_request = []
    for saved in saved_dicts:
        rows = _rows(saved)
        if len(rows) < new_tokens:
            raise RuntimeError(f"collected {len(rows)} readout rows, expected at least {new_tokens}")
        per_request.append(torch.cat(rows[:new_tokens]))
    return torch.stack(per_request, dim=1)


def _in_order(stacked, hooked, listed):
    """`stacked`, one entry per layer of `hooked` (ascending) along dim 0, in the `listed` order:
    `stacked` itself when the two orders agree, else a reindexed copy."""
    return stacked if listed == hooked else stacked[[hooked.index(i) for i in listed]]


def _hook_args(fns, layers):
    """One extra_args per request, request i carrying `fns[i]` as its Hook on `layers`."""
    from vllm_lens import Hook

    return [{"apply_hooks": [Hook(fn=fn, layer_indices=sorted(set(layers)))]} for fn in fns]


def _direction(model, token_id):
    """The target token's unit unembedding row, fetched once from the worker through a hook."""
    if token_id not in model.directions:
        def fetch(ctx, h):
            if _rank0():
                ctx.saved["row"] = ctx.get_parameter("lm_head.weight")[token_id].float().cpu()
        (saved,) = _hooked(model, [" "], [fetch], [0])
        model.directions[token_id] = F.normalize(saved["row"], dim=0)
    return model.directions[token_id]


def _norm_matched(model, token_id, layers, alpha):
    """vLLM-Lens's own per-token form: SteeringVector(norm_match=True) adds
    scale * ||h|| * v / ||v|| at every forward of each of `layers`, with ||h|| from the summed
    stream."""
    from vllm_lens import SteeringVector

    direction = _direction(model, token_id)
    vector = SteeringVector(activations=direction.expand(len(layers), -1).contiguous(),
                            layer_indices=list(layers), scale=alpha, norm_match=True)
    return {"apply_steering_vectors": [vector]}


def mean_norms(model, prompts, layers):
    """The unsteered summed stream's mean per-token norm at each of `layers`, averaged over
    `prompts`: one hooked `generate` whose hook only reads (`calibrated_strengths`)."""
    def read(ctx, h):
        if _rank0():
            ctx.saved[f"norm{ctx.layer_idx}"] = h.float().norm(dim=-1).mean().item()

    saved = _hooked(model, prompts, [read] * len(prompts), layers)
    return [sum(s[f"norm{i}"] for s in saved) / len(saved) for i in layers]


def _fixed_vectors(model, token_id, layers, strengths):
    """vLLM-Lens's documented steering form with fixed vectors (README "Steering vectors"):
    SteeringVector adds `scale * activations[i]` to the summed stream at `layer_indices[i]` on every
    forward (`_worker_ext._apply_steering`, norm_match off); row i is `strengths[i]` times the
    target's unit unembedding row."""
    from vllm_lens import SteeringVector

    direction = _direction(model, token_id)
    vector = SteeringVector(activations=torch.stack([s * direction for s in strengths]),
                            layer_indices=list(layers), scale=1.0)
    return {"apply_steering_vectors": [vector]}


def _read_last(last):
    def read(ctx, h):
        if ctx.layer_idx == last and _rank0():
            _append(ctx, "rows", _readout(ctx, h))
    return read


def _transplant(clean, layer, positions, last):
    """Replace the request's residual at `layer` with its clean snapshot (`None`: no patch), and
    read the next-token logits at `last` (`None`: no read). With the read (a check call), a
    transplant the hook returns leaves `ctx.saved["patched"]`: a hook that raises is logged and
    skipped by the plugin (`_make_hook`), so the client checks it."""
    def transplant(ctx, h):
        if clean is not None and ctx.layer_idx == layer:
            if clean.shape != h.shape:
                raise ValueError(f"patch shape {tuple(clean.shape)} != target {tuple(h.shape)}")
            patched = clean.to(device=h.device, dtype=h.dtype)
            if positions == "last":                        # keep the corrupt rows, swap the last
                patched = torch.cat([h[:-1], patched[-1:]])
            if last is not None:
                ctx.saved["patched"] = True
            return patched
        if ctx.layer_idx == last and _rank0():
            _append(ctx, "rows", _readout(ctx, h))
        return None
    return transplant


@cell("logit_lens", family="llama", backend="vllm_lens")
def logit_lens(be, model, units, *, layers="all", check=False):
    """A Hook on every read layer projects the request's last row through the final norm and the
    unembedding on the worker and copies it to the host, as in vLLM-Lens's logit-lens example:
    a timed call keeps each layer's top-1 token id, `[n_layers, B, 1]`, a check call the logits in
    fp32, `[n_layers, B, vocab]`, and also checks each request collected one row per layer."""
    n = model.n_layers
    idx = list(range(n)) if layers == "all" else [i % n for i in layers]
    hooked = sorted(set(idx))

    def lens(ctx, h):
        if _rank0():
            _append(ctx, "rows", _readout(ctx, h) if check
                    else _unembed(ctx, h[-1:]).argmax(-1, keepdim=True).cpu())

    saved = _hooked(model, units, [lens] * len(units), hooked)
    expected = len(hooked) if check else None
    stacked = torch.stack([torch.cat(_rows(s, expected)) for s in saved], dim=1)
    return _in_order(stacked, hooked, idx)


def _generated_tokens(model, prompts, extra=None, *, new_tokens=1, keep_persistent=False):
    """Each prompt's `new_tokens` greedy tokens among the non-stop tokens (`min_tokens`, as the
    plain request), `[B, new_tokens]` int64, read off vLLM's request outputs in prompt order
    (`outputs[0].token_ids`), as the README runs a steered or hooked generation. `extra` is the
    extra_args every request carries, a list of one per prompt, or None (the plain request); each
    dict is copied, since the plugin pops the steer and the hooks off it
    (`vllm_lens/_activations_plugin.py`, `_prepare_offline_params`)."""
    from vllm import SamplingParams

    if not keep_persistent:
        clear_persistent_hooks(model)

    def params(args):
        return SamplingParams(max_tokens=new_tokens, min_tokens=new_tokens, **_GREEDY,
                              extra_args=dict(args) if args else None)

    sampling = [params(args) for args in extra] if isinstance(extra, list) else params(extra)
    outs = model.llm.generate(list(prompts), sampling, use_tqdm=False)
    return torch.tensor([list(out.outputs[0].token_ids) for out in outs])


def _mean_norm_fn(layers, direction, share, last):
    """The mean-norm steer as a Hook function: at each of `layers` add `share` times the request's
    mean per-token norm of the stream that layer sees (earlier writes included) along `direction`,
    which moves onto the stream's device and dtype at the first steered layer; at `last` read the
    next-token logits. Registered on `layers` alone it only steers; on `layers` and `last` it also
    reads."""
    layers = frozenset(layers)
    moved = []

    def steer(ctx, h):
        if ctx.layer_idx in layers:
            if not moved:
                moved.append(direction.to(device=h.device, dtype=h.dtype))
            return h + (share * h.norm(dim=-1).mean()) * moved[0]
        if ctx.layer_idx == last and _rank0():
            _append(ctx, "rows", _readout(ctx, h))
        return None
    return steer


def _steer_args(be, model, units, steered, target, alpha, scale_by):
    """The extra_args that steer a request toward `target` at the `steered` layers, built once per
    loaded engine and kept on `model.steers`, so warm-up calls build them and the timed and check
    calls carry the same objects. "calibrated_mean_norm" and "token_norm" are SteeringVectors
    (`_fixed_vectors`, `_norm_matched`); the mean norm, which the per-token norm_match of a
    SteeringVector cannot express (`vllm_lens/_worker_ext.py`, `norm_match`), is a Hook on
    `_mean_norm_fn`."""
    key = (scale_by, target, tuple(steered), alpha)
    if key not in model.steers:
        from vllm_lens import Hook

        token_id = resolve_token(model.tokenizer, target)
        share = alpha / len(steered)
        if scale_by == CALIBRATED:
            strengths = calibrated_strengths(be, model, steered, alpha, units,
                                             functools.partial(mean_norms, model))
            model.steers[key] = _fixed_vectors(model, token_id, steered, strengths)
        elif scale_by == "token_norm":
            model.steers[key] = _norm_matched(model, token_id, steered, share)
        else:
            fn = _mean_norm_fn(steered, _direction(model, token_id), share, model.n_layers - 1)
            model.steers[key] = {"apply_hooks": [Hook(fn=fn, layer_indices=sorted(set(steered)))]}
    return model.steers[key]


@cell("steering", family="llama", backend="vllm_lens")
def steering(be, model, units, *, layer=8, layers=None, target=" Rome", alpha=6.0,
             scale_by="mean_norm", check=False):
    """`layers` steers every listed layer in the one forward (and `layer` is ignored), each with
    `alpha / len(layers)`; `scale_by="calibrated_mean_norm"` adds fixed vectors whose norms one
    read-only hooked request measures (isb/methodologies/steering.py, `calibrated_strengths`). A
    timed call sends the steer (`_steer_args`), or at `alpha=0` the plain request, on one greedy
    one-token `generate` and returns each request's generated token, `[B, 1]`. A check call
    carries the same steer and reads the next-token logits on the worker at the last layer,
    `[B, vocab]`."""
    last = model.n_layers - 1
    steered = [i % model.n_layers for i in (layers if layers is not None else [layer])]
    if alpha != 0 and last in steered:
        raise ValueError(f"steer layers {steered} include the read-out layer; pick layers < {last}")
    steer = _steer_args(be, model, units, steered, target, alpha, scale_by) if alpha != 0 else None
    if not check:
        return _generated_tokens(model, units, steer)                              # [B, 1]
    if steer is not None and "apply_hooks" in steer:      # the mean-norm Hook, on `last` too
        (hook,) = steer["apply_hooks"]
        return _logits(_hooked(model, units, [hook.fn] * len(units), [*steered, last]))
    return _logits(_hooked(model, units, [_read_last(last)] * len(units), [last],
                           extra=steer))                                           # [B, vocab]


@cell("gen_steering", family="llama", backend="vllm_lens")
def gen_steering(be, model, units, *, layer=8, target=" Rome", alpha=6.0, new_tokens=8,
                 scale_by="mean_norm", layers=None, check=False):
    """The steering cell's steer at `layer` (`_steer_args`: each token's norm for "token_norm", the
    mean norm for "mean_norm") on every forward of a greedy `new_tokens`-step decode, or at
    `alpha=0` the plain request. `layers` replaces `layer`: every listed layer is steered,
    `alpha / len(layers)` each. A timed call returns the generated tokens, `[new_tokens, B, 1]`; a
    check call carries the same steer and reads each step's next-token logits at the last layer,
    `[new_tokens, B, vocab]`."""
    last = model.n_layers - 1
    steered = [i % model.n_layers for i in (layers if layers is not None else [layer])]
    if scale_by not in ("mean_norm", "token_norm"):
        raise ValueError(f"unknown decode-steering scale {scale_by!r} (expected 'mean_norm' or "
                         f"'token_norm', as the shared gen_steering cells)")
    if alpha != 0 and layers is not None and last in steered:
        raise ValueError(f"steer layers {steered} include the read-out layer; pick layers < {last}")
    scale = scale_by
    steer = _steer_args(be, model, units, steered, target, alpha, scale) if alpha != 0 else None
    if not check:
        return _generated_tokens(model, units, steer, new_tokens=new_tokens).t().unsqueeze(-1)
    if steer is not None and "apply_hooks" in steer:      # the mean-norm Hook, on `last` too
        (hook,) = steer["apply_hooks"]
        saved = _hooked(model, units, [hook.fn] * len(units), [*steered, last],
                        max_tokens=new_tokens)
    else:
        saved = _hooked(model, units, [_read_last(last)] * len(units), [last],
                        max_tokens=new_tokens, extra=steer)
    return _steps(saved, new_tokens)                                            # [new_tokens, B, vocab]


def _stage(model, layer):
    """The pipeline stage holding decoder layer `layer` (vLLM's own partition)."""
    from vllm.distributed.utils import get_pp_indices

    for rank in range(model.pp_size):
        start, end = get_pp_indices(model.n_layers, rank, model.pp_size)
        if start <= layer < end:
            return rank
    raise ValueError(f"layer {layer} is outside the {model.n_layers}-layer model")


def _monitor_fn(*, probe_layer, layer, condition, probe, token_id, eps, tau, direction, alpha,
                last=None, calibrate=False):
    """The monitor as one Hook function on `probe_layer` and `layer` (and `last` for a check
    call's readout). At `probe_layer` it scores the request's newest row: the probe's dot product,
    or ("lens") the target token's logit through the final norm and the unembedding, both from
    `ctx.get_parameter` (prefetched under pipeline parallelism, where the first stage holds
    neither), computed as vLLM's RMSNorm computes it. `calibrate` keeps the scores instead of
    deciding. At `layer` a request that fired gets its newest row steered by `alpha` times its
    norm along `direction`, and the steered row copied to the host (the monitor's log). The
    decision lives in the request's `ctx.saved`, which a worker process holds: both layers must be
    on one pipeline stage."""
    moved = {}

    def monitor(ctx, h):
        if ctx.layer_idx == probe_layer:
            row = h[-1:]
            if condition == "probe":
                if "probe" not in moved:
                    moved["probe"] = probe.to(h.device)
                score = (row.float() @ moved["probe"])[0]
            else:
                x = row.float()
                x = (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)).to(h.dtype)
                normed = x * ctx.get_parameter("model.norm.weight")
                score = F.linear(normed, ctx.get_parameter("lm_head.weight"))[0, token_id].float()
            if calibrate:
                if _rank0():
                    _append(ctx, "scores", score.item())
            else:
                ctx.saved["_fire"] = bool(score > tau)
            return None
        if ctx.layer_idx == last:
            if _rank0():
                _append(ctx, "rows", _readout(ctx, h))
            return None
        if ctx.layer_idx == layer and ctx.saved.pop("_fire", False):
            if "dir" not in moved:
                moved["dir"] = direction.to(device=h.device, dtype=h.dtype)
            out = h.clone()
            out[-1:] = h[-1:] + (alpha * h[-1:].norm(dim=-1, keepdim=True)) * moved["dir"]
            out[-1:].cpu()                                           # the monitor's log
            return out
        return None
    return monitor


def _monitor(be, model, units, *, probe_layer, layer, new_tokens, target, alpha, monitor,
             trigger_rate, calibrate_on, condition, check, write):
    """The conditional monitor in vLLM-Lens's Hook form. `write(units, hooks, new_tokens)` runs a
    timed call's write-only decode and returns its tokens `[B, new_tokens]`."""
    last = model.n_layers - 1
    if not monitor:
        if not check:
            return _generated_tokens(model, units, new_tokens=new_tokens).t().unsqueeze(-1)
        return _steps(_hooked(model, units, [_read_last(last)] * len(units), [last],
                              max_tokens=new_tokens), new_tokens)
    check_monitor(probe_layer, layer, condition)
    if model.pp_size > 1 and _stage(model, probe_layer) != _stage(model, layer):
        raise Unsupported(f"the probe at layer {probe_layer} and the write at layer {layer} run "
                          f"on different pipeline stages: a hook's decision lives in its "
                          f"request's ctx.saved, which one worker process holds (_worker_ext.py, "
                          f"_hook_contexts), and the stages exchange only the hidden states")
    if layer == last:
        raise ValueError(f"the written layer {layer} is the read-out layer; pick layer < {last}")
    token_id = resolve_token(model.tokenizer, target)
    spec = dict(probe_layer=probe_layer, layer=layer, condition=condition,
                probe=probe_vector(model.config.hidden_size), token_id=token_id,
                eps=model.config.rms_norm_eps, direction=_direction(model, token_id), alpha=alpha)

    def peaks(prompts):
        fn = _monitor_fn(**spec, tau=None, calibrate=True)
        saved = _hooked(model, prompts, [fn] * len(prompts), [probe_layer], max_tokens=new_tokens)
        return torch.tensor([max(s["scores"]) for s in saved])

    tau = calibrated_threshold(be, model, (probe_layer, condition, target, trigger_rate,
                                           new_tokens, calibrate_on), trigger_rate, peaks)
    from vllm_lens import Hook

    if not check:
        hook = Hook(fn=_monitor_fn(**spec, tau=tau), layer_indices=[probe_layer, layer])
        return write(units, [hook], new_tokens).t().unsqueeze(-1)            # [new_tokens, B, 1]
    fn = _monitor_fn(**spec, tau=tau, last=last)
    return _steps(_hooked(model, units, [fn] * len(units), [probe_layer, layer, last],
                          max_tokens=new_tokens), new_tokens)               # [new_tokens, B, vocab]


@cell("conditional_gen_monitor", family="llama", backend="vllm_lens")
def conditional_gen_monitor(be, model, units, *, probe_layer, layer, new_tokens, target=" Rome",
                            alpha=6.0, monitor=True, trigger_rate=0.5,
                            calibrate_on="counterfact:32", condition="probe", check=False):
    """A timed call carries the monitor Hook on each request (`apply_hooks`) through a greedy
    `new_tokens`-step decode and returns the tokens, `[new_tokens, B, 1]`; a check call also reads
    each step's next-token logits at the last layer, `[new_tokens, B, vocab]`. `monitor=False`
    runs the plain request."""
    def write(prompts, hooks, n):
        return _generated_tokens(model, prompts, {"apply_hooks": hooks}, new_tokens=n)

    return _monitor(be, model, units, probe_layer=probe_layer, layer=layer,
                    new_tokens=new_tokens, target=target, alpha=alpha, monitor=monitor,
                    trigger_rate=trigger_rate, calibrate_on=calibrate_on, condition=condition,
                    check=check, write=write)


@cell("activation_patching", family="llama", backend="vllm_lens")
def activation_patching(be, model, units, *, layer=6, patch=True, positions="all", check=False):
    """Capture every clean residual at `layer` with output_residual_stream, then replace each
    corrupt run's residual there with its pair's (`patch=False`: the corrupt runs alone). A timed
    call sends the transplant alone and returns each corrupt request's generated token, `[B, 1]`;
    a check call also reads the corrupt run's next-token logits at the last layer, `[B, vocab]`,
    and checks every request took the transplant."""
    from vllm import SamplingParams

    layer = layer % model.n_layers
    clean_prompts = [unit[0] for unit in units]
    corrupt_prompts = [unit[1] for unit in units]
    last = model.n_layers - 1
    cleans = [None] * len(units)
    if patch:
        params = SamplingParams(max_tokens=1, **_GREEDY,
                                extra_args={"output_residual_stream": [layer]})
        outs = model.llm.generate(clean_prompts, params, use_tqdm=False)
        cleans = [out.activations["residual_stream"][0] for out in outs]      # [prompt_len, hidden]
    if not check:
        patches = (_hook_args([_transplant(clean, layer, positions, None) for clean in cleans],
                              [layer]) if patch else None)
        return _generated_tokens(model, corrupt_prompts, patches)                  # [B, 1]
    fns = [_transplant(clean, layer, positions, last) for clean in cleans]
    saved = _hooked(model, corrupt_prompts, fns, [layer, last] if patch else [last])
    if patch and not all(s.get("patched") for s in saved):
        raise ValueError("a transplant raised in its hook, which vLLM-Lens logs and skips, so the "
                         "corrupt run came back unpatched; clean/corrupted prompts must be "
                         "length-matched for position-aligned patching")
    return _logits(saved)


@cell("ablation", family="llama", backend="vllm_lens")
def ablation(be, model, units, *, layer=6, target="mlp", check=False):
    """The baseline alone (`target="none"`): a timed call is the plain request and returns each
    request's generated token, `[B, 1]`; a check call reads the next-token logits at the last layer,
    `[B, vocab]`."""
    if target != "none":
        raise Unsupported(f"hooks fire only at decoder-layer boundaries on the summed residual "
                          f"stream; the {target} output inside a layer is not addressable")
    if not check:
        return _generated_tokens(model, units)                                      # [B, 1]
    last = model.n_layers - 1
    return _logits(_hooked(model, units, [_read_last(last)] * len(units), [last]))


def _prefill_transplant(clean, layer, last):
    """Replace the request's residual at `layer` with its clean snapshot on the request's first
    forward only (the prefill, which holds the whole prompt), and read the next-token logits at
    `last` (`None`: no read) on every forward. The returned stream is written into the layer's
    output (1.2.1 adds the difference onto the first element, `_worker_ext.py`,
    `_apply_hook_delta`; 1.3.0 stores it there and zeroes the second, `_helpers/_hook_output.py`),
    so the summed stream after the layer becomes the clean one at every prompt position, and the
    decode steps carry it through the request's own KV cache. `clean=None` reads only. The
    prefill's shape goes to `ctx.saved["patched"]`: a hook that raises is logged and skipped by the
    plugin (`_make_hook`), so the client checks it."""
    def transplant(ctx, h):
        out = None
        if clean is not None and ctx.layer_idx == layer and "patched" not in ctx.saved:
            ctx.saved["patched"] = tuple(h.shape)
            if tuple(clean.shape) == tuple(h.shape):
                out = clean.to(device=h.device, dtype=h.dtype)
        if ctx.layer_idx == last and _rank0():
            _append(ctx, "rows", _unembed(ctx, (h if out is None else out)[-1:]).cpu())
        return out
    return transplant


@cell("gen_patching", family="llama", backend="vllm_lens")
def gen_patching(be, model, units, *, layer=9, new_tokens=8, patch=True, check=False):
    """Capture every clean residual at `layer` with output_residual_stream (`[1, n_prompt, d]` of
    the summed stream per request), then greedily decode each corrupt prompt `new_tokens` steps
    with its pair's clean residual transplanted at the prefill (`patch=False`: without it). A timed
    call returns the generated tokens, `[new_tokens, B, 1]`; a check call reads each step's
    next-token logits, `[new_tokens, B, vocab]` in the engine's dtype, and checks every prefill
    took the transplant."""
    from vllm import SamplingParams

    layer = layer % model.n_layers
    corrupt_prompts = [unit[1] for unit in units]
    last = model.n_layers - 1
    cleans = [None] * len(units)
    if patch:
        params = SamplingParams(max_tokens=1, **_GREEDY,
                                extra_args={"output_residual_stream": [layer]})
        outs = model.llm.generate([unit[0] for unit in units], params, use_tqdm=False)
        cleans = [out.activations["residual_stream"][0] for out in outs]      # [prompt_len, d]
    if not check:
        patches = (_hook_args([_prefill_transplant(clean, layer, None) for clean in cleans],
                              [layer]) if patch else None)
        tokens = _generated_tokens(model, corrupt_prompts, patches, new_tokens=new_tokens)
        return tokens.t().unsqueeze(-1)                                         # [new_tokens, B, 1]
    fns = [_prefill_transplant(clean, layer, last) for clean in cleans]
    saved = _hooked(model, corrupt_prompts, fns, [layer, last] if patch else [last],
                    max_tokens=new_tokens)
    for clean, s in zip(cleans, saved):
        if clean is not None and s.get("patched") != tuple(clean.shape):
            raise ValueError(f"transplant shape {tuple(clean.shape)} != prefill residual "
                             f"{s.get('patched')}; clean/corrupted prompts must be length-matched "
                             f"and the prefill unchunked for position-aligned patching")
    return _steps(saved, new_tokens)                                            # [new_tokens, B, vocab]


def _transport(model, transport, layers):
    """The J-lens transport for the read `layers` in the engine's dtype on the host: None (the
    identity), one `[d, d]` map shared by every layer (an int seed, `orthogonal`, or a tensor), or
    an `[n_layers, d, d]` stack of per-layer maps (a fitted lens, `load_fitted`, or a mapping).
    A seed or a fitted spec is built once per model and kept."""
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


def _jlens_fn(maps, layers, position):
    """The J-lens readout of the request's row at `position` (an index into its own prompt tokens,
    the prefill's slice): `J_l @ h` in the stream's dtype, then the final norm and the unembedding,
    one full-vocab row per layer copied to the host, as in vLLM-Lens's jacobian-lens example. The
    maps move to the GPU once per request, on the first hooked layer."""
    slot = {layer: k for k, layer in enumerate(layers)}
    on_device = []

    def read(ctx, h):
        if not _rank0():
            return
        x = h[position].unsqueeze(0)
        if maps is not None:
            if not on_device:
                on_device.append(maps.to(h.device))
            J = on_device[0] if maps.dim() == 2 else on_device[0][slot[ctx.layer_idx]]
            x = x @ J.T
        _append(ctx, "rows", _unembed(ctx, x).cpu())
    return read


@cell("jacobian_lens", family="llama", backend="vllm_lens")
def jacobian_lens(be, model, units, *, layers="all", position="last", transport=None,
                  check=False):
    """The J-lens readout in the form of vLLM-Lens's jacobian-lens example
    (examples/jacobian_lens.py, `run_jlens`): a Hook on the read layers whose closure carries the
    transport maps to the worker, applies them to the summed stream (hidden + residual after the
    layer), and projects through the final norm and the unembedding there. Prompts that resolve to
    the same readout index (`position='last'` -> `-1`) share one closure object so `_hooked`
    cloudpickles `maps` once per batch instead of once per prompt. Output `[n_layers, B, vocab]`
    in the engine's dtype; a check call also checks each request collected one row per read layer."""
    n = model.n_layers
    idx = list(range(n)) if layers == "all" else [i % n for i in layers]
    hooked = sorted(set(idx))                         # the order the hook fires and appends in
    maps = _transport(model, transport, hooked)
    positions = [locate(model.tokenizer, unit, position) for unit in units]
    by_pos = {pos: _jlens_fn(maps, hooked, pos) for pos in set(positions)}
    saved = _hooked(model, units, [by_pos[pos] for pos in positions], hooked)
    expected = len(hooked) if check else None
    stacked = torch.stack([torch.cat(_rows(s, expected)) for s in saved], dim=1)
    return _in_order(stacked, hooked, idx)                                      # [n_layers, B, vocab]


def _last_row_stack(last):
    """Keep a copy of the request's last row at each hooked layer on the GPU and copy the stack to
    the host once, at the deepest hooked layer. `h` is a view into the layer's clone of the whole
    batch (`_worker_ext.py`, hook_hidden[start:end]), so the row is copied rather than kept."""
    def read(ctx, h):
        if not _rank0():
            return
        ctx.saved.setdefault("_rows", []).append(h[-1:].clone())
        if ctx.layer_idx == last:
            ctx.saved["stream"] = torch.cat(ctx.saved.pop("_rows")).cpu()
    return read


@cell("residual_readout", family="llama", backend="vllm_lens")
def residual_readout(be, model, units, *, layers):
    """The residual stream after each listed layer at each prompt's last token,
    `[len(layers), B, d]` in the engine's dtype. A Hook on the listed layers sees the summed
    stream (hidden + residual after the layer, `_worker_ext.py`, `_hook_inner`) of its request's
    token slice and keeps only the last row, so the worker copies `[n_layers, d]` per request to
    the host instead of the whole prompt that `output_residual_stream` copies at every layer."""
    n = model.n_layers
    read = [i % n for i in layers]
    hooked = sorted(set(read))
    saved = _hooked(model, units, [_last_row_stack(hooked[-1])] * len(units), hooked)
    stacked = torch.stack([s["stream"] for s in saved], dim=1)              # [n_hooked, B, d]
    return _in_order(stacked, hooked, read)                                 # [len(layers), B, d]


@cell("attention_pattern", family="llama", backend="vllm_lens")
def attention_pattern(be, model, units, *, layers="all", check=False):
    """vLLM-Lens 1.3.0's attention read (README "Attention pattern capture"): `output_qk` records
    the post-RoPE query and key at the input of each listed layer's attention kernel, each
    request's own token slice (`_worker_ext.py`, `_qk_hook_inner`: a forward pre-hook on vLLM's
    `Attention`), with the kernel's parameters, and `vllm_lens.attention.attention_patterns`
    replays the softmax on the client in fp32 over the request's positions, the prompt's at
    max_tokens=1: `(n_heads, n_prompt, n_prompt)` per layer. The last query's row,
    `[n_layers, B, n_heads, k_len]`: the replay's probabilities for a timed call and, for a check
    call, their log like the reference's, a zero probability floored at the dtype's smallest
    normal first. 1.2.1 has no capture inside a layer."""
    if not _QK:
        raise Unsupported(_NO_QK)
    from vllm import SamplingParams
    from vllm_lens.attention import attention_patterns

    clear_persistent_hooks(model)
    n = model.n_layers
    idx = list(range(n)) if layers == "all" else [i % n for i in layers]
    params = SamplingParams(max_tokens=1, min_tokens=1, **_GREEDY,
                            extra_args={"output_qk": sorted(set(idx))})
    outs = model.llm.generate(list(units), params, use_tqdm=False)
    probs = [[attention_patterns(out.activations, layer=i)[:, -1, :] for out in outs] for i in idx]
    if not check:
        return torch.stack([torch.stack(layer) for layer in probs])
    return torch.stack([torch.stack([torch.log(p.clamp_min(torch.finfo(p.dtype).tiny)) for p in layer])
                        for layer in probs])


@cell("attention_slice", family="llama", backend="vllm_lens")
def attention_slice(be, model, units, *, layer, head=0, window=4, export=True):
    """The attention-pattern cell's read at one layer (`output_qk`), reconstructed ONLY for head
    `head`'s last query via vLLM-Lens's own exported `vllm_lens.attention.compute_attention_weights`
    (O(T) instead of O(H * T^2) full `[n_heads, T, T]` materialization), then sliced to the last
    `window` keys, `[B, window]`. `export=False` is the plain request's token."""
    if not export:
        return _generated_tokens(model, units)
    if not _QK:
        raise Unsupported(_NO_QK)
    from vllm import SamplingParams
    from vllm_lens.attention import compute_attention_weights

    clear_persistent_hooks(model)
    at = layer % model.n_layers
    params = SamplingParams(max_tokens=1, min_tokens=1, **_GREEDY, extra_args={"output_qk": [at]})
    outs = model.llm.generate(list(units), params, use_tqdm=False)
    rows = []
    for out in outs:
        acts = out.activations
        i = list(acts["qk_layers"]).index(at)
        q, k, meta = acts["attn_q"][i], acts["attn_k"][i], acts["qk_meta"][i]
        if meta.get("use_alibi_sqrt"):
            raise NotImplementedError(
                "use_alibi_sqrt models are not supported by the offline replay"
            )
        kv_head = head // (q.shape[1] // k.shape[1])
        sw = meta.get("sliding_window") or (-1, -1)
        alibi = meta.get("alibi_slopes")
        sinks = meta.get("sinks")
        w = compute_attention_weights(
            q[-1:, head:head + 1, :],
            k[:, kv_head:kv_head + 1, :],
            scale=float(meta["scale"]),
            causal=True,
            q_start=q.shape[0] - 1,
            sliding_window=(int(sw[0]), int(sw[1])),
            logits_soft_cap=float(meta.get("logits_soft_cap") or 0.0),
            alibi_slopes=None if alibi is None else alibi[head:head + 1],
            sinks=None if sinks is None else sinks[head:head + 1],
        )[0, 0]
        rows.append(window_slice(w, window))
    return torch.stack(rows)


def _captured(model, prompts, layers, max_tokens, export):
    """One generate call for `prompts`; with `export`, vLLM-Lens's activation capture at `layers`
    (returned stacked in ascending layer order, `_worker_ext.py`, `_build_payload`)."""
    from vllm import SamplingParams

    clear_persistent_hooks(model)
    extra = {"output_residual_stream": sorted(set(layers))} if export else None
    params = SamplingParams(max_tokens=max_tokens, min_tokens=max_tokens, **_GREEDY, extra_args=extra)
    outs = model.llm.generate(list(prompts), params, use_tqdm=False)
    return outs


@cell("activation_harvest", family="llama", backend="vllm_lens")
def activation_harvest(be, model, units, *, layer=None, layers=None, export=True):
    """The documented activation capture, `output_residual_stream`, on one generate call for the
    whole batch. At every forward the worker copies each request's slice of the summed stream
    (hidden + residual after the layer) to host memory (`_worker_ext.py`, `_hook_inner` phase 3),
    and the plugin returns it as `[n_layers, n_prompt, d]` per request at max_tokens=1
    (`_activations_plugin.py`, `_finalize_offline_outputs`). vLLM's `LLM.generate` returns outputs
    in prompt order. `layers` captures every listed layer in the same call and returns
    `[len(layers), tokens, d]` (`layer` is ignored). `export=False` runs the same call without
    capture and returns the greedy tokens."""
    if not export:
        outs = _captured(model, units, [], 1, export)
        return torch.tensor([[out.outputs[0].token_ids[0]] for out in outs])      # [B, 1]
    n = model.n_layers
    read = [i % n for i in (layers if layers is not None else [layer])]
    outs = _captured(model, units, read, 1, export)
    stacked = torch.cat([out.activations["residual_stream"] for out in outs], dim=1)
    stacked = _in_order(stacked, sorted(set(read)), read)            # listed order of the stack
    return stacked if layers is not None else stacked[0]          # [len(layers), tokens, d] or [tokens, d]


@cell("gen_capture", family="llama", backend="vllm_lens")
def gen_capture(be, model, units, *, new_tokens, layer=None, layers=None, export=True,
                check=False):
    """The same capture over a greedy decode: it appends every decode step's row and is trimmed to
    n_prompt + n_gen - 1 positions (`_finalize_offline_outputs`). The rows from the last prompt
    token on are the newest position of each step, the rows the nnsight cell reads; a check call
    also checks each request has `new_tokens` of them. `layers` replaces `layer`: one call
    captures every listed layer, `[new_tokens, len(layers), B, d]`."""
    read = [i % model.n_layers for i in (layers if layers is not None else [layer])]
    hooked = sorted(set(read))
    outs = _captured(model, units, read, new_tokens, export)
    rows = []
    for out in outs:
        if export:                                  # [n_hooked, positions, d] -> [steps, K, d]
            stream = out.activations["residual_stream"][:, len(out.prompt_token_ids) - 1:]
            steps = _in_order(stream, hooked, read).transpose(0, 1)
        else:
            steps = torch.tensor(out.outputs[0].token_ids)[:, None]
        if check and len(steps) != new_tokens:     # an early EOS shortens the decode
            raise RuntimeError(f"collected {len(steps)} per-step rows, expected {new_tokens}")
        rows.append(steps)
    out = torch.stack(rows, dim=-2)                 # [new_tokens, K, B, d] or [new_tokens, B, 1]
    return out[:, 0] if export and layers is None else out     # one layer: [new_tokens, B, d]


@cell("das", family="*", backend="vllm_lens")
def das(be, model, m, units, *, train=0, **kwargs):
    if train:
        raise Unsupported("vLLM workers run under torch.inference_mode() and vLLM-Lens exposes "
                          "forward hooks only, with no autograd backward graph to fit a rotation")
    raise Unsupported("vLLM-Lens's declarative SteeringVector API adds or scales 1D directions; "
                      "rotated k-dimensional subspace interchange is not a built-in primitive")


@cell("attribution_patching", family="*", backend="vllm_lens")
@cell("jacobian_collect", family="*", backend="vllm_lens")
def _autograd_unsupported(be, model, m, units, **kwargs):
    raise Unsupported("vLLM workers run under torch.inference_mode() and vLLM-Lens exposes "
                      "forward hooks only, so backward-pass gradients are unavailable")
