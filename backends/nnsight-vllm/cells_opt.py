"""nnsight 0.8 cells in the fastest documented realization (backend `nnsight_opt`).

Same semantics as the general nnsight cells (isb/methodologies/): the fused-residual stream is
`out[0] + out[1]` on vLLM's Qwen2 layers, steering adds `alpha * scale * d` with `d` the target's
unit unembedding row, ablation zeroes a submodule's output. A timed call returns the user's result
(the tokens a written request generated, a read in the engine's dtype), a check call what the scorer
compares (the next-token logits, a lens in fp32).
Realization differs (docs/models/vllm-editing.md, vllm.md):

- per-task-fixed blocks are engine edits installed once per case and call kind (backend_opt.py,
  `NnsightOptBackend`; a check call's edit also saves the engine logits `model.logits`, so the
  switch between the two reinstalls it, in an untimed call), selected by name on each plain
  request over all units of a call; a timed call reads the generated ids off the request outputs;
- patching keeps two traces (the clean value changes per call), one invoke per unit, whose blocks
  reference only the layer handles they touch, never the root model, and read the engine's sample
  `model.samples` when timed;
- writes are in place; reads of activations that outlive their step are cloned (they alias engine
  memory).

Tensor parallelism is transparent to the blocks (docs/models/vllm-parallelism.md) except for
parameters, which are this rank's slice; so the lens projects through `model.logits_processor`
(vllm-parallelism.md's form) and the steering direction is the checkpoint's unembedding row
(`readout.checkpoint_direction`), built before the edit and moved onto the stream inside it.

A `with` block must sit in the cell's own frame: nnsight compiles the block from that frame.
Registered for family "llama" (vLLM Qwen2 paths `model.layers`, `model.norm`, `lm_head`), the
Jacobian lens for every family through its profile. Outputs carry the unit axis at dim -2.
"""
import functools
import inspect
import types

import torch

from isb.methodologies.readout import checkpoint_direction, checkpoint_of
from isb.methodologies.registry import cell
from isb.methodologies.steering import (CALIBRATED, mean_norms, resolve_token,
                                      calibrated_strengths)

EDIT = "isb-cell"


def _ensure(be, key):
    """True when the edit for `key` is already installed; otherwise clear whatever is."""
    if be.edit_installed(key):
        return True
    be.clear_edit()
    return False


def _uncached(model):
    """`model.edit` options for a block that reads earlier prompt positions or writes only at some
    steps: `cache=False` makes its requests recompute their whole prompt under
    `enable_prefix_caching=True` (an nnsight without the option has no per-edit prefix cache)."""
    return {"cache": False} if "cache" in inspect.signature(model.edit).parameters else {}


def _steps(rows, new_tokens):
    """One request's per-step rows -> `[new_tokens, vocab]`."""
    if len(rows) != new_tokens:
        raise RuntimeError(f"collected {len(rows)} per-step rows, expected {new_tokens}")
    return torch.cat([r.float().cpu() for r in rows], dim=0)


@cell("logit_lens", family="llama", backend="nnsight_opt")
def logit_lens(be, model, units, *, layers="all", check=False):
    blocks = model.model.layers
    n = len(blocks)
    idx = list(range(n)) if layers == "all" else [i % n for i in layers]
    key = ("logit_lens", tuple(idx), check)
    if not _ensure(be, key):
        norm, head = model.model.norm, model.lm_head
        with model.edit(name=EDIT) as (tracer, edit):
            rows = []
            for i in idx:
                out = blocks[i].output
                rows.append(out[0][-1:] + out[1][-1:])          # last-token fused stream
            lens = model.logits_processor(head, norm(torch.cat(rows)))         # one batched readout
            lens = (lens if check else lens.argmax(-1, keepdim=True)).save()
        be.remember_edit(key, edit)
    saves = be.run_edit(model, units)
    lens = torch.stack([s["lens"].cpu() for s in saves], dim=1)
    return lens.float() if check else lens     # [n_layers, B, vocab] checked, [n_layers, B, 1] timed


@cell("residual_readout", family="llama", backend="nnsight_opt")
def residual_readout(be, model, units, *, layers):
    """The last-token fused stream `out[0] + out[1]` after each listed layer, concatenated in the
    worker and copied to host memory there, in the engine's dtype: one save per request."""
    blocks = model.model.layers
    n = len(blocks)
    idx = [i % n for i in layers]
    key = ("residual_readout", tuple(idx))
    if not _ensure(be, key):
        with model.edit(name=EDIT) as (tracer, edit):
            rows = []
            for i in idx:
                out = blocks[i].output
                rows.append(out[0][-1:] + out[1][-1:])          # last-token fused stream
            stream = torch.cat(rows).cpu().save()               # [n_layers, d]
        be.remember_edit(key, edit)
    saves = be.run_edit(model, units)
    return torch.stack([s["stream"] for s in saves], dim=1)     # [n_layers, B, d]


def _last_row(t):
    return t[-1:, :]


@cell("probe_readout", family="llama", backend="nnsight_opt")
def probe_readout(be, model, units, *, layer, operator="linear", width=2, decay=0.9,
                  heads=8, values=64):
    """The probe operator (isb/methodologies/probe_readout.py, `apply_operator`) as an installed
    edit on the fused stream `out[0] + out[1]` after `layer`. On SOMNA engines supporting
    `model.attach`, the probe module is attached once per engine so concurrent requests coalesce
    into one call; otherwise the seeded weights ride the installed edit once."""
    from isb.methodologies.probe_readout import (apply_operator, ensure_attached, probe_module,
                                                 seeded_rows)

    blocks = model.model.layers
    at = layer % len(blocks)
    key = ("probe_readout", at, operator, width, decay, heads, values)
    if not _ensure(be, key):
        block, head = blocks[at], model.lm_head
        d = head.weight.shape[-1]
        attached = None
        held = None
        if operator != "none":
            attached = ensure_attached(
                be, model, ("opt_probe", d, operator, width, decay, heads, values),
                lambda: probe_module(d, operator, width=width, decay=decay, heads=heads,
                                     values=values),
            )
            if attached is None:
                held = types.SimpleNamespace(weights=seeded_rows(d, width).to(
                    dtype=head.weight.dtype))
        span = operator in ("ema", "attention_pool")             # reads every prompt row
        with model.edit(name=EDIT, **(_uncached(model) if span else {})) as (tracer, edit):
            out = block.output
            stream = out[0] + out[1]                             # [tokens, d]
            if operator == "none":
                probe = _last_row(stream).cpu().save()
            elif attached is not None:
                envoy = getattr(model, attached)
                inp = _last_row(stream) if operator in ("linear", "sae") else stream
                probe = envoy(inp).cpu().save()
            else:
                if held.weights.device != stream.device:         # this worker's first request
                    held.weights = held.weights.to(stream.device)
                probe = apply_operator(stream, held.weights, operator=operator, decay=decay,
                                       last=_last_row, heads=heads, values=values).cpu().save()
        be.remember_edit(key, edit)
    saves = be.run_edit(model, units)
    # a span module's coalesced call hands each request `[width]`, the others `[1, width]`
    return torch.cat([s["probe"].reshape(1, -1) for s in saves])   # [B, width] or [B, d]


@cell("activation_harvest", family="llama", backend="nnsight_opt")
def activation_harvest(be, model, units, *, layer=None, export=True, residual=None, layers=None):
    from isb.methodologies.activation_harvest import _layers
    from isb.methodologies.observations import record_resolved

    record_resolved(residual="fused")
    if not export:                  # the baseline: the plain request, with no edit installed
        be.clear_edit()
        return be.run_edit(model, units, tokens=True)                       # [B, 1]
    read = _layers(layer, layers, export)
    blocks = model.model.layers
    n = len(blocks)
    idx = None if read is None else tuple(i % n for i in read)
    key = ("activation_harvest", layer, idx)
    if not _ensure(be, key):
        with model.edit(name=EDIT) as (tracer, edit):
            if idx is None:
                out = blocks[layer % n].output
                acts = (out[0] + out[1]).cpu().save()
            else:
                acts = torch.stack([blocks[i].output[0] + blocks[i].output[1]
                                    for i in idx]).cpu().save()
        be.remember_edit(key, edit)
    saves = be.run_edit(model, units)
    if idx is None:
        return torch.cat([s["acts"] for s in saves], dim=0)
    return torch.cat([s["acts"] for s in saves], dim=1)


@cell("gen_capture", family="llama", backend="nnsight_opt")
def gen_capture(be, model, units, *, layer, new_tokens, export=True, bound="bounded",
                residual=None):
    import nnsight
    from isb.methodologies.gen_steering import _check_bound
    from isb.methodologies.observations import record_resolved

    _check_bound(bound)
    record_resolved(residual="fused")
    if not export:                  # the baseline: the plain generation, with no edit installed
        be.clear_edit()
        return be.run_edit(model, units, max_tokens=new_tokens, tokens=True).T.unsqueeze(-1)
    key = ("gen_capture", layer)
    if not _ensure(be, key):
        block = model.model.layers[layer]
        with model.edit(name=EDIT) as (tracer, edit):
            rows = nnsight.save([])
            for _ in tracer.all():
                out = block.output
                rows.append((out[0][-1:] + out[1][-1:]).cpu())
        be.remember_edit(key, edit)
    saves = be.run_edit(model, units, max_tokens=new_tokens)
    return torch.stack([torch.cat(s["rows"], dim=0) for s in saves], dim=1)


@cell("steering", family="llama", backend="nnsight_opt")
def steering(be, model, units, *, layer=8, target=" Rome", alpha=6.0, scale_by="mean_norm",
             layers=None, check=False):
    """`layers` applies the edit at each listed layer in forward order, `alpha / len(layers)`
    each; `scale_by="calibrated_mean_norm"` adds fixed vectors whose norms one plain read measures
    before the edit is installed (`calibrated_strengths`). A timed call returns the token each
    steered request generated, `[B, 1]`; a check call's edit also saves the engine logits,
    `[B, vocab]`. At `alpha=0` a timed call is the plain request, with no edit installed."""
    idx = (layer,) if layers is None else tuple(layers)
    if alpha == 0 and not check:
        be.clear_edit()
        return be.run_edit(model, units, tokens=True)
    key = ("steering", idx, target, alpha, scale_by, check)
    if not _ensure(be, key):
        unit = checkpoint_direction(checkpoint_of(model), resolve_token(model.tokenizer, target))
        blocks = model.model.layers
        targets = [blocks[i] for i in idx]
        share = alpha / len(idx)
        strengths = None
        if scale_by == CALIBRATED and alpha != 0:       # no edit is installed during the read
            measure = functools.partial(mean_norms, be, model, blocks, residual="fused",
                                        masked=False)
            strengths = calibrated_strengths(be, model, list(idx), alpha, units, measure)
        with model.edit(name=EDIT) as (tracer, edit):
            if alpha != 0:
                direction = None
                for k, block in enumerate(targets):
                    out = block.output
                    if direction is None:
                        direction = unit.to(device=out[0].device, dtype=out[0].dtype)
                    if strengths is not None:
                        out[0][:] += strengths[k] * direction             # in place, fixed
                    else:
                        stream = out[0] + out[1]
                        if scale_by == "mean_norm":
                            scale = stream.norm(dim=-1).mean()
                        else:
                            scale = stream.norm(dim=-1, keepdim=True)
                        out[0][:] += (share * scale) * direction          # in place
            if check:
                logits = model.logits.save()
        be.remember_edit(key, edit)
    if not check:
        return be.run_edit(model, units, tokens=True)                        # [B, 1]
    saves = be.run_edit(model, units)
    return torch.cat([s["logits"][-1:].float().cpu() for s in saves])        # [B, vocab]


@cell("gen_steering", family="llama", backend="nnsight_opt")
def gen_steering(be, model, units, *, layer=8, target=" Rome", alpha=6.0, new_tokens=8,
                 scale_by="mean_norm", check=False):
    """A timed call returns the tokens each steered request generated, `[new_tokens, B, 1]`; a
    check call's edit also saves each step's engine logits, `[new_tokens, B, vocab]`. At `alpha=0`
    a timed call is the plain generation, with no edit installed."""
    if alpha == 0 and not check:
        be.clear_edit()
        return be.run_edit(model, units, max_tokens=new_tokens, tokens=True).T.unsqueeze(-1)
    key = ("gen_steering", layer, target, alpha, scale_by, check)
    if not _ensure(be, key):
        import nnsight

        unit = checkpoint_direction(checkpoint_of(model), resolve_token(model.tokenizer, target))
        block = model.model.layers[layer]
        with model.edit(name=EDIT) as (tracer, edit):
            if check:
                rows = nnsight.save([])
            for _ in tracer.all():                                # prefill and every decode step
                if alpha != 0:
                    out = block.output
                    direction = unit.to(device=out[0].device, dtype=out[0].dtype)
                    stream = out[0] + out[1]
                    if scale_by == "mean_norm":
                        scale = stream.norm(dim=-1).mean()
                    else:
                        scale = stream.norm(dim=-1, keepdim=True)
                    out[0][:] += (alpha * scale) * direction
                if check:
                    rows.append(model.logits[-1:].clone())
        be.remember_edit(key, edit)
    if not check:                                                 # [new_tokens, B, 1]
        return be.run_edit(model, units, max_tokens=new_tokens, tokens=True).T.unsqueeze(-1)
    saves = be.run_edit(model, units, max_tokens=new_tokens)
    return torch.stack([_steps(s["rows"], new_tokens) for s in saves], dim=1)   # [new_tokens, B, vocab]


def _probe_score(probe, attached, model, newest):
    """The probe's fp32 score of the newest row `[1, d]`: the attached probe module's call when
    the engine holds one (shared between the requests of a step), else a matmul with `probe`."""
    if attached is not None:
        return getattr(model, attached)(newest.float()).reshape(-1)
    return newest.float() @ probe.to(newest.device)


def _peak_scores(be, model, early, probe, attached, *, calibrate_on, new_tokens):
    """Each `calibrate_on` prompt's highest probe score over an unsteered decode, `[N]`: a
    read-only edit installed for one `generate` over those prompts, then cleared."""
    import nnsight
    from isb.data import DataRef, load_data

    name, _, count = calibrate_on.partition(":")
    prompts, _ = load_data(DataRef(name, int(count)))
    with model.edit(name=EDIT) as (tracer, edit):
        scores = nnsight.save([])
        for _ in tracer.all():
            out = early.output
            newest = out[0][-1:] + out[1][-1:]
            scores.append(_probe_score(probe, attached, model, newest).cpu())
    be.remember_edit(("conditional_gen_monitor calibration",), edit)
    saves = be.run_edit(model, prompts, max_tokens=new_tokens)
    be.clear_edit()
    return torch.stack([torch.cat(s["scores"]).amax() for s in saves])


@cell("conditional_gen_monitor", family="llama", backend="nnsight_opt")
def conditional_gen_monitor(be, model, units, *, probe_layer, layer, new_tokens, target=" Rome",
                            alpha=6.0, monitor=True, trigger_rate=0.5,
                            calibrate_on="counterfact:32", early_lens=False, check=False):
    """The monitor as one installed edit (isb/methodologies/conditional_gen_monitor.py has the
    semantics): each request's own copy of the block probes the newest token's fused stream at
    `probe_layer` on the prefill and every decode step and, when the score exceeds the threshold,
    adds the steer to that token at `layer` in place and appends the steered stream to the
    request's `log`. The threshold is calibrated by a read-only edit before this one is installed.
    A timed call returns the tokens each request generated, `[new_tokens, B, 1]`; a check call's
    edit also saves each step's engine logits, `[new_tokens, B, vocab]`. With the monitor off a
    timed call is the plain generation, with no edit installed."""
    if not monitor and not check:
        be.clear_edit()
        return be.run_edit(model, units, max_tokens=new_tokens, tokens=True).T.unsqueeze(-1)
    key = ("conditional_gen_monitor", probe_layer, layer, target, alpha, monitor, trigger_rate,
           calibrate_on, early_lens, new_tokens, check)
    if not _ensure(be, key):
        import nnsight
        from isb.methodologies.conditional_gen_monitor import calibrated_threshold
        from isb.methodologies.probe_readout import TokenLinearProbe, ensure_attached, seeded_rows

        early, late = model.model.layers[probe_layer], model.model.layers[layer]
        norm, head = model.model.norm, model.lm_head
        tau = unit = probe = attached = None
        if monitor:
            if not probe_layer < layer:
                raise ValueError(f"the probe layer {probe_layer} must come before the steered "
                                 f"layer {layer}")
            unit = checkpoint_direction(checkpoint_of(model),
                                        resolve_token(model.tokenizer, target))
            d = unit.shape[0]
            probe = seeded_rows(d, 1)[0]
            attached = ensure_attached(be, model, ("cond_monitor_probe", d),
                                       lambda: (TokenLinearProbe(d, 1, relu=False), "token"))
            tau = calibrated_threshold(
                be, model, (probe_layer, calibrate_on, trigger_rate, new_tokens), trigger_rate,
                functools.partial(_peak_scores, be, model, early, probe, attached,
                                  calibrate_on=calibrate_on, new_tokens=new_tokens))
        # writes only at the steps that fire: its requests recompute their prompt
        with model.edit(name=EDIT, **_uncached(model)) as (tracer, edit):
            log = nnsight.save([])
            if early_lens:
                tops = nnsight.save([])
            if check:
                rows = nnsight.save([])
            for _ in tracer.all():                                # prefill and every decode step
                if monitor:
                    out = early.output
                    newest = out[0][-1:] + out[1][-1:]
                    if early_lens:
                        tops.append(model.logits_processor(head, norm(newest)).argmax(-1).cpu())
                    if _probe_score(probe, attached, model, newest).item() > tau:
                        out = late.output
                        stream = out[0][-1:] + out[1][-1:]
                        direction = unit.to(device=out[0].device, dtype=out[0].dtype)
                        out[0][-1:] += (alpha * stream.norm(dim=-1, keepdim=True)) * direction
                        log.append((out[0][-1:] + out[1][-1:]).cpu())
                if check:
                    rows.append(model.logits[-1:].clone())
        be.remember_edit(key, edit)
    if not check:                                                 # [new_tokens, B, 1]
        return be.run_edit(model, units, max_tokens=new_tokens, tokens=True).T.unsqueeze(-1)
    saves = be.run_edit(model, units, max_tokens=new_tokens)
    return torch.stack([_steps(s["rows"], new_tokens) for s in saves], dim=1)   # [new_tokens, B, vocab]


@cell("activation_patching", family="llama", backend="nnsight_opt")
def activation_patching(be, model, units, *, layer=6, patch=True, positions="all", check=False):
    """A timed call returns each corrupted request's generated token (`model.samples`), `[B, 1]`;
    a check call its engine logits, `[B, vocab]`."""
    be.clear_edit()                    # traces only; no installed block may ride these requests
    clean_prompts = [unit[0] for unit in units]
    corrupt_prompts = [unit[1] for unit in units]
    block = model.model.layers[layer]
    n = len(units)
    sampling = {"temperature": 0.0, "top_p": 1, "max_tokens": 1, "edits": []}
    clean = [None] * n
    if patch:
        with model.trace(**sampling) as tracer:
            clean = clean.save()
            for i, prompt in enumerate(clean_prompts):
                with tracer.invoke(prompt):
                    out = block.output
                    clean[i] = (out[0] + out[1]).clone()         # the clean stream, bf16
    with model.trace(**sampling) as tracer:
        rows = [None] * n
        rows = rows.save()
        for i, prompt in enumerate(corrupt_prompts):
            with tracer.invoke(prompt):
                if patch:
                    out = block.output
                    value = clean[i].to(out[0].device, out[0].dtype)
                    if positions == "last":
                        out[0][-1:] = value[-1:] - out[1][-1:]
                    else:
                        out[0][:] = value - out[1]              # stream := clean, in place
                rows[i] = model.logits[-1:] if check else model.samples    # the engine site
    out = torch.cat([r.cpu() for r in rows])                      # [B, vocab] or [B, 1]
    return out.float() if check else out


@cell("ablation", family="llama", backend="nnsight_opt")
def ablation(be, model, units, *, layer=6, target="mlp", check=False):
    """A timed call returns the token each ablated request generated, `[B, 1]`; a check call's
    edit also saves the engine logits, `[B, vocab]`. At `target="none"` a timed call is the plain
    request, with no edit installed."""
    if target == "none" and not check:
        be.clear_edit()
        return be.run_edit(model, units, tokens=True)
    key = ("ablation", layer, target, check)
    if not _ensure(be, key):
        block = model.model.layers[layer]
        sub = block.mlp if target in ("mlp", "none") else block.self_attn
        with model.edit(name=EDIT) as (tracer, edit):
            if target != "none":
                out = sub.output
                if isinstance(out, tuple):
                    out[0][:] = 0
                else:
                    out[:] = 0                                    # in place
            if check:
                logits = model.logits.save()
        be.remember_edit(key, edit)
    if not check:
        return be.run_edit(model, units, tokens=True)                        # [B, 1]
    saves = be.run_edit(model, units)
    return torch.cat([s["logits"][-1:].float().cpu() for s in saves])        # [B, vocab]


@cell("jacobian_lens", family="*", backend="nnsight_opt")
def jacobian_lens(be, model, m, units, *, layers="all", position="last", residual=None,
                  transport=None, check=False):
    """The J-lens readout `logits_processor(head, norm(J_l @ h_l))` as an installed edit.

    The general cell (isb/methodologies/jacobian_lens.py) is a trace, and a trace's block is
    serialized onto every request with what it references (vllm-editing.md, "When to edit instead
    of trace"); for the fitted Qwen3.5-4B lens that is the 31 transport maps on each request. Here
    the maps go to the engine once, with the edit: stacked `[n_layers, d, d]` (one `[d, d]` for a
    seeded map) in the engine's dtype on the host, held by one object that every request's copy of
    the block shares (`GPUModelRunner.Requests` deserializes an edit once and copies only the
    lists, dicts and sets its block binds from outside). Each worker moves them onto the served
    value's device on its first request (vllm.md, "Where tensors live": a referenced tensor arrives
    in every worker as it was sent) and keeps them there, so later requests move no transport bytes.

    Sites, as in the general cell: a vLLM decoder layer's output is `(hidden, residual)` whose sum
    is the stream after the layer ("fused", vllm.md "What your block sees on vLLM"); the row at the
    readout position goes through one batched matmul, the final norm and the logits processor once
    per request, and the `[n_layers, vocab]` lens comes back on the host (`.cpu()` in the block,
    vllm.md), in the engine's dtype when timed and in fp32 in a check call. An edit carries no
    per-request value, so every unit must read the same position (`last` is -1 in every
    prompt). The profile view is the vLLM one: this backend is nnsight's sync
    vLLM engine, so the module paths carry the family's vLLM prefix."""
    from collections.abc import Mapping

    from isb.methodologies.jacobian_lens import load_fitted, orthogonal
    from isb.methodologies.observations import record_resolved
    from isb.profiles import _resid
    from isb.data import locate

    view = m.for_backend("vllm_sync")
    residual = residual if residual is not None else view.default_residual("vllm_sync")
    record_resolved(residual=residual)
    positions = {locate(model.tokenizer, unit, position) for unit in units}
    if len(positions) != 1:
        raise ValueError(f"an installed edit reads one position for every request; position "
                         f"{position!r} resolves to {sorted(positions)} over these units")
    pos = positions.pop()
    blocks = view.blocks(model)
    n = len(blocks)
    idx = list(range(n)) if layers == "all" else [i % n for i in layers]
    spec = transport if transport is None or isinstance(transport, (int, str)) else id(transport)
    key = ("jacobian_lens", tuple(idx), pos, residual, spec)
    if not _ensure(be, key):
        norm, head, processor = view.norm(model), view.head(model), view.logits_processor(model)
        dtype = head.weight.dtype                          # the engine's dtype (the meta tree's)
        maps = load_fitted(transport) if isinstance(transport, str) else transport
        if maps is None:
            J = None
        elif isinstance(maps, Mapping):
            J = torch.stack([maps[i] for i in idx])        # [n_layers, d, d]
        elif isinstance(maps, torch.Tensor):
            J = maps
        else:
            J = orthogonal(head.weight.shape[-1], maps)   # one seeded [d, d] for every layer
        held = None if J is None else types.SimpleNamespace(maps=J.to(dtype=dtype))
        with model.edit(name=EDIT) as (tracer, edit):
            rows = []
            for i in idx:
                out = blocks[i].output
                rows.append(out[0][pos] + out[1][pos] if residual == "fused"
                            else _resid(out, residual)[pos])
            h = torch.stack(rows)                                          # [n_layers, d]
            if held is not None:
                if held.maps.device != h.device:          # this worker's first request
                    held.maps = held.maps.to(h.device)
                jmaps = held.maps           # a block-local name: an outer name the block reads ships
                h = (torch.bmm(jmaps, h.unsqueeze(-1)).squeeze(-1) if jmaps.dim() == 3
                     else h @ jmaps.T)                                     # J_l @ h_l per layer
            lens = processor(head, norm(h)).cpu().save()                   # [n_layers, vocab]
        be.remember_edit(key, edit)
    saves = be.run_edit(model, units)
    lens = torch.stack([s["lens"] for s in saves], dim=1)                 # [n_layers, B, vocab]
    return lens.float() if check else lens
