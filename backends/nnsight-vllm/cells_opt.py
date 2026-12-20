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

On a backend with `vectorized` (backend_opt.py) the lens, harvest, generation capture, generation
steering, monitor and last-token probe cells install their block with
`model.edit(vectorized=True)`: the block is written for one request with inline operators, keeps
no Python state between steps (a vector is moved onto the stream where it is used) and runs once
per engine step for every request (nnsight modeling/vllm/vectorized.py lists the form).

A `with` block must sit in the cell's own frame: nnsight compiles the block from that frame.
Registered for family "llama" (vLLM Qwen2 paths `model.layers`, `model.norm`, `lm_head`), the
Jacobian lens for every family through its profile. Outputs carry the unit axis at dim -2.
"""
import functools
import types

import torch

from isb.backends.nnsight_ops import ArgmaxCpu, ProbeGate, SteerOp, SumLast, SumLastCpu, TokenGate
from isb.methodologies.conditional_gen_monitor import (calibrated_threshold, check_monitor,
                                                       probe_vector)
from isb.methodologies.readout import checkpoint_direction, checkpoint_of
from isb.methodologies.registry import cell
from isb.methodologies.steering import (CALIBRATED, mean_norms, resolve_token,
                                      calibrated_strengths)

EDIT = "isb-cell"
# Layers unembedded per readout call in the batched lens: K * B rows of vocab logits at once
# (B=256, vocab 128,256, bf16: 1.05 GB per call at K=16).
LENS_CHUNK = 16


def _ensure(be, key):
    """True when the edit for `key` is already installed; otherwise clear whatever is."""
    if be.edit_installed(key):
        return True
    be.clear_edit()
    return False


def _idx(model, layer, layers):
    """The layers a call edits or reads (`layers` replaces `layer`) as nonnegative indices, so a
    negative index and its positive form share one installed edit."""
    n = len(model.model.layers)
    return tuple(i % n for i in ((layer,) if layers is None else layers))


def _steps(rows, new_tokens):
    """One request's per-step rows -> `[new_tokens, vocab]`."""
    if len(rows) != new_tokens:
        raise RuntimeError(f"collected {len(rows)} per-step rows, expected {new_tokens}")
    return torch.cat([r.float().cpu() for r in rows], dim=0)


@cell("logit_lens", family="*", backend="nnsight_opt")
def logit_lens(be, model, m, units, *, layers="all", check=False):
    """Each layer's last-token fused stream through the final norm and `logits_processor`.
    With `attach=True` (default), collects last-token fused rows across layers and runs
    16-layer chunked coalesced `norm -> logits_processor -> ArgmaxCpu` once after the final
    layer (fair parity with vLLM-Lens and interp-engine, pure single-request code); with
    `attach=False` (EQ2 inline-op control), unembeds inline one layer at a time."""
    view = m.for_backend("vllm_sync")
    blocks = view.blocks(model)
    n = len(blocks)
    idx = list(range(n)) if layers == "all" else [i % n for i in layers]
    attach = be.attach
    key = ("logit_lens", tuple(idx), check, attach)
    if not _ensure(be, key):
        norm, head, processor = view.norm(model), view.head(model), view.logits_processor(model)
        if be.vectorized:
            with model.edit(name=EDIT, vectorized=True) as (tracer, edit):
                h_rows = []
                for i in idx:
                    out = blocks[i].output
                    h_rows.append(out[0][-1:] + out[1][-1:])
                chunks = []
                for s in range(0, len(h_rows), LENS_CHUNK):
                    logits = processor(head, norm(torch.cat(h_rows[s:s + LENS_CHUNK])))
                    chunks.append(logits.cpu() if check else logits.argmax(-1, keepdim=True).cpu())
                    del logits
                lens = torch.cat(chunks).save()                     # [n_layers, vocab] or [n_layers, 1]
        elif attach:
            sum_last = be.ensure_attached(model, ("sum_last",), SumLast, rows="token")
            argmax_cpu = be.ensure_attached(model, ("argmax_cpu",), ArgmaxCpu, rows="token")
            with model.edit(name=EDIT) as (tracer, edit):
                h_rows = []
                for i in idx:
                    out = blocks[i].output
                    h_rows.append(sum_last(out[0][-1:], out[1][-1:]))
                chunks = []
                for s in range(0, len(h_rows), LENS_CHUNK):
                    logits = processor(head, norm(torch.cat(h_rows[s:s + LENS_CHUNK])))
                    chunks.append(logits.cpu() if check else argmax_cpu(logits))
                    del logits
                lens = torch.cat(chunks).save()                     # [n_layers, vocab] or [n_layers, 1]
        else:
            with model.edit(name=EDIT) as (tracer, edit):
                rows = []
                for i in idx:
                    out = blocks[i].output
                    logits = processor(head, norm(out[0][-1:] + out[1][-1:]))
                    rows.append(logits.cpu() if check else logits.argmax(-1, keepdim=True))
                lens = torch.cat(rows).cpu().save()                 # [n_layers, vocab] or [n_layers, 1]
        be.remember_edit(key, edit)
    saves = be.run_edit(model, units)
    lens = torch.stack([s["lens"] for s in saves], dim=1)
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


@cell("probe_readout", family="*", backend="nnsight_opt")
def probe_readout(be, model, m, units, *, layer, operator="linear", width=2, decay=0.9,
                  heads=8, values=64, residual=None):
    """On a vectorized backend the operators that act on the last token alone ("none", "linear",
    "sae") run as an installed vectorized edit: the seeded weights travel with the edit once and
    the block moves them onto the served row's device and dtype where it reads. The span operators
    ("ema", "attention_pool") need a request's whole span in one call, which a vectorized block
    does not have, so they and every call on a backend without `vectorized` run the trace cell
    (isb/methodologies/probe_readout.py). Returns `[B, width]`, or `[B, d]` for "none"."""
    from isb.methodologies.observations import record_resolved
    from isb.methodologies.probe_readout import probe_readout_vllm, seeded_rows
    from isb.profiles import _resid

    view = m.for_backend("vllm_sync")
    # Resolved here: the trace cell would look it up by this backend's name, which the profiles do not list.
    residual = residual if residual is not None else view.default_residual("vllm_sync")
    if not be.vectorized or operator in ("ema", "attention_pool"):
        if be.vectorized:
            be.clear_edit()             # a token-wise row's edit must not ride the trace's requests
        return probe_readout_vllm(be, model, m, units, layer=layer, operator=operator, width=width,
                                  decay=decay, heads=heads, values=values, residual=residual)
    record_resolved(residual=residual)
    blocks = view.blocks(model)
    index = layer % len(blocks)
    key = ("probe_readout", index, operator, width, residual)
    if not _ensure(be, key):
        block = blocks[index]
        weights = None
        if operator != "none":
            d = checkpoint_direction(checkpoint_of(model), 0).shape[0]
            weights = seeded_rows(d, width).to(dtype=view.head(model).weight.dtype)
        with model.edit(name=EDIT, vectorized=True) as (tracer, edit):
            out = block.output
            row = (out[0][-1:] + out[1][-1:] if residual == "fused"
                   else _resid(out, residual)[-1:])                # the last token's stream
            if weights is not None:
                row = row @ weights.to(device=row.device, dtype=row.dtype).T
                if operator == "sae":
                    row = torch.relu(row)
            probe = row.cpu().save()                                # [1, width] or [1, d]
        be.remember_edit(key, edit)
    saves = be.run_edit(model, units)
    return torch.cat([s["probe"] for s in saves])                   # [B, width] or [B, d]


@cell("activation_harvest", family="llama", backend="nnsight_opt")
def activation_harvest(be, model, units, *, layer=None, export=True, residual=None, layers=None,
                       check=False):
    """The fused stream after each read layer at every prompt token, `[tokens, d]` or
    `[n_layers, tokens, d]` in the engine's dtype. With the export store (`export_dir`) a timed
    call's edit exports each read (`Envoy.export`) and the call flushes the store before it
    returns: an `Exported` result, read back after the timer. A check call, or a call without the
    store, returns the rows in the reply, a check call's single layer in fp32."""
    import nnsight

    from isb.methodologies.activation_harvest import _layers, exported_rows
    from isb.methodologies.observations import record_resolved

    record_resolved(residual="fused")
    if not export:                  # the baseline: the plain request, with no edit installed
        be.clear_edit()
        return be.run_edit(model, units, tokens=True)                       # [B, 1]
    read = _layers(layer, layers, export)
    blocks = model.model.layers
    n = len(blocks)
    idx = None if read is None else tuple(i % n for i in read)
    exporting = be.export_dir is not None and (not check or idx is not None)
    key = ("activation_harvest", None if layer is None else layer % n, idx, exporting)
    # The harvest blocks are in the vectorized form as written (per-token values, converted and
    # exported or saved), so one block serves both kinds of edit. The keyword is passed only when
    # set: the releases before the paper branch do not take it.
    form = {"vectorized": True} if be.vectorized else {}
    if exporting:
        if not _ensure(be, key):
            with model.edit(name=EDIT, **form) as (tracer, edit):
                if idx is None:
                    acts = nnsight.save(blocks[layer % n].export(lambda out: out[0] + out[1]))
                else:
                    handles = []
                    for i in idx:
                        handles.append(blocks[i].export(lambda out: out[0] + out[1]))
                    acts = nnsight.save(handles)
            be.remember_edit(key, edit)
        saves = be.run_edit(model, units)
        be.export_flush(model)
        res = exported_rows([s["acts"] for s in saves], be.export_dir, layered=idx is not None)
        return res.materialize() if check else res
    if not _ensure(be, key):
        with model.edit(name=EDIT, **form) as (tracer, edit):
            if idx is None:
                out = blocks[layer % n].output
                acts = (out[0] + out[1]).cpu().save()
            else:
                rows = []
                for i in idx:
                    out = blocks[i].output                  # one read of each layer, to host
                    rows.append((out[0] + out[1]).cpu())
                # one `[tokens, d]` per layer: a vectorized edit has no stack over a request's tokens
                acts = nnsight.save(rows)
        be.remember_edit(key, edit)
    saves = be.run_edit(model, units)
    if idx is None:
        rows = torch.cat([s["acts"] for s in saves], dim=0)
        return rows.float() if check else rows
    return torch.cat([torch.stack(s["acts"]) for s in saves], dim=1)


@cell("gen_capture", family="llama", backend="nnsight_opt")
def gen_capture(be, model, units, *, new_tokens, layer=None, layers=None, export=True,
                bound="bounded", residual=None, check=False):
    """`layers` replaces `layer`: each step saves the newest fused row after each listed layer,
    `[new_tokens, len(layers), B, d]`. A timed call returns the rows in the engine's dtype, a
    check call in fp32."""
    import nnsight
    from isb.methodologies.gen_steering import _check_bound
    from isb.methodologies.observations import record_resolved

    _check_bound(bound)
    record_resolved(residual="fused")
    if not export:                  # the baseline: the plain generation, with no edit installed
        be.clear_edit()
        return be.run_edit(model, units, max_tokens=new_tokens, tokens=True).T.unsqueeze(-1)
    attach = be.attach
    idx = _idx(model, layer, layers)
    key = ("gen_capture", idx, attach)
    if not _ensure(be, key):
        blocks = [model.model.layers[i] for i in idx]
        if be.vectorized:
            with model.edit(name=EDIT, vectorized=True) as (tracer, edit):
                rows = nnsight.save([])
                for _ in tracer.all():
                    for block in blocks:                    # forward order
                        out = block.output
                        rows.append((out[0][-1:] + out[1][-1:]).cpu())
        elif attach:
            sum_cpu = be.ensure_attached(model, ("sum_last_cpu",), SumLastCpu, rows="token")
            with model.edit(name=EDIT) as (tracer, edit):
                rows = nnsight.save([])
                for _ in tracer.all():
                    for block in blocks:                    # forward order
                        out = block.output
                        rows.append(sum_cpu(out[0][-1:], out[1][-1:]))
        else:
            with model.edit(name=EDIT) as (tracer, edit):
                rows = nnsight.save([])
                for _ in tracer.all():
                    for block in blocks:
                        out = block.output
                        rows.append((out[0][-1:] + out[1][-1:]).cpu())
        be.remember_edit(key, edit)
    saves = be.run_edit(model, units, max_tokens=new_tokens)
    # each request saved one [1, d] row per step and layer, steps outermost
    out = torch.stack([torch.cat(s["rows"], dim=0) for s in saves], dim=1)   # [steps * K, B, d]
    if layers is not None:
        out = out.reshape(new_tokens, len(idx), *out.shape[1:])              # [steps, K, B, d]
    return out.float() if check else out


@cell("steering", family="llama", backend="nnsight_opt")
def steering(be, model, units, *, layer=8, target=" Rome", alpha=6.0, scale_by="mean_norm",
             layers=None, check=False):
    """`layers` applies the edit at each listed layer in forward order, `alpha / len(layers)`
    each; `scale_by="calibrated_mean_norm"` adds fixed vectors whose norms one plain read measures
    before the edit is installed (`calibrated_strengths`). A timed call returns the token each
    steered request generated, `[B, 1]`; a check call's edit also saves the engine logits,
    `[B, vocab]`. At `alpha=0` a timed call is the plain request, with no edit installed."""
    idx = _idx(model, layer, layers)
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


@cell("gen_steering", family="*", backend="nnsight_opt")
def gen_steering(be, model, m, units, *, layer=8, target=" Rome", alpha=6.0, new_tokens=8,
                 scale_by="mean_norm", layers=None, check=False):
    """A timed call returns the tokens each steered request generated, `[new_tokens, B, 1]`; a
    check call's edit also saves each step's engine logits, `[new_tokens, B, vocab]`. At `alpha=0`
    a timed call is the plain generation, with no edit installed. `layers` replaces `layer`: each
    listed block is written in forward order, `alpha / len(layers)` each."""
    if alpha == 0 and not check:
        be.clear_edit()
        return be.run_edit(model, units, max_tokens=new_tokens, tokens=True).T.unsqueeze(-1)
    attach = be.attach
    view = m.for_backend("vllm_sync")
    all_blocks = view.blocks(model)
    n = len(all_blocks)
    idx = tuple(i % n for i in ((layer,) if layers is None else layers))
    share = alpha / len(idx)
    key = ("gen_steering", idx, target, alpha, scale_by, check, attach)
    if not _ensure(be, key):
        import nnsight

        unit = checkpoint_direction(checkpoint_of(model), resolve_token(model.tokenizer, target))
        blocks = [all_blocks[i] for i in idx]
        head = view.head(model)
        if be.vectorized:
            unit = unit.to(head.weight.dtype)                        # one cast, outside the edit
            with model.edit(name=EDIT, vectorized=True) as (tracer, edit):
                if check:
                    rows = nnsight.save([])
                for _ in tracer.all():                                # prefill and every decode step
                    if alpha != 0:
                        direction = None                              # bound per step: one copy to the device
                        for block in blocks:
                            out = block.output
                            # `.to` returns its input when device and dtype already match
                            direction = (unit if direction is None else direction).to(
                                device=out[0].device, dtype=out[0].dtype)
                            stream = out[0] + out[1]
                            if scale_by == "mean_norm":
                                scale = stream.norm(dim=-1).mean()    # over this request's rows
                            else:
                                scale = stream.norm(dim=-1, keepdim=True)
                            out[0][:] += (share * scale) * direction
                    if check:
                        rows.append(model.logits[-1:].cpu())
        elif attach and alpha != 0:
            dtype = head.weight.dtype
            steer_op = be.ensure_attached(
                model, ("steer_op", target, float(share), str(dtype)),
                lambda: SteerOp(unit.to(dtype=dtype), share), rows="token",
            )
            with model.edit(name=EDIT) as (tracer, edit):
                if check:
                    rows = nnsight.save([])
                direction = None
                for _ in tracer.all():
                    for block in blocks:
                        out = block.output
                        if scale_by == "mean_norm" and out[0].shape[0] > 1:
                            if direction is None:
                                direction = unit.to(device=out[0].device, dtype=out[0].dtype)
                            stream = out[0] + out[1]
                            out[0].add_((share * stream.norm(dim=-1).mean()) * direction)
                        else:
                            out[0].add_(steer_op(out[0], out[1]))
                    if check:
                        rows.append(model.logits[-1:].cpu())
        else:
            with model.edit(name=EDIT) as (tracer, edit):
                if check:
                    rows = nnsight.save([])
                direction = None                              # moved onto the stream once per request
                for _ in tracer.all():                                # prefill and every decode step
                    if alpha != 0:
                        for block in blocks:
                            out = block.output
                            if direction is None:
                                direction = unit.to(device=out[0].device, dtype=out[0].dtype)
                            stream = out[0] + out[1]
                            if scale_by == "mean_norm":
                                scale = stream.norm(dim=-1).mean()
                            else:
                                scale = stream.norm(dim=-1, keepdim=True)
                            out[0][:] += (share * scale) * direction
                    if check:
                        rows.append(model.logits[-1:].cpu())
        be.remember_edit(key, edit)
    if not check:                                                 # [new_tokens, B, 1]
        return be.run_edit(model, units, max_tokens=new_tokens, tokens=True).T.unsqueeze(-1)
    saves = be.run_edit(model, units, max_tokens=new_tokens)
    return torch.stack([_steps(s["rows"], new_tokens) for s in saves], dim=1)   # [new_tokens, B, vocab]


def _monitor_peaks(be, model, view, prompts, *, probe_layer, condition, probe, token_id, new_tokens):
    """Each prompt's peak monitor score over an unsteered `new_tokens`-step decode, `[N]`, from a
    read-only edit installed for this measurement and cleared after it."""
    import nnsight

    early = view.blocks(model)[probe_layer]
    norm, head, processor = view.norm(model), view.head(model), view.logits_processor(model)
    be.clear_edit()
    with model.edit(name=EDIT) as (tracer, edit):
        scores = nnsight.save([])
        probe_d = None
        for _ in tracer.all():
            out = early.output
            row = out[0][-1:] + out[1][-1:]                       # newest fused-stream row
            if condition == "probe":
                if probe_d is None:
                    probe_d = probe.to(device=row.device)
                scores.append((row.float() @ probe_d).cpu())
            else:
                lens = processor(head, norm(row))
                scores.append(lens[0, token_id:token_id + 1].float().cpu())
    be.remember_edit(("monitor_peaks", probe_layer, condition), edit)
    saves = be.run_edit(model, prompts, max_tokens=new_tokens)
    be.clear_edit()
    return torch.tensor([float(torch.cat(s["scores"]).max()) for s in saves])


@cell("conditional_gen_monitor", family="*", backend="nnsight_opt")
def conditional_gen_monitor(be, model, m, units, *, probe_layer, layer, new_tokens, target=" Rome",
                            alpha=6.0, monitor=True, trigger_rate=0.5,
                            calibrate_on="counterfact:32", condition="probe", check=False):
    """An installed edit runs the monitor at every forward of each request: the newest row's
    score at `probe_layer` (the probe, or the target's lens logit through `model.logits_processor`)
    decides an in-place steer of the newest row at `layer` and its host copy (the monitor's log).
    A timed call returns the generated tokens, `[new_tokens, B, 1]`; a check call's edit also
    saves each step's engine logits, `[new_tokens, B, vocab]`. `monitor=False` is the plain
    generation."""
    import nnsight

    if not monitor and not check:
        be.clear_edit()
        return be.run_edit(model, units, max_tokens=new_tokens, tokens=True).T.unsqueeze(-1)
    view = m.for_backend("vllm_sync")
    tau = token_id = unit = probe = None
    if monitor:
        check_monitor(probe_layer, layer, condition)
        token_id = resolve_token(model.tokenizer, target)
        unit = checkpoint_direction(checkpoint_of(model), token_id)
        probe = probe_vector(unit.shape[0])
        tau = calibrated_threshold(
            be, model, (probe_layer, condition, target, trigger_rate, new_tokens, calibrate_on),
            trigger_rate, functools.partial(_monitor_peaks, be, model, view, probe_layer=probe_layer,
                                            condition=condition, probe=probe, token_id=token_id,
                                            new_tokens=new_tokens))
    attach = be.attach
    key = ("conditional_gen_monitor", monitor, probe_layer, layer, condition, target, alpha, tau,
           check, attach)
    if not _ensure(be, key):
        blocks = view.blocks(model)
        early, late = blocks[probe_layer], blocks[layer]
        norm, head, processor = view.norm(model), view.head(model), view.logits_processor(model)
        if be.vectorized:
            # One worker runs the step for every request, so a request's branch is a
            # `torch.where`: the late layer is read for all and an untriggered request adds zero.
            with model.edit(name=EDIT, vectorized=True) as (tracer, edit):
                if check:
                    rows = nnsight.save([])
                for _ in tracer.all():                                # prefill and every decode step
                    if monitor:
                        out = early.output
                        row = out[0][-1:] + out[1][-1:]               # newest fused-stream row
                        if condition == "probe":
                            score = (row.float() @ probe.to(device=row.device))[0]
                        else:
                            score = processor(head, norm(row))[0, token_id].float()
                        o = late.output
                        direction = unit.to(device=o[0].device, dtype=o[0].dtype)
                        stream = o[0][-1:] + o[1][-1:]
                        delta = (alpha * stream.norm(dim=-1, keepdim=True)) * direction
                        applied = torch.where(score > tau, delta, torch.zeros_like(delta))
                        o[0][-1:] += applied
                        (stream + applied).cpu()                      # the monitor's log
                    if check:
                        rows.append(model.logits[-1:].cpu())
        elif attach and monitor:
            dtype = head.weight.dtype
            steer_log_op = be.ensure_attached(
                model, ("steer_log_op", target, float(alpha), str(dtype)),
                lambda: SteerOp(unit.to(dtype=dtype), alpha, return_log=True), rows="token",
            )
            if condition == "probe":
                gate_op = be.ensure_attached(
                    model, ("probe_gate", int(probe.shape[0]), float(tau)),
                    lambda: ProbeGate(probe, tau), rows="token",
                )
            else:
                sum_last = be.ensure_attached(model, ("sum_last",), SumLast, rows="token")
                gate_op = be.ensure_attached(
                    model, ("token_gate", int(token_id), float(tau)),
                    lambda: TokenGate(token_id, tau), rows="token",
                )
            with model.edit(name=EDIT) as (tracer, edit):
                if check:
                    rows = nnsight.save([])
                for _ in tracer.all():                                # prefill and every decode step
                    out = early.output
                    if condition == "probe":
                        fired = bool(gate_op(out[0][-1:], out[1][-1:])[0])
                    else:
                        logits = processor(head, norm(sum_last(out[0][-1:], out[1][-1:])))
                        fired = bool(gate_op(logits)[0])
                    if fired:                                         # this request's own branch
                        o = late.output
                        delta, _log = steer_log_op(o[0][-1:], o[1][-1:])
                        o[0][-1:].add_(delta)
                    if check:
                        rows.append(model.logits[-1:].cpu())
        else:
            with model.edit(name=EDIT) as (tracer, edit):
                if check:
                    rows = nnsight.save([])
                probe_d = direction = None
                for _ in tracer.all():                                # prefill and every decode step
                    if monitor:
                        out = early.output
                        row = out[0][-1:] + out[1][-1:]               # newest fused-stream row
                        if condition == "probe":
                            if probe_d is None:
                                probe_d = probe.to(device=row.device)
                            score = (row.float() @ probe_d)[0]
                        else:
                            score = processor(head, norm(row))[0, token_id].float()
                        if score > tau:                               # this request's own branch
                            o = late.output
                            if direction is None:
                                direction = unit.to(device=o[0].device, dtype=o[0].dtype)
                            stream = o[0][-1:] + o[1][-1:]
                            o[0][-1:] += (alpha * stream.norm(dim=-1, keepdim=True)) * direction
                            (o[0][-1:] + o[1][-1:]).cpu()              # the monitor's log
                    if check:
                        rows.append(model.logits[-1:].cpu())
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
                    # the clean stream, bf16, in host memory: a saved device tensor reaches the
                    # client on its cuda:0 from every rank
                    clean[i] = (out[0] + out[1]).cpu()
    with model.trace(**sampling) as tracer:
        rows = [None] * n
        rows = rows.save()
        for i, prompt in enumerate(corrupt_prompts):
            # bound outside the invoke: an invoke ships the names its body reads, so reading
            # `clean[i]` inside would send every request the whole list
            clean_i = clean[i]
            with tracer.invoke(prompt):
                if patch:
                    out = block.output
                    value = clean_i.to(out[0].device, out[0].dtype)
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
    key = ("ablation", layer % len(model.model.layers), target, check)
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
