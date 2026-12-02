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
import types

import torch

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


def _steps(rows, new_tokens):
    """One request's per-step rows -> `[new_tokens, vocab]`."""
    if len(rows) != new_tokens:
        raise RuntimeError(f"collected {len(rows)} per-step rows, expected {new_tokens}")
    return torch.cat([r.float().cpu() for r in rows], dim=0)


@cell("logit_lens", family="llama", backend="nnsight_opt")
def logit_lens(be, model, units, *, layers="all", check=False):
    """Each layer's last-token fused stream through the final norm and `logits_processor`, one
    layer at a time so a coalesced readout holds `[B, vocab]` for one layer: timed, the top-1 id
    per layer; checked, the logits copied to host memory as each layer is read."""
    blocks = model.model.layers
    n = len(blocks)
    idx = list(range(n)) if layers == "all" else [i % n for i in layers]
    batched = be.batched
    key = ("logit_lens", tuple(idx), check, batched)
    if not _ensure(be, key):
        norm, head = model.model.norm, model.lm_head
        if batched:
            with model.edit(name=EDIT, batched=True) as (tracer, edit):
                batch = tracer.batch
                rows, chunk = [], []
                for k, i in enumerate(idx):
                    out = blocks[i].output
                    chunk.append(out[0][batch.ends] + out[1][batch.ends])       # [B, d], newest rows
                    if len(chunk) == LENS_CHUNK or k == len(idx) - 1:
                        logits = model.logits_processor(head, norm(torch.cat(chunk)))
                        logits = logits.view(len(chunk), batch.size, -1)        # [k, B, vocab]
                        rows.append(logits.cpu() if check else logits.argmax(-1, keepdim=True))
                        del logits                              # free the chunk's vocab logits
                        chunk = []
                batch.save("lens", torch.cat(rows).cpu(), dim=1)    # each: [n_layers, vocab] or [n_layers, 1]
        else:
            with model.edit(name=EDIT) as (tracer, edit):
                rows = []
                for i in idx:
                    out = blocks[i].output
                    logits = model.logits_processor(head, norm(out[0][-1:] + out[1][-1:]))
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
    exporting = be.export_dir is not None and not check
    batched = be.batched
    key = ("activation_harvest", layer, idx, exporting, batched)
    if exporting:
        if not _ensure(be, key):
            if batched:
                with model.edit(name=EDIT, batched=True) as (tracer, edit):
                    batch = tracer.batch                # one write per layer for the step's requests
                    if idx is None:
                        batch.save("acts", batch.export(blocks[layer % n], lambda out: out[0] + out[1]))
                    else:
                        handles = []
                        for i in idx:
                            handles.append(batch.export(blocks[i], lambda out: out[0] + out[1]))
                        batch.save("acts", {rid: [h[rid] for h in handles] for rid in batch.req_ids})
            else:
                with model.edit(name=EDIT) as (tracer, edit):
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
        return exported_rows([s["acts"] for s in saves], be.export_dir, layered=idx is not None)
    if not _ensure(be, key):
        if batched:
            with model.edit(name=EDIT, batched=True) as (tracer, edit):
                batch = tracer.batch
                if idx is None:
                    out = blocks[layer % n].output
                    batch.save_spans("acts", (out[0] + out[1]).cpu())              # each [tokens, d]
                else:
                    rows = []
                    for i in idx:
                        out = blocks[i].output                  # one read of each layer, to host
                        rows.append((out[0] + out[1]).cpu())
                    batch.save_spans("acts", torch.stack(rows), dim=1)  # each [n_layers, tokens, d]
        else:
            with model.edit(name=EDIT) as (tracer, edit):
                if idx is None:
                    out = blocks[layer % n].output
                    acts = (out[0] + out[1]).cpu().save()
                else:
                    rows = []
                    for i in idx:
                        out = blocks[i].output                  # one read of each layer, to host
                        rows.append((out[0] + out[1]).cpu())
                    acts = torch.stack(rows).save()
        be.remember_edit(key, edit)
    saves = be.run_edit(model, units)
    if idx is None:
        rows = torch.cat([s["acts"] for s in saves], dim=0)
        return rows.float() if check else rows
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
    batched = be.batched
    key = ("gen_capture", layer, batched)
    if not _ensure(be, key):
        block = model.model.layers[layer]
        if batched:
            with model.edit(name=EDIT, batched=True) as (tracer, edit):
                batch = tracer.batch                        # the body runs once per step
                out = block.output
                newest = out[0][batch.ends] + out[1][batch.ends]               # [B, d]
                batch.append("rows", newest.unsqueeze(1).cpu())                # each step: [1, d]
        else:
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
    batched = be.batched
    key = ("gen_steering", layer, target, alpha, scale_by, check, batched)
    if not _ensure(be, key):
        import nnsight

        unit = checkpoint_direction(checkpoint_of(model), resolve_token(model.tokenizer, target))
        block = model.model.layers[layer]
        if batched:
            cache = types.SimpleNamespace(direction=None)   # rides to the worker; kept across steps there
            with model.edit(name=EDIT, batched=True) as (tracer, edit):
                batch = tracer.batch                        # the body runs once per step
                if alpha != 0:
                    out = block.output
                    if cache.direction is None:
                        cache.direction = unit.to(device=out[0].device, dtype=out[0].dtype)
                    stream = out[0] + out[1]
                    if scale_by == "mean_norm" and stream.shape[0] != batch.size:
                        # a prefill: each request's mean over its own tokens, summed in fp32
                        norms = stream.norm(dim=-1).float()
                        sums = torch.zeros(batch.size, dtype=torch.float32, device=norms.device)
                        sums.index_add_(0, batch.token_to_req, norms)
                        counts = torch.tensor([n for _, n in batch.spans], dtype=torch.float32,
                                              device=norms.device)
                        scale = (sums / counts).to(stream.dtype)[batch.token_to_req].unsqueeze(-1)
                    else:
                        # one token per request (a decode step): its mean is its own norm
                        scale = stream.norm(dim=-1, keepdim=True)
                    out[0][:] += (alpha * scale) * cache.direction
                if check:
                    batch.append("rows", model.logits.unsqueeze(1).cpu())     # each step: [1, vocab]
        else:
            with model.edit(name=EDIT) as (tracer, edit):
                if check:
                    rows = nnsight.save([])
                direction = None                              # moved onto the stream once per request
                for _ in tracer.all():                                # prefill and every decode step
                    if alpha != 0:
                        out = block.output
                        if direction is None:
                            direction = unit.to(device=out[0].device, dtype=out[0].dtype)
                        stream = out[0] + out[1]
                        if scale_by == "mean_norm":
                            scale = stream.norm(dim=-1).mean()
                        else:
                            scale = stream.norm(dim=-1, keepdim=True)
                        out[0][:] += (alpha * scale) * direction
                    if check:
                        rows.append(model.logits[-1:].cpu())
        be.remember_edit(key, edit)
    if not check:                                                 # [new_tokens, B, 1]
        return be.run_edit(model, units, max_tokens=new_tokens, tokens=True).T.unsqueeze(-1)
    saves = be.run_edit(model, units, max_tokens=new_tokens)
    return torch.stack([_steps(s["rows"], new_tokens) for s in saves], dim=1)   # [new_tokens, B, vocab]


def _monitor_peaks(be, model, prompts, *, probe_layer, condition, probe, token_id, new_tokens):
    """Each prompt's peak monitor score over an unsteered `new_tokens`-step decode, `[N]`, from a
    read-only edit installed for this measurement and cleared after it."""
    import nnsight

    early = model.model.layers[probe_layer]
    norm, head = model.model.norm, model.lm_head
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
                lens = model.logits_processor(head, norm(row))
                scores.append(lens[0, token_id:token_id + 1].float().cpu())
    be.remember_edit(("monitor_peaks", probe_layer, condition), edit)
    saves = be.run_edit(model, prompts, max_tokens=new_tokens)
    be.clear_edit()
    return torch.tensor([float(torch.cat(s["scores"]).max()) for s in saves])


@cell("conditional_gen_monitor", family="llama", backend="nnsight_opt")
def conditional_gen_monitor(be, model, units, *, probe_layer, layer, new_tokens, target=" Rome",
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
    tau = token_id = unit = probe = None
    if monitor:
        check_monitor(probe_layer, layer, condition)
        token_id = resolve_token(model.tokenizer, target)
        unit = checkpoint_direction(checkpoint_of(model), token_id)
        probe = probe_vector(unit.shape[0])
        tau = calibrated_threshold(
            be, model, (probe_layer, condition, target, trigger_rate, new_tokens, calibrate_on),
            trigger_rate, functools.partial(_monitor_peaks, be, model, probe_layer=probe_layer,
                                            condition=condition, probe=probe, token_id=token_id,
                                            new_tokens=new_tokens))
    batched = be.batched
    key = ("conditional_gen_monitor", monitor, probe_layer, layer, condition, target, alpha, tau,
           check, batched)
    if not _ensure(be, key):
        blocks = model.model.layers
        early, late = blocks[probe_layer], blocks[layer]
        norm, head = model.model.norm, model.lm_head
        if batched:
            cache = types.SimpleNamespace(probe=None, direction=None)  # kept on the worker across steps
            with model.edit(name=EDIT, batched=True) as (tracer, edit):
                batch = tracer.batch                        # the body runs once per step
                if monitor:
                    out = early.output
                    rows = out[0][batch.ends] + out[1][batch.ends]        # newest fused-stream rows [B, d]
                    if condition == "probe":
                        if cache.probe is None:
                            cache.probe = probe.to(device=rows.device)
                        score = rows.float() @ cache.probe                   # [B]
                    else:
                        score = model.logits_processor(head, norm(rows))[:, token_id].float()
                    fire = (score > tau).unsqueeze(-1)       # each request's branch, a mask on the device
                    if bool(fire.any()):                     # as per request: no request fired, no read
                        o = late.output
                        if cache.direction is None:
                            cache.direction = unit.to(device=o[0].device, dtype=o[0].dtype)
                        stream = o[0][batch.ends] + o[1][batch.ends]
                        step = fire.to(stream.dtype) * (alpha * stream.norm(dim=-1, keepdim=True)) * cache.direction
                        o[0].index_add_(0, batch.ends, step)                 # newest rows, fired ones only
                        (stream + step)[fire.squeeze(-1)].cpu()             # the monitor's log: fired rows
                if check:
                    batch.append("rows", model.logits.unsqueeze(1).cpu())     # each step: [1, vocab]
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
                            score = model.logits_processor(head, norm(row))[0, token_id].float()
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
