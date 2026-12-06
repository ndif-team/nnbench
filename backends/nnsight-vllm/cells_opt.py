"""nnsight 0.8 cells in the fastest documented realization (backends `nnsight_opt` and
`nnsight_opt_async`).

Same semantics as the general nnsight cells (isb/methodologies/): the fused-residual stream is
`out[0] + out[1]` on vLLM's RMSNorm layers, steering adds `alpha * scale * d` with `d` the target's
unit unembedding row, ablation zeroes a submodule's output. A timed call returns the user's result
(the tokens a written request generated, a read in the engine's dtype), a check call what the scorer
compares (the next-token logits, a lens in fp32).
Realization differs (docs/models/vllm-editing.md, vllm.md):

- per-task-fixed blocks are engine edits installed once per case and call kind (backend_opt.py,
  `NnsightOptBackend` / `NnsightOptAsyncBackend`; a check call's edit also saves the engine logits
  `model.logits`, so the switch between the two reinstalls it, in an untimed call), selected by
  name on each plain request over all units of a call; a timed call reads the generated ids off the
  request outputs;
- patching keeps two traces (the clean value changes per call), one invoke per unit on sync and
  gathered single-unit coroutines on async, whose blocks reference only the layer handles they touch,
  never the root model, and read the engine's sample `model.samples` when timed;
- writes are in place; reads of activations that outlive their step are cloned (they alias engine
  memory).

Tensor parallelism is transparent to the blocks (docs/models/vllm-parallelism.md) except for
parameters, which are this rank's slice; so the lens projects through `model.logits_processor`
(vllm-parallelism.md's form) and the steering direction is the checkpoint's unembedding row
(`readout.checkpoint_direction`), built before the edit and moved onto the stream inside it.

A `with` / `async with` block must sit in its own frame: nnsight compiles the block from that frame
and collects top-level `.save()` bindings from `mediator.lcls`.
Family-generic via `m.for_backend("vllm_sync")` (matching `isb/methodologies/`). Outputs carry the
unit axis at dim -2.
"""
import functools
import types

import torch

from isb.methodologies.observations import record_resolved
from isb.methodologies.readout import checkpoint_direction, checkpoint_of
from isb.methodologies.registry import cell
from isb.methodologies.steering import (CALIBRATED, mean_norms, resolve_token,
                                      calibrated_strengths)
from isb.profiles import _resid

EDIT = "isb-cell"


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


def _resolve_view(m, residual):
    view = m.for_backend("vllm_sync")
    residual = residual if residual is not None else view.default_residual("vllm_sync")
    record_resolved(residual=residual)
    return view, residual


def _last_row(out, residual):
    return out[0][-1:] + out[1][-1:] if residual == "fused" else _resid(out, residual)[-1:]


def _full_stream(out, residual):
    return out[0] + out[1] if residual == "fused" else _resid(out, residual)


def _logit_lens_plan(m, model, layers, residual, check):
    view, residual = _resolve_view(m, residual)
    blocks = view.blocks(model)
    n = len(blocks)
    idx = list(range(n)) if layers == "all" else [i % n for i in layers]
    key = ("logit_lens", view.family, tuple(idx), residual, check)
    return view, blocks, idx, residual, key


def _logit_lens_body(blocks, idx, residual, norm, head, processor, check):
    rows = [_last_row(blocks[i].output, residual) for i in idx]
    lens = processor(head, norm(torch.cat(rows)))
    return lens if check else lens.argmax(-1, keepdim=True)


def _logit_lens_finish(saves, check):
    lens = torch.stack([s["lens"].cpu() for s in saves], dim=1)
    return lens.float() if check else lens     # [n_layers, B, vocab] checked, [n_layers, B, 1] timed


@cell("logit_lens", family="*", backend="nnsight_opt")
def logit_lens(be, model, m, units, *, layers="all", residual=None, check=False):
    view, blocks, idx, residual, key = _logit_lens_plan(m, model, layers, residual, check)
    if not _ensure(be, key):
        norm, head, processor = view.norm(model), view.head(model), view.logits_processor(model)
        with model.edit(name=EDIT) as (tracer, edit):
            lens = _logit_lens_body(blocks, idx, residual, norm, head, processor, check).save()
        be.remember_edit(key, edit)
    return _logit_lens_finish(be.run_edit(model, units), check)


@cell("logit_lens", family="*", backend="nnsight_opt_async")
def logit_lens_async(be, model, m, units, *, layers="all", residual=None, check=False):
    view, blocks, idx, residual, key = _logit_lens_plan(m, model, layers, residual, check)
    with be.edit_lock:
        if not _ensure(be, key):
            norm, head, processor = view.norm(model), view.head(model), view.logits_processor(model)

            async def _install():
                async with model.edit(name=EDIT) as (tracer, edit):
                    lens = _logit_lens_body(blocks, idx, residual, norm, head, processor, check).save()
                return edit

            be.remember_edit(key, be._run_coro(_install()))
    return _logit_lens_finish(be.run_edit(model, units), check)


def _readout_plan(m, model, layers, residual):
    view, residual = _resolve_view(m, residual)
    blocks = view.blocks(model)
    n = len(blocks)
    idx = [i % n for i in layers]
    key = ("residual_readout", view.family, tuple(idx), residual)
    return blocks, idx, residual, key


@cell("residual_readout", family="*", backend="nnsight_opt")
def residual_readout(be, model, m, units, *, layers, residual=None):
    """The last-token residual stream after each listed layer, concatenated in the worker and copied
    to host memory there, in the engine's dtype: one save per request."""
    blocks, idx, residual, key = _readout_plan(m, model, layers, residual)
    if not _ensure(be, key):
        with model.edit(name=EDIT) as (tracer, edit):
            stream = torch.cat([_last_row(blocks[i].output, residual) for i in idx]).cpu().save()
        be.remember_edit(key, edit)
    saves = be.run_edit(model, units)
    return torch.stack([s["stream"] for s in saves], dim=1)     # [n_layers, B, d]


@cell("residual_readout", family="*", backend="nnsight_opt_async")
def residual_readout_async(be, model, m, units, *, layers, residual=None):
    blocks, idx, residual, key = _readout_plan(m, model, layers, residual)
    with be.edit_lock:
        if not _ensure(be, key):
            async def _install():
                async with model.edit(name=EDIT) as (tracer, edit):
                    stream = torch.cat([_last_row(blocks[i].output, residual) for i in idx]).cpu().save()
                return edit

            be.remember_edit(key, be._run_coro(_install()))
    saves = be.run_edit(model, units)
    return torch.stack([s["stream"] for s in saves], dim=1)     # [n_layers, B, d]


class _ExportedHarvest:
    """Lazy handle over worker-side `nnsight.modeling.vllm.store` export records.

    Returned by timed `activation_harvest` calls once `be.flush_exports(model)` has fsynced every
    tensor to disk, so the timed window measures end-to-end export to storage without re-reading
    gigabytes into client RAM; `timed_check` (`tensors_match`) calls `.materialize()` post-timing
    to verify every exported byte against the check output.
    """

    def __init__(self, saves, idx):
        self._saves = saves
        self._idx = idx
        self.exported_bytes = self._count_bytes()

    def _count_bytes(self) -> int:
        total = 0
        for s in self._saves:
            recs = [s["acts"]] if self._idx is None else s["acts"]
            for rec in recs:
                if rec is None:
                    continue
                dtype = getattr(torch, rec["dtype"].removeprefix("torch."))
                n = torch.empty(0, dtype=dtype).element_size()
                for extent in rec["shape"]:
                    n *= extent
                total += n
        return total

    def materialize(self) -> torch.Tensor:
        from nnsight.modeling.vllm.store import read

        if self._idx is None:
            return torch.cat([read(s["acts"]) for s in self._saves], dim=0)
        per_req = [torch.stack([read(r) for r in s["acts"]], dim=0) for s in self._saves]
        return torch.cat(per_req, dim=1)


def _harvest_plan(m, model, layer, layers, export, residual, use_store=False):
    from isb.methodologies.activation_harvest import _layers

    view, residual = _resolve_view(m, residual)
    read = _layers(layer, layers, export)
    blocks = view.blocks(model)
    n = len(blocks)
    idx = None if read is None else tuple(i % n for i in read)
    key = ("activation_harvest", view.family, layer, idx, residual, use_store)
    return blocks, n, idx, residual, key


def _harvest_body(blocks, layer, n, idx, residual, use_store=False):
    if use_store:
        from nnsight.modeling.vllm.store import export as store_export

        if idx is None:
            return store_export(_full_stream(blocks[layer % n].output, residual))
        return [store_export(_full_stream(blocks[i].output, residual)) for i in idx]
    if idx is None:
        return _full_stream(blocks[layer % n].output, residual).cpu()
    return torch.stack([_full_stream(blocks[i].output, residual) for i in idx]).cpu()


def _harvest_finish(be, model, saves, idx, *, use_store=False, check=False):
    if use_store:
        be.flush_exports(model)
        handle = _ExportedHarvest(saves, idx)
        return handle.materialize() if check else handle
    if idx is None:
        return torch.cat([s["acts"] for s in saves], dim=0)
    return torch.cat([s["acts"] for s in saves], dim=1)


@cell("activation_harvest", family="*", backend="nnsight_opt")
def activation_harvest(be, model, m, units, *, layer=None, export=True, residual=None,
                       layers=None, check=False):
    import nnsight

    use_store = getattr(be, "has_export_store", False)
    blocks, n, idx, residual, key = _harvest_plan(m, model, layer, layers, export, residual,
                                                  use_store=use_store)
    if not export:                  # the baseline: the plain request, with no edit installed
        be.clear_edit()
        return be.run_edit(model, units, tokens=True)                       # [B, 1]
    if not _ensure(be, key):
        with model.edit(name=EDIT) as (tracer, edit):
            acts = nnsight.save(_harvest_body(blocks, layer, n, idx, residual, use_store=use_store))
        be.remember_edit(key, edit)
    return _harvest_finish(be, model, be.run_edit(model, units), idx,
                           use_store=use_store, check=check)


@cell("activation_harvest", family="*", backend="nnsight_opt_async")
def activation_harvest_async(be, model, m, units, *, layer=None, export=True, residual=None,
                             layers=None, check=False):
    import nnsight

    use_store = getattr(be, "has_export_store", False)
    blocks, n, idx, residual, key = _harvest_plan(m, model, layer, layers, export, residual,
                                                  use_store=use_store)
    if not export:
        be.clear_edit()
        return be.run_edit(model, units, tokens=True)
    with be.edit_lock:
        if not _ensure(be, key):
            async def _install():
                async with model.edit(name=EDIT) as (tracer, edit):
                    acts = nnsight.save(_harvest_body(blocks, layer, n, idx, residual,
                                                      use_store=use_store))
                return edit

            be.remember_edit(key, be._run_coro(_install()))
    return _harvest_finish(be, model, be.run_edit(model, units), idx,
                           use_store=use_store, check=check)

@cell("gen_capture", family="*", backend="nnsight_opt")
def gen_capture(be, model, m, units, *, new_tokens, layer=None, layers=None, export=True,
                bound="bounded", residual=None):
    """`layers` replaces `layer`: each step saves the newest row after each listed layer,
    `[new_tokens, B, len(layers), d]`."""
    import nnsight
    from isb.methodologies.gen_steering import _check_bound

    _check_bound(bound)
    view, residual = _resolve_view(m, residual)
    if not export:                  # the baseline: the plain generation, with no edit installed
        be.clear_edit()
        return be.run_edit(model, units, max_tokens=new_tokens, tokens=True).T.unsqueeze(-1)
    idx = (layer,) if layers is None else tuple(layers)
    key = ("gen_capture", view.family, idx, residual)
    if not _ensure(be, key):
        all_blocks = view.blocks(model)
        blocks = [all_blocks[i] for i in idx]
        with model.edit(name=EDIT) as (tracer, edit):
            rows = nnsight.save([])
            for _ in tracer.all():
                for block in blocks:                        # forward order
                    rows.append(_last_row(block.output, residual).cpu())
        be.remember_edit(key, edit)
    saves = be.run_edit(model, units, max_tokens=new_tokens)
    # each request saved one [1, d] row per step and layer, steps outermost
    out = torch.stack([torch.cat(s["rows"], dim=0) for s in saves], dim=1)   # [steps * K, B, d]
    if layers is None:
        return out
    return out.reshape(new_tokens, len(idx), *out.shape[1:]).transpose(1, 2)


@cell("gen_capture", family="*", backend="nnsight_opt_async")
def gen_capture_async(be, model, m, units, *, new_tokens, layer=None, layers=None, export=True,
                      bound="bounded", residual=None):
    import nnsight
    from isb.methodologies.gen_steering import _check_bound

    _check_bound(bound)
    view, residual = _resolve_view(m, residual)
    if not export:
        be.clear_edit()
        return be.run_edit(model, units, max_tokens=new_tokens, tokens=True).T.unsqueeze(-1)
    idx = (layer,) if layers is None else tuple(layers)
    key = ("gen_capture", view.family, idx, residual)
    with be.edit_lock:
        if not _ensure(be, key):
            all_blocks = view.blocks(model)
            blocks = [all_blocks[i] for i in idx]

            async def _install():
                async with model.edit(name=EDIT) as (tracer, edit):
                    rows = nnsight.save([])
                    for _ in tracer.all():
                        for block in blocks:                # forward order
                            rows.append(_last_row(block.output, residual).cpu())
                return edit

            be.remember_edit(key, be._run_coro(_install()))
    saves = be.run_edit(model, units, max_tokens=new_tokens)
    out = torch.stack([torch.cat(s["rows"], dim=0) for s in saves], dim=1)
    if layers is None:
        return out
    return out.reshape(new_tokens, len(idx), *out.shape[1:]).transpose(1, 2)


def _apply_steering(targets, unit, share, strengths, scale_by, residual):
    """Apply in-place steering across `targets` inside an installed edit."""
    direction = None
    for k, block in enumerate(targets):
        out = block.output
        hidden = out[0] if (residual == "fused" or isinstance(out, tuple)) else out
        if direction is None:
            direction = unit.to(device=hidden.device, dtype=hidden.dtype)
        if strengths is not None:
            hidden[:] += strengths[k] * direction             # in place, fixed
        else:
            stream = _full_stream(out, residual)
            if scale_by == "mean_norm":
                scale = stream.norm(dim=-1).mean()
            else:
                scale = stream.norm(dim=-1, keepdim=True)
            hidden[:] += (share * scale) * direction          # in place


def _steering_prepare(be, model, blocks, idx, target, alpha, scale_by, residual, units):
    unit = checkpoint_direction(checkpoint_of(model), resolve_token(model.tokenizer, target))
    targets = [blocks[i] for i in idx]
    share = alpha / len(idx)
    strengths = None
    if scale_by == CALIBRATED and alpha != 0:       # no edit is installed during the read
        measure = functools.partial(mean_norms, be, model, blocks, residual=residual, masked=False)
        strengths = calibrated_strengths(be, model, list(idx), alpha, units, measure)
    return unit, targets, share, strengths


def _steering_finish(be, model, units, check):
    if not check:
        return be.run_edit(model, units, tokens=True)                        # [B, 1]
    saves = be.run_edit(model, units)
    return torch.cat([s["logits"][-1:].float().cpu() for s in saves])        # [B, vocab]


@cell("steering", family="*", backend="nnsight_opt")
def steering(be, model, m, units, *, layer=8, target=" Rome", alpha=6.0, scale_by="mean_norm",
             layers=None, residual=None, check=False):
    """`layers` applies the edit at each listed layer in forward order, `alpha / len(layers)`
    each; `scale_by="calibrated_mean_norm"` adds fixed vectors whose norms one plain read measures
    before the edit is installed (`calibrated_strengths`). A timed call returns the token each
    steered request generated, `[B, 1]`; a check call's edit also saves the engine logits,
    `[B, vocab]`. At `alpha=0` a timed call is the plain request, with no edit installed."""
    view, residual = _resolve_view(m, residual)
    idx = (layer,) if layers is None else tuple(layers)
    if alpha == 0 and not check:
        be.clear_edit()
        return be.run_edit(model, units, tokens=True)
    key = ("steering", view.family, idx, target, alpha, scale_by, residual, check)
    if not _ensure(be, key):
        blocks = view.blocks(model)
        unit, targets, share, strengths = _steering_prepare(
            be, model, blocks, idx, target, alpha, scale_by, residual, units)
        with model.edit(name=EDIT) as (tracer, edit):
            if alpha != 0:
                _apply_steering(targets, unit, share, strengths, scale_by, residual)
            if check:
                logits = model.logits.save()
        be.remember_edit(key, edit)
    return _steering_finish(be, model, units, check)


@cell("steering", family="*", backend="nnsight_opt_async")
def steering_async(be, model, m, units, *, layer=8, target=" Rome", alpha=6.0,
                   scale_by="mean_norm", layers=None, residual=None, check=False):
    view, residual = _resolve_view(m, residual)
    idx = (layer,) if layers is None else tuple(layers)
    if alpha == 0 and not check:
        be.clear_edit()
        return be.run_edit(model, units, tokens=True)
    key = ("steering", view.family, idx, target, alpha, scale_by, residual, check)
    with be.edit_lock:
        if not _ensure(be, key):
            blocks = view.blocks(model)
            unit, targets, share, strengths = _steering_prepare(
                be, model, blocks, idx, target, alpha, scale_by, residual, units)

            async def _install():
                async with model.edit(name=EDIT) as (tracer, edit):
                    if alpha != 0:
                        _apply_steering(targets, unit, share, strengths, scale_by, residual)
                    if check:
                        logits = model.logits.save()
                return edit

            be.remember_edit(key, be._run_coro(_install()))
    return _steering_finish(be, model, units, check)


def _gen_steering_finish(be, model, units, new_tokens, check):
    if not check:                                                 # [new_tokens, B, 1]
        return be.run_edit(model, units, max_tokens=new_tokens, tokens=True).T.unsqueeze(-1)
    saves = be.run_edit(model, units, max_tokens=new_tokens)
    return torch.stack([_steps(s["rows"], new_tokens) for s in saves], dim=1)   # [new_tokens, B, vocab]


@cell("gen_steering", family="*", backend="nnsight_opt")
def gen_steering(be, model, m, units, *, layer=8, target=" Rome", alpha=6.0, new_tokens=8,
                 scale_by="mean_norm", layers=None, residual=None, check=False):
    """A timed call returns the tokens each steered request generated, `[new_tokens, B, 1]`; a
    check call's edit also saves each step's engine logits, `[new_tokens, B, vocab]`. At `alpha=0`
    a timed call is the plain generation, with no edit installed. `layers` replaces `layer`: each
    listed block is written in forward order, `alpha / len(layers)` each."""
    view, residual = _resolve_view(m, residual)
    if alpha == 0 and not check:
        be.clear_edit()
        return be.run_edit(model, units, max_tokens=new_tokens, tokens=True).T.unsqueeze(-1)
    idx = (layer,) if layers is None else tuple(layers)
    share = alpha / len(idx)
    key = ("gen_steering", view.family, idx, target, alpha, scale_by, residual, check)
    if not _ensure(be, key):
        import nnsight

        unit = checkpoint_direction(checkpoint_of(model), resolve_token(model.tokenizer, target))
        all_blocks = view.blocks(model)
        targets = [all_blocks[i] for i in idx]
        with model.edit(name=EDIT) as (tracer, edit):
            if check:
                rows = nnsight.save([])
            for _ in tracer.all():                                # prefill and every decode step
                if alpha != 0:
                    _apply_steering(targets, unit, share, None, scale_by, residual)
                if check:
                    rows.append(model.logits[-1:].clone())
        be.remember_edit(key, edit)
    return _gen_steering_finish(be, model, units, new_tokens, check)


@cell("gen_steering", family="*", backend="nnsight_opt_async")
def gen_steering_async(be, model, m, units, *, layer=8, target=" Rome", alpha=6.0, new_tokens=8,
                       scale_by="mean_norm", layers=None, residual=None, check=False):
    view, residual = _resolve_view(m, residual)
    if alpha == 0 and not check:
        be.clear_edit()
        return be.run_edit(model, units, max_tokens=new_tokens, tokens=True).T.unsqueeze(-1)
    idx = (layer,) if layers is None else tuple(layers)
    share = alpha / len(idx)
    key = ("gen_steering", view.family, idx, target, alpha, scale_by, residual, check)
    with be.edit_lock:
        if not _ensure(be, key):
            import nnsight

            unit = checkpoint_direction(checkpoint_of(model), resolve_token(model.tokenizer, target))
            all_blocks = view.blocks(model)
            targets = [all_blocks[i] for i in idx]

            async def _install():
                async with model.edit(name=EDIT) as (tracer, edit):
                    if check:
                        rows = nnsight.save([])
                    for _ in tracer.all():                        # prefill and every decode step
                        if alpha != 0:
                            _apply_steering(targets, unit, share, None, scale_by, residual)
                        if check:
                            rows.append(model.logits[-1:].clone())
                return edit

            be.remember_edit(key, be._run_coro(_install()))
    return _gen_steering_finish(be, model, units, new_tokens, check)


def _apply_patch(out, clean_act, residual, positions):
    if residual == "fused":
        value = clean_act.to(out[0].device, out[0].dtype)
        if positions == "last":
            out[0][-1:] = value[-1:] - out[1][-1:]
        else:
            out[0][:] = value - out[1]              # stream := clean, in place
    else:
        hidden = out[0] if isinstance(out, tuple) else out
        value = clean_act.to(hidden.device, hidden.dtype)
        if positions == "last":
            hidden[-1:] = value[-1:]
        else:
            hidden[:] = value


@cell("activation_patching", family="*", backend="nnsight_opt")
def activation_patching(be, model, m, units, *, layer=6, patch=True, positions="all",
                        residual=None, check=False):
    """A timed call returns each corrupted request's generated token (`model.samples`), `[B, 1]`;
    a check call its engine logits, `[B, vocab]`."""
    be.clear_edit()                    # traces only; no installed block may ride these requests
    view, residual = _resolve_view(m, residual)
    clean_prompts = [unit[0] for unit in units]
    corrupt_prompts = [unit[1] for unit in units]
    block = view.blocks(model)[layer]
    n = len(units)
    sampling = {"temperature": 0.0, "top_p": 1, "max_tokens": 1, "edits": []}
    clean = [None] * n
    if patch:
        with model.trace(**sampling) as tracer:
            clean = clean.save()
            for i, prompt in enumerate(clean_prompts):
                with tracer.invoke(prompt):
                    clean[i] = _full_stream(block.output, residual).clone()     # clean stream, bf16
    with model.trace(**sampling) as tracer:
        rows = [None] * n
        rows = rows.save()
        for i, prompt in enumerate(corrupt_prompts):
            with tracer.invoke(prompt):
                if patch:
                    _apply_patch(block.output, clean[i], residual, positions)
                rows[i] = model.logits[-1:] if check else model.samples    # the engine site
    out = torch.cat([r.cpu() for r in rows])                      # [B, vocab] or [B, 1]
    return out.float() if check else out


@cell("activation_patching", family="*", backend="nnsight_opt_async")
def activation_patching_async(be, model, m, units, *, layer=6, patch=True, positions="all",
                              residual=None, check=False):
    """Async activation patching: two per-pair traces gathered concurrently on `AsyncLLM`."""
    be.clear_edit()
    view, residual = _resolve_view(m, residual)
    block = view.blocks(model)[layer]
    sampling = {"temperature": 0.0, "top_p": 1, "max_tokens": 1, "edits": []}

    async def one(clean_prompt, corrupt_prompt):
        clean_act = None
        if patch:
            with model.trace(clean_prompt, **sampling) as t1:
                ca = _full_stream(block.output, residual).clone().save()  # noqa: F841
            clean_act = be._saves(await t1.backend, "activation_patching")["ca"]
        with model.trace(corrupt_prompt, **sampling) as t2:
            if patch:
                _apply_patch(block.output, clean_act, residual, positions)
            row = (model.logits[-1:] if check else model.samples).save()  # noqa: F841
        return be._saves(await t2.backend, "activation_patching")["row"].cpu()

    rows = be._gather([one(unit[0], unit[1]) for unit in units])
    out = torch.cat(rows)
    return out.float() if check else out


def _ablation_plan(m, model, layer, target, check):
    view = m.for_backend("vllm_sync")
    key = ("ablation", view.family, layer, target, check)
    sub = None
    if target != "none":
        block = view.blocks(model)[layer]
        sub = block.mixer if view.mixer and target == "mixer" else view.submodule(block, target)
    return key, sub


def _apply_ablation(sub):
    if sub is not None:
        out = sub.output
        if isinstance(out, tuple):
            out[0][:] = 0
        else:
            out[:] = 0                                    # in place


def _ablation_finish(be, model, units, check):
    if not check:
        return be.run_edit(model, units, tokens=True)                        # [B, 1]
    saves = be.run_edit(model, units)
    return torch.cat([s["logits"][-1:].float().cpu() for s in saves])        # [B, vocab]


@cell("ablation", family="*", backend="nnsight_opt")
def ablation(be, model, m, units, *, layer=6, target="mlp", check=False):
    """A timed call returns the token each ablated request generated, `[B, 1]`; a check call's
    edit also saves the engine logits, `[B, vocab]`. At `target="none"` a timed call is the plain
    request, with no edit installed."""
    if target == "none" and not check:
        be.clear_edit()
        return be.run_edit(model, units, tokens=True)
    key, sub = _ablation_plan(m, model, layer, target, check)
    if not _ensure(be, key):
        with model.edit(name=EDIT) as (tracer, edit):
            _apply_ablation(sub)
            if check:
                logits = model.logits.save()
        be.remember_edit(key, edit)
    return _ablation_finish(be, model, units, check)


@cell("ablation", family="*", backend="nnsight_opt_async")
def ablation_async(be, model, m, units, *, layer=6, target="mlp", check=False):
    if target == "none" and not check:
        be.clear_edit()
        return be.run_edit(model, units, tokens=True)
    key, sub = _ablation_plan(m, model, layer, target, check)
    with be.edit_lock:
        if not _ensure(be, key):
            async def _install():
                async with model.edit(name=EDIT) as (tracer, edit):
                    _apply_ablation(sub)
                    if check:
                        logits = model.logits.save()
                return edit

            be.remember_edit(key, be._run_coro(_install()))
    return _ablation_finish(be, model, units, check)


def _jlens_plan(m, model, units, layers, position, residual, transport):
    from isb.data import locate

    view, residual = _resolve_view(m, residual)
    positions = {locate(model.tokenizer, unit, position) for unit in units}
    if len(positions) != 1:
        raise ValueError(f"an installed edit reads one position for every request; position "
                         f"{position!r} resolves to {sorted(positions)} over these units")
    pos = positions.pop()
    blocks = view.blocks(model)
    n = len(blocks)
    idx = list(range(n)) if layers == "all" else [i % n for i in layers]
    spec = transport if transport is None or isinstance(transport, (int, str)) else id(transport)
    key = ("jacobian_lens", view.family, tuple(idx), pos, residual, spec)
    return view, blocks, idx, pos, residual, key


def _jlens_prepare(view, model, idx, transport):
    from collections.abc import Mapping

    from isb.methodologies.jacobian_lens import load_fitted, orthogonal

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
    return norm, head, processor, held


def _jlens_body(blocks, idx, pos, residual, held, norm, head, processor):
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
    return processor(head, norm(h)).cpu()                          # [n_layers, vocab]


def _jlens_finish(saves, check):
    lens = torch.stack([s["lens"] for s in saves], dim=1)                 # [n_layers, B, vocab]
    return lens.float() if check else lens


@cell("jacobian_lens", family="*", backend="nnsight_opt")
def jacobian_lens(be, model, m, units, *, layers="all", position="last", residual=None,
                  transport=None, check=False):
    """The J-lens readout `logits_processor(head, norm(J_l @ h_l))` as an installed edit."""
    view, blocks, idx, pos, residual, key = _jlens_plan(
        m, model, units, layers, position, residual, transport)
    if not _ensure(be, key):
        norm, head, processor, held = _jlens_prepare(view, model, idx, transport)
        with model.edit(name=EDIT) as (tracer, edit):
            lens = _jlens_body(blocks, idx, pos, residual, held, norm, head, processor).save()
        be.remember_edit(key, edit)
    return _jlens_finish(be.run_edit(model, units), check)


@cell("jacobian_lens", family="*", backend="nnsight_opt_async")
def jacobian_lens_async(be, model, m, units, *, layers="all", position="last", residual=None,
                        transport=None, check=False):
    view, blocks, idx, pos, residual, key = _jlens_plan(
        m, model, units, layers, position, residual, transport)
    with be.edit_lock:
        if not _ensure(be, key):
            norm, head, processor, held = _jlens_prepare(view, model, idx, transport)

            async def _install():
                async with model.edit(name=EDIT) as (tracer, edit):
                    lens = _jlens_body(blocks, idx, pos, residual, held, norm, head, processor).save()
                return edit

            be.remember_edit(key, be._run_coro(_install()))
    return _jlens_finish(be.run_edit(model, units), check)
