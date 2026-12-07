"""Activation harvesting: the residual stream at every prompt token, copied to host memory,
`[tokens, d]` in prompt order. HF's batch is left-padded to its longest prompt, so prompt i's tokens
are the last n_i positions of row i and the pad positions are dropped; vLLM serves each request's
own `[tokens, d]` with no padding. `export=False` is the baseline: the same forward, returning each
prompt's greedy next token. `layers`, when given, replaces `layer`: the result is `[len(layers),
tokens, d]`, each layer's rows in the single-layer order, in the engine's activation dtype. A timed
call returns every read in the engine's dtype; a check call returns a single layer's in fp32.

On SOMNA's worker-side export store (`transport="export"`, or an engine loaded with
`export_store=True`), each block writes its rows from the worker into the engine's `export_dir`
through `block.export(select)` and the trace returns file handles (`nnsight.modeling.vllm.store`),
on the sync and the async engine alike. A timed call returns each unit's handle count, the value
the user holds, unless the engine is built with `materialize_exports`; a check call reads the
tensors back from the files.
"""
from __future__ import annotations

import torch

from ..oracle.checks import read_matches, timed_check_of
from ..profiles import _resid
from .observations import record_resolved
from .readout import next_token
from .registry import Unsupported, cell

timed_check_of("activation_harvest")(read_matches)


def _layers(layer, layers, export):
    """The layers a call reads (None for the export=False baseline, which reads none)."""
    if not export:
        return None
    if layers is None and layer is None:
        raise ValueError("activation_harvest needs `layer` or `layers`")
    return None if layers is None else list(layers)


@cell("activation_harvest", family="*", backend="hf")
def activation_harvest_hf(be, model, m, units, *, layer=None, export=True, residual="plain",
                          layers=None, check=False):
    counts = [len(model.tokenizer(p)["input_ids"]) for p in units]
    if len(units) > 1 and model.tokenizer.padding_side != "left":
        raise ValueError(f"the tokenizer pads on the {model.tokenizer.padding_side}; valid tokens are "
                         f"located as each row's last positions, which needs left padding")
    read = _layers(layer, layers, export)

    def valid(h, rows):
        """A padded `[B, seq, d]` stream -> its valid tokens `[tokens, d]`, prompt by prompt."""
        if h.shape[1] != max(counts):
            raise ValueError(f"batch is padded to {h.shape[1]} positions but the longest prompt "
                             f"tokenizes to {max(counts)}; valid tokens cannot be located")
        return torch.cat([row[row.shape[0] - counts[r]:] for row, r in zip(h, rows)])

    def build(rows):
        if not export:
            return be.last(m.head(model).output).argmax(-1, keepdim=True).cpu()     # [B, 1]
        if read is None:
            return valid(_resid(m.blocks(model)[layer].output, residual), rows).cpu()   # [tokens, d]
        blocks = m.blocks(model)
        return torch.stack([valid(_resid(blocks[i].output, residual), rows)
                            for i in read])                                # [n_layers, tokens, d]

    with torch.no_grad():
        return be.run(model, units, build, keep_dtype=not check or read is not None)


def _fused(out):
    """A fused-residual layer's stream, `hidden + residual`; runs where the layer does."""
    return out[0] + out[1]


def _hidden(out):
    """A layer's hidden state, the first element of a tuple output; runs where the layer does."""
    return out[0] if isinstance(out, tuple) else out


_SAMPLING = {"temperature": 0.0, "top_p": 1, "max_tokens": 1}


def _from_store(be, handles, layers, read, check):
    """Per-unit export handles -> the harvest. A timed call on an engine that does not
    `materialize_exports` returns what the user holds, each unit's handle count, `[B, 1]` int64; a
    check call (or a materializing engine) reads every tensor back from `be._export_dir`."""
    if not check and not be.materialize_exports:
        return torch.tensor([[len(h)] for h in handles], dtype=torch.int64)
    from nnsight.modeling.vllm.store import read as store_read

    per_layer = [torch.cat([store_read(h[li], directory=be._export_dir) for h in handles], dim=0)
                 for li in range(len(layers))]
    out = per_layer[0] if read is None else torch.stack(per_layer, dim=0)
    return out.float() if (check and read is None) else out


def _store_harvest_sync(be, model, blocks, units, *, layer, read, residual, check):
    """Harvest through `block.export(select)` on the worker export store: one trace, one invoke
    per unit, each merging its handles back into its own pre-sized slot (as `be.run` does), then
    `model.export_flush()`."""
    prompts = be.many(units, "run")
    layers = [layer] if read is None else read
    select = _fused if residual == "fused" else _hidden
    with model.trace(**_SAMPLING) as tracer:
        handles = [None] * len(prompts)
        handles = handles.save()                  # pre-sized slots: each invoke merges back its own
        for i, p in enumerate(prompts):
            with tracer.invoke(p):
                handles[i] = [blocks[j].export(select) for j in layers]
    model.export_flush()
    return _from_store(be, handles, layers, read, check)


def _store_harvest_async(be, model, blocks, units, *, layer, read, residual, check):
    """The export-store harvest on the async engine: one request per unit, gathered on the
    backend's loop, then `await model.aexport_flush()`."""
    import asyncio

    import nnsight

    prompts = be.many(units, "run")
    layers = [layer] if read is None else read
    select = _fused if residual == "fused" else _hidden

    async def one(prompt):
        with model.trace(prompt, **_SAMPLING) as tracer:
            handles = nnsight.save([blocks[j].export(select) for j in layers])  # noqa: F841
        return be._saves(await be._finished(tracer), "trace")["handles"]

    async def harvest():
        handles = await asyncio.gather(*(one(p) for p in prompts))
        await model.aexport_flush()
        return handles

    return _from_store(be, be._run_coro(harvest()), layers, read, check)


@cell("activation_harvest", family="*", backend="vllm_async",
      realizations=[{"transport": "export"}])
def activation_harvest_vllm(be, model, m, units, *, layer=None, export=True, residual=None,
                            layers=None, transport="auto", check=False):
    residual = residual if residual is not None else m.default_residual(be.name)
    record_resolved(residual=residual)
    read = _layers(layer, layers, export)
    blocks = m.blocks(model) if model is not None else None
    has_export = (blocks is not None and len(blocks) > 0
                  and callable(getattr(blocks[0], "export", None))
                  and callable(getattr(model, "export_flush", None))
                  and callable(getattr(model, "aexport_flush", None)))
    use_store = export and (
        transport == "export"
        or (transport == "auto" and getattr(be, "export_store", False) and has_export)
    )
    if transport == "export" and export and not has_export:
        raise Unsupported("`transport='export'` requires SOMNA's worker export store "
                          "(`VLLM(..., export_dir=...)` + `module.export()`)")
    if use_store:
        harvest = _store_harvest_sync if be.name == "vllm_sync" else _store_harvest_async
        return harvest(be, model, blocks, units, layer=layer, read=read, residual=residual,
                       check=check)

    def build(rows):
        if not export:
            return next_token(model, None, "engine")                               # [1, 1]
        if read is None:
            return _resid(m.blocks(model)[layer].output, residual).cpu()           # [tokens, d]
        blks = m.blocks(model)
        return torch.stack([_resid(blks[i].output, residual)
                            for i in read]).cpu()                          # [n_layers, tokens, d]

    return be.run(model, units, build, keep_dtype=not check or read is not None)
