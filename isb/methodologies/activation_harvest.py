"""Activation harvesting: the residual stream at every prompt token, copied to host memory,
`[tokens, d]` in prompt order. HF's batch is padded to its longest prompt and its attention mask
selects each prompt's tokens, dropping the pad positions; vLLM serves each request's
own `[tokens, d]` with no padding. `export=False` is the baseline: the same forward, returning each
prompt's greedy next token. `layers`, when given, replaces `layer`: the result is `[len(layers),
tokens, d]`, each layer's rows in the single-layer order, in the engine's activation dtype. A timed
call returns every read in the engine's dtype; a check call returns a single layer's in fp32. On a
vLLM engine with nnsight's export store (`export_dir`) a timed call exports each read with
`Envoy.export` and flushes the store before it returns, the documented bulk path (nnsight
modeling/vllm/store.py): one coalesced write per layer and step on one stage, and under pipeline
parallelism a write on the stage that holds the layer, which no other stage waits for. The result
is `Exported`, read back from the files after the timer."""
from __future__ import annotations

import torch

from ..oracle.checks import check_of, tensor_check, tensors_match, timed_check_of
from ..perf.core import Exported
from ..profiles import _resid
from .observations import record_resolved
from .readout import next_token
from .steering import _attention_mask
from .registry import cell

check_of("activation_harvest")(tensor_check)
timed_check_of("activation_harvest")(tensors_match)


def _layers(layer, layers, export):
    """The layers a call reads (None for the export=False baseline, which reads none)."""
    if not export:
        return None
    if layers is None and layer is None:
        raise ValueError("activation_harvest needs `layer` or `layers`")
    return None if layers is None else list(layers)


def _record_bytes(record):
    count = 1
    for extent in record["shape"]:
        count *= extent
    return count * getattr(torch, record["dtype"].removeprefix("torch.")).itemsize


def exported_rows(handles, directory, layered):
    """The `Exported` result of a harvest whose units exported through nnsight's store: `handles`
    holds each unit's handle (a record, or under pipeline parallelism a `{"key": ...}` naming one),
    or with `layered` its list of one handle per layer, in prompt order. Reads back
    `[tokens, d]`, or `[n_layers, tokens, d]`, as the reply path returns it."""
    import json
    import math
    import os

    from nnsight.modeling.vllm import store

    def records():
        """Each handle's record, the store's index files read once."""
        flat = [h for per in handles for h in per] if layered else list(handles)
        index = {}
        if any("file" not in h for h in flat):
            for name in os.listdir(directory):
                if name.endswith(".idx"):
                    for record in store.records(os.path.join(directory, name[:-4])):
                        index[json.dumps(record.get("key"))] = record
        return [h if "file" in h else rows_of(index[json.dumps(h["key"])], h.get("rows")) for h in flat]

    def rows_of(record, rows):
        """A batched edit's handle under pipeline parallelism names its request's rows of one write."""
        if rows is None:
            return record
        start, length = rows
        shape = record["shape"]
        row = math.prod(shape[1:]) * torch.empty(0, dtype=getattr(torch, record["dtype"].removeprefix("torch."))).element_size()
        return {**record, "offset": record["offset"] + start * row, "shape": [length, *shape[1:]]}

    def read():
        rows = [store.read(r) for r in records()]
        if not layered:
            return torch.cat(rows, dim=0)
        n = len(handles[0])
        return torch.cat([torch.stack(rows[i:i + n]) for i in range(0, len(rows), n)], dim=1)

    return Exported(read, lambda: sum(_record_bytes(r) for r in records()))


@cell("activation_harvest", family="*", backend="hf")
def activation_harvest_hf(be, model, m, units, *, layer=None, export=True, residual="plain",
                          layers=None, check=False):
    read = _layers(layer, layers, export)

    def build(rows):
        if not export:
            return be.last(m.head(model).output).argmax(-1, keepdim=True).cpu()     # [B, 1]
        # the batch's own attention mask, read before any block runs past the inputs
        mask = _attention_mask(model)

        def valid(h):
            """A padded `[B, seq, d]` stream -> its valid tokens `[tokens, d]` on the host, prompt
            by prompt in position order (row-major boolean selection)."""
            if mask is None:                                  # an unpadded batch
                return h.reshape(-1, h.shape[-1]).cpu()
            return h[mask.to(device=h.device, dtype=torch.bool)].cpu()

        if read is None:
            return valid(_resid(m.blocks(model)[layer].output, residual))       # [tokens, d]
        blocks = m.blocks(model)
        # each layer leaves the GPU as soon as it is read, so the device holds one layer's copy
        return torch.stack([valid(_resid(blocks[i].output, residual))
                            for i in read])                                # [n_layers, tokens, d]

    with torch.no_grad():
        return be.run(model, units, build, keep_dtype=not check or read is not None)


@cell("activation_harvest", family="*", backend="vllm_async")
def activation_harvest_vllm(be, model, m, units, *, layer=None, export=True, residual=None,
                            layers=None, check=False):
    residual = residual if residual is not None else m.default_residual(be.name)
    record_resolved(residual=residual)
    read = _layers(layer, layers, export)

    if export and be.export_dir is not None and not check:
        def exporting(rows):
            blocks = m.blocks(model)
            if read is None:
                return blocks[layer].export(lambda out: _resid(out, residual))
            handles = []
            for i in read:
                handles.append(blocks[i].export(lambda out: _resid(out, residual)))
            return handles

        return exported_rows(be.run_export(model, units, exporting), be.export_dir,
                             layered=read is not None)

    def build(rows):
        if not export:
            return next_token(model, None, "engine")                               # [1, 1]
        if read is None:
            return _resid(m.blocks(model)[layer].output, residual).cpu()           # [tokens, d]
        blocks = m.blocks(model)
        # each layer leaves the GPU as it is read: stacking them there first would hold every
        # listed layer's rows on the device at once
        return torch.stack([_resid(blocks[i].output, residual).cpu()
                            for i in read])                                # [n_layers, tokens, d]

    return be.run(model, units, build, keep_dtype=not check or read is not None)
