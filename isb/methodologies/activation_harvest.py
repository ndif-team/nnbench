"""Activation harvesting: the residual stream at every prompt token, copied to host memory,
`[tokens, d]` in prompt order. HF's batch is padded to its longest prompt and its attention mask
selects each prompt's tokens, dropping the pad positions; vLLM serves each request's
own `[tokens, d]` with no padding. `export=False` is the baseline: the same forward, returning each
prompt's greedy next token. `layers`, when given, replaces `layer`: the result is `[len(layers),
tokens, d]`, each layer's rows in the single-layer order, in the engine's activation dtype. A timed
call returns every read in the engine's dtype; a check call returns a single layer's in fp32."""
from __future__ import annotations

import torch

from ..oracle.checks import check_of, tensor_check, tensors_match, timed_check_of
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

    def build(rows):
        if not export:
            return next_token(model, None, "engine")                               # [1, 1]
        if read is None:
            return _resid(m.blocks(model)[layer].output, residual).cpu()           # [tokens, d]
        blocks = m.blocks(model)
        return torch.stack([_resid(blocks[i].output, residual)
                            for i in read]).cpu()                          # [n_layers, tokens, d]

    return be.run(model, units, build, keep_dtype=not check or read is not None)
