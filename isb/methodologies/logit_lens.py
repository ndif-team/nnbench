"""Logit lens: the final norm and unembedding applied to each block's last-token residual stream.
Family-generic; the profile `m` says where the blocks, norm and head live. `unembed` selects the
projection: the model's head module (HF), vLLM's `logits_processor` (whole under tensor
parallelism) or a matmul with the head weight (this rank's slice under TP). `residual` selects the
stream read on vLLM's fused-residual families (`fused` = hidden + residual). A timed call returns
each layer's top-1 token id, `[n_layers, B, 1]`, taken where the logits are computed (nnsight's
docs/patterns/logit-lens.md saves the argmax inside the trace); a check call returns the lens
logits `[n_layers, B, vocab]` in fp32."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from ..oracle.checks import timed_check_of, top_tokens_match
from ..profiles import _resid
from .observations import record_resolved
from .registry import cell

timed_check_of("logit_lens")(top_tokens_match)


def _lens_proxy(blocks, norm, head, *, layers, unembed, last_fn, residual="plain", processor=None,
                top=False):
    """The stacked logit-lens proxy `[n_layers, B, vocab]`, or with `top` each layer's top-1 token
    id `[n_layers, B, 1]`. Runs inside a trace."""
    idx = range(len(blocks)) if layers == "all" else layers
    rows = []
    with torch.no_grad():
        for i in idx:
            normed = norm(last_fn(_resid(blocks[i].output, residual)))
            if unembed == "module":
                logits = head(normed)
            elif unembed == "logits_processor":
                logits = processor(head, normed)
            elif unembed == "weight":
                logits = F.linear(normed, head.weight)
            else:
                raise ValueError(f"unknown unembed {unembed!r}")
            # per layer, so one layer's [B, vocab] logits live on the device at a time: the top-1
            # id, or the logits copied to host memory
            rows.append(logits.argmax(-1, keepdim=True) if top else logits.cpu())
    return torch.stack(rows, dim=0)


@cell("logit_lens", family="*", backend="hf", realizations=[{"unembed": "weight"}])
def logit_lens_hf(be, model, m, units, *, layers="all", unembed="module", residual="plain",
                  check=False):
    def build(rows):
        return _lens_proxy(m.blocks(model), m.norm(model), m.head(model), layers=layers,
                           unembed=unembed, last_fn=be.last, residual=residual, top=not check)

    return be.run(model, units, build, keep_dtype=not check)


# alternatives: the weight-matmul unembed (a rank slice under TP) and the plain-residual read, the
# naive port that drops the accumulated residual on fused-residual families
@cell("logit_lens", family="*", backend="vllm_async",
      realizations=[{"unembed": "weight"}, {"residual": "plain"}])
def logit_lens_vllm(be, model, m, units, *, layers="all", unembed="logits_processor", residual=None,
                    check=False):
    residual = residual if residual is not None else m.default_residual(be.name)
    record_resolved(residual=residual)

    def build(rows):
        return _lens_proxy(m.blocks(model), m.norm(model), m.head(model), layers=layers,
                           unembed=unembed, last_fn=be.last, residual=residual,
                           processor=m.logits_processor(model), top=not check)

    return be.run(model, units, build, keep_dtype=not check)
