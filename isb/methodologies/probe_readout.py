"""Probe readout: an operator applied to the residual stream after one block, where it is read.

`operator` selects it:
- "linear" and "sae" act on each request's last token alone (row-independent, `rows="token"`):
  `W h`, and `relu(W h)` with `W` of `[width, d]`, returning `[B, width]`.
- "ema" and "attention_pool" act on each request's whole token span (`rows="span"`):
  - "ema": the linear probe's score at every token, `s_t = W h_t`, folded by
    `e_t = decay * e_(t-1) + (1 - decay) * s_t` from `e = 0`, returning `[B, width]`.
  - "attention_pool": multi-head softmax attention pooling + max pooling over each request's own
    token span followed by a linear readout (Kramar et al. 2026; McKenzie et al. 2025), returning
    `[B, width]`.
- "none" (the baseline) returns the last token's stream itself, `[B, d]`.

On SOMNA's vLLM runtime (`VLLM.attach` / `VLLM.aattach`), each probe or SAE module is attached to
the engine's model tree once per loaded engine (`rows="token"` for row-independent probes,
`rows="span"` for span-bounded probes) so concurrent coroutines parked at `blocks[layer]` coalesce
their invocations into one batched GPU kernel at the site barrier (`nnsight.intervention.coalesce`).
On runtimes without `.attach` (HF `LanguageModel`, legacy nnsight 0.8.1, or unit-test fakes), the
same seeded modules/operators execute inline with identical weights and numerics.
"""
from __future__ import annotations

import functools
import weakref

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence

from ..profiles import _resid
from .observations import record_resolved
from .readout import checkpoint_direction, checkpoint_of, engine_copies, moved, per_model
from .registry import cell
from .steering import _attention_mask

OPERATORS = ("none", "linear", "sae", "ema", "attention_pool")

# backend -> (loaded model weakref, {attach_key: attr_name})
_ATTACHED = weakref.WeakKeyDictionary()


@functools.lru_cache(maxsize=None)
def seeded_rows(d, width, seed=0):
    """`[width, d]` unit rows in fp32 on the CPU from a generator seeded with `seed`: one object per
    `(d, width, seed)`, so every call and engine holds the same weights."""
    generator = torch.Generator().manual_seed(seed)
    return F.normalize(torch.randn(width, d, generator=generator), dim=-1)


def _seeded_module(module: nn.Module, seed: int = 0) -> nn.Module:
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for param in module.parameters():
            param.copy_(torch.randn(param.shape, generator=generator) * 0.05)
    return module


class TokenLinearProbe(nn.Module):
    """Row-independent linear or ReLU (SAE encoder) projection (`rows="token"`)."""

    def __init__(self, d: int, width: int, *, relu: bool = False, seed: int = 0):
        super().__init__()
        self.relu = relu
        self.register_buffer("weights", seeded_rows(d, width, seed=seed).clone())

    def forward(self, rows: torch.Tensor) -> torch.Tensor:
        w = self.weights.to(device=rows.device, dtype=rows.dtype)
        out = rows @ w.T
        return torch.relu(out) if self.relu else out


class SpanEMAProbe(nn.Module):
    """Span-bounded exponential moving average probe (`rows="span"`): folds each request's token
    span `[s_i, s_i + n_i)` independently without cross-request bleed."""

    def __init__(self, d: int, width: int, *, decay: float = 0.9, seed: int = 0):
        super().__init__()
        self.decay = float(decay)
        self.register_buffer("weights", seeded_rows(d, width, seed=seed).clone())

    def forward(self, rows: torch.Tensor, sizes: list[int] | None = None) -> torch.Tensor:
        if sizes is None:
            sizes = [rows.shape[0]]
        w = self.weights.to(device=rows.device, dtype=rows.dtype)
        scores = rows @ w.T                                             # [sum(sizes), width]
        counts = torch.tensor(sizes, device=rows.device)
        span = torch.repeat_interleave(torch.arange(len(sizes), device=rows.device), counts)
        age = counts.cumsum(0)[span] - 1 - torch.arange(int(counts.sum()), device=rows.device)
        weight = ((1.0 - self.decay) * (self.decay ** age.float())).to(scores.dtype)
        out = torch.zeros(len(sizes), scores.shape[-1], device=scores.device, dtype=scores.dtype)
        out.index_add_(0, span, scores * weight.unsqueeze(-1))
        return out


class SpanAttentionPoolProbe(nn.Module):
    """Multi-head attention pooling + max pooling over each request's token span (`rows="span"`,
    Kramar et al. 2026; McKenzie et al. 2025), matching `tests/probes.py::AttentionPoolProbe`."""

    def __init__(self, d: int, classes: int = 2, *, heads: int = 8, values: int = 64, seed: int = 0):
        super().__init__()
        self.heads = heads
        self.query = nn.Linear(d, heads, bias=False)
        self.value = nn.Linear(d, values, bias=False)
        self.readout = nn.Linear(heads * values + values, classes)
        _seeded_module(self, seed=seed)

    def forward(self, rows: torch.Tensor, sizes: list[int] | None = None) -> torch.Tensor:
        orig_dtype = rows.dtype
        if sizes is None:
            sizes = [rows.shape[0]]
        x = rows.float()
        q_w = self.query.weight.to(device=x.device, dtype=torch.float32)
        v_w = self.value.weight.to(device=x.device, dtype=torch.float32)
        r_w = self.readout.weight.to(device=x.device, dtype=torch.float32)
        r_b = self.readout.bias.to(device=x.device, dtype=torch.float32)
        scores = pad_sequence((x @ q_w.T).split(sizes), batch_first=True)       # [K, L, heads]
        vals = pad_sequence((x @ v_w.T).split(sizes), batch_first=True)         # [K, L, values]
        lengths = torch.tensor(sizes, device=x.device)
        absent = torch.arange(scores.shape[1], device=x.device) >= lengths[:, None]
        attn = torch.softmax((scores / (self.heads ** 0.5)).masked_fill(
            absent[..., None], float("-inf")), dim=1)
        pooled = attn.transpose(1, 2) @ vals                                    # [K, heads, values]
        peak = vals.masked_fill(absent[..., None], float("-inf")).amax(dim=1)   # [K, values]
        logits = F.linear(torch.cat([pooled.flatten(1), peak], dim=-1), r_w, r_b)
        return logits.to(orig_dtype)


@functools.lru_cache(maxsize=None)
def probe_module(d: int, operator: str, width: int = 2, decay: float = 0.9,
                 heads: int = 8, values: int = 64, seed: int = 0) -> tuple[nn.Module, str]:
    """Return `(module, rows_mode)` for `operator` on hidden size `d`."""
    if operator == "linear":
        return TokenLinearProbe(d, width, relu=False, seed=seed), "token"
    if operator == "sae":
        return TokenLinearProbe(d, width, relu=True, seed=seed), "token"
    if operator == "ema":
        return SpanEMAProbe(d, width, decay=decay, seed=seed), "span"
    if operator == "attention_pool":
        return SpanAttentionPoolProbe(d, classes=width, heads=heads, values=values, seed=seed), "span"
    raise ValueError(f"unknown probe operator {operator!r} (expected one of {OPERATORS})")


def ensure_attached(be, model, key: tuple, make_module) -> str | None:
    """Attach `make_module() -> (module, rows_mode)` once to `model` when the engine supports
    `attach` / `aattach`; return its attribute name on `model`, or `None` when unsupported. A
    `rows="span"` module needs the engine's coalescer, so an engine built with coalescing off
    (`coalesce: false`) gets `None` and the cell runs the operator inline."""
    has_sync = callable(getattr(model, "attach", None))
    has_async = callable(getattr(model, "aattach", None))
    if not (has_sync or has_async):
        return None
    known = per_model(_ATTACHED, be, model)
    if key in known:
        return known[key]
    mod, rows_mode = make_module()
    if rows_mode == "span" and getattr(be, "coalesce", None) is False:
        return None
    attr = f"isb_probe_{len(known)}"          # VLLM._attachable refuses a leading underscore
    if getattr(model, "_async_engine", False) and has_async and hasattr(be, "_run_coro"):
        be._run_coro(model.aattach(attr, mod, rows=rows_mode))
    else:
        model.attach(attr, mod, rows=rows_mode)
    known[key] = attr
    return attr


def apply_operator(stream, weights, *, operator, decay, last, mask=None,
                   heads=8, values=64):
    """`operator` over a served stream, `[B, seq, d]` or one request's `[tokens, d]`; `last` takes
    its newest row and `mask` (`[B, S]`, or None) marks a padded batch's real tokens. Runs inside a
    trace."""
    if operator == "none":
        return last(stream)
    if operator == "linear":
        return last(stream) @ weights.T
    if operator == "sae":
        return torch.relu(last(stream) @ weights.T)
    if operator == "attention_pool":
        d = stream.shape[-1]
        width = weights.shape[0] if weights is not None else 2
        mod, _ = probe_module(d, "attention_pool", width=width, heads=heads, values=values)
        if stream.dim() == 2:
            return mod(stream, sizes=[stream.shape[0]])
        if mask is None:
            spans = [row for row in stream]
        else:
            trimmed = mask[..., mask.shape[-1] - stream.shape[1]:].bool()
            spans = [row[m] for row, m in zip(stream, trimmed)]
        return mod(torch.cat(spans, dim=0), sizes=[s.shape[0] for s in spans])
    if operator != "ema":
        raise ValueError(f"unknown probe operator {operator!r} (expected one of {OPERATORS})")
    scores = stream @ weights.T                                   # [.., seq, width]
    n = scores.shape[-2]
    age = torch.arange(n - 1, -1, -1, device=scores.device)       # 0 at the newest token
    weight = ((1 - decay) * decay ** age).to(scores.dtype)        # [seq]
    if mask is not None:
        weight = weight * mask[..., mask.shape[-1] - n:].to(scores.device, scores.dtype)   # [B, seq]
    folded = (scores * weight.unsqueeze(-1)).sum(-2)              # [B, width] or [width]
    return folded if stream.dim() == 3 else folded.unsqueeze(0)


def _last_position(t):
    return t[:, -1, :]


def split_spans(tokens, counts):
    """Rows `[tokens, d]` of several prompts concatenated in prompt order -> each prompt's own
    rows, by its token count; a total that does not match raises."""
    if sum(counts) != tokens.shape[0]:
        raise RuntimeError(f"{tokens.shape[0]} captured rows for prompts of {counts} tokens")
    return list(torch.split(tokens, counts))


def host_operator(operator, width, decay, *, last_rows, spans, heads=8, values=64):
    """The operator as user code on activations a system returned to the client, for a system
    that captures the stream and offers no operator of its own. `last_rows()` returns each unit's
    last-token row, `[B, d]`; `spans()` each unit's `[tokens, d]` rows. fp32 on the host; "none"
    returns the rows as captured."""
    if operator in ("ema", "attention_pool"):
        rows = [span.float() for span in spans()]
        weights = seeded_rows(rows[0].shape[-1], width)
        return torch.cat([apply_operator(span, weights, operator=operator, decay=decay,
                                         last=None, heads=heads, values=values)
                          for span in rows])
    rows = last_rows()
    if operator == "none":
        return rows
    return apply_operator(rows.float().unsqueeze(1), seeded_rows(rows.shape[-1], width),
                          operator=operator, decay=decay, last=_last_position,
                          heads=heads, values=values)


@cell("probe_readout", family="*", backend="hf")
def probe_readout_hf(be, model, m, units, *, layer, operator="linear", width=2, decay=0.9,
                     heads=8, values=64, residual="plain"):
    d = m.head(model).in_features
    weights = None if operator == "none" else seeded_rows(d, width)
    copies = engine_copies(be, model)

    def build(rows):
        mask = _attention_mask(model) if operator in ("ema", "attention_pool") else None
        stream = _resid(m.blocks(model)[layer].output, residual)
        placed = None if weights is None else moved(weights, stream, copies)
        return apply_operator(stream, placed, operator=operator, decay=decay, last=be.last,
                              mask=mask, heads=heads, values=values)

    with torch.no_grad():
        return be.run(model, units, build, keep_dtype=True)               # [B, width] or [B, d]


@cell("probe_readout", family="*", backend="vllm_async")
def probe_readout_vllm(be, model, m, units, *, layer, operator="linear", width=2, decay=0.9,
                       heads=8, values=64, residual=None):
    residual = residual if residual is not None else m.default_residual(be.name)
    record_resolved(residual=residual)
    attached = None
    weights = None
    if operator != "none":
        d = checkpoint_direction(checkpoint_of(model), 0).shape[0]
        key = ("probe_readout", d, operator, width, decay, heads, values)
        attached = ensure_attached(
            be, model, key,
            lambda: probe_module(d, operator, width=width, decay=decay, heads=heads, values=values),
        )
        if attached is None:
            weights = seeded_rows(d, width)

    def build(rows):
        with torch.no_grad():
            stream = _resid(m.blocks(model)[layer].output, residual)
            if operator == "none":
                return be.last(stream).cpu()
            if attached is not None:
                probe_envoy = getattr(model, attached)
                inp = be.last(stream) if operator in ("linear", "sae") else stream
                return probe_envoy(inp).cpu()
            placed = weights.to(device=stream.device, dtype=stream.dtype)
            return apply_operator(stream, placed, operator=operator, decay=decay,
                                  last=be.last, heads=heads, values=values).cpu()

    return be.run(model, units, build, keep_dtype=True)                   # [B, width] or [B, d]
