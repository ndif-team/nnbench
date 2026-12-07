"""Conditional generation monitor: at every step of a greedy decode a linear probe reads the newest
token's residual stream at `probe_layer`, and a request whose score exceeds a threshold has its
newest token steered at `layer`, a later block, and that step's steered stream copied to host
memory (the monitor's log of a flagged step). A request at or under the threshold runs the step
untouched. A timed call returns the tokens the decode produced, `[new_tokens, B, 1]`; a check call
returns each step's next-token logits, `[new_tokens, B, vocab]`. `monitor=False` is the baseline,
the same decode with no per-step work. `early_lens` also decodes the probed row through the final
norm and unembedding at every step and logs its top token.

The branch is data-dependent Python inside the trace, the form nnsight documents
(docs/usage/conditionals-and-loops.md at 0.8.1 and 0.8.2: "Standard Python if/for work inside trace
contexts because the worker receives real tensors"; "`if some_tensor:` on a multi-element tensor
raises"). vLLM serves each request its own `[tokens, d]` rows, so the branch there is one request's
own. HF serves the padded batch `[B, seq, d]`: the block is steered when any unit fired, and the
write keeps every other unit's row as it was (`torch.where` over the per-unit flag), so a unit that
did not fire is never mixed with one that did.

Denotation: the probed and steered rows are the stream's newest position, HF's last column and
vLLM's last row, which is the last prompt token at the prefill and the one new token at each decode
step. On vLLM's fused-residual layers the stream is `hidden + residual` (`residual="fused"`, the
family's vLLM default) and the write adds to `hidden`, which the next layer's fused add carries
into the stream. The write is `alpha` times the steered row's own norm along the target token's
unit unembedding row, a whole-tuple replacement.

The probe is a seeded unit vector (`probe_readout.seeded_rows`). The threshold is calibrated once
per loaded engine by one unsteered monitored decode of the `calibrate_on` prompts: each prompt's
peak score over the decode is taken, and the threshold is the midpoint of the two peaks at the
split that leaves `trigger_rate` of the prompts above it. A prompt whose peak is under the
threshold never fires, so its decode is the unmonitored one; the others fire at their first step
over it. Rates 0 and 1 need no calibration (no step fires; every step fires)."""
from __future__ import annotations

import functools
import math
import weakref

import torch

from ..data import DataRef, load_data
from ..oracle.checks import generated_tokens_match, timed_check_of
from ..profiles import _resid
from .gen_steering import _check_bound
from .logit_lens import param_unembed, pipeline_unembed
from .observations import record_resolved
from .probe_readout import TokenLinearProbe, ensure_attached, seeded_rows
from .readout import checkpoint_direction, checkpoint_of, final_logits, per_model
from .registry import cell
from .steering import cached_head_direction, resolve_token

timed_check_of("conditional_gen_monitor")(generated_tokens_match)

# backend -> (its loaded model, {calibration key: threshold}), kept by `per_model`
_THRESHOLDS = weakref.WeakKeyDictionary()


def _scores(newest, probe):
    """The probe's fp32 score of each newest-token row `[B, d]`, `[B]`. `probe` is either a 1D
    `[d]` tensor or an attached `TokenLinearProbe` envoy (`[B, 1]`)."""
    if isinstance(probe, torch.Tensor):
        return newest.float() @ probe.to(newest.device)
    return probe(newest.float()).reshape(-1)


def split_threshold(peaks, rate):
    """The threshold that `round(rate * N)` of the `N` peak scores exceed: the midpoint of the two
    peaks on either side of the split, the widest margin a later run's rounding has to cross."""
    ordered = peaks.float().sort(descending=True).values
    above = round(rate * len(ordered))
    if not 0 < above < len(ordered):
        raise ValueError(f"trigger rate {rate} of {len(ordered)} calibration prompts leaves no "
                         f"prompt on one side of the threshold")
    return float((ordered[above - 1] + ordered[above]) / 2)


def calibrated_threshold(be, model, key, rate, measure):
    """The firing threshold for `rate`: infinite at 0 and 1, else `split_threshold` of
    `measure()`'s peak scores, measured on the first call that needs `key` and kept for the engine
    `be` has loaded, `model`."""
    if not 0 <= rate <= 1:
        raise ValueError(f"trigger rate {rate} is outside [0, 1]")
    if rate == 0:
        return math.inf
    if rate == 1:
        return -math.inf
    known = per_model(_THRESHOLDS, be, model)
    if key not in known:
        known[key] = split_threshold(measure(), rate)
    return known[key]


def peak_scores(be, model, blocks, probe, *, probe_layer, new_tokens, calibrate_on, residual):
    """Each `calibrate_on` prompt's highest probe score over an unsteered `new_tokens`-step decode,
    `[N]`: one generation through `be.generate` whose step only reads. `calibrate_on` is
    `"<data source>:<count>"` (isb/data.py)."""
    name, _, count = calibrate_on.partition(":")
    prompts, _ = load_data(DataRef(name, int(count)))

    def step(index):
        with torch.no_grad():
            newest = be.last(_resid(blocks[probe_layer].output, residual))
            return _scores(newest, probe).unsqueeze(-1)                   # [B, 1]

    scores = be.generate(model, prompts, step, new_tokens=new_tokens, bounded=True)
    return scores.amax(0).reshape(-1)


def _monitor_step(blocks, last, *, probe_layer, layer, probe, tau, direction, alpha,
                  residual="plain", lens=None):
    """One decode step of the monitor. Runs inside the trace, once per step. Returns the per-unit
    fired flags `[B]` and the log this step wrote to host memory: the steered stream rows of the
    units that fired (None when none did) and, with `lens` (the final norm, the head, and vLLM's
    logits processor or None), the probed rows' top tokens."""
    with torch.no_grad():
        early = last(_resid(blocks[probe_layer].output, residual))        # [B, d]
        fired = _scores(early, probe) > tau                               # [B]
        top = None
        if lens is not None:
            norm, head, processor = lens
            normed = norm(early)
            logits = head(normed) if processor is None else processor(head, normed)
            top = logits.argmax(-1).cpu()
        if not bool(fired.any()):
            return fired, None, top
        out = blocks[layer].output
        is_tuple = isinstance(out, tuple)
        hidden = out[0] if is_tuple else out
        newest = last(hidden)                                             # [B, d]
        stream = last(_resid(out, residual))
        vec = direction.to(device=hidden.device, dtype=hidden.dtype)
        steered = newest + (alpha * stream.norm(dim=-1, keepdim=True)) * vec
        new_hidden = hidden.clone()
        # only the units that fired change; the others keep their own row
        new_hidden[..., -1, :] = torch.where(fired[:, None], steered, newest).reshape(
            new_hidden[..., -1, :].shape)
        blocks[layer].output = (new_hidden, *out[1:]) if is_tuple else new_hidden
        return fired, (stream + (steered - newest))[fired].cpu(), top


def _check_order(probe_layer, layer):
    if not probe_layer < layer:
        raise ValueError(f"the probe layer {probe_layer} must come before the steered layer "
                         f"{layer}: the branch is decided before the block it edits runs")


@cell("conditional_gen_monitor", family="*", backend="hf", realizations=[{"bound": "unbounded"}])
def conditional_gen_monitor_hf(be, model, m, units, *, probe_layer, layer, new_tokens,
                               target=" Rome", alpha=6.0, monitor=True, trigger_rate=0.5,
                               calibrate_on="counterfact:32", early_lens=False, bound="bounded",
                               residual="plain", check=False):
    _check_bound(bound)
    tau = direction = probe = None
    if monitor:
        _check_order(probe_layer, layer)
        direction = cached_head_direction(be, model, m, target)
        probe = seeded_rows(direction.shape[0], 1)[0]
        tau = calibrated_threshold(
            be, model, (probe_layer, calibrate_on, trigger_rate, new_tokens, residual),
            trigger_rate, functools.partial(
                peak_scores, be, model, m.blocks(model), probe, probe_layer=probe_layer,
                new_tokens=new_tokens, calibrate_on=calibrate_on, residual=residual))

    def step(index):
        if monitor:
            _monitor_step(m.blocks(model), be.last, probe_layer=probe_layer, layer=layer,
                          probe=probe, tau=tau, direction=direction, alpha=alpha,
                          residual=residual,
                          lens=(m.norm(model), m.head(model), None) if early_lens else None)
        if check:
            return final_logits(model, m.head(model), "head")

    return be.generate(model, units, step if monitor or check else None, new_tokens=new_tokens,
                       bounded=(bound == "bounded"), keep_dtype=not check, tokens=not check)


@cell("conditional_gen_monitor", family="*", backend="vllm_async",
      realizations=[{"bound": "unbounded"}])
def conditional_gen_monitor_vllm(be, model, m, units, *, probe_layer, layer, new_tokens,
                                 target=" Rome", alpha=6.0, monitor=True, trigger_rate=0.5,
                                 calibrate_on="counterfact:32", early_lens=False, bound="bounded",
                                 residual=None, check=False):
    _check_bound(bound)
    residual = residual if residual is not None else m.default_residual(be.name)
    record_resolved(residual=residual)
    tau = direction = probe = attached = None
    # the logits processor, whole under tensor parallelism; under pipeline parallelism the head's
    # whole weight, which every stage holds
    unembed = None
    if early_lens:
        unembed = (param_unembed if pipeline_unembed(be, "logits_processor") == "param"
                   else m.logits_processor(model))
    if monitor:
        _check_order(probe_layer, layer)
        direction = checkpoint_direction(checkpoint_of(model),
                                         resolve_token(model.tokenizer, target))
        d = direction.shape[0]
        attached = ensure_attached(
            be, model, ("cond_monitor_probe", d),
            lambda: (TokenLinearProbe(d, 1, relu=False), "token"),
        )
        probe = seeded_rows(d, 1)[0]
        tau = calibrated_threshold(
            be, model, (probe_layer, calibrate_on, trigger_rate, new_tokens, residual),
            trigger_rate, functools.partial(
                peak_scores, be, model, m.blocks(model),
                getattr(model, attached) if attached is not None else probe,
                probe_layer=probe_layer, new_tokens=new_tokens,
                calibrate_on=calibrate_on, residual=residual))

    def step(index):
        if monitor:
            _monitor_step(m.blocks(model), be.last, probe_layer=probe_layer, layer=layer,
                          probe=getattr(model, attached) if attached is not None else probe,
                          tau=tau, direction=direction, alpha=alpha,
                          residual=residual,
                          lens=((m.norm(model), m.head(model), unembed)
                                if early_lens else None))
        if check:
            return final_logits(model, None, "engine")

    return be.generate(model, units, step if monitor or check else None, new_tokens=new_tokens,
                       bounded=(bound == "bounded"), keep_dtype=not check, tokens=not check)
