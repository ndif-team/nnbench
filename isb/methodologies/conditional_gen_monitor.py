"""Conditional generation monitor: at every step of a greedy decode a condition scores the newest
token's residual stream at `probe_layer`; a request whose score exceeds a threshold has its newest
token steered at `layer`, a later block, and that step's steered row copied to host memory (the
monitor's log), while every other request runs the step untouched. A timed call returns the tokens
the decode produced, `[new_tokens, B, 1]`; a check call each step's next-token logits,
`[new_tokens, B, vocab]`. `monitor=False` is the baseline: the same decode with no per-step work.

`condition` selects the score: "probe" is a linear probe, a seeded unit vector (`probe_vector`)
dotted with the row; "lens" is the row's logit-lens logit of the target token, the final norm and
the unembedding applied at `probe_layer`, so the branch depends on the model's head.

The branch is data-dependent Python inside the trace, the form nnsight documents
(docs/usage/conditionals-and-loops.md at 0.8.1: "Standard Python if/for work inside trace contexts
because the worker receives real tensors"). vLLM serves each request its own `[tokens, d]` rows, so
the branch there is one request's. HF serves the padded batch `[B, seq, d]`: the block is written
when any unit fired, and every unit that did not fire keeps its own row (`torch.where` over the
per-unit flag). The probed and steered rows are the stream's newest position: the last prompt token
at the prefill and the new token at each decode step. On vLLM's fused-residual layers the stream is
`hidden + residual` and the write adds to `hidden`, which the next layer's fused add carries. The
write is `alpha` times the steered row's own stream norm along the target token's unit unembedding
row, a whole-tuple replacement.

The threshold is calibrated once per loaded engine from one unsteered monitored decode of the
`calibrate_on` prompts: each prompt's peak score over the decode, split so that `trigger_rate` of
them lie above it (`split_threshold`). Rates 0 and 1 need no calibration."""
from __future__ import annotations

import functools
import math
import weakref

import torch

from ..data import DataRef, load_data
from ..oracle.checks import generated_tokens_match, timed_check_of
from ..profiles import _resid
from .gen_steering import _check_bound
from .observations import record_resolved
from .readout import (checkpoint_direction, checkpoint_of, engine_copies, final_logits, moved,
                      per_model)
from .registry import cell
from .steering import cached_head_direction, resolve_token

timed_check_of("conditional_gen_monitor")(generated_tokens_match)

CONDITIONS = ("probe", "lens")
HF_CALIBRATION_BATCH = 16       # prompts per HF calibration decode
# backend -> (its loaded model, {calibration key: threshold}), kept by `per_model`
_THRESHOLDS = weakref.WeakKeyDictionary()


@functools.lru_cache(maxsize=16)
def probe_vector(d, seed=0):
    """The linear probe: a unit vector `[d]` in fp32 on the CPU, the same on every system. One
    shared tensor per `(d, seed)`, which `moved` keys its device copies on; callers do not write it."""
    v = torch.randn(d, generator=torch.Generator().manual_seed(seed))
    return v / v.norm()


def check_monitor(probe_layer, layer, condition):
    if condition not in CONDITIONS:
        raise ValueError(f"unknown condition {condition!r} (expected one of {CONDITIONS})")
    if not probe_layer < layer:
        raise ValueError(f"the probe layer {probe_layer} must come before the steered layer "
                         f"{layer}: the branch is decided before the block it edits runs")


def split_threshold(peaks, rate):
    """The threshold that `round(rate * N)` of the `N` peak scores exceed: the midpoint of the two
    peaks on either side of the split."""
    ordered = torch.as_tensor(peaks).float().sort(descending=True).values
    above = round(rate * len(ordered))
    if not 0 < above < len(ordered):
        raise ValueError(f"trigger rate {rate} of {len(ordered)} calibration prompts leaves no "
                         f"prompt on one side of the threshold")
    return float((ordered[above - 1] + ordered[above]) / 2)


def calibrated_threshold(be, model, key, rate, measure):
    """The firing threshold for `rate`: +inf at 0, -inf at 1, else `split_threshold` of
    `measure(prompts)`'s per-prompt peak scores over the `calibrate_on` prompts (the last element
    of `key`), measured on the first call that needs `key` and kept for the engine `be` has
    loaded."""
    if not 0 <= rate <= 1:
        raise ValueError(f"trigger rate {rate} is outside [0, 1]")
    if rate == 0:
        return math.inf
    if rate == 1:
        return -math.inf
    known = per_model(_THRESHOLDS, be, model)
    if key not in known:
        name, _, count = key[-1].partition(":")
        prompts, _ = load_data(DataRef(name, int(count)))
        known[key] = split_threshold(measure(prompts), rate)
    return known[key]


def _score(early, condition, probe, lens, token_id, copies):
    """The condition's fp32 score of each newest row `early` `[B, d]`, `[B]`. `lens` is
    `(norm, head, logits_processor or None)`."""
    if condition == "probe":
        return early.float() @ moved(probe, early.float(), copies)
    norm, head, processor = lens
    normed = norm(early)
    logits = head(normed) if processor is None else processor(head, normed)
    return logits[:, token_id].float()


def _monitor_step(blocks, last, *, probe_layer, layer, condition, probe, lens, token_id, tau,
                  direction, alpha, copies, residual):
    """One decode step of the monitor; runs inside the trace once per step."""
    with torch.no_grad():
        early = last(_resid(blocks[probe_layer].output, residual))       # [B, d]
        fired = _score(early, condition, probe, lens, token_id, copies) > tau      # [B]
        if not bool(fired.any()):
            return
        out = blocks[layer].output
        is_tuple = isinstance(out, tuple)
        hidden = out[0] if is_tuple else out
        newest = last(hidden)                                            # [B, d]
        stream = last(_resid(out, residual))
        steered = newest + (alpha * stream.norm(dim=-1, keepdim=True)) * moved(direction, hidden,
                                                                                copies)
        new_hidden = hidden.clone()
        # only the units that fired change; the others keep their own row
        fired_d = fired.to(hidden.device)
        new_hidden[..., -1, :] = torch.where(fired_d[:, None], steered, newest).reshape(
            new_hidden[..., -1, :].shape)
        blocks[layer].output = (new_hidden, *out[1:]) if is_tuple else new_hidden
        (stream + (steered - newest))[fired_d].cpu()                       # the monitor's log


def _lens(m, model, condition, engine):
    """`(norm, head, logits_processor or None)` for the "lens" condition, else None; `engine`
    selects vLLM's logits processor, whole under tensor parallelism. Called inside the step, so
    the envoys are resolved where the step runs."""
    if condition != "lens":
        return None
    return m.norm(model), m.head(model), m.logits_processor(model) if engine else None


def _monitor_cell(be, model, m, units, *, probe_layer, layer, new_tokens, target, alpha, monitor,
                  trigger_rate, calibrate_on, condition, bound, residual, check, direction,
                  engine, copies, head, site):
    """The cell body both interfaces share. `direction` is the target's unit unembedding row,
    `engine` whether the lens goes through vLLM's logits processor, `head`/`site` the check call's
    readout."""
    _check_bound(bound)
    bounded = bound == "bounded"
    if not monitor:
        def plain_step(index):
            return final_logits(model, head, site)

        return be.generate(model, units, plain_step if check else None, new_tokens=new_tokens,
                           bounded=bounded, keep_dtype=not check, tokens=not check)
    check_monitor(probe_layer, layer, condition)
    token_id = resolve_token(model.tokenizer, target)
    probe = probe_vector(direction.shape[0])

    def peaks(prompts):
        """Each prompt's peak score over an unsteered `new_tokens`-step decode, `[N]`."""
        def score_step(index):
            with torch.no_grad():
                early = be.last(_resid(m.blocks(model)[probe_layer].output, residual))
                return _score(early, condition, probe, _lens(m, model, condition, engine),
                              token_id, copies).unsqueeze(-1)                       # [B, 1]

        # HF pads one static batch per call, so the calibration prompts go in chunks; the engine
        # batches its own requests
        size = len(prompts) if engine else HF_CALIBRATION_BATCH
        return torch.cat([
            be.generate(model, prompts[start:start + size], score_step, new_tokens=new_tokens,
                        bounded=True).amax(0).reshape(-1)
            for start in range(0, len(prompts), size)])

    tau = calibrated_threshold(
        be, model, (probe_layer, condition, target, trigger_rate, new_tokens, residual,
                    calibrate_on), trigger_rate, peaks)

    def step(index):
        _monitor_step(m.blocks(model), be.last, probe_layer=probe_layer, layer=layer,
                      condition=condition, probe=probe,
                      lens=_lens(m, model, condition, engine), token_id=token_id, tau=tau,
                      direction=direction, alpha=alpha, copies=copies, residual=residual)
        if check:
            return final_logits(model, head, site)

    return be.generate(model, units, step, new_tokens=new_tokens, bounded=bounded,
                       keep_dtype=not check, tokens=not check)


@cell("conditional_gen_monitor", family="*", backend="hf", realizations=[{"bound": "unbounded"}])
def conditional_gen_monitor_hf(be, model, m, units, *, probe_layer, layer, new_tokens,
                               target=" Rome", alpha=6.0, monitor=True, trigger_rate=0.5,
                               calibrate_on="counterfact:32", condition="probe", bound="bounded",
                               residual="plain", check=False):
    return _monitor_cell(
        be, model, m, units, probe_layer=probe_layer, layer=layer, new_tokens=new_tokens,
        target=target, alpha=alpha, monitor=monitor, trigger_rate=trigger_rate,
        calibrate_on=calibrate_on, condition=condition, bound=bound, residual=residual,
        check=check, direction=cached_head_direction(be, model, m, target), engine=False,
        copies=engine_copies(be, model), head=m.head(model), site="head")


@cell("conditional_gen_monitor", family="*", backend="vllm_async",
      realizations=[{"bound": "unbounded"}])
def conditional_gen_monitor_vllm(be, model, m, units, *, probe_layer, layer, new_tokens,
                                 target=" Rome", alpha=6.0, monitor=True, trigger_rate=0.5,
                                 calibrate_on="counterfact:32", condition="probe",
                                 bound="bounded", residual=None, check=False):
    residual = residual if residual is not None else m.default_residual(be.name)
    record_resolved(residual=residual)
    return _monitor_cell(
        be, model, m, units, probe_layer=probe_layer, layer=layer, new_tokens=new_tokens,
        target=target, alpha=alpha, monitor=monitor, trigger_rate=trigger_rate,
        calibrate_on=calibrate_on, condition=condition, bound=bound, residual=residual,
        check=check, engine=True, copies={}, head=None, site="engine",
        direction=checkpoint_direction(checkpoint_of(model), resolve_token(model.tokenizer, target)))
