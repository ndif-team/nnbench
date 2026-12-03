"""Equivalence oracle (design.md §8.3, §11.8).

Compares a backend's result against a reference. Threshold failures are numerical
diagnostics with unresolved correctness, and remain eligible for performance comparison.

For a logits-producing motif (logit lens), the output IS a per-row distribution. We gate
on TWO criteria so a top-1-preserving divergence cannot pass as SUPPORTED:
  - **top-1 token agreement** per row, and
  - **softmax total-variation distance** (the distributional difference).
A uniform additive logit shift leaves both top-1 and softmax unchanged — correctly judged
equivalent, since it does not change the lens's prediction. `max_abs` on raw logits is a
diagnostic only (logit scale is not itself a correctness signal), never a gate.
"""
from __future__ import annotations

REDUCE_CHUNK = 4_000_000        # elements per float64 slice in `compare_tensors`


def compare(ref, got) -> dict:
    import torch

    miss = {
        "shape_match": False, "top1_agree": 0.0, "tv": 1.0,
        "max_abs": float("inf"), "has_ref": ref is not None,
    }
    if ref is None or got is None:
        return miss
    r = ref.float()
    g = got.float()
    # vLLM's ParallelLMHead pads the vocab (50257->50304); align the real vocab so
    # padding positions don't skew argmax / distance.
    if r.shape[-1] != g.shape[-1]:
        m = min(r.shape[-1], g.shape[-1])
        r, g = r[..., :m], g[..., :m]
    # rescue [.,1,V] vs [.,V] alignment ONLY when squeezing makes shapes equal.
    if r.shape != g.shape and r.squeeze().shape == g.squeeze().shape:
        r, g = r.squeeze(), g.squeeze()
    if tuple(r.shape) != tuple(g.shape):
        return {**miss, "has_ref": True}

    rt = r.argmax(-1).flatten()
    gt = g.argmax(-1).flatten()
    top1 = (rt == gt).double().mean().item()
    pr = r.softmax(-1)
    pg = g.softmax(-1)
    tv = (0.5 * (pr - pg).abs().sum(-1)).mean().item()  # mean total variation in [0,1]
    max_abs = (r - g).abs().max().item()
    return {"shape_match": True, "top1_agree": top1, "tv": tv, "max_abs": max_abs, "has_ref": True}


def is_equivalent(metrics: dict, top1_thresh: float = 0.9, tv_tol: float = 0.05) -> bool:
    return (
        metrics["shape_match"]
        and metrics["top1_agree"] >= top1_thresh
        and metrics["tv"] <= tv_tol
    )


def compare_tensors(ref, got, *, atol: float = 1e-4) -> dict:
    """Compare non-logit raw tensors (hidden states, attribution scores, Jacobians) by cosine
    similarity, relative L2 distance and max absolute difference. Unlike logits, a uniform additive
    shift or arbitrary rescaling corrupts raw representations and must fail."""
    import torch

    miss = {
        "shape_match": False, "cosine_sim": 0.0, "rel_l2": float("inf"),
        "max_abs": float("inf"), "has_ref": ref is not None,
    }
    if ref is None or got is None:
        return miss
    r, g = ref, got
    if r.shape != g.shape and r.squeeze().shape == g.squeeze().shape:
        r, g = r.squeeze(), g.squeeze()
    if tuple(r.shape) != tuple(g.shape):
        return {**miss, "has_ref": True}

    # Sums in float64 over slices: a float32 sum over 10^8 elements drifts enough to report a
    # cosine above 1, and a float64 copy of a whole harvest would not fit beside it.
    rf = r.reshape(-1)
    gf = g.reshape(-1)
    dot = ref_sq = got_sq = diff_sq = max_abs = 0.0
    for start in range(0, rf.numel(), REDUCE_CHUNK):
        a = rf[start:start + REDUCE_CHUNK].double()
        b = gf[start:start + REDUCE_CHUNK].double()
        if not bool(torch.isfinite(a).all() and torch.isfinite(b).all()):
            return {**miss, "shape_match": True, "has_ref": True}
        diff = a - b
        dot += torch.dot(a, b).item()
        ref_sq += torch.dot(a, a).item()
        got_sq += torch.dot(b, b).item()
        diff_sq += torch.dot(diff, diff).item()
        max_abs = max(max_abs, diff.abs().max().item())
    ref_norm = ref_sq ** 0.5
    got_norm = got_sq ** 0.5
    if max_abs == 0.0 or (ref_norm <= atol and got_norm <= atol):
        cos_sim = 1.0                    # the same tensor is exactly 1, whatever the norms round to
        rel_l2 = 0.0
    else:
        # the product of the norms: the product of the squared sums overflows float64 above 1e154
        denom = max(ref_norm * got_norm, 1e-30)
        cos_sim = min(1.0, max(-1.0, dot / denom))
        rel_l2 = float(diff_sq ** 0.5 / max(ref_norm, atol))
    return {
        "shape_match": True, "cosine_sim": cos_sim, "rel_l2": rel_l2,
        "max_abs": max_abs, "has_ref": True,
    }


def is_tensor_equivalent(metrics: dict, cos_thresh: float = 0.99, rel_l2_tol: float = 0.05,
                         atol: float = 1e-4) -> bool:
    return bool(
        metrics["shape_match"]
        and (metrics["max_abs"] <= atol
             or (metrics["cosine_sim"] >= cos_thresh and metrics["rel_l2"] <= rel_l2_tol))
    )
