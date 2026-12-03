"""Oracle unit tests (design.md §8.1, §8.3) — no GPU, CPU tensors.

Locks the review must-fix: the equivalence gate must NOT pass a top-1-preserving but
genuinely divergent distribution (false SUPPORTED), and must NOT condemn a correct
result when there's no reference.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from isb.oracle.checks import (  # noqa: E402
    check_for, generated_tokens_match, probabilities_match, read_matches, tensors_match,
)
from isb.oracle.equivalence import (  # noqa: E402
    compare, compare_tensors, is_equivalent, is_tensor_equivalent,
)


def test_generated_tokens_are_compared_up_to_the_first_flip():
    """Each step's timed token must be the check's argmax until the first step where it is not;
    that step's token must be a near tie, and later steps continue a different prefix."""
    logits = torch.tensor([[1.0, 50.0, 0.0, 0.0],      # step 0: token 1, far ahead
                           [0.0, 0.0, 10.0, 9.9],      # step 1: tokens 2 and 3 a near tie
                           [7.0, 0.0, 0.0, 0.0]])[:, None, :]       # [steps, B, vocab]
    passed, metrics = generated_tokens_match(torch.tensor([1, 3, 2])[:, None, None], logits)
    assert passed and abs(metrics["steps_matched"] - 1 / 3) < 1e-6   # flipped at step 1
    assert generated_tokens_match(torch.tensor([1, 2, 0])[:, None, None], logits)[0]
    assert not generated_tokens_match(torch.tensor([1, 0, 0])[:, None, None], logits)[0]
    assert not generated_tokens_match(torch.tensor([0, 2, 0])[:, None, None], logits)[0]


def test_an_exact_bf16_tie_resolved_to_the_runner_up_ends_the_comparison():
    """Where the check's top two logits are exactly equal in bf16 and the timed call took the tied
    token the check's greedy pick did not, the two calls continue different prefixes from that
    step: later steps, far from the check's argmax, are not compared."""
    logits = torch.tensor([[0.0, 30.0, 2.0, 1.0],
                           [0.0, 0.0, 12.5, 12.5],     # step 1: tokens 2 and 3 tie exactly
                           [40.0, 0.0, 0.0, 1.0],
                           [40.0, 0.0, 0.0, 1.0]], dtype=torch.bfloat16).float()[:, None, :]
    timed = torch.tensor([1, 3, 3, 3])[:, None, None]  # the runner-up, then a different prefix
    passed, metrics = generated_tokens_match(timed, logits)
    assert passed and metrics["max_gap"] == 0.0
    assert abs(metrics["steps_matched"] - 1 / 4) < 1e-6
    # the check's own pick at the tie keeps comparing, and its later steps must then match
    assert not generated_tokens_match(torch.tensor([1, 2, 3, 3])[:, None, None], logits)[0]
    assert generated_tokens_match(torch.tensor([1, 2, 0, 0])[:, None, None], logits)[0]


def test_a_token_sampled_with_the_stop_tokens_masked_matches_the_best_other_token():
    """An engine holding a generation to its minimum length masks the stop tokens: where a stop
    token tops the check logits, the timed token is the best other one. Without the stop tokens
    named, that token fails; a token below the best non-stop token fails either way."""
    from isb.oracle.checks import tokens_match

    logits = torch.tensor([[0.0, 20.0, 5.0, 40.0], [3.0, 1.0, 9.0, 2.0]])     # token 3 a stop
    timed = torch.tensor([[1], [2]])
    assert tokens_match(timed, logits, stops={3})[0]
    assert not tokens_match(timed, logits)[0]
    assert not tokens_match(torch.tensor([[2], [2]]), logits, stops={3})[0]
    assert tokens_match(torch.tensor([[3], [2]]), logits, stops={3})[0]        # the raw argmax
    steps = logits[:, None, :]                                       # [steps, B=1, vocab]
    assert generated_tokens_match(timed[:, :, None], steps, stops=[3])[0]
    assert not generated_tokens_match(timed[:, :, None], steps)[0]


def test_a_timed_read_and_attention_probabilities_match_their_check_forms():
    """A read returned in the model's dtype matches its fp32 check copy; timed attention
    probabilities match the check call's log-probabilities; a different read fails either way."""
    lens = torch.randn(3, 2, 50)
    assert read_matches(lens.bfloat16(), lens.bfloat16().float())[0]
    assert not read_matches(lens.bfloat16(), torch.randn(3, 2, 50))[0]
    probs = torch.softmax(torch.randn(2, 1, 4, 6), dim=-1)          # [layers, B, heads, keys]
    assert probabilities_match(probs, torch.log(probs))[0]
    assert not probabilities_match(probs, torch.log(probs.flip(-1)))[0]


def test_identical_is_equivalent():
    x = torch.randn(12, 1, 50257)
    m = compare(x, x.clone())
    assert m["top1_agree"] == 1.0 and m["tv"] < 1e-6 and m["shape_match"]
    assert is_equivalent(m)


def test_vocab_padding_aligned():
    ref = torch.randn(12, 1, 50257)
    got = torch.cat([ref, torch.full((12, 1, 47), -1e9)], dim=-1)  # padded junk
    m = compare(ref, got)
    assert m["shape_match"] and m["top1_agree"] == 1.0 and is_equivalent(m)


def test_uniform_shift_is_equivalent_but_maxabs_large():
    ref = torch.randn(12, 1, 1000)
    got = ref + 5.0  # uniform logit shift: softmax & argmax unchanged
    m = compare(ref, got)
    assert m["top1_agree"] == 1.0 and m["tv"] < 1e-5
    assert is_equivalent(m)        # correct: a shift does not change the lens prediction
    assert m["max_abs"] >= 4.9     # max_abs is large -> proves it is NOT the gate


def test_top1_preserving_divergence_is_caught():
    # same argmax everywhere, but a genuinely different distribution -> high TV.
    ref = torch.zeros(4, 1, 1000)
    ref[..., 0] = 10.0             # sharply peaked on token 0
    got = torch.zeros(4, 1, 1000)
    got[..., 0] = 0.2             # token 0 still top-1, but nearly flat
    m = compare(ref, got)
    assert m["top1_agree"] == 1.0  # top-1 agrees ...
    assert m["tv"] > 0.05          # ... but distributions differ
    assert not is_equivalent(m)    # caught by TV gate, NOT a false SUPPORTED


def test_unrelated_is_not_equivalent():
    m = compare(torch.randn(12, 1, 1000), torch.randn(12, 1, 1000))
    assert not is_equivalent(m)


def test_missing_reference_is_not_equivalent():
    m = compare(None, torch.randn(4, 1, 10))
    assert not m["has_ref"] and not is_equivalent(m)


def test_raw_tensor_oracle_rejects_uniform_shift_and_rescaling():
    """Unlike vocabulary logits, raw hidden states, Jacobians, and attribution vectors must reject
    uniform additive shifts and arbitrary rescaling while accepting bf16 rounding."""
    ref = torch.randn(8, 64)
    bf16_copy = ref.bfloat16().float()
    assert is_tensor_equivalent(compare_tensors(ref, bf16_copy))
    assert tensors_match(ref.bfloat16(), ref)[0]
    # A uniform shift leaves softmax/argmax unchanged, so compare() passes it, while compare_tensors()
    # catches it immediately.
    shifted = ref + 50.0
    assert is_equivalent(compare(ref, shifted))
    assert not is_tensor_equivalent(compare_tensors(ref, shifted))
    assert not is_tensor_equivalent(compare_tensors(ref, ref * 5.0))
    for method in ("activation_harvest", "gen_capture", "residual_readout",
                   "attribution_patching", "jacobian_collect"):
        passed, _ = check_for(method)(ref, shifted, {})
        assert not passed, f"{method} accepted a shifted raw tensor"
        assert check_for(method)(ref, bf16_copy, {})[0]


def test_raw_tensor_metrics_are_summed_in_float64_over_chunks(monkeypatch):
    """A large tensor compared with itself has cosine exactly 1 and never above, a float32 sum's
    drift; the chunked sums equal the one-pass float64 ones, and the edge cases stand."""
    from isb.oracle import equivalence

    big = torch.randn(3_000_000, generator=torch.Generator().manual_seed(0)) * 40 + 7
    same = compare_tensors(big, big.clone())
    assert same["cosine_sim"] == 1.0 and same["rel_l2"] == 0.0 and same["max_abs"] == 0.0
    # 1e100 squared and summed is past the root of the float64 range: the norms still multiply
    huge = torch.tensor([1e100, -2e100, 3e100], dtype=torch.float64)
    near = compare_tensors(huge, huge * torch.tensor([1.0, 1.0, 1.01], dtype=torch.float64))
    assert 0.999 < near["cosine_sim"] <= 1.0 and 0 < near["rel_l2"] < 0.01
    assert abs(compare_tensors(huge, -huge)["cosine_sim"] + 1.0) < 1e-12
    assert compare_tensors(huge, huge.clone())["cosine_sim"] == 1.0
    monkeypatch.setattr(equivalence, "REDUCE_CHUNK", 1000)       # 9 slices, the last one short
    ref = torch.randn(4, 2001, generator=torch.Generator().manual_seed(1))
    got = ref + 0.01 * torch.randn(4, 2001, generator=torch.Generator().manual_seed(2))
    metrics = compare_tensors(ref.bfloat16(), got)
    r, g = ref.bfloat16().double().reshape(-1), got.double().reshape(-1)
    assert abs(metrics["cosine_sim"] - float(r @ g / (r.norm() * g.norm()))) < 1e-12
    assert metrics["cosine_sim"] <= 1.0
    assert abs(metrics["rel_l2"] - float((r - g).norm() / r.norm())) < 1e-12
    assert metrics["max_abs"] == float((r - g).abs().max())
    assert compare_tensors(ref.unsqueeze(0), ref)["shape_match"]                # squeezed alike
    assert not compare_tensors(ref, ref[:2])["shape_match"]
    late_nan = ref.clone()
    late_nan[-1, -1] = float("nan")                                             # in the last slice
    bad = compare_tensors(ref, late_nan)
    assert bad["shape_match"] and bad["cosine_sim"] == 0.0 and bad["max_abs"] == float("inf")
    zero = compare_tensors(torch.zeros(5), torch.zeros(5))
    assert (zero["cosine_sim"], zero["rel_l2"], zero["max_abs"]) == (1.0, 0.0, 0.0)
    empty = compare_tensors(torch.zeros(0, 3), torch.zeros(0, 3))
    assert empty["shape_match"] and empty["cosine_sim"] == 1.0 and empty["max_abs"] == 0.0
    assert not compare_tensors(None, ref)["has_ref"]


def _run_all():
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn()
        print(f"  PASS {fn.__name__}")
    print(f"\n{len(fns)} tests passed.")


if __name__ == "__main__":
    _run_all()
