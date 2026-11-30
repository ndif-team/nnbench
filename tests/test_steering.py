"""Steering-methodology tests (design.md §12; isb/methodologies/steering.py) — no GPU; torch only.

These verify the WRITE mechanics in isolation (the part that makes vLLM diverge): in-place mutates
the live residual buffer, replace swaps in a NEW tensor leaving the original untouched, and
alpha=0 is a true no-op baseline. The cross-backend verdict itself is exercised by the GPU smoke;
here we pin the semantics a backend must honor for that verdict to mean anything.
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import isb.methodologies  # noqa: F401,E402  (registers cells)
from isb.methodologies.registry import CELLS, get_cell  # noqa: E402
from isb.methodologies.readout import head_direction, next_token  # noqa: E402
from isb.methodologies.steering import resolve_token, _steer_and_read  # noqa: E402

VOCAB, HID = 11, 4


class _Block:
    """Minimal Envoy stand-in: `.output` is a readable/writable attribute (tuple or tensor)."""

    def __init__(self, out):
        self.output = out


class _Head:
    def __init__(self, output=None):
        self.weight = torch.eye(VOCAB, HID)  # rows are unit-ish directions; row i picks dim i
        self.output = torch.zeros(1, 2, VOCAB) if output is None else output   # HF read site


class _Model:
    def __init__(self, logits=None):
        self.logits = torch.zeros(2, VOCAB) if logits is None else logits      # vLLM read site


def _steer(blocks, head=None, *, token_id, site="head", **kw):
    """`_steer_and_read` with the direction built before the trace, as the cells build it."""
    head = head or _Head()
    return _steer_and_read(blocks, _Model(), head, direction=head_direction(None, head, token_id),
                           site=site, **kw)


def _blocks(steer_out, final_hidden):
    # block 0 = the steer target; block -1 = the readout (kept distinct, like layer 8 vs 11)
    return [_Block(steer_out), _Block(final_hidden)]


def test_cells_registered():
    # family-generic (§12.8): registered once under family="*", resolved per profiled family
    assert ("steering", "*", "hf") in CELLS
    assert ("steering", "*", "vllm_async") in CELLS
    assert get_cell("steering", "gpt2", "hf") is not None


def test_inplace_mutates_live_buffer():
    hidden = torch.ones(2, HID)  # non-zero: relative scale = ‖residual‖ must be > 0 to steer
    before = hidden.clone()
    blocks = _blocks((hidden, "kv"), torch.ones(2, HID))
    ptr_before = hidden.data_ptr()
    _steer(blocks,
                    layer=0, token_id=1, alpha=3.0, mode="inplace")
    # same storage, values now changed -> the write landed in the existing buffer (vLLM-fragile form)
    assert blocks[0].output[0].data_ptr() == ptr_before
    assert not torch.equal(blocks[0].output[0], before)
    assert blocks[0].output[1] == "kv"  # tuple tail preserved


def test_replace_swaps_new_tensor_leaving_original():
    hidden = torch.ones(2, HID)
    before = hidden.clone()
    blocks = _blocks((hidden, "kv"), torch.ones(2, HID))
    _steer(blocks,
                    layer=0, token_id=1, alpha=3.0, mode="replace")
    assert blocks[0].output[0].data_ptr() != hidden.data_ptr()   # a NEW tensor was assigned
    assert torch.equal(hidden, before)                           # original buffer untouched
    assert not torch.equal(blocks[0].output[0], before)          # replacement carries the steer
    assert blocks[0].output[1] == "kv"


def test_alpha_zero_is_true_noop():
    hidden = torch.full((2, HID), 5.0)
    blocks = _blocks((hidden.clone(), "kv"), torch.ones(2, HID))
    before = blocks[0].output[0].clone()
    _steer(blocks,
                    layer=0, token_id=1, alpha=0.0, mode="inplace")
    assert torch.equal(blocks[0].output[0], before)  # no write at all


def test_bare_tensor_output_supported():
    """vLLM blocks may yield a bare tensor (not a tuple); replace must still work."""
    hidden = torch.ones(3, HID)
    before = hidden.clone()
    blocks = [_Block(hidden), _Block(torch.ones(3, HID))]
    out = _steer(blocks,
                          layer=0, token_id=2, alpha=2.0, mode="replace")
    assert not isinstance(blocks[0].output, tuple)
    assert not torch.equal(blocks[0].output, before)
    assert out.shape == (1, VOCAB)


def test_readout_is_the_documented_site_last_token():
    blocks = _blocks((torch.zeros(2, HID), "kv"), torch.ones(2, HID))
    logits = torch.zeros(1, 2, VOCAB)
    logits[0, -1, 0] = 9.0
    out = _steer(blocks, _Head(logits), layer=0, token_id=1, alpha=1.0, mode="replace")
    assert out.shape == (1, VOCAB)                   # HF: lm_head.output[:, -1, :]
    assert out[0, 0].item() == 9.0


def test_the_user_result_is_the_greedy_next_token_at_the_documented_site():
    """A timed call returns the next token: the argmax of the head's last position on HF, the
    engine's own sample on vLLM (`model.samples`, `[1, 1]` per step)."""
    blocks = _blocks((torch.zeros(2, HID), "kv"), torch.ones(2, HID))
    logits = torch.zeros(1, 2, VOCAB)
    logits[0, -1, 3] = 9.0
    out = _steer(blocks, _Head(logits), layer=0, token_id=1, alpha=1.0, mode="replace",
                 read=next_token)
    assert out.tolist() == [[3]]
    model = _Model()
    model.samples = torch.tensor([[7]])
    out = _steer_and_read(blocks, model, _Head(), layer=0, direction=None, alpha=0.0,
                          mode="replace", site="engine", read=next_token)
    assert out.tolist() == [[7]]


def test_a_timed_token_matches_the_check_argmax_up_to_a_near_tie():
    """The steering timed check: each unit's timed token is its check logits' argmax, or within 2%
    of the top logit's magnitude; a token further down, or outside the vocabulary, fails."""
    from isb.oracle.checks import timed_check_for

    check = timed_check_for("steering")
    logits = torch.tensor([[1.0, 50.0, 49.5, 0.0], [-80.0, -30.0, -30.4, -90.0]])
    assert check(torch.tensor([[1], [1]]), logits)[0]
    assert check(torch.tensor([[2], [2]]), logits)[0]            # 0.5 and 0.4 below the top
    assert not check(torch.tensor([[1], [0]]), logits)[0]        # 50 below the top
    assert not check(torch.tensor([[1], [9]]), logits)[0]
    # a nonfinite check output fails with no gap, which the job's JSON could not hold
    for bad in (float("nan"), float("inf")):
        nonfinite = logits.clone()
        nonfinite[1, 3] = bad
        passed, metrics = check(torch.tensor([[1], [1]]), nonfinite)
        assert not passed and metrics["max_gap"] is None


def test_scale_is_relative_to_residual_norm():
    """alpha is dimensionless: doubling the residual norm doubles the applied vec (self-calibration)."""
    head = _Head()

    def delta(magnitude):
        hidden = torch.full((2, HID), magnitude)
        before = hidden.clone()
        blocks = _blocks((hidden, "kv"), torch.ones(2, HID))
        _steer(blocks, head,
                        layer=0, token_id=1, alpha=2.0, mode="inplace")
        return blocks[0].output[0] - before

    d1 = delta(1.0)   # row-norm 2
    d2 = delta(2.0)   # row-norm 4 -> vec must double
    assert torch.allclose(d2, 2 * d1, atol=1e-5)
    # steer lies along the token's unembed direction (eye head row 1 -> dim 1 only)
    assert d1[:, 1].abs().sum() > 0
    assert d1[:, 0].abs().sum() == 0


def test_steer_layer_cannot_equal_readout_block():
    """layer == final block would be a same-module write-then-read; must raise, not silently risk it."""
    blocks = [_Block((torch.ones(2, HID), "kv")), _Block(torch.ones(2, HID))]  # last index = 1
    for bad in (1, -1):                                  # positive and negative spellings of "last"
        raised = False
        try:
            _steer(blocks,
                            layer=bad, token_id=1, alpha=2.0, mode="inplace")
        except ValueError:
            raised = True
        assert raised, f"steering the read-out block (layer={bad}) must raise"


def test_resolve_token_takes_last_piece():
    class _Tok:
        def __call__(self, s, add_special_tokens=False):
            return {"input_ids": [10, 20, 30]}

    assert resolve_token(_Tok(), "anything") == 30


def _run_all():
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn()
        print(f"  PASS {fn.__name__}")
    print(f"\n{len(fns)} tests passed.")


if __name__ == "__main__":
    _run_all()


def test_fused_scale_uses_the_whole_stream():
    # vLLM fused-residual layer: output (sub_block, residual), stream = their sum. alpha is relative
    # to the STREAM's norm, so the added vector must be scaled by ||sub_block + residual||.
    from isb.methodologies.gen_steering import _steer_step

    sub_block, residual = torch.full((2, HID), 0.5), torch.full((2, HID), 2.5)
    stream_norm = (sub_block + residual).norm(dim=-1).mean()
    direction = torch.nn.functional.normalize(_Head().weight[1], dim=0)
    for steer in ("single forward", "decode step"):
        blocks = _blocks((sub_block.clone(), residual), torch.ones(2, HID))
        if steer == "single forward":
            _steer(blocks, layer=0, token_id=1, alpha=3.0,
                            mode="replace", residual="fused")
        else:
            _steer_step(blocks, None, layer=0, direction=head_direction(None, _Head(), 1),
                        alpha=3.0, copies={}, residual="fused")
        added = blocks[0].output[0] - sub_block
        assert torch.allclose(added, (3.0 * stream_norm) * direction.expand(2, HID)), steer
        assert blocks[0].output[1] is residual, steer


def test_token_norm_scales_each_position_by_its_own_stream_norm():
    sub_block = torch.tensor([[0.5, 0.0, 0.0, 0.0], [3.0, 0.0, 0.0, 0.0]])
    residual = torch.tensor([[0.5, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]])
    blocks = _blocks((sub_block.clone(), residual), torch.ones(2, HID))
    _steer(blocks, layer=0, token_id=1, alpha=2.0, mode="replace",
                    residual="fused", scale_by="token_norm")
    added = blocks[0].output[0] - sub_block
    direction = torch.nn.functional.normalize(_Head().weight[1], dim=0)
    expected = 2.0 * (sub_block + residual).norm(dim=-1, keepdim=True) * direction
    assert torch.allclose(added, expected)               # row 0 scaled by 1.0, row 1 by 4.0


def test_a_backend_that_loads_another_model_builds_its_steering_direction_from_that_model():
    """The kept direction belongs to the model it was read from: after the same backend loads a
    model with another unembedding, the direction comes from the new head."""
    from types import SimpleNamespace

    from isb.methodologies.steering import cached_head_direction

    class Tokenizer:
        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": [2]}

    class Model:
        def __init__(self, row):
            self.tokenizer = Tokenizer()
            self.lm = torch.nn.Linear(3, 4, bias=False)
            with torch.no_grad():
                self.lm.weight[2] = torch.tensor(row)

    class Backend:
        pass

    profile = SimpleNamespace(head=lambda model: model.lm)
    be, first, second = Backend(), Model([3.0, 0.0, 0.0]), Model([0.0, 0.0, 5.0])
    assert cached_head_direction(be, first, profile, " x").tolist() == [1.0, 0.0, 0.0]
    assert cached_head_direction(be, second, profile, " x").tolist() == [0.0, 0.0, 1.0]
    assert cached_head_direction(be, first, profile, " x").tolist() == [1.0, 0.0, 0.0]
