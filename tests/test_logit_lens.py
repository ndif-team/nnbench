"""Residual-extraction tests (isb/profiles.py `_resid`/`_untuple`); no GPU, torch only.

`_resid` is load-bearing for the vLLM-Llama SILENTLY_WRONG finding (the fused-residual denotation
mismatch — a plain read is silently wrong): vLLM's fused-residual
RMSNorm layers return `(hidden, residual)` whose SUM is the real residual stream. `plain` (the
GPT-2 idiom) reads only `hidden` -> silently wrong; `fused` reconstructs the sum. These tests pin
that distinction without a model.
"""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from isb.profiles import _resid, _untuple  # noqa: E402


def test_plain_takes_first_element_or_bare():
    h, r = torch.ones(2, 4), torch.full((2, 4), 9.0)
    assert torch.equal(_resid((h, r), "plain"), h)        # ignores residual -> the GPT-2 idiom
    assert torch.equal(_resid(h, "plain"), h)             # bare tensor passes through


def test_fused_sums_hidden_and_residual():
    h, r = torch.ones(2, 4), torch.full((2, 4), 9.0)
    out = _resid((h, r), "fused")
    assert torch.equal(out, h + r)                        # the real residual stream = hidden+residual
    # the whole point: fused != plain when residual is non-zero, which is why plain is silently wrong
    assert not torch.equal(out, _resid((h, r), "plain"))


def test_fused_falls_back_when_not_a_2tuple():
    h = torch.ones(2, 4)
    assert torch.equal(_resid(h, "fused"), h)             # bare tensor -> plain (safe on HF)
    assert torch.equal(_resid((h,), "fused"), h)          # 1-tuple -> plain (HF single-output block)


def test_fused_safe_on_hf_kv_tuple_via_plain_only():
    # An HF block may return (hidden, past_kv). We must NEVER fuse those (garbage); the HF cell
    # uses residual="plain", so verify plain ignores element 1 entirely.
    hidden, fake_kv = torch.ones(2, 4), "DynamicCache"
    assert torch.equal(_resid((hidden, fake_kv), "plain"), hidden)


def test_fused_sums_pp_lazy_tuple_not_just_hidden():
    # Under pipeline parallelism a block's output is a LazyRemoteTensor wrapping (hidden, residual):
    # NOT a tuple instance, but [i]-indexable. `fused` must still sum both halves on the PP candidate;
    # an isinstance(out, tuple) check would drop the residual (read only hidden) and score a spurious
    # divergence vs the single-GPU control (which sees a real tuple).
    class FakeLazy:                     # stand-in for nnsight's LazyRemoteTensor (not Tensor, not tuple)
        def __init__(self, parts):
            self._parts = parts

        def __getitem__(self, i):
            return self._parts[i]

    h, r = torch.ones(2, 4), torch.full((2, 4), 9.0)
    assert torch.equal(_resid(FakeLazy([h, r]), "fused"), h + r)   # the fix: sum, do not drop residual
    assert torch.equal(_resid(FakeLazy([h, r]), "plain"), h)       # plain still reads element 0


def test_untuple_helper():
    h = torch.ones(3)
    assert torch.equal(_untuple((h, "x")), h)
    assert torch.equal(_untuple(h), h)


def _run_all():
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn()
        print(f"  PASS {fn.__name__}")
    print(f"\n{len(fns)} tests passed.")


if __name__ == "__main__":
    _run_all()


def test_pipeline_parallel_lens_unembeds_with_the_heads_whole_weight():
    # under pipeline parallelism the logits processor is another stage's module; nnsight documents
    # `normed @ lm_head.param("weight").T`, the head being on every stage from load
    import isb.methodologies  # noqa: F401  (registers the cells)
    from types import SimpleNamespace

    from isb.methodologies.registry import CELLS
    from isb.profiles import ModelProfile

    profile = ModelProfile("pp", "trunk.decoder_blocks", "trunk.final_norm",
                           head_path="output_projection", logits_processor_path="sampler_logits",
                           residual_denotation={"hf": "plain", "vllm": "fused"})
    weight = torch.randn(7, 3, generator=torch.Generator().manual_seed(0))
    hidden = torch.randn(2, 3, generator=torch.Generator().manual_seed(1))

    def remote(*args):
        raise RuntimeError("RemoteModuleError: held on the last stage")

    block = SimpleNamespace(output=(hidden, torch.zeros(2, 3)))
    model = SimpleNamespace(
        trunk=SimpleNamespace(decoder_blocks=[block, block], final_norm=lambda x: x),
        output_projection=SimpleNamespace(param=lambda name: {"weight": weight}[name]),
        sampler_logits=remote)

    def run(model, prompts, build, keep_dtype=False):
        return build([0])

    fn = CELLS[("logit_lens", "*", "vllm_async")]
    for size, expect_remote in ((2, False), (1, True)):
        be = SimpleNamespace(name="vllm_async", pipeline_parallel_size=size, run=run,
                             last=lambda t: t[-1:, :])
        if expect_remote:
            with pytest.raises(RuntimeError, match="RemoteModuleError"):
                fn(be, model, profile, ["p"], layers=[1], check=True)
            continue
        out = fn(be, model, profile, ["p"], layers=[1], check=True)
        assert torch.allclose(out[0], hidden[-1:] @ weight.T)
