"""interp-engine's logit_lens cell (backends/interp-engine-vllm/cells.py) against a fake engine whose
residual at each layer and prompt prefix is fixed and whose unembed is one matrix. No GPU."""
import asyncio
import importlib
import sys
from importlib import metadata
from types import ModuleType, SimpleNamespace

import pytest
import torch

D, VOCAB, N_LAYERS = 4, 6, 3
W = torch.randn(D, VOCAB, generator=torch.Generator().manual_seed(0))


def _resid(layer, prefix):
    g = torch.Generator().manual_seed(1000 * layer + 31 * sum(prefix) + len(prefix))
    return torch.randn(D, generator=g)


class _Engine:
    """The async model: `capture` of resid_post rows, `generate_with_lens` read out in the worker,
    `decode_residuals_topk`; every decode records how many rows it unembedded at once."""

    def __init__(self):
        self.decoded, self.lens_calls = [], []

    async def capture(self, ids, points, steering_spec=None, rows=None):
        layers = [int(p.split(".")[1]) for p in points]
        positions = range(len(ids)) if rows is None else rows
        return {p: torch.stack([_resid(layer, ids[:pos + 1]) for pos in positions])
                for p, layer in zip(points, layers)}

    async def generate_with_lens(self, ids, lenses, *, top_n, max_tokens, skip_before):
        self.lens_calls.append((list(lenses[0].layers), top_n, max_tokens, skip_before, len(ids)))
        rows = torch.stack([_resid(layer, ids) for layer in lenses[0].layers])
        self.decoded.append(len(rows))
        yield SimpleNamespace(top_ids=[(rows @ W).topk(top_n).indices])

    async def decode_residuals_topk(self, flat, *, top_n):
        self.decoded.append(len(flat))
        top = (flat @ W).topk(top_n)
        return top.indices, top.values


def _model():
    engine = _Engine()

    def decode_residuals(flat):
        engine.decoded.append(len(flat))
        return (flat @ W).to(torch.bfloat16)

    facade = SimpleNamespace(model=engine, decode_residuals=decode_residuals,
                             runner=SimpleNamespace(run=asyncio.run))
    tokenizer = lambda text: {"input_ids": [ord(c) % 11 for c in text]}   # noqa: E731
    return SimpleNamespace(engine=facade, tokenizer=tokenizer, n_layers=N_LAYERS), engine


@pytest.fixture
def cells(monkeypatch):
    fake = ModuleType("interp_engine")
    fake.LensSpec = lambda layers: SimpleNamespace(layers=layers)
    fake.to_address = lambda point: point
    monkeypatch.setitem(sys.modules, "interp_engine", fake)
    real = metadata.version
    monkeypatch.setattr(metadata, "version",
                        lambda name: "1.14.3" if name == "interp-engine" else real(name))
    from isb.methodologies import registry
    monkeypatch.setattr(registry, "CELLS", dict(registry.CELLS))
    module = importlib.import_module("backends.interp-engine-vllm.cells")
    monkeypatch.setattr(module, "_BLOCKS", True)        # 1.14.3, however an earlier test imported it
    return module


UNITS = [f"prompt number {i}" + "x" * (i % 5) for i in range(19)]   # the last chunk holds 3
LAYERS = [2, 0, -1]                                                  # layer 2 twice, out of order


def _expected():
    ids = [[ord(c) % 11 for c in u] for u in UNITS]
    return torch.stack([torch.stack([_resid(layer % N_LAYERS, row) for row in ids])
                        for layer in LAYERS]) @ W                    # [n_layers, B, vocab]


def test_timed_lens_reads_each_prompts_last_position_in_the_worker(cells):
    model, engine = _model()
    out = cells.logit_lens(None, model, UNITS, layers=LAYERS)
    assert out.shape == (3, len(UNITS), 1)
    assert torch.equal(out[..., 0], _expected().argmax(-1))
    assert all(call[0] == [0, 2] and call[1:3] == (1, 0) and call[3] == call[4] - 1
               for call in engine.lens_calls) and len(engine.lens_calls) == len(UNITS)


@pytest.mark.parametrize("check", [False, True])
def test_captured_rows_decode_a_bounded_number_of_prompts_per_unembed(cells, monkeypatch, check):
    monkeypatch.setattr(cells, "_BLOCKS", False)                     # 1.12.0: no generate_with_lens
    model, engine = _model()
    out = cells.logit_lens(None, model, UNITS, layers=LAYERS, check=check)
    expected = _expected()
    if check:
        assert out.dtype == torch.float32 and out.shape == expected.shape
        assert torch.equal(out, expected.to(torch.bfloat16).float())
    else:
        assert torch.equal(out[..., 0], expected.argmax(-1))
    assert engine.decoded == [cells.READOUT_CHUNK * len(LAYERS)] * 2 + [3 * len(LAYERS)]
