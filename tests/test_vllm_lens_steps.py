"""vLLM-Lens per-step readouts keep a request's first `new_tokens` rows and refuse fewer."""
import importlib
import sys
import types
from importlib import metadata

import pytest
import torch


@pytest.fixture
def cells(monkeypatch):
    monkeypatch.setitem(sys.modules, "cloudpickle",
                        types.SimpleNamespace(register_pickle_by_value=lambda module: None))
    version = metadata.version
    monkeypatch.setattr(metadata, "version",
                        lambda name: "1.3.0" if name == "vllm-lens" else version(name))
    from isb.methodologies import registry
    monkeypatch.setattr(registry, "CELLS", dict(registry.CELLS))
    monkeypatch.delitem(sys.modules, "backends.vllm-lens.cells", raising=False)
    return importlib.import_module("backends.vllm-lens.cells")


def _saved(n_rows, request, vocab=3):
    return {"rows": [torch.full((1, vocab), 100.0 * request + step) for step in range(n_rows)]}


@pytest.mark.parametrize("collected,new_tokens", [(10, 8), (66, 64), (5, 5)])
def test_steps_keep_the_first_new_tokens_rows(cells, collected, new_tokens):
    out = cells._steps([_saved(collected, 0), _saved(new_tokens, 1)], new_tokens)
    assert out.shape == (new_tokens, 2, 3)
    assert torch.equal(out[:, 0, 0], torch.arange(new_tokens, dtype=torch.float32))
    assert torch.equal(out[:, 1, 0], 100.0 + torch.arange(new_tokens, dtype=torch.float32))


def _row(layer, request, position, d=2):
    return torch.full((d,), 1000.0 * layer + 100.0 * request + position)


def test_gen_capture_reads_listed_layers_as_steps_layers_units(cells, monkeypatch):
    """vLLM-Lens returns `[n_layers, positions, d]` in ascending layer order; the cell keeps the
    decode positions and returns the listed order, `[new_tokens, K, B, d]`."""
    from types import SimpleNamespace

    new_tokens, prompts = 3, [4, 6]
    captured = []

    def capture(model, units, layers, max_tokens, export):
        captured.append(sorted(set(layers)))
        return [SimpleNamespace(
            prompt_token_ids=[0] * n,
            activations={"residual_stream": torch.stack([
                torch.stack([_row(layer, request, p) for p in range(n + new_tokens - 1)])
                for layer in captured[-1]])})
            for request, n in enumerate(prompts)]
    monkeypatch.setattr(cells, "_captured", capture)
    model = SimpleNamespace(n_layers=6)
    out = cells.gen_capture(None, model, ["a", "b"], new_tokens=new_tokens, layers=[4, 1, -1],
                            check=True)
    assert out.shape == (new_tokens, 3, 2, 2) and captured == [[1, 4, 5]]
    for k, layer in enumerate((4, 1, 5)):
        for request, n in enumerate(prompts):
            assert torch.equal(out[:, k, request, 0],
                               1000.0 * layer + 100.0 * request + torch.arange(n - 1, n + 2))
    one = cells.gen_capture(None, model, ["a", "b"], new_tokens=new_tokens, layer=-2)
    assert one.shape == (new_tokens, 2, 2) and torch.equal(one, out[:, 0])


def test_the_hook_capture_orders_each_forwards_rows_by_listed_layer(cells):
    """The persistent-hook capture: each forward appends one row per hooked layer, ascending;
    forwards that end before the last prompt token (prefill chunks) are dropped."""
    import importlib
    from types import SimpleNamespace

    opt = importlib.import_module("backends.vllm-lens.cells_opt")
    hooked, read, new_tokens = [1, 4], [4, 1], 3
    outs, saved = [], []
    for request, n in enumerate((4, 6)):
        ends = [2] + list(range(n, n + new_tokens))         # a two-token prefill chunk first
        outs.append(SimpleNamespace(prompt_token_ids=[0] * n))
        saved.append({"ends": ends, "rows": [_row(layer, request, end)[None]
                                             for end in ends for layer in hooked]})
    out = opt.step_rows(outs, saved, hooked, read, new_tokens, layered=True)
    assert out.shape == (new_tokens, 2, 2, 2)
    assert torch.equal(out[:, 0, 1, 0], 4000.0 + 100.0 + torch.arange(6, 9))
    assert torch.equal(out[:, 1, 0, 0], 1000.0 + torch.arange(4, 7))
    single = opt.step_rows(outs, [{"ends": s["ends"], "rows": s["rows"][::2]} for s in saved],
                           [1], [1], new_tokens, layered=False)
    assert torch.equal(single, out[:, 1])
    saved[0]["ends"].pop()                                  # an early EOS: one decode step short
    with pytest.raises(RuntimeError, match="collected 2 per-step rows, expected 3"):
        opt.step_rows(outs, saved, hooked, read, new_tokens, layered=True)


def test_steps_refuse_a_request_short_of_new_tokens(cells):
    with pytest.raises(RuntimeError, match="collected 7 readout rows, expected at least 8"):
        cells._steps([_saved(10, 0), _saved(7, 1)], 8)
