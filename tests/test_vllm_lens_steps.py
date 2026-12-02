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


def test_steps_refuse_a_request_short_of_new_tokens(cells):
    with pytest.raises(RuntimeError, match="collected 7 readout rows, expected at least 8"):
        cells._steps([_saved(10, 0), _saved(7, 1)], 8)
