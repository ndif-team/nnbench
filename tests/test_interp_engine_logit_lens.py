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
    """The async model: `capture` of resid_post rows (only the asked-for rows from 1.13) and
    `decode_residuals_topk`; every decode records how many rows it unembedded at once."""

    def __init__(self):
        self.decoded, self.lensed = [], []

    async def capture(self, ids, points, steering_spec=None, rows=None):
        layers = [int(p.split(".")[1]) for p in points]
        positions = range(len(ids)) if rows is None else rows
        return {p: torch.stack([_resid(layer, ids[:pos + 1]) for pos in positions])
                for p, layer in zip(points, layers)}

    async def generate_with_lens(self, ids, specs, *, top_n, max_tokens, skip_before):
        """The in-worker lens of 1.13+: one step per position read, each spec's top ids."""
        (spec,) = specs
        self.lensed.append(list(spec.layers))
        for pos in range(skip_before, len(ids) + max_tokens):
            rows = torch.stack([_resid(layer, ids[:pos + 1]) for layer in spec.layers])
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
    fake.to_address = lambda point: point
    api = ModuleType("interp_engine.api")
    api.LensSpec = lambda layers: SimpleNamespace(layers=layers)
    fake.api = api
    monkeypatch.setitem(sys.modules, "interp_engine", fake)
    monkeypatch.setitem(sys.modules, "interp_engine.api", api)
    real = metadata.version
    monkeypatch.setattr(metadata, "version",
                        lambda name: "1.14.3" if name == "interp-engine" else real(name))
    from isb.methodologies import registry
    monkeypatch.setattr(registry, "CELLS", dict(registry.CELLS))
    return importlib.import_module("backends.interp-engine-vllm.cells")


UNITS = [f"prompt number {i}" + "x" * (i % 5) for i in range(19)]
LAYERS = [2, 0, -1]                                                  # layer 2 twice, out of order


def _expected():
    ids = [[ord(c) % 11 for c in u] for u in UNITS]
    return torch.stack([torch.stack([_resid(layer % N_LAYERS, row) for row in ids])
                        for layer in LAYERS]) @ W                    # [n_layers, B, vocab]


@pytest.mark.parametrize("blocks", [False, True])                  # capture as on 1.12.0 / 1.14.3
@pytest.mark.parametrize("check", [False, True])
def test_captured_rows_decode_a_bounded_number_of_prompts_per_unembed(cells, monkeypatch, check,
                                                                      blocks):
    monkeypatch.setattr(cells, "_BLOCKS", blocks)
    monkeypatch.setattr(cells, "READOUT_ROW_BUDGET", 26)     # 8 prompts of 3 layers; the last has 3
    model, engine = _model()
    out = cells.logit_lens(None, model, UNITS, layers=LAYERS, check=check)
    expected = _expected()
    if check:
        assert out.dtype == torch.float32 and out.shape == expected.shape
        assert torch.equal(out, expected.to(torch.bfloat16).float())
    else:
        assert torch.equal(out[..., 0], expected.argmax(-1))
    if blocks and not check:        # 1.13+ timed read: one in-worker lens request per prompt
        assert engine.decoded == [] and engine.lensed == [[0, 2]] * len(UNITS)
    else:
        assert engine.decoded == [8 * len(LAYERS)] * 2 + [3 * len(LAYERS)]


@pytest.mark.parametrize("n_layers,calls,last", [(32, 4, 64), (80, 11, 6), (126, 16, 16),
                                                 (4096, 256, 1)])
def test_prompts_per_decode_shrink_as_the_layers_read_grow(cells, n_layers, calls, last):
    """At B=256 with the default budget: 64 prompts per call on 32 layers, 25 on 80 (a final call
    of 6), 16 on 126, and one prompt per call once a prompt's layers alone exceed the budget."""
    rows = torch.arange(n_layers * 256, dtype=torch.float).reshape(n_layers, 256, 1)
    sizes = []

    def decode(flat):
        sizes.append(len(flat))
        return flat * 2

    out = cells._decode_chunked(rows, decode)
    assert torch.equal(out, rows * 2)
    assert len(sizes) == calls and sizes[-1] == last * n_layers
    assert max(sizes) <= max(cells.READOUT_ROW_BUDGET, n_layers)


def test_plain_runs_both_sides_of_a_pair_unit_at_the_llm_class_token_budget(cells, monkeypatch):
    """`plain` tokenizes the prompts of its units, a pair unit being its two prompts (activation
    patching's floor), and every config asks vLLM for the 16384 batched tokens its `LLM` class
    gives the other systems."""
    import threading

    from isb.jobs import layout

    backend = importlib.import_module("backends.interp-engine-vllm.backend")
    model, _ = _model()
    model.steer_lock, model.global_steer_key = threading.Lock(), None
    seen = {}

    def next_tokens(model, ids, *, max_tokens):
        seen["ids"], seen["max_tokens"] = ids, max_tokens
        return torch.zeros(len(ids), max_tokens, dtype=torch.int64)

    monkeypatch.setattr(cells, "_next_tokens", next_tokens)
    units = [("clean one", "corrupt one", [1, 2]), "alone", ("clean two", "corrupt two")]
    out = backend.InterpEngineBackend().plain(model, units, new_tokens=3)
    prompts = ["clean one", "corrupt one", "alone", "clean two", "corrupt two"]
    assert seen["ids"] == [model.tokenizer(p)["input_ids"] for p in prompts]
    assert seen["max_tokens"] == 3 and out.shape == (5, 3)
    catalog = layout.catalog("interp-engine-vllm")
    assert catalog
    for chosen in catalog.values():
        assert chosen.options["extra_vllm_kwargs"] == {"enable_prefix_caching": False,
                                                       "max_num_batched_tokens": 16384,
                                                       "max_num_seqs": 1024}, chosen.name


@pytest.mark.parametrize("options, n_layers, tokens", [
    ({}, 80, 16384),                                                          # eager, 70B
    ({"backend": "vllm-static"}, 32, 16384),                                  # every layer of 8B
    ({"backend": "vllm-static", "static_points": [f"resid_post.{i}" for i in range(4)]}, 80, 16384),
    ({"backend": "vllm-static", "static_points": [f"resid_post.{i}" for i in range(80)]}, 80, 2048),
    ({"backend": "vllm-static"}, 80, 2048),                                   # every layer of 70B
    ({"backend": "vllm-static", "static_points": "auto"}, 126, 2048),         # every layer of 405B
])
def test_a_static_engine_with_64_or_more_read_taps_runs_at_2048_batched_tokens(
        cells, monkeypatch, options, n_layers, tokens):
    import json

    backend = importlib.import_module("backends.interp-engine-vllm.backend")
    configured = {"enable_prefix_caching": False, "max_num_batched_tokens": 16384,
                  "max_num_seqs": 1024}
    monkeypatch.setenv("ISB_ENGINE_OPTIONS", json.dumps({**options, "extra_vllm_kwargs": configured}))
    built, run = backend.create_backend(SimpleNamespace(vllm_kwargs={}, n_layers=n_layers))
    extra = built.engine_options["extra_vllm_kwargs"]
    assert extra == {**configured, "max_num_batched_tokens": tokens}
    assert run.engine.params["extra_vllm_kwargs"] == extra


def test_lens_steered_check_logits_decode_a_bounded_number_of_prompts_per_unembed(cells,
                                                                                  monkeypatch):
    """The check call of a generation under the lens's steer unembeds `max_tokens` rows per
    prompt: as many whole prompts per `decode_residuals` call as READOUT_ROW_BUDGET holds."""
    import threading

    max_tokens, last = 3, N_LAYERS - 1
    monkeypatch.setattr(cells, "READOUT_ROW_BUDGET", 26)     # 8 prompts of 3 steps; the last has 3
    model, engine = _model()
    model.steer_lock, model.global_steer_key = threading.Lock(), None
    ids = [[ord(c) % 11 for c in u] for u in UNITS]

    def forwards(row):                   # the prefix of each forward: the prompt, then each step
        return [row[:pos + 1] for pos in range(len(row))] + [row + [0] * k
                                                             for k in range(1, max_tokens)]

    async def capture_generation(row, points, *, max_tokens, temperature):
        (point,) = points
        assert point == f"resid_post.{last}"
        return None, {point: torch.stack([_resid(last, prefix) for prefix in forwards(row)])}

    engine.capture_generation = capture_generation
    out = cells._lens_steered_logits(model, ids, layer=1, direction=None, alpha=0,
                                     max_tokens=max_tokens)
    rows = torch.stack([torch.stack([_resid(last, prefix) for prefix in forwards(row)[-max_tokens:]])
                        for row in ids], dim=1)                      # [max_tokens, B, d]
    assert out.dtype == torch.float32 and out.shape == (max_tokens, len(UNITS), VOCAB)
    assert torch.equal(out, (rows @ W).to(torch.bfloat16).float())
    assert engine.decoded == [8 * max_tokens] * 2 + [3 * max_tokens]
