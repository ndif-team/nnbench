"""Activation harvesting cells (isb/methodologies/activation_harvest.py): what each engine's export
contains. No GPU; fake backends serve the block output each engine serves, on a family whose module
names differ from every bundled one."""
import pytest
import torch

import isb.methodologies  # noqa: F401  (registers the cells)
from isb.methodologies.registry import CELLS
from isb.profiles import ModelProfile

PROFILE = ModelProfile("probe", "trunk.decoder_blocks", "trunk.final_norm",
                       head_path="output_projection",
                       residual_denotation={"hf": "plain", "vllm": "fused"})
HF = CELLS[("activation_harvest", "*", "hf")]
VLLM = CELLS[("activation_harvest", "*", "vllm_async")]
D = 4


def _acts(prompt):
    """What the fake forward computes: one distinct row per whitespace token."""
    return torch.tensor([[len(w), j, sum(map(ord, w)) % 97, 1.0]
                         for j, w in enumerate(prompt.split())])


class _Tokenizer:
    def __init__(self, padding_side):
        self.padding_side = padding_side

    def __call__(self, text):
        return {"input_ids": text.split()}


class _Model:
    def __init__(self, padding_side="left"):
        self.trunk = type("Trunk", (), {})()
        self.trunk.decoder_blocks = [type("Block", (), {})() for _ in range(2)]
        self.tokenizer = _Tokenizer(padding_side)


class _HF:
    """One padded batch on the tokenizer's padding side (nnsight left-pads a causal decoder) with
    its attention mask among the model's inputs; pad positions hold values."""
    name = "hf"

    def run(self, model, prompts, build, *, keep_dtype=False):
        acts = [_acts(p) for p in prompts]
        width = max(len(a) for a in acts)
        pad = lambda a: torch.full((width - len(a), D), 1e4)    # noqa: E731
        left = model.tokenizer.padding_side == "left"
        batch = torch.stack([torch.cat([pad(a), a] if left else [a, pad(a)]) for a in acts])
        ones = lambda a: torch.ones(len(a), dtype=torch.long)   # noqa: E731
        zeros = lambda a: torch.zeros(width - len(a), dtype=torch.long)   # noqa: E731
        mask = torch.stack([torch.cat([zeros(a), ones(a)] if left else [ones(a), zeros(a)])
                            for a in acts])
        model.inputs = ((), {"attention_mask": mask})
        for i, block in enumerate(model.trunk.decoder_blocks):
            block.output = (batch + 100 * i, "attention weights")
        out = build(list(range(len(prompts)))).detach().cpu()
        return out if keep_dtype else out.float()


class _VLLM:
    """One request: `[tokens, d]` with no batch axis, a fused-residual layer's (hidden, residual)."""
    name = "vllm_async"
    export_dir = None                   # an engine without nnsight's export store

    def run(self, model, prompts, build, *, keep_dtype=False):
        (prompt,) = prompts
        hidden = _acts(prompt)
        model.trunk.decoder_blocks[1].output = (hidden, 10 * hidden + 3)
        out = build([0]).detach().cpu()
        return out if keep_dtype else out.float()


def test_hf_exports_every_valid_token_in_prompt_order():
    prompts = ["the cat sat", "dogs", "a quick brown fox"]
    batched = HF(_HF(), _Model(), PROFILE, prompts, layer=1)
    assert torch.equal(batched, torch.cat([_acts(p) + 100 for p in prompts]))   # [8, d], no pad row
    alone = torch.cat([HF(_HF(), _Model(), PROFILE, [p], layer=1) for p in prompts])
    assert torch.equal(batched, alone)                     # the per-prompt reference's layout


def test_hf_mask_selects_the_valid_tokens_on_either_padding_side():
    prompts = ["the cat sat", "a quick brown fox"]
    right = HF(_HF(), _Model(padding_side="right"), PROFILE, prompts, layer=1)
    assert torch.equal(right, torch.cat([_acts(p) + 100 for p in prompts]))


def test_hf_layers_stack_each_layers_valid_tokens():
    prompts = ["the cat sat", "dogs"]
    out = HF(_HF(), _Model(), PROFILE, prompts, layers=[1, 0])
    valid = torch.cat([_acts(p) for p in prompts])
    assert out.shape == (2, len(valid), D)
    assert torch.equal(out[0], valid + 100) and torch.equal(out[1], valid)    # listed order


def test_vllm_exports_the_summed_stream_on_a_fused_residual_family():
    hidden = _acts("the cat sat")
    out = VLLM(_VLLM(), _Model(), PROFILE, ["the cat sat"], layer=1)
    assert torch.equal(out, hidden + (10 * hidden + 3))    # hidden + residual at every token
    naive = VLLM(_VLLM(), _Model(), PROFILE, ["the cat sat"], layer=1, residual="plain")
    assert torch.equal(naive, hidden)                      # an explicit plain read stays possible


def test_vllm_baseline_returns_the_token_the_engine_sampled():
    # the export=False baseline is the user's plain forward: vLLM's own sample, with no logits read
    model = _Model()                                          # carries no `logits` to read
    model.samples = torch.tensor([[5]], dtype=torch.int32)    # the sampler's output for the step
    out = VLLM(_VLLM(), model, PROFILE, ["the cat sat"], export=False)
    assert out.dtype == torch.int32 and out.tolist() == [[5]]



def _fake_store(monkeypatch, directory):
    """nnsight's export store as the harvest reads it back: `records(path)` lists a file's index,
    `read(record)` loads the tensor a record points at. `write` appends to `w.bin`/`w.idx`."""
    import json
    import sys
    from types import ModuleType

    store = ModuleType("nnsight.modeling.vllm.store")
    files = {}

    def write(tensor, key):
        record = {"file": str(directory / "w.bin"), "offset": len(files), "key": key,
                  "dtype": str(tensor.dtype), "shape": list(tensor.shape)}
        files[record["offset"]] = tensor.clone()
        with open(directory / "w.idx", "a") as index:
            index.write(json.dumps(record) + "\n")
        return record

    store.write = write
    store.records = lambda path: [json.loads(line) for line in open(path + ".idx")]
    store.read = lambda record: files[record["offset"]]
    package = ModuleType("nnsight.modeling.vllm")
    package.store = store
    for name, module in (("nnsight", ModuleType("nnsight")),
                         ("nnsight.modeling", ModuleType("nnsight.modeling")),
                         ("nnsight.modeling.vllm", package),
                         ("nnsight.modeling.vllm.store", store)):
        monkeypatch.setitem(sys.modules, name, module)
    return store


class _ExportingVLLM(_VLLM):
    """An engine with nnsight's export store: each unit's request runs `build`, whose
    `Envoy.export` writes the selected value and returns its record (one stage) or, under
    pipeline parallelism, a `{"key": ...}` handle naming it; `run_export` flushes before returning."""
    name = "vllm_sync"

    def __init__(self, directory, store, staged):
        self.export_dir, self.store, self.staged, self.flushed = str(directory), store, staged, False

    def run_export(self, model, prompts, build):
        handles = []
        for n, prompt in enumerate(prompts):
            hidden = _acts(prompt)
            for i, block in enumerate(model.trunk.decoder_blocks):
                block.output = (hidden + 1000 * (1 - i), 10 * hidden + 3)   # layer 1 as `_VLLM` serves it

                def export(select, block=block, i=i):
                    record = self.store.write(select(block.output), key=[n, i, len(prompts)])
                    return {"key": record["key"]} if self.staged else record
                block.export = export
            handles.append(build([n]))
        self.flushed = True
        return handles


@pytest.mark.parametrize("staged", [False, True])          # one stage / pipeline-parallel handles
def test_vllm_export_store_harvest_reads_back_the_reply_paths_rows(tmp_path, monkeypatch, staged):
    from isb.perf.core import Exported, materialize, returned_bytes

    store = _fake_store(monkeypatch, tmp_path)
    prompts = ["the cat sat", "dogs", "a quick brown fox"]
    one = torch.cat([VLLM(_VLLM(), _Model(), PROFILE, [p], layer=1) for p in prompts])
    for params, expected in (({"layer": 1}, one),
                             ({"layers": [1, 0]}, torch.stack([one, one + 1000]))):
        be = _ExportingVLLM(tmp_path, store, staged)
        out = VLLM(be, _Model(), PROFILE, prompts, **params)
        assert isinstance(out, Exported) and be.flushed
        assert returned_bytes(out) == expected.numel() * expected.element_size()
        assert torch.equal(materialize(out), expected)
    # a check call takes the reply path whatever the engine
    check = VLLM(_ExportingVLLM(tmp_path, store, staged), _Model(), PROFILE, prompts[:1],
                 layer=1, check=True)
    assert torch.equal(check, one[:3])
