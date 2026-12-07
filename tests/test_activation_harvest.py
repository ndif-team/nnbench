"""Activation harvesting cells (isb/methodologies/activation_harvest.py): what each engine's export
contains. No GPU; fake backends serve the block output each engine serves, on a family whose module
names differ from every bundled one."""
from pathlib import Path
from types import SimpleNamespace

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
    """One padded batch on the tokenizer's padding side (nnsight left-pads a causal decoder); pad
    positions hold values."""
    name = "hf"

    def __init__(self, extra_pad=0):
        self.extra_pad = extra_pad

    def run(self, model, prompts, build, *, keep_dtype=False):
        acts = [_acts(p) for p in prompts]
        width = max(len(a) for a in acts) + self.extra_pad
        pad = lambda a: torch.full((width - len(a), D), 1e4)    # noqa: E731
        left = model.tokenizer.padding_side == "left"
        batch = torch.stack([torch.cat([pad(a), a] if left else [a, pad(a)]) for a in acts])
        model.trunk.decoder_blocks[1].output = (batch, "attention weights")
        out = build(list(range(len(prompts)))).detach().cpu()
        return out if keep_dtype else out.float()


class _VLLM:
    """One request: `[tokens, d]` with no batch axis, a fused-residual layer's (hidden, residual)."""
    name = "vllm_async"

    def run(self, model, prompts, build, *, keep_dtype=False):
        (prompt,) = prompts
        hidden = _acts(prompt)
        model.trunk.decoder_blocks[1].output = (hidden, 10 * hidden + 3)
        out = build([0]).detach().cpu()
        return out if keep_dtype else out.float()


def test_hf_exports_every_valid_token_in_prompt_order():
    prompts = ["the cat sat", "dogs", "a quick brown fox"]
    batched = HF(_HF(), _Model(), PROFILE, prompts, layer=1)
    assert torch.equal(batched, torch.cat([_acts(p) for p in prompts]))      # [8, d], no pad row
    alone = torch.cat([HF(_HF(), _Model(), PROFILE, [p], layer=1) for p in prompts])
    assert torch.equal(batched, alone)                     # the per-prompt reference's layout


def test_hf_refuses_a_batch_its_token_counts_do_not_describe():
    with pytest.raises(ValueError, match="padded to 5 positions"):
        HF(_HF(extra_pad=1), _Model(), PROFILE, ["the cat sat", "a quick brown fox"], layer=1)


def test_hf_refuses_a_right_padded_batch():
    prompts = ["the cat sat", "a quick brown fox"]
    with pytest.raises(ValueError, match="pads on the right"):
        HF(_HF(), _Model(padding_side="right"), PROFILE, prompts, layer=1)
    alone = HF(_HF(), _Model(padding_side="right"), PROFILE, prompts[:1], layer=1)
    assert torch.equal(alone, _acts(prompts[0]))           # one prompt has no padding to locate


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


def test_export_store_timed_call_returns_handle_counts_and_a_check_call_reads_the_files(
        monkeypatch, tmp_path):
    import sys
    import types

    from isb.methodologies import activation_harvest as harvest

    files = {("u0", 0): torch.ones(2, D), ("u0", 1): 2 * torch.ones(2, D),
             ("u1", 0): 3 * torch.ones(3, D), ("u1", 1): 4 * torch.ones(3, D)}
    read_from = []

    def read(where, directory=None):
        read_from.append(directory)
        return files[where]

    store = types.ModuleType("nnsight.modeling.vllm.store")
    store.read = read
    for name in ("nnsight", "nnsight.modeling", "nnsight.modeling.vllm"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "nnsight.modeling.vllm.store", store)
    handles = [[("u0", 0), ("u0", 1)], [("u1", 0), ("u1", 1)]]
    be = SimpleNamespace(materialize_exports=False, _export_dir=str(tmp_path))
    timed = harvest._from_store(be, handles, [3, 7], [3, 7], check=False)
    assert timed.dtype == torch.int64 and timed.tolist() == [[2], [2]] and not read_from
    checked = harvest._from_store(be, handles, [3, 7], [3, 7], check=True)
    assert checked.shape == (2, 5, D)                     # [n_layers, tokens, d], prompt order
    assert checked[0, :, 0].tolist() == [1, 1, 3, 3, 3] and checked[1, :, 0].tolist() == [2, 2, 4, 4, 4]
    assert set(read_from) == {str(tmp_path)}


def test_export_dir_follows_the_option_then_the_environment(monkeypatch, tmp_path):
    from isb.backends.vllm_base import _fresh_export_dir

    chosen = _fresh_export_dir(str(tmp_path / "opt"))
    assert Path(chosen).parent == tmp_path / "opt" and Path(chosen).is_dir()
    monkeypatch.setenv("ISB_EXPORT_DIR", str(tmp_path / "env"))
    assert Path(_fresh_export_dir(None)).parent == tmp_path / "env"
