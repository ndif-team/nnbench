"""CPU-only unit tests for non-Llama (Qwen3.5 & NemotronH) adapter and harness portability."""
import importlib
from importlib import metadata as _meta
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from isb.backends.base import (  # noqa: E402
    config_attention_heads, config_hidden_size, config_layer_count, config_norm_eps,
    config_vocab_size,
)
from isb.jobs import session  # noqa: E402
from isb.methodologies import registry  # noqa: E402
from isb.methodologies.readout import checkpoint_direction  # noqa: E402
from isb.methodologies.registry import Unsupported, get_cell  # noqa: E402
from isb.models import FAMILIES, MODELS  # noqa: E402
from isb.profiles import PROFILES  # noqa: E402
from isb.sweep.spec import BaselineSpec, CellConfig, ExecutionRegime, TaskSpec  # noqa: E402


_ALL_CELL_MODULES = (
    ("backends.nnsight-vllm.cells_opt", ("nnsight_opt",)),
    ("backends.vllm-lens.cells", ("vllm_lens",)),
    ("backends.vllm-lens.cells_opt", ("vllm_lens_opt",)),
    ("backends.interp-engine-vllm.cells", ("interp_engine",)),
    ("backends.vllm-hook.cells", ("vllm_hook", "vllm_hook_async")),
    ("backends.transformer-lens-vllm.cells", ("transformer_lens",)),
    ("backends.transformer-lens-vllm.cells_opt", ("transformer_lens_opt",)),
)


def _stub_container_deps(monkeypatch):
    """Stub container-only libraries (`cloudpickle`, `vllm_lens`, package metadata) on CPU host."""
    if "cloudpickle" not in sys.modules:
        monkeypatch.setitem(sys.modules, "cloudpickle",
                            SimpleNamespace(register_pickle_by_value=lambda mod: None))
    if "vllm_lens" not in sys.modules:
        monkeypatch.setitem(
            sys.modules, "vllm_lens",
            SimpleNamespace(Hook=lambda *, fn, layer_indices, pre=False: SimpleNamespace(
                fn=fn, layer_indices=layer_indices, pre=pre)),
        )
    orig_ver = _meta.version

    def fake_version(dist):
        if dist == "vllm-lens":
            return "1.2.1"
        if dist == "interp-engine":
            return "1.12.0"
        if dist == "vllm-hook-mia":
            raise _meta.PackageNotFoundError(dist)
        if dist == "vllm-hook-plugins":
            return "0.2.0"
        return orig_ver(dist)

    monkeypatch.setattr(_meta, "version", fake_version)


def _import_backend_cells(monkeypatch, targets=_ALL_CELL_MODULES):
    """Load backend cell modules freshly into an isolated copy of `registry.CELLS`."""
    _stub_container_deps(monkeypatch)
    drop_backends = {b for _, bs in targets for b in bs}
    isolated = {k: v for k, v in registry.CELLS.items() if k[2] not in drop_backends}
    monkeypatch.setattr(registry, "CELLS", isolated)
    loaded = {}
    for mod_name, _ in targets:
        sys.modules.pop(mod_name, None)
        loaded[mod_name] = importlib.import_module(mod_name)
    return loaded


def test_config_helpers_handle_nested_text_config_and_nemotron_eps():
    llama_cfg = SimpleNamespace(
        num_hidden_layers=36, hidden_size=4096, vocab_size=151936,
        num_attention_heads=32, rms_norm_eps=1e-6,
    )
    qwen35_cfg = SimpleNamespace(
        text_config=SimpleNamespace(
            num_hidden_layers=32, hidden_size=2560, vocab_size=248320,
            num_attention_heads=16, rms_norm_eps=1e-6,
        )
    )
    nemo_cfg = SimpleNamespace(
        num_hidden_layers=52, hidden_size=2688, vocab_size=131072,
        num_attention_heads=32, rms_norm_eps=None, layer_norm_epsilon=1e-5, norm_eps=1e-5,
    )

    assert config_layer_count(llama_cfg) == 36
    assert config_layer_count(qwen35_cfg) == 32
    assert config_hidden_size(qwen35_cfg) == 2560
    assert config_vocab_size(qwen35_cfg) == 248320
    assert config_attention_heads(qwen35_cfg) == 16
    assert config_norm_eps(qwen35_cfg) == 1e-6

    assert config_layer_count(nemo_cfg) == 52
    assert config_hidden_size(nemo_cfg) == 2688
    assert config_vocab_size(nemo_cfg) == 131072
    assert config_norm_eps(nemo_cfg) == 1e-5

    with pytest.raises(AttributeError):
        config_norm_eps(SimpleNamespace(hidden_size=8))


def test_model_rows_carry_norm_offset_and_nemotron_30b_max_model_len():
    assert FAMILIES["qwen3_5"].norm_weight_offset == 1.0
    assert FAMILIES["llama"].norm_weight_offset == 0.0
    assert FAMILIES["nemotron"].norm_weight_offset == 0.0
    assert PROFILES["qwen3_5"].norm_weight_offset == 1.0
    assert MODELS["nemotron3-nano-30b"].vllm_kwargs["trust_remote_code"] is True
    assert MODELS["nemotron3-nano-30b"].vllm_kwargs["max_model_len"] == 4096


def test_readout_checkpoint_direction_supports_qwen3_5_and_nemotron_keys(tmp_path):
    from safetensors.torch import save_file

    q35_dir = tmp_path / "q35"
    q35_dir.mkdir()
    save_file(
        {"model.language_model.embed_tokens.weight": torch.tensor([[0.0, 3.0, 4.0], [1.0, 0.0, 0.0]])},
        str(q35_dir / "model.safetensors"),
    )
    d_q35 = checkpoint_direction(str(q35_dir), 0)
    assert torch.allclose(d_q35, torch.tensor([0.0, 0.6, 0.8]))

    nemo_dir = tmp_path / "nemo"
    nemo_dir.mkdir()
    # Must prefer lm_head.weight over backbone.embeddings.weight when both exist.
    save_file({
        "backbone.embeddings.weight": torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
        "lm_head.weight": torch.tensor([[0.0, 5.0], [1.0, 0.0]]),
    }, str(nemo_dir / "model.safetensors"))
    d_nemo = checkpoint_direction(str(nemo_dir), 0)
    assert torch.allclose(d_nemo, torch.tensor([0.0, 1.0]))


def test_spec_taps_covers_nemotron_mixer_and_qwen3_5_prefix():
    s_nemo = CellConfig(
        "ablate_nemo", "ablation", "nemotron", "repo",
        [ExecutionRegime("interactive", ["u1"])],
        [TaskSpec("t1", {"layer": 17, "target": "mixer"}),
         TaskSpec("t2", {"layer": 35, "target": "mixer"})],
        BaselineSpec({"layer": 26, "target": "none"}),
        n_layers=52, warmup=0, n_trials=1,
    )
    assert session.spec_taps(s_nemo) == [
        "model.layers.17.mixer.output",
        "model.layers.35.mixer.output",
    ]

    s_q35 = CellConfig(
        "ablate_q35", "ablation", "qwen3_5", "repo",
        [ExecutionRegime("interactive", ["u1"])],
        [TaskSpec("t1", {"layer": 1, "target": "mlp"}),
         TaskSpec("t2", {"layer": 16, "target": "mlp"})],
        BaselineSpec({"layer": 16, "target": "none"}),
        n_layers=32, warmup=0, n_trials=1,
    )
    assert session.spec_taps(s_q35) == [
        "language_model.model.layers.1.mlp.output",
        "language_model.model.layers.16.mlp.output",
    ]


def test_all_external_backend_cells_registered_for_qwen3_5_and_nemotron(monkeypatch):
    _import_backend_cells(monkeypatch)
    workloads = (
        "logit_lens", "jacobian_lens", "steering", "ablation", "gen_steering",
        "residual_readout", "activation_harvest", "gen_capture", "activation_patching",
    )
    backends = (
        "nnsight_opt", "vllm_lens", "vllm_lens_opt", "interp_engine",
        "vllm_hook", "transformer_lens", "transformer_lens_opt",
    )
    for fam in ("llama", "qwen3_5", "nemotron"):
        for be_name in backends:
            for w in workloads:
                assert get_cell(w, fam, be_name) is not None, (w, fam, be_name)
        for w in ("logit_lens", "steering", "gen_steering", "gen_capture"):
            assert get_cell(w, fam, "vllm_hook_async") is not None, (w, fam, "vllm_hook_async")


def test_vllm_lens_view_paths_create_backend_and_ablation(monkeypatch):
    loaded = _import_backend_cells(monkeypatch, (
        ("backends.vllm-lens.cells", ("vllm_lens",)),
        ("backends.vllm-lens.cells_opt", ("vllm_lens_opt",)),
    ))
    lens_be = importlib.reload(importlib.import_module("backends.vllm-lens.backend"))
    lens_cells = loaded["backends.vllm-lens.cells"]
    lens_opt = loaded["backends.vllm-lens.cells_opt"]

    assert lens_cells._view_paths(PROFILES["llama"]) == ("model.norm", "lm_head.weight")
    assert lens_cells._view_paths(PROFILES["qwen3_5"]) == (
        "language_model.model.norm", "language_model.lm_head.weight",
    )
    assert lens_cells._view_paths(PROFILES["nemotron"]) == ("model.norm_f", "lm_head.weight")

    # create_backend captures head_weight separately and never leaks it into engine_options.
    monkeypatch.setattr(lens_be, "options", lambda: {"tensor_parallel_size": 2})
    for fam, expected_hw in (("nemotron", "lm_head.weight"),
                             ("qwen3_5", "language_model.lm_head.weight")):
        spec = SimpleNamespace(family=fam, vllm_kwargs={})
        be_obj, run = lens_be.create_backend(spec)
        assert be_obj.head_weight == expected_hw
        assert "head_weight" not in be_obj.engine_options
        assert "head_weight" not in run.engine.params

    # Nemotron mixer ablation captures layer - 1 stream and restores it after `layer`.
    hooks = lens_opt._ablation_hooks(PROFILES["nemotron"], 17, 51, "mixer")
    assert len(hooks) == 1 and hooks[0].layer_indices == [16, 17] and hooks[0].pre is False
    ctx16 = SimpleNamespace(layer_idx=16, saved={})
    x_before = torch.tensor([[1.5, -2.5]])
    assert hooks[0].fn(ctx16, x_before) is None
    ctx17 = SimpleNamespace(layer_idx=17, saved=ctx16.saved)
    out17 = hooks[0].fn(ctx17, torch.tensor([[99.0, 99.0]]))
    assert torch.equal(out17, x_before)
    assert ctx17.saved == {}

    with pytest.raises(Unsupported):
        lens_opt._ablation_hooks(PROFILES["nemotron"], 0, 51, "mixer")

    # Qwen3.5 mlp ablation raises clear Unsupported (pre-hook positional args[1] bug vs kwargs).
    with pytest.raises(Unsupported, match="_make_pre_hook"):
        lens_opt._ablation_hooks(PROFILES["qwen3_5"], 1, 31, "mlp")

    # Llama pre-existing behavior stays unchanged.
    llama_mlp = lens_opt._ablation_hooks(PROFILES["llama"], 6, 31, "mlp")
    assert len(llama_mlp) == 1 and llama_mlp[0].layer_indices == [7] and llama_mlp[0].pre is True
    llama_attn = lens_opt._ablation_hooks(PROFILES["llama"], 6, 31, "attn")
    assert len(llama_attn) == 1 and llama_attn[0].layer_indices == [5, 6]


def test_vllm_hook_weights_and_tl_zero_centered_rmsnorm(tmp_path, monkeypatch):
    from safetensors.torch import save_file

    loaded = _import_backend_cells(monkeypatch, (
        ("backends.vllm-hook.cells", ("vllm_hook", "vllm_hook_async")),
        ("backends.transformer-lens-vllm.cells", ("transformer_lens",)),
        ("backends.interp-engine-vllm.cells", ("interp_engine",)),
    ))
    hook_cells = loaded["backends.vllm-hook.cells"]
    tl_cells = loaded["backends.transformer-lens-vllm.cells"]
    ie_cells = loaded["backends.interp-engine-vllm.cells"]

    assert hook_cells._blocks_prefix(PROFILES["qwen3_5"]) == "language_model.model.layers"
    assert hook_cells._blocks_prefix(PROFILES["nemotron"]) == "model.layers"

    q35_repo = tmp_path / "q35_ckpt"
    q35_repo.mkdir()
    save_file({
        "model.language_model.norm.weight": torch.zeros(4),
        "model.language_model.embed_tokens.weight": torch.eye(4),
    }, str(q35_repo / "model.safetensors"))
    m_q35 = SimpleNamespace(repo=str(q35_repo), weights={})
    w_q35 = hook_cells._stored_weights(m_q35, PROFILES["qwen3_5"])
    assert torch.equal(w_q35["norm"], torch.zeros(4))
    assert torch.equal(w_q35["unembed"], torch.eye(4))

    nemo_repo = tmp_path / "nemo_ckpt"
    nemo_repo.mkdir()
    save_file({
        "backbone.norm_f.weight": torch.full((4,), 2.0),
        "backbone.embeddings.weight": torch.zeros(4, 4),
        "lm_head.weight": torch.eye(4),
    }, str(nemo_repo / "model.safetensors"))
    m_nemo = SimpleNamespace(repo=str(nemo_repo), weights={})
    w_nemo = hook_cells._stored_weights(m_nemo, PROFILES["nemotron"])
    assert torch.equal(w_nemo["norm"], torch.full((4,), 2.0))
    assert torch.equal(w_nemo["unembed"], torch.eye(4))

    # TransformerLens `_lens_logits` on CPU applies `+1.0` zero-centered RMSNorm for qwen3_5.
    tl_model = SimpleNamespace(
        weights={},
        config=SimpleNamespace(text_config=SimpleNamespace(vocab_size=4, rms_norm_eps=1e-6)),
        bridge=SimpleNamespace(_driver=SimpleNamespace(
            _unembed=None,
            get_param=lambda name: {
                "language_model.model.norm.weight": torch.zeros(4),
                "language_model.lm_head.weight": torch.eye(4),
            }.get(name),
        )),
    )
    rows = torch.full((1, 1, 4), 2.0)
    logits_q35 = tl_cells._lens_logits(tl_model, PROFILES["qwen3_5"], rows)
    # With zero weights + 1.0 offset, RMSNorm(full(2.0)) == ones(4), times eye(4) -> ones.
    assert torch.allclose(logits_q35, torch.ones(1, 1, 4), atol=1e-5)

    # Nemotron mixer ablation on both interp_engine and transformer_lens raises clean Unsupported.
    with pytest.raises(Unsupported):
        ie_cells.ablation(None, None, PROFILES["nemotron"], ["p"], layer=17, target="mixer")
    with pytest.raises(Unsupported):
        tl_cells.ablation(None, SimpleNamespace(n_layers=52), PROFILES["nemotron"], ["p"],
                          layer=17, target="mixer")
