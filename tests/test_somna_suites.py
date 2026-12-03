"""The SOMNA evaluation's rows and suites: the mid-layer and layer-count selectors, the cells'
`layers` form, and what each `somna-eq*` suite expands to (isb/suites.py)."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from isb.jobs.layout import config  # noqa: E402
from isb.methodologies.gen_capture import _newest  # noqa: E402
from isb.methodologies.gen_steering import _steer_step  # noqa: E402
from isb.suites import SUITES, _GEN_RATES, _READ_RATES, suite_cases  # noqa: E402
from isb.sweep.spec import (FirstLayers, MidContiguousLayers, NotApplicable,  # noqa: E402
                            instantiate, stratified)
from isb.workloads import WORKLOADS  # noqa: E402

MID = "4 contiguous mid layers, all valid tokens"


def test_mid_contiguous_layers_centre_on_half_depth():
    four = MidContiguousLayers(4)
    assert four.resolve(32) == [14, 15, 16, 17]
    assert four.resolve(80) == [38, 39, 40, 41]
    assert four.resolve(126) == [61, 62, 63, 64]
    assert MidContiguousLayers(1).resolve(12) == [6] and MidContiguousLayers(3).resolve(7) == [2, 3, 4]
    with pytest.raises(NotApplicable):
        four.resolve(3)
    with pytest.raises(ValueError):
        MidContiguousLayers(0)
    spec, _ = instantiate(WORKLOADS["activation_harvest"], "llama3.1-70b")
    (row,) = [t for t in spec.tasks if t.label == MID]
    assert row.params == {"layers": [38, 39, 40, 41], "export": True}


def test_layer_count_rows_resolve_to_one_four_sixteen_and_every_layer():
    def counts(workload, model):
        spec, skipped = instantiate(WORKLOADS[workload], model)
        return [len(t.params["layers"]) for t in spec.tasks], skipped

    for workload in ("logit_lens_layers", "gen_readout_layers"):
        assert counts(workload, "llama3.1-8b") == ([1, 4, 16, 32], [])
    # a write leaves the final (readout) layer unedited
    assert counts("gen_steering_layers", "llama3.1-8b") == ([1, 4, 16, 31], [])
    harvest, _ = counts("activation_harvest_layers", "llama3.1-8b")
    assert {1, 4, 16, 32} <= set(harvest)
    # a model shallower than a row's count cannot express it: reported, not clipped
    kept, skipped = counts("logit_lens_layers", "gpt2")
    assert kept == [1, 4, 12] and [s["label"] for s in skipped] == ["first 16 layers, last token"]
    with pytest.raises(NotApplicable):
        FirstLayers(count=16).resolve(12)
    # a count above the layers a write may touch is refused, never cut to fewer layers
    with pytest.raises(NotApplicable):
        FirstLayers(count=16, below_final=True).resolve(12)
    with pytest.raises(NotApplicable):
        FirstLayers(count=12, below_final=True).resolve(12)
    assert FirstLayers(count=11, below_final=True).resolve(12) == list(range(11))
    assert FirstLayers(1.0, below_final=True).resolve(12) == list(range(11))    # a fraction is capped
    assert FirstLayers(1.0).resolve(12) == list(range(12))
    for workload in ("gen_steering_layers", "gen_readout_layers"):
        spec, _ = instantiate(WORKLOADS[workload], "llama3.1-8b")
        assert [r.new_tokens for r in spec.regimes] == [64]


class _Block:
    def __init__(self, output):
        self.output = output


class _Last:
    def last(self, t):
        return t[:, -1, :]


def test_decode_cells_write_and_read_every_listed_layer():
    direction = torch.tensor([0.0, 1.0, 0.0, 0.0])
    blocks = [_Block(torch.ones(2, 3, 4) * (i + 1)) for i in range(4)]
    _steer_step(blocks, None, layer=None, layers=[0, 2], direction=direction, alpha=6.0,
                copies={}, scale_by="token_norm")
    # alpha / 2 at each listed layer, times each token's norm (2 at layer 0, 6 at layer 2)
    assert torch.allclose(blocks[0].output[..., 1], torch.full((2, 3), 1.0 + 3.0 * 2.0))
    assert torch.allclose(blocks[2].output[..., 1], torch.full((2, 3), 3.0 + 3.0 * 6.0))
    assert torch.equal(blocks[1].output, torch.ones(2, 3, 4) * 2)          # unlisted: untouched
    assert torch.equal(blocks[0].output[..., 0], torch.ones(2, 3))

    read = [_Block(torch.arange(24.0).reshape(2, 3, 4) + 100 * i) for i in range(3)]
    one = _newest(_Last(), read, "plain", 1, None)
    assert one.shape == (2, 4) and torch.equal(one, read[1].output[:, -1])
    many = _newest(_Last(), read, "plain", None, [0, 2])
    assert many.shape == (2, 2, 4)                                         # [K, B, d]
    assert torch.equal(many[0], read[0].output[:, -1])
    assert torch.equal(many[1], read[2].output[:, -1])


def _by_name(suite):
    return {s.name: s for s in suite_cases(suite)}


def test_eq1_offline_sweeps_ultrachat_and_wikitext_with_a_stratified_single_unit_regime():
    from isb.data import DataRef, load_data

    chat, _ = load_data(DataRef("ultrachat", 256))
    for size, model in (("8b", "llama3.1-8b"), ("70b", "llama3.1-70b"),
                        ("405b", "llama3.1-405b-fp8")):
        specs = _by_name(f"somna-eq1-offline-{size}")
        assert set(specs) == {f"{w}/{model}@{d}" for w, d in (
            ("gen_steering", "ultrachat"), ("conditional_gen_monitor", "ultrachat"),
            ("logit_lens", "ultrachat"), ("activation_harvest", "wikitext_raw"))}
        for name, spec in specs.items():
            assert [(r.batch_size, len(r.units), r.sampled_from) for r in spec.regimes] == [
                (1, 16, 256), (16, 256, None), (64, 256, None), (256, 256, None)], name
            decodes = name.startswith(("gen_steering", "conditional_gen_monitor"))
            assert {r.new_tokens for r in spec.regimes} == ({64} if decodes else {0}), name
        steer = specs[f"gen_steering/{model}@ultrachat"]
        assert steer.regimes[0].units == stratified(chat, 16) and steer.regimes[3].units == chat
        harvest = specs[f"activation_harvest/{model}@wikitext_raw"]
        assert [t.label for t in harvest.tasks] == [MID]
        assert len(harvest.tasks[0].params["layers"]) == 4


def test_the_monitor_threshold_is_calibrated_on_the_data_a_suite_binds():
    monitor = _by_name("somna-eq1-offline-8b")["conditional_gen_monitor/llama3.1-8b@ultrachat"]
    params = [t.params for t in monitor.tasks] + [
        monitor.baseline.params, monitor.effect.baseline_params, monitor.effect.perturbed_params]
    assert {p["calibrate_on"] for p in params} == {"ultrachat:256"}
    default, _ = instantiate(WORKLOADS["conditional_gen_monitor"], "llama3.1-8b")
    assert {t.params["calibrate_on"] for t in default.tasks} == {"counterfact:32"}
    (branch,) = suite_cases("somna-eq1-branch-70b")
    assert sorted(t.params["trigger_rate"] for t in branch.tasks) == [0.0, 0.5, 1.0]
    assert [(r.batch_size, len(r.units), r.new_tokens) for r in branch.regimes] == [(256, 256, 64)]
    assert {t.params["calibrate_on"] for t in branch.tasks} == {"ultrachat:256"}
    small = _by_name("somna-eq3-tp")["conditional_gen_monitor/llama3.1-70b@ultrachat"]
    assert {t.params["calibrate_on"] for t in small.tasks} == {"ultrachat:32"}


def test_eq1_patching_and_online_suites():
    for size, model in (("8b", "llama3.1-8b"), ("70b", "llama3.1-70b")):
        (spec,) = suite_cases(f"somna-eq1-w4-{size}")
        assert spec.name == f"activation_patching/{model}" and spec.regimes[0].data_name == "mib/ioi"
    assert all("/tp4" in b for b in SUITES["somna-eq1-w4-70b"].backends)
    assert _GEN_RATES == (6, 15, 30, 45, 56) and _READ_RATES == (10, 25, 45, 70, 90)
    for name, spec in _by_name("somna-eq1-online-70b").items():
        reads = name.startswith("logit_lens")
        assert [r.rate for r in spec.regimes] == list(_READ_RATES if reads else _GEN_RATES), name
        assert {(r.data_name, len(r.units), r.new_tokens) for r in spec.regimes} == {
            ("ultrachat", 256, 0 if reads else 64)}, name


def test_eq2_suites_run_eager_engines_at_the_stated_points():
    for name in ("somna-eq2-coalesce", "somna-eq2-k-sweep", "somna-eq2-probes"):
        for backend in SUITES[name].backends:
            options = config(backend).options
            if backend.startswith("vllm-plain"):
                assert options["enforce_eager"] is True, backend
            assert options.get("enforce_eager", True) is not False, backend
            assert "taps" not in options, backend           # nnsight builds eager without taps
            assert options.get("backend") != "vllm-static", backend   # interp-engine's graph mode
            assert "static_points" not in options, backend
    for name in ("somna-eq2-coalesce", "somna-eq2-k-sweep"):
        backends = set(SUITES[name].backends)
        # the trace cells and the installed-edit cells, attached and inline, each with and without
        # coalescing, beside the eager plain engine of their release
        assert {"nnsight-vllm/paper", "nnsight-vllm/paper/no-coalesce", "nnsight-vllm/paper/opt",
                "nnsight-vllm/paper/opt/no-coalesce", "nnsight-vllm/paper/opt/inline",
                "nnsight-vllm/paper/opt/inline/no-coalesce",
                "vllm-plain/0-33-0/eager"} <= backends, name
    for attach, coalesce in ((True, True), (True, False), (False, True), (False, False)):
        name = "paper/opt" + ("" if attach else "/inline") + ("" if coalesce else "/no-coalesce")
        options = config(f"nnsight-vllm/{name}").options
        assert options.get("attach", True) is attach and options.get("coalesce", True) is coalesce
    coalesce = _by_name("somna-eq2-coalesce")
    assert set(coalesce) == {"logit_lens/llama3.1-8b@ultrachat",
                             "activation_harvest/llama3.1-8b@wikitext_raw",
                             "conditional_gen_monitor/llama3.1-8b@ultrachat"}
    for spec in coalesce.values():
        assert [(r.batch_size, len(r.units)) for r in spec.regimes] == [
            (1, 16), (16, 256), (64, 256), (256, 256)]
    monitor = coalesce["conditional_gen_monitor/llama3.1-8b@ultrachat"]
    assert sorted(t.params["trigger_rate"] for t in monitor.tasks) == [0.0, 0.5]

    sweep = suite_cases("somna-eq2-k-sweep")
    assert len(sweep) == 16 and all(len(s.tasks) == 1 for s in sweep)   # one case per row
    counts = {}
    for spec in sweep:
        assert [(r.batch_size, len(r.units)) for r in spec.regimes] == [(256, 256)], spec.name
        counts.setdefault(spec.name.split("/")[0], []).append(len(spec.tasks[0].params["layers"]))
    assert counts == {"logit_lens_layers": [1, 4, 16, 32], "gen_steering_layers": [1, 4, 16, 31],
                      "gen_readout_layers": [1, 4, 16, 32],
                      "activation_harvest_layers": [1, 4, 16, 32]}
    assert {s.regimes[0].new_tokens for s in sweep if s.name.startswith("gen_")} == {64}
    # interp-engine on its eager backend, beside the eager plain engine of the release it runs on
    assert {"interp-engine-vllm/1-14-3", "vllm-plain/0-28-0/eager",
            "nnsight-hf/0-8-1"} <= set(SUITES["somna-eq2-k-sweep"].backends)


def test_eq3_suites_share_32_units_and_64_decode_steps():
    for name in ("somna-eq3-tp", "somna-eq3-ep", "somna-eq3-pp"):
        for case, spec in _by_name(name).items():
            if case.startswith("moe_expert_slice"):
                continue
            source = "wikitext_raw" if case.startswith("activation_harvest") else "ultrachat"
            assert {r.data_name for r in spec.regimes} == {source}, case
            assert max(len(r.units) for r in spec.regimes) == 32, case
            if case.startswith(("gen_steering", "conditional_gen_monitor")):
                assert {r.new_tokens for r in spec.regimes} == {64}, case
