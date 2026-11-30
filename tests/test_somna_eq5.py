"""SOMNA EQ5 harness and EQ1-EQ3 runner (scripts/somna_eq5.py, scripts/run_somna_baselines.py):
the measurement plan, the TPOT and pollution arithmetic, container isolation and the fairness
check. No GPU."""
import importlib.util
import json
from pathlib import Path

import pytest

from isb.suites import SUITES, Suite

ROOT = Path(__file__).resolve().parents[1]


def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


eq5 = _script("somna_eq5")
runner = _script("run_somna_baselines")


def test_tap_layers_are_the_first_k_and_all_is_every_layer():
    assert eq5.tap_layers(0, 40) == [] and eq5.tap_layers(4, 40) == [0, 1, 2, 3]
    assert eq5.tap_layers("all", 40) == list(range(40))
    with pytest.raises(ValueError):
        eq5.tap_layers(41, 40)


def test_plan_sweeps_every_tap_count_beside_both_vllm_modes_and_every_prefix_engine():
    plan = eq5.points("llama3.1-8b")
    json.dumps(plan)                                          # each point crosses into a container
    taps = [p for p in plan if p["part"] == "taps"]
    assert [p.get("taps") for p in taps if p["engine"] == "somna-taps"] == [0, 1, 2, 4, 8, "all"]
    assert {p["engine"] for p in taps} == {"vllm", "vllm-eager", "somna-taps"}
    assert all(p["batch_sizes"] == [1, 16] for p in taps)
    prefix = {p["engine"]: p for p in plan if p["part"] == "prefix"}
    assert set(prefix) == {"somna-cache-off", "somna-salted", "somna-unsalted", "vllm-cache-on"}
    assert prefix["somna-salted"]["probes"] and prefix["somna-unsalted"]["probes"]
    assert not prefix["vllm-cache-on"]["probes"] and not prefix["somna-unsalted"]["rounds"]
    assert prefix["somna-salted"]["layer"] == 16                 # half depth of 32 layers
    assert len({p["name"] for p in plan}) == len(plan)


def test_tpot_counts_only_the_decode_steps_and_pollution_compares_exactly():
    assert eq5.tpot_ms(1.0, 0.37, 64) == pytest.approx(10.0)
    with pytest.raises(ValueError):
        eq5.tpot_ms(1.0, 0.5, 1)
    assert [eq5.hooked_count(f, 20) for f in (0.0, 0.1, 0.5)] == [0, 2, 10]
    ref = [([1, 2], [-0.5, -0.25]), ([3, 4], [-1.0, -2.0])]
    assert eq5.pollution(ref, [([1, 2], [-0.5, -0.25]), ([3, 4], [-1.0, -2.0])]) == 0.0
    # a logprob that moved while the tokens held still counts
    assert eq5.pollution(ref, [([1, 2], [-0.5, -0.26]), ([3, 4], [-1.0, -2.0])]) == 50.0


def test_each_point_runs_in_its_own_container_on_one_gpu(tmp_path):
    argv = eq5.docker_argv("isb-nnsight-vllm-paper:local", "3", tmp_path, "{}", "p.json")
    assert argv[:3] == ["docker", "run", "--rm"]
    assert argv[argv.index("--gpus") + 1] == "device=3"
    assert f"{ROOT}:/workspace:ro" in argv and f"{tmp_path.resolve()}:/output" in argv
    tail = argv[argv.index("isb-nnsight-vllm-paper:local"):]
    assert tail[1:3] == ["scripts/somna_eq5.py", "point"]


def test_runner_orders_baselines_first_and_reruns_the_reference_for_the_paper_phase():
    suite = Suite("x", entries=(), backends=(
        "nnsight-vllm/paper/opt/taps", "nnsight-hf/0-8-1", "vllm-plain/0-33-0",
        "nnsight-vllm/paper"), reference="nnsight-hf/0-8-1")
    everything, ref = runner.phase_backends(suite, "all")
    assert everything == ["nnsight-hf/0-8-1", "vllm-plain/0-33-0", "nnsight-vllm/paper/opt/taps",
                          "nnsight-vllm/paper"] and ref == "nnsight-hf/0-8-1"
    assert runner.phase_backends(suite, "baselines")[0] == ["nnsight-hf/0-8-1", "vllm-plain/0-33-0"]
    assert runner.phase_backends(suite, "paper")[0] == [
        "nnsight-hf/0-8-1", "nnsight-vllm/paper/opt/taps", "nnsight-vllm/paper"]


def test_every_eq1_to_eq3_config_is_bf16_without_prefix_caching():
    names = runner.somna_suites([1, 2, 3])
    assert names and all(n.startswith(("somna-eq1-", "somna-eq2-", "somna-eq3-")) for n in names)
    assert runner.fairness_violations({b for n in names for b in SUITES[n].backends}) == []
    assert runner.fairness_violations(["nnsight-vllm/paper/fp32"]) == [
        "nnsight-vllm/paper/fp32: dtype float32"]
