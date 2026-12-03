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
    # what the Compose services give a job: the GPU's CPUs, a named user, the compile threads
    pinned = eq5.docker_argv("i:local", "3", tmp_path, "{}", "p.json", cpuset="24-35,120-131")
    assert pinned[pinned.index("--cpuset-cpus") + 1] == "24-35,120-131"
    assert "USER=isb" in pinned and "TORCHINDUCTOR_COMPILE_THREADS=8" in pinned
    assert "--cpuset-cpus" not in eq5.docker_argv("i:local", "3", tmp_path, "{}", "p.json",
                                                  cpuset="")     # unknown topology: unconfined


def test_every_eq5_engine_shares_one_scheduler_budget_and_the_record_names_the_lens_image():
    assert (eq5._COMMON["max_num_batched_tokens"], eq5._COMMON["max_num_seqs"]) == (16384, 256)
    lens = {"spec": {"engine": "vllm-lens"}}
    assert eq5.sweep_record("paper:t", "lens:t", [lens], []) == {
        "image": "paper:t", "vllm_lens_image": "lens:t", "points": [lens], "failed": []}
    plain = {"spec": {"engine": "vllm"}}
    assert "vllm_lens_image" not in eq5.sweep_record("paper:t", "lens:t", [plain], [])
    assert "image" not in eq5.sweep_record("paper:t", "lens:t", [lens], [], local=True)


def test_the_prefix_parts_adhoc_trace_runs_without_the_installed_edit():
    import ast
    import inspect

    traces = [node for node in ast.walk(ast.parse(inspect.getsource(eq5.run_prefix)))
              if isinstance(node, ast.Call) and ast.unparse(node.func) == "model.trace"]
    assert traces and all(any(k.arg == "edits" and ast.unparse(k.value) == "[]"
                              for k in call.keywords) for call in traces)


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


# ---- the multi-tenant panel and the preemption check -------------------------------------------

preemption = _script("somna_preemption")


def test_mixed_panel_plans_four_engines_and_cycles_distinct_programs():
    plan = {p["engine"]: p for p in eq5.points("llama3.1-8b", ("mixed",))}
    assert set(plan) == {"vllm", "somna-taps", "somna-dynamic", "vllm-lens"}
    for engine, point in plan.items():
        assert point["batch"] == 64 and point["new_tokens"] == 64
        assert point["layers"] == {"steer": 8, "probe": 16, "readout": 24}      # L/4, L/2, 3L/4
        hooks = engine != "vllm"                             # plain vLLM has no hooked tenant
        assert point["fractions"] == ([0.0, 0.1, 0.25, 0.5, 1.0] if hooks else [0.0])
    assert plan["somna-taps"]["programs"] == ["steer", "probe", "readout", "adhoc"]
    assert plan["vllm-lens"]["programs"] == ["steer", "probe", "readout"]
    (ast,) = eq5.points("llama3.1-8b", ("ast",))
    assert ast["new_tokens"] == 64

    programs = plan["somna-taps"]["programs"]
    assert eq5.tenants(0.0, 64, programs) == ["unhooked"] * 64
    quarter = eq5.tenants(0.25, 64, programs)
    assert [i for i, p in enumerate(quarter) if p != "unhooked"] == list(range(0, 64, 4))
    assert [p for p in quarter if p != "unhooked"] == programs * 4
    assert "unhooked" not in eq5.tenants(1.0, 64, programs)
    assert sum(p != "unhooked" for p in eq5.tenants(0.1, 64, programs)) == 6
    with pytest.raises(ValueError):
        eq5.tenants(0.5, 64, [])


def test_each_tenants_stream_stamps_its_own_record_and_the_summary_reads_unhooked_tenants():
    import asyncio
    import types

    class _Engine:
        async def generate(self, prompt, steps):
            for count in range(1, steps + 1):
                await asyncio.sleep(0.002)
                yield types.SimpleNamespace(outputs=[types.SimpleNamespace(token_ids=[0] * count)])

    engine = _Engine()
    eq5.clock_streams(engine)

    async def request(program, steps):
        record = {"program": program, "tokens": 0, "start": eq5.time.perf_counter()}
        eq5._REQUEST.set(record)
        # the stream is consumed in a child task, as nnsight's `generate` drains its requests
        await asyncio.gather(_drain(engine.generate("p", steps)))
        return record

    async def _drain(stream):
        async for _ in stream:
            pass

    async def one_pass():
        start = eq5.time.perf_counter()
        records = await asyncio.gather(request("unhooked", 4), request("steer", 6),
                                       request("unhooked", 4))
        return list(records), eq5.time.perf_counter() - start

    records, wall = asyncio.run(one_pass())
    assert [r["tokens"] for r in records] == [4, 6, 4]       # no stream stamped another's record
    assert all(r["start"] < r["first"] < r["last"] for r in records)

    async def unclocked():
        return [o async for o in engine.generate("p", 2)]
    assert len(asyncio.run(unclocked())) == 2                # no record: passed through

    def record(program, ttft_ms, tpot_ms, tokens=5):
        return {"program": program, "tokens": tokens, "start": 0.0, "first": ttft_ms / 1e3,
                "last": (ttft_ms + tpot_ms * (tokens - 1)) / 1e3}
    passes = [([record("unhooked", 10, 2), record("steer", 500, 90), record("unhooked", 30, 4)], 0.5),
              ([record("unhooked", 20, 3), record("steer", 500, 90), record("unhooked", 40, 5)], 1.0)]
    summary = eq5.tenant_summary(passes)
    assert summary["requests"] == 3 and summary["unhooked_requests"] == 2
    assert summary["unhooked_ttft_p50_ms"] == pytest.approx(20) and summary[
        "unhooked_ttft_p99_ms"] == pytest.approx(40)
    assert summary["unhooked_tpot_p50_ms"] == pytest.approx(3) and summary[
        "unhooked_tpot_p99_ms"] == pytest.approx(5)
    assert summary["throughput_tok_s"] == pytest.approx((15 / 0.5 + 15 / 1.0) / 2)
    hooked_only = eq5.tenant_summary([([record("steer", 5, 1)], 1.0)])
    assert hooked_only["unhooked_ttft_p50_ms"] is None and hooked_only["throughput_tok_s"] == 5.0


def test_the_lens_point_runs_in_the_lens_image(tmp_path, capsys):
    from isb.jobs.layout import config

    assert eq5.main(["sweep", "--parts", "mixed", "--dry-run", "--out", str(tmp_path)]) == 0
    lines = {line.split(":")[0]: line for line in capsys.readouterr().out.splitlines()}
    assert f" {config('vllm-lens/1-3-0').tag} scripts/somna_eq5.py point" in lines["[eq5] mixed-vllm-lens"]
    assert f" {config('nnsight-vllm/paper').tag} scripts/somna_eq5.py point" in lines[
        "[eq5] mixed-somna-taps"]


def test_preemption_check_sizes_the_kv_cache_to_force_a_preemption_and_compares_step_rows(tmp_path):
    import torch

    spec = preemption.plan("llama3.1-8b")
    json.dumps(spec)
    assert (spec["steer_layer"], spec["read_layer"], spec["new_tokens"]) == (16, 24, 64)
    # four 512-token prompts and one of 32 tokens in 16-token blocks, three blocks spare
    assert spec["kv_blocks"] == 4 * 32 + 2 + 3 and preemption.must_preempt(spec)
    assert not preemption.must_preempt({**spec, "kv_blocks": 4 * 36 + 6})    # the whole decode fits

    rows = torch.arange(64 * 4.0).reshape(64, 4)

    def seen(tokens, state, preemptions, latency_ms):
        return {"tokens": tokens, "rows": state, "preemptions": preemptions, "latency_ms": latency_ms}
    reference = seen([1, 2, 3], rows, 0, 100.0)
    good = preemption.verdict(reference, seen([1, 2, 3], rows + 0.5, 2, 340.0), 0.05, steps=64)
    assert good["passed"] and good["contended_preemptions"] == 2 and not good["state_exact"]
    assert good["recovery_overhead_ms"] == pytest.approx(240.0)
    assert good["state_max_relative_diff"] == pytest.approx(0.5 / 255.0)
    # no preemption happened, a token moved, a step's row is missing, or the state drifted
    assert not preemption.verdict(reference, seen([1, 2, 3], rows, 0, 120.0), 0.05, steps=64)["passed"]
    assert not preemption.verdict(reference, seen([1, 2, 4], rows, 1, 120.0), 0.05, steps=64)["passed"]
    short = preemption.verdict(reference, seen([1, 2, 3], rows[:-1], 1, 120.0), 0.05, steps=64)
    assert not short["passed"] and short["steps_saved"] == [64, 63]
    assert not preemption.verdict(reference, seen([1, 2, 3], rows * 2, 1, 120.0), 0.05, steps=64)["passed"]
    assert not preemption.verdict(seen([1, 2, 3], rows, 1, 100.0),
                                  seen([1, 2, 3], rows, 1, 120.0), 0.05, steps=64)["passed"]

    # both requests saved the same wrong number of rows, or a row is not finite
    assert not preemption.verdict(seen([1, 2, 3], rows[:-1], 0, 100.0),
                                  seen([1, 2, 3], rows[:-1], 1, 120.0), 0.05, steps=64)["passed"]
    nan = rows.clone()
    nan[5, 1] = float("nan")
    assert not preemption.verdict(reference, seen([1, 2, 3], nan, 1, 120.0), 0.05, steps=64)["passed"]
    # the check runs on the eager engine and on the tapped one
    assert preemption.ENGINES == {"eager": False, "taps": True}
    assert spec["taps"] is False and preemption.plan("llama3.1-8b", taps=True)["taps"] is True
    assert preemption.main(["run", "--dry-run", "--out", str(tmp_path)]) == 0

    argv = preemption.docker_argv("isb-nnsight-vllm-paper:local", "2", tmp_path, "{}", "p.json")
    tail = argv[argv.index("isb-nnsight-vllm-paper:local"):]
    assert tail[1:3] == ["scripts/somna_preemption.py", "point"]
    assert argv[argv.index("--gpus") + 1] == "device=2"
