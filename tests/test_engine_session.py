"""Multi-experiment single-engine-load sessions: planning, worker lifecycle, log splitting,
scoring and run-directory auditing. Runs strictly on CPU with no Docker/Apptainer daemon or GPU."""
from __future__ import annotations

import io
import json
import subprocess
import sys
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from isb.backends.base import Backend
from isb.jobs import apptainer, contract, local, score, session, worker
from isb.jobs.cli import _recipe, parser
from isb.methodologies import registry
from isb.perf import timing
from isb.protocol import InterventionSpec
from isb.runs import EngineConfig, RunConfig
from isb.suites import cases
from isb.sweep.spec import BaselineSpec, CellConfig, EffectSpec, ExecutionRegime, TaskSpec


def test_session_module_is_torch_free():
    code = ("import isb.jobs.session, isb.jobs.cli, sys; "
            "assert 'torch' not in sys.modules; assert 'nnsight' not in sys.modules")
    subprocess.run([sys.executable, "-c", code], check=True, cwd=local.ROOT)


def test_plan_sessions_collapses_workloads_and_splits_distinct_taps(tmp_path):
    keep = [
        "every layer, last token",
        "add toward ' Rome' at half depth",
        "zero the MLP output at half depth",
        "add toward ' Rome' at half depth, every step, scaled by each token's norm",
    ]
    args = parser().parse_args([
        "run", "--workload", "logit_lens", "steering", "ablation", "gen_steering",
        "--model", "qwen2.5-7b",
        "--backends", "nnsight-vllm/0-8-1", "nnsight-vllm/0-8-1/opt",
        "nnsight-vllm/0-8-1/opt/taps", "vllm-lens/default", "vllm-lens/opt",
        "interp-engine-vllm/static", "nnsight-hf/0-8-1",
        "--reference", "nnsight-hf/0-8-1",
        "--labels", *keep,
    ])
    _, entries, settings = _recipe(args)
    specs, _ = cases(entries, settings["realizations"], labels=args.labels)
    jobs = []
    for idx, spec in enumerate(specs):
        job_dir = tmp_path / "experiments" / f"exp-{idx}"
        exp = contract.prepare(spec, job_dir)
        jobs.append((job_dir, exp, spec))

    plans = session.plan_sessions(jobs, [local.canonical(b) for b in settings["backends"]],
                                  reference="nnsight-hf/0-8-1")
    # Reference runs first so downstream inspection sees reference outputs earliest.
    assert plans[0].backend == "nnsight-hf/0-8-1"
    assert len(plans[0].items) == 4

    by_backend = {}
    for p in plans:
        by_backend.setdefault(p.backend, []).append(len(p.items))

    # Every non-taps backend loads Qwen2.5-7B ONCE across all 4 workloads!
    assert by_backend["nnsight-hf/0-8-1"] == [4]
    assert by_backend["nnsight-vllm/0-8-1"] == [4]
    assert by_backend["nnsight-vllm/0-8-1/opt"] == [4]
    assert by_backend["vllm-lens/default"] == [4]
    assert by_backend["vllm-lens/opt"] == [4]
    assert by_backend["interp-engine-vllm/static"] == [4]

    # On opt/taps: steering (layer 14) and gen_steering (layer 14) share ['model.layers.14.output'],
    # while logit_lens (layers.*.output) and ablation (layers.14.mlp.output) get separate tap sets:
    # 4 workloads -> 3 loads (sizes 1, 2, 1).
    assert sorted(by_backend["nnsight-vllm/0-8-1/opt/taps"]) == [1, 1, 2]

    # Image grouping keeps vllm-lens/default and vllm-lens/opt back-to-back.
    backends_order = [p.backend for p in plans]
    assert abs(backends_order.index("vllm-lens/default") - backends_order.index("vllm-lens/opt")) == 1

    # --no-share-engine falls back to 1 container per (experiment, backend): 4 * 7 = 28 loads.
    isolated = session.plan_sessions(jobs, [local.canonical(b) for b in settings["backends"]],
                                     reference="nnsight-hf/0-8-1", share=False)
    assert len(isolated) == 28 and all(len(p.items) == 1 for p in isolated)


def test_async_opt_taps_load_one_engine_per_tap_set(tmp_path):
    """The AsyncLLM installed-edit mode declares its taps from the case as the sync one does, so
    cases reading different sites get their own engines; the trace config shares one."""
    from isb.suites import SUITES

    suite = SUITES["somna-eq1-online-70b"]
    specs, _ = cases(suite.entries, suite.realizations)
    jobs = [(tmp_path / f"j{i}", contract.prepare(s, tmp_path / f"j{i}"), s)
            for i, s in enumerate(specs)]
    taps, trace = "nnsight-vllm/paper/async/opt/taps/tp4", "nnsight-vllm/paper/async/tp4"
    assert sorted(s.methodology for s in specs) == ["conditional_gen_monitor", "gen_capture",
                                                    "gen_steering", "logit_lens"]
    # gen_capture and gen_steering both touch the half-depth block output: one engine serves both
    assert len({tuple(session.spec_taps(s)) for s in specs}) == 3
    plans = session.plan_sessions(jobs, [taps, trace])
    assert sorted(len(p.items) for p in plans if p.backend == taps) == [1, 1, 2]
    assert [len(p.items) for p in plans if p.backend == trace] == [4]


def test_vllm_lens_isolates_attention_pattern_qk_hooks(tmp_path):
    s1 = CellConfig("s1", "logit_lens", "gpt2", "repo",
                    [ExecutionRegime("interactive", ["u1"])],
                    [TaskSpec("r1", {"layers": (0,)})], BaselineSpec({}), warmup=0, n_trials=1)
    s2 = CellConfig("s2", "attention_pattern", "gpt2", "repo",
                    [ExecutionRegime("interactive", ["u1"])],
                    [TaskSpec("r1", {"layers": (0,)})], BaselineSpec({}), warmup=0, n_trials=0)
    s3 = CellConfig("s3", "steering", "gpt2", "repo",
                    [ExecutionRegime("interactive", ["u1"])],
                    [TaskSpec("r1", {"layer": 0, "alpha": 1.0})], BaselineSpec({"layer": 0, "alpha": 0.0}),
                    warmup=0, n_trials=1)
    jobs = [(tmp_path / f"j{i}", contract.prepare(s, tmp_path / f"j{i}"), s)
            for i, s in enumerate((s1, s2, s3))]
    plans = session.plan_sessions(jobs, ["vllm-lens/default"])
    # logit_lens + steering share 1 residual-hook engine; attention_pattern runs separately.
    assert sorted(len(p.items) for p in plans) == [1, 2]


def test_worker_session_loads_once_resets_caches_and_isolates_slot_failures(tmp_path, monkeypatch):
    import isb.runs

    method = "session_cpu_fixture"
    backend_name = "fixture-system/default"
    interface = "session-cpu-iface"
    monkeypatch.setenv("ISB_BACKEND", backend_name)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(timing, "force_gc", lambda: None)
    monkeypatch.setattr(isb.runs, "resolve_provenance", lambda run: {
        "engine": {"kind": run.engine.kind, "mode": run.engine.mode},
        "client": {}, "host": {}, "deployment": {}})
    monkeypatch.setattr(registry, "CELLS", dict(registry.CELLS))

    events = []

    @registry.cell(method, family="gpt2", backend=interface)
    def run_cell(be, model, prompts, *, scale=1.0):
        # Populate per-experiment cache inside the experiment; reset_experiment must clear it
        # before the next experiment starts!
        events.append(("cell", scale, dict(model.weights)))
        model.weights["cached_for_this_experiment"] = scale
        return torch.tensor([[2.0 * scale + 1.0, -1.0]]).repeat(len(prompts), 1)

    class SessionFixtureBackend(Backend):
        name = interface

        def __init__(self):
            self.active_edit = None

        def load(self, repo):
            events.append(("load", repo))
            return SimpleNamespace(
                config=SimpleNamespace(_commit_hash="abc123rev"),
                tokenizer=SimpleNamespace(get_vocab=lambda: {"x": 0, "y": 1}),
                weights={},
                transports={"stale": 1},
            )

        def reset_experiment(self, model):
            events.append(("reset_experiment", dict(model.weights)))
            self.active_edit = None
            super().reset_experiment(model)

        def teardown(self, model):
            events.append(("teardown", dict(model.weights)))

    template = InterventionSpec(
        components=("block_output", "lm_head"), operations=("read", "write"),
        mechanisms=("add_scaled",), write_components=("block_output",),
        semantic_params=("scale",))

    specs = [
        CellConfig(f"case-{idx}", method, "gpt2", "test/shared-model",
                   [ExecutionRegime("interactive", ["hello", "world"])],
                   [TaskSpec("row", {"scale": float(idx + 1)})],
                   BaselineSpec({"scale": 0.0}),
                   EffectSpec({"scale": 0.0}, {"scale": float(idx + 1)}),
                   warmup=0, n_trials=1, protocol=template)
        for idx in range(3)
    ]

    session_in = tmp_path / "in"
    session_out = tmp_path / "out"
    experiments = []
    for idx, spec in enumerate(specs):
        exp = contract.prepare(spec, session_in / str(idx), seed=10 + idx)
        experiments.append(exp)
    # Tamper slot 1 inputs to verify slot-level failure isolation!
    (session_in / "1" / "inputs.jsonl").write_text("corrupted\n")
    contract.write_json(session_in / "session.json", {
        "version": session.SESSION_VERSION,
        "slots": [{"slot": str(idx), "experiment_id": exp["id"]}
                  for idx, exp in enumerate(experiments)],
    })

    def create_backend(restored):
        return SessionFixtureBackend(), RunConfig(engine=EngineConfig("vllm", mode="fixture"))

    buf = io.StringIO()
    with redirect_stdout(buf), pytest.raises(ValueError, match="input checksum"):
        worker.main(create_backend, job=session_in, output=session_out)

    # Model loaded ONCE and torn down ONCE across slots 0 and 2!
    assert [e[0] for e in events].count("load") == 1
    assert [e[0] for e in events].count("teardown") == 1
    assert [e[0] for e in events].count("reset_experiment") == 2

    # When slot 2 started (its baseline call runs first at scale=0.0, then its row at scale=3.0),
    # slot 0's `model.weights["cached_for_this_experiment"] == 1.0` had been cleared!
    reset_idx = next(i for i, e in enumerate(events) if e[0] == "reset_experiment")
    slot2_baseline_cell = next(e for e in events[reset_idx:] if e[0] == "cell")
    assert slot2_baseline_cell == ("cell", 0.0, {})
    slot2_task_cell = next(e for e in events[reset_idx:] if e[0] == "cell" and e[1] == 3.0)
    assert slot2_task_cell[2] == {"cached_for_this_experiment": 0.0}

    # Slot 0 and Slot 2 completed cleanly and pass contract validation; Slot 1 recorded its failure.
    res0 = contract.validate_result(session_out / "0", experiments[0], backend_name)
    res2 = contract.validate_result(session_out / "2", experiments[2], backend_name)
    assert res0["status"] == "completed" and res2["status"] == "completed"
    failed1 = json.loads((session_out / "1" / "result.json").read_text())
    assert failed1["status"] == "failed" and "checksum" in failed1["error"]

    # Also verify non-zero torchrun rank (`RANK=1`) executes in lockstep without touching output!
    clean_in = tmp_path / "clean_in"
    clean_out = tmp_path / "clean_out"
    clean_exps = [contract.prepare(s, clean_in / str(i)) for i, s in enumerate(specs[:2])]
    contract.write_json(clean_in / "session.json", {
        "version": session.SESSION_VERSION,
        "slots": [{"slot": str(i), "experiment_id": e["id"]} for i, e in enumerate(clean_exps)],
    })
    events.clear()
    monkeypatch.setenv("RANK", "1")
    worker.main(create_backend, job=clean_in, output=clean_out)
    assert [e[0] for e in events].count("load") == 1
    assert [e[0] for e in events].count("teardown") == 1
    assert not clean_out.exists()


@pytest.mark.parametrize("launcher", ["docker", "apptainer"])
def test_run_session_end_to_end_scores_and_passes_audit(tmp_path, monkeypatch, launcher):
    """End-to-end test: run_session -> split_session_log -> score_run -> audit_run_dir."""
    import isb.runs

    # Import audit_run_dir from scripts/audit_runs.py to prove 100% schema compatibility.
    import importlib.util
    audit_spec = importlib.util.spec_from_file_location(
        "audit_runs", local.ROOT / "scripts" / "audit_runs.py")
    audit_mod = importlib.util.module_from_spec(audit_spec)
    audit_spec.loader.exec_module(audit_mod)

    repo = tmp_path / "repo"
    for sys_name, mode_opt in (("nnsight-hf", "{}"), ("cand-vllm", '{"mode":"fast"}'),
                               ("vllm-plain", '{"enforce_eager":false}')):
        sys_dir = repo / "backends" / sys_name
        sys_dir.mkdir(parents=True)
        (sys_dir / "Dockerfile").write_text("ARG BASE=base:v1\nFROM ${BASE}\nRUN echo ok\n")
        (sys_dir / "compose.yml").write_text(
            "services:\n"
            "  runner:\n"
            "    image: ${ISB_IMAGE:-img:local}\n"
            "    entrypoint: [python3, -m, isb.jobs.entry]\n"
            "    environment:\n"
            "      ISB_BACKEND: ${ISB_BACKEND}\n"
            "      ISB_ENGINE_OPTIONS: ${ISB_ENGINE_OPTIONS}\n"
            "    volumes:\n"
            "      - ${ISB_JOB_DIR}:/job:ro\n"
            "      - ${ISB_OUTPUT_DIR}:/output\n"
        )
        (sys_dir / "configs.yml").write_text(
            f"images: {{base: {{}}}}\nconfigs: {{default: {{image: base, options: {mode_opt}}}}}\n"
        )

    if launcher == "apptainer":
        monkeypatch.setenv("ISB_APPTAINER_DIR", str(tmp_path / "sif-store"))
        for sys_name in ("nnsight-hf", "cand-vllm", "vllm-plain"):
            sif = apptainer.sif_path(repo, f"isb-{sys_name}-base:local")
            sif.parent.mkdir(parents=True, exist_ok=True)
            sif.write_bytes(f"sif-{sys_name}".encode())

    method = "e2e_session_method"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(timing, "force_gc", lambda: None)
    monkeypatch.setattr(local, "gpu_state", lambda gpus: {"0": {"used_mib": 12, "processes": []}})
    monkeypatch.setattr(local, "gpu_clocks", lambda gpus: {"0": {"clocks.sm": "1410"}})
    monkeypatch.setattr(local, "source_identity",
                        lambda root=None: {"commit": "deadbeef", "source_sha256": "cafebabe" * 8})
    monkeypatch.setattr(isb.runs, "resolve_provenance", lambda run: {
        "engine": {"kind": run.engine.kind, "mode": run.engine.mode},
        "client": {}, "host": {}, "deployment": {}})
    monkeypatch.setattr(registry, "CELLS", dict(registry.CELLS))

    @registry.cell(method, family="gpt2", backend="hf_iface")
    @registry.cell(method, family="gpt2", backend="vllm_iface")
    def e2e_cell(be, model, prompts, *, alpha=0.0):
        print(f"cell-trace backend={be.name} alpha={alpha}")
        return torch.tensor([[5.0 * alpha + 1.0, -5.0 * alpha]]).repeat(len(prompts), 1)

    @registry.cell(method, family="gpt2", backend="plain_iface")
    def plain_cell(be, model, prompts, *, alpha=0.0):
        raise registry.Unsupported("plain vLLM runs no intervention")

    class FakeBackend(Backend):
        def __init__(self, iface, engine_kind, mode):
            self.name = iface
            self.engine_kind = engine_kind
            self.mode = mode

        def load(self, model_repo):
            if self.engine_kind == "vllm":
                print("(EngineCore pid=99) INFO Initializing a V1 LLM engine (v0.27.1) with config: "
                      "model='test/m', tensor_parallel_size=1, enforce_eager=False, "
                      "compilation_config={'mode': <CompilationMode.VLLM_COMPILE: 3>, "
                      "'cudagraph_mode': <CUDAGraphMode.FULL_AND_PIECEWISE: (2, 1)>}", flush=True)
            return SimpleNamespace(
                config=SimpleNamespace(_commit_hash="commit40" * 5),
                tokenizer=SimpleNamespace(get_vocab=lambda: {"tok0": 0, "tok1": 1}),
                weights={},
            )

        def plain(self, model, units, *, new_tokens=1):
            return torch.zeros((len(units), 1), dtype=torch.long)

    def make_factory(backend_label):
        if backend_label.startswith("nnsight-hf/"):
            return lambda s: (FakeBackend("hf_iface", "transformers", "eager"),
                              RunConfig(EngineConfig("transformers", mode="eager")))
        if backend_label.startswith("cand-vllm/"):
            return lambda s: (FakeBackend("vllm_iface", "vllm", "cand"),
                              RunConfig(EngineConfig("vllm", mode="cand")))
        return lambda s: (FakeBackend("plain_iface", "vllm", "plain"),
                          RunConfig(EngineConfig("vllm", mode="plain")))

    container_launches = []

    def execute_in_fake_container(env_map, log_handle):
        backend_label = env_map["ISB_BACKEND"]
        container_launches.append(backend_label)
        old_backend = os.environ.get("ISB_BACKEND")
        os.environ["ISB_BACKEND"] = backend_label
        buf = io.StringIO()
        try:
            with redirect_stdout(buf):
                worker.main(make_factory(backend_label),
                            job=Path(env_map["ISB_JOB_DIR"]),
                            output=Path(env_map["ISB_OUTPUT_DIR"]))
        finally:
            if old_backend is None:
                os.environ.pop("ISB_BACKEND", None)
            else:
                os.environ["ISB_BACKEND"] = old_backend
            log_handle.write(buf.getvalue())
            log_handle.flush()
        return 0

    import os
    if launcher == "docker":
        def fake_docker_run(argv, **kwargs):
            if "config" in argv:
                return subprocess.CompletedProcess(argv, 0, json.dumps({"services": {"runner": {}}}))
            if "run" in argv:
                rc = execute_in_fake_container(kwargs["env"], kwargs["stdout"])
                return subprocess.CompletedProcess(argv, rc)
            if "inspect" in argv:
                return subprocess.CompletedProcess(argv, 0, "sha256:fake-docker-img\n")
            return subprocess.CompletedProcess(argv, 0, "")

        monkeypatch.setattr(local.subprocess, "run", fake_docker_run)
    else:
        def fake_apptainer_run(argv, extra_env, log, timeout):
            env_map = {k.removeprefix("APPTAINERENV_"): v for k, v in extra_env.items()}
            binds = [argv[i + 1] for i, a in enumerate(argv) if a == "--bind"]
            for bind in binds:
                host_p, dest_p, *_ = bind.split(":")
                if dest_p == "/job":
                    env_map["ISB_JOB_DIR"] = host_p
                elif dest_p == "/output":
                    env_map["ISB_OUTPUT_DIR"] = host_p
            return execute_in_fake_container(env_map, log)

        monkeypatch.setattr(apptainer, "run", fake_apptainer_run)

    template = InterventionSpec(
        components=("block_output", "lm_head"), operations=("read", "write"),
        mechanisms=("add_scaled",), write_components=("block_output",),
        semantic_params=("alpha",))

    run_dir = tmp_path / "run-2026"
    run_dir.mkdir()
    backends = ["nnsight-hf/default", "cand-vllm/default", "vllm-plain/default"]
    jobs = []
    exp_names = []
    for idx, alpha in enumerate((2.0, 4.0)):
        spec = CellConfig(
            f"w-{idx}", method, "gpt2", "test/m",
            [ExecutionRegime("interactive", ["p1", "p2"])],
            [TaskSpec(f"steer-{idx}", {"alpha": alpha})],
            BaselineSpec({"alpha": 0.0}),
            EffectSpec({"alpha": 0.0}, {"alpha": alpha}),
            warmup=0, n_trials=1, protocol=template)
        exp_dir = run_dir / "experiments" / f"exp{idx}"
        exp = contract.prepare(spec, exp_dir, seed=idx)
        exp_names.append(exp_dir.name)
        jobs.append((exp_dir, exp, spec))

    sessions = session.plan_sessions(jobs, backends, reference="nnsight-hf/default", root=repo)
    assert len(sessions) == 3  # 2 experiments x 3 backends -> ONLY 3 container launches!

    for idx, s in enumerate(sessions):
        recs = local.run_session(s.backend, s.items, run_dir / ".sessions" / f"s-{idx}",
                                 root=repo, launcher=launcher)
        assert all(r["status"] == "completed" for r in recs)
        assert all(set(r["cpuset"]) == {"cpus", "mems"} for r in recs)  # as a single job records

    assert container_launches == ["nnsight-hf/default", "cand-vllm/default", "vllm-plain/default"]
    assert not (run_dir / ".sessions").exists()

    # Verify log splitting: BOTH experiments have the shared vLLM startup header in execution.log,
    # while each experiment's cell trace appears ONLY in its own execution.log!
    log0 = (run_dir / "experiments" / "exp0" / "cand-vllm/default" / "execution.log").read_text()
    log1 = (run_dir / "experiments" / "exp1" / "cand-vllm/default" / "execution.log").read_text()
    assert "Initializing a V1 LLM engine (v0.27.1)" in log0
    assert "Initializing a V1 LLM engine (v0.27.1)" in log1
    assert "alpha=2.0" in log0 and "alpha=4.0" not in log0
    assert "alpha=4.0" in log1 and "alpha=2.0" not in log1

    contract.write_json(run_dir / "plan.json", {
        "version": 1, "suite": None, "backends": backends, "reference": "nnsight-hf/default",
        "comparison": "equivalence", "realizations": "default", "labels": None,
        "gpu": "0", "launcher": launcher, "experiments": exp_names,
        "cases": ["w-0", "w-1"], "not_applicable": [], "status": "completed",
        "share_engine": True, "engine_loads": len(sessions),
    })

    report = score.score_run(run_dir)
    for exp_report in report["experiments"]:
        by_be = {c["backend"]: c for c in exp_report["cells"]}
        assert by_be["cand-vllm/default"]["state"] == "EQUIVALENT"
        assert by_be["cand-vllm/default"]["plain_vllm"] == "vllm-plain/default"
        assert by_be["cand-vllm/default"]["overhead_vs_plain_vllm"] is not None

    errors, warnings, summary = audit_mod.audit_run_dir(run_dir)
    assert errors == [], f"audit errors: {errors}"
    assert warnings == [], f"audit warnings: {warnings}"
    assert summary["jobs"] == 6


def test_phase_profiler_session_shares_single_model_load(tmp_path, monkeypatch):
    import types
    import isb.jobs.entry as entry
    import isb.perf.phase_profiler as pp
    import isb.perf.worker_memory as wm

    monkeypatch.setenv("ISB_BACKEND", "cand-vllm/default")
    monkeypatch.setenv("ISB_ENGINE_OPTIONS", '{"mode":"fast"}')
    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(__version__="0.27.1"))
    monkeypatch.setattr(wm, "allow_callable_rpc", lambda: None)
    monkeypatch.setattr(registry, "CELLS", dict(registry.CELLS))

    method = "pp_session_method"

    @registry.cell(method, family="gpt2", backend="pp_iface")
    def pp_cell(be, model, prompts, *, alpha=1.0):
        return torch.ones((len(prompts), 1))

    lifecycle = []

    class PPBackend(Backend):
        name = "pp_iface"

        def load(self, repo):
            lifecycle.append(("load", repo))
            return SimpleNamespace(weights={"cached": 1})

        def plain(self, model, units, *, new_tokens=1):
            return torch.zeros((len(units), 1))

        def reset_experiment(self, model):
            lifecycle.append(("reset", dict(model.weights)))
            super().reset_experiment(model)

        def teardown(self, model):
            lifecycle.append(("teardown", dict(model.weights)))

    monkeypatch.setattr(entry, "load", lambda name, root=None: (
        lambda spec: (PPBackend(), RunConfig(EngineConfig("vllm"))), None))
    monkeypatch.setattr(pp, "profile_call", lambda prepare, warmup, n_trials: {
        "e2e_wall_ms": 12.5, "uninstrumented_e2e_ms": 12.0,
        "segments_raw_ms": {"engine_outside_spans": 10.0, "hook_dispatch_and_edit": 1.5,
                            "readout_and_host_ipc": 1.0},
    })

    template = InterventionSpec(
        components=("block_output",), operations=("write",),
        mechanisms=("add_scaled",), write_components=("block_output",),
        semantic_params=("alpha",))
    s_in, s_out = tmp_path / "in", tmp_path / "out"
    exps = []
    for idx in range(2):
        spec = CellConfig(f"pp-{idx}", method, "gpt2", "test/m",
                          [ExecutionRegime("interactive", ["u1"])],
                          [TaskSpec("row", {"alpha": float(idx + 1)})],
                          BaselineSpec({"alpha": 0.0}), warmup=0, n_trials=1, protocol=template)
        exps.append(contract.prepare(spec, s_in / str(idx)))
    contract.write_json(s_in / "session.json", {
        "version": session.SESSION_VERSION,
        "slots": [{"slot": str(i), "experiment_id": e["id"]} for i, e in enumerate(exps)],
    })

    pp.main(job=s_in, output=s_out)
    assert [x[0] for x in lifecycle] == ["load", "reset", "teardown"]
    p0 = json.loads((s_out / "0" / "phase_profile.json").read_text())
    p1 = json.loads((s_out / "1" / "phase_profile.json").read_text())
    assert p0["case"] == "pp-0" and "interactive|row" in p0["rows"]
    assert p1["case"] == "pp-1" and "interactive|row" in p1["rows"]


def test_between_calls_restores_grad_enabled_and_hf_methods_guard_no_grad():
    """Regression test: greenlet switches inside `with torch.no_grad():` on HF generate/patch
    previously flipped thread-local grad_enabled=False for subsequent gradient experiments."""
    from isb.backends.hf import HFBackend

    be = HFBackend()
    torch.set_grad_enabled(False)
    try:
        be.between_calls(object())
        assert torch.is_grad_enabled() is True
    finally:
        torch.set_grad_enabled(True)


def test_transformer_lens_auto_position_interventions_and_unembedding_slice(tmp_path):
    """`enable_position_interventions: auto` stays False at 0.85 util outside `positions='last'`
    and isolates `activation_patching(positions='last')` into its own session."""
    from isb.jobs import entry, layout

    s_lens = CellConfig("s1", "logit_lens", "llama", "repo",
                        [ExecutionRegime("interactive", ["u1"])],
                        [TaskSpec("r1", {"layers": (0,)})], BaselineSpec({}), warmup=0, n_trials=1)
    s_steer = CellConfig("s2", "steering", "llama", "repo",
                         [ExecutionRegime("interactive", ["u1"])],
                         [TaskSpec("r1", {"layer": 0, "alpha": 1.0})],
                         BaselineSpec({"layer": 0, "alpha": 0.0}), warmup=0, n_trials=1)
    s_patch_all = CellConfig("s3", "activation_patching", "llama", "repo",
                             [ExecutionRegime("interactive", [("c1", "x1")])],
                             [TaskSpec("r1", {"layer": 0, "patch": True, "positions": "all"})],
                             BaselineSpec({"layer": 0, "patch": False}), warmup=0, n_trials=1)
    s_patch_last = CellConfig("s4", "activation_patching", "llama", "repo",
                              [ExecutionRegime("interactive", [("c1", "x1")])],
                              [TaskSpec("r1", {"layer": 0, "patch": True, "positions": "last"})],
                              BaselineSpec({"layer": 0, "patch": False}), warmup=0, n_trials=1)

    for cfg_name, exp_tp_util in (("transformer-lens-vllm/opt", 0.85),
                                  ("transformer-lens-vllm/opt/tp2", 0.70),
                                  ("transformer-lens-vllm/opt/tp4", 0.55)):
        cfg = layout.config(cfg_name)
        r_lens = session.resolve_transformer_lens_options(cfg.options, s_lens)
        r_last = session.resolve_transformer_lens_options(cfg.options, s_patch_last)
        assert r_lens["enable_position_interventions"] is False
        assert r_lens["gpu_memory_utilization"] == 0.85
        assert "max_model_len" not in r_lens
        assert r_last["enable_position_interventions"] is True
        assert r_last["gpu_memory_utilization"] == exp_tp_util

    jobs = [(tmp_path / f"tl-{i}", contract.prepare(s, tmp_path / f"tl-{i}"), s)
            for i, s in enumerate((s_lens, s_steer, s_patch_all, s_patch_last))]
    plans = session.plan_sessions(jobs, ["transformer-lens-vllm/opt"])
    assert sorted(len(p.items) for p in plans) == [1, 3]

    # Verify `_weight(model, "unembedding")` slices padded vocab columns (`[:vocab_size]`).
    import importlib

    monkeypatch_cells = dict(registry.CELLS)
    try:
        tl_cells = importlib.import_module("backends.transformer-lens-vllm.cells")
    finally:
        registry.CELLS.clear()
        registry.CELLS.update(monkeypatch_cells)
    padded = torch.randn(136, 16, dtype=torch.bfloat16)  # e.g. vocab_size=100 padded to 136
    m_fallback = SimpleNamespace(
        weights={}, config=SimpleNamespace(vocab_size=100),
        bridge=SimpleNamespace(_driver=SimpleNamespace(
            _unembed=None, get_param=lambda name: padded if name == "lm_head.weight" else None)))
    assert tl_cells._weight(m_fallback, "unembedding").shape == (100, 16)

    cached_w = torch.randn(128, 16, dtype=torch.float32)
    m_cached = SimpleNamespace(
        weights={}, config=SimpleNamespace(vocab_size=100),
        bridge=SimpleNamespace(_driver=SimpleNamespace(
            _unembed=(cached_w, None),
            get_param=lambda name: (_ for _ in ()).throw(AssertionError("should use _unembed")))))
    assert tl_cells._weight(m_cached, "unembedding").shape == (100, 16)


def test_interp_engine_timed_logit_lens_uses_worker_topk(monkeypatch):
    """Timed `logit_lens` (`check=False`) calls `decode_residuals_topk(..., top_n=1)` rather than
    shipping `[L*B, vocab]` logits over `decode_residuals`."""
    import importlib
    from importlib import metadata as _meta

    orig_ver = _meta.version
    monkeypatch.setattr(_meta, "version",
                        lambda dist: "1.12.0" if dist == "interp-engine" else orig_ver(dist))
    monkeypatch.setattr(registry, "CELLS", dict(registry.CELLS))
    ie_cells = importlib.import_module("backends.interp-engine-vllm.cells")
    calls = []

    class FakeVLLMModel:
        async def capture(self, row, points, steering_spec=None, rows=None):
            return {p: torch.randn(len(row), 8) for p in points}

        async def decode_residuals_topk(self, residuals, *, top_n):
            calls.append(("topk", tuple(residuals.shape), top_n))
            return torch.arange(residuals.shape[0], dtype=torch.int64).unsqueeze(1), torch.ones(residuals.shape[0], 1)

    class FakeSync:
        model = FakeVLLMModel()

        class runner:
            @staticmethod
            def run(coro):
                import asyncio
                return asyncio.run(coro)

        @staticmethod
        def decode_residuals(residuals):
            calls.append(("full", tuple(residuals.shape)))
            return torch.randn(residuals.shape[0], 32)

    monkeypatch.setitem(sys.modules, "interp_engine", SimpleNamespace(to_address=lambda p: p))
    m = SimpleNamespace(
        n_layers=4, config=SimpleNamespace(hidden_size=8),
        tokenizer=lambda s: {"input_ids": [1, 2, 3]},
        engine=FakeSync(), maps={}, directions={},
    )
    out_timed = ie_cells.logit_lens(None, m, ["a", "b"], layers=[-1, 1], check=False)
    assert out_timed.shape == (2, 2, 1) and out_timed.dtype == torch.int64
    assert calls == [("topk", (4, 8), 1)]

    calls.clear()
    out_check = ie_cells.logit_lens(None, m, ["a", "b"], layers=[-1, 1], check=True)
    assert out_check.shape == (2, 2, 32) and out_check.dtype == torch.float32
    assert calls == [("full", (4, 8))]


def test_generated_tensors_match_requires_step0_and_handles_later_prefix_flip():
    from isb.oracle.checks import generated_tensors_match

    base = torch.randn(8, 16, 32)
    timed = base.to(torch.bfloat16)
    # Unit 10 flips a near-tie greedy token at step 4 and continues a different prefix on steps 4..7.
    checked = base.clone()
    checked[4:, 10, :] = torch.randn(4, 32)
    ok, metrics = generated_tensors_match(timed, checked)
    assert ok is True and 0.9 < metrics["steps_matched"] < 1.0

    # Corrupting step 0 (before any token is sampled — e.g. live buffer overwrite) must fail!
    bad_timed = timed.clone()
    bad_timed[0, :, :] = -bad_timed[0, :, :]
    ok_bad, _ = generated_tensors_match(bad_timed, checked)
    assert ok_bad is False


def test_a_multi_layer_capture_keeps_its_units_on_the_second_to_last_axis():
    """`[steps, K, B, d]`: the per-unit stack joins units on dim -2, cutting to the scored units
    leaves steps and layers whole, and the timed check follows each unit across its layers."""
    from types import SimpleNamespace

    from isb.oracle.checks import generated_tensors_match
    from isb.sweep.execute import _first_rows, _per_unit_stack

    steps, layers, units, d = 64, 32, 256, 8
    full = torch.randn(steps, layers, units, d)
    call = SimpleNamespace(prepare=lambda be, model, chunk, check: lambda: full[:, :, chunk])
    stacked = _per_unit_stack(call, None, None, list(range(units)))
    assert stacked.shape == (steps, layers, units, d) and torch.equal(stacked, full)
    cut = _first_rows(stacked, 16)
    assert cut.shape == (steps, layers, 16, d) and torch.equal(cut, full[:, :, :16])

    timed = cut.to(torch.bfloat16)
    ok, metrics = generated_tensors_match(timed, cut)
    assert ok is True and metrics["steps_matched"] == 1.0
    flipped = cut.clone()                       # unit 5 leaves the prefix at step 3, at one layer
    flipped[3:, 7, 5] = torch.randn(steps - 3, d)
    ok, metrics = generated_tensors_match(timed, flipped)
    assert ok is True and metrics["steps_matched"] == pytest.approx(1 - (steps - 3) / (steps * 16))
    wrong = cut.clone()
    wrong[0, 7, 5] = -wrong[0, 7, 5]            # the prefill row of one layer and unit
    assert generated_tensors_match(timed, wrong)[0] is False
