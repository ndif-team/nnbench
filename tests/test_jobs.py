"""Runner contracts and failure modes; no Docker daemon or inference packages required."""
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from isb.jobs import contract, schema, local
from isb.jobs.cli import _recipe, parser
from isb.suites import cases, parse_data
from isb.jobs.worker import merge_requirements
from isb.sweep.spec import BaselineSpec, CellConfig, ExecutionRegime, TaskSpec


def specimen():
    return CellConfig("tiny", "logit_lens", "gpt2", "test/model",
                      [ExecutionRegime("interactive", ["one", "two"])],
                      [({"layers": (1, 2)}, "layers")], BaselineSpec({}), warmup=0, n_trials=1)


def completed(output, experiment, backend):
    (output / "result.pt").write_bytes(b"a tensor artifact")
    contract.write_json(output / "result.json", {
        "version": schema.WIRE_VERSION, "status": "completed", "backend": backend,
        "experiment_id": experiment["id"], "inputs_sha256": experiment["inputs_sha256"],
        "outputs_sha256": contract.file_digest(output / "result.pt"),
        "cells": [{"regime": w, "label": label, "state": "RAN"}
                  for w, label in sorted(contract.expected_cells(experiment))],
    })


def test_inputs_roundtrip_preserves_pairs_and_dataset_level_work(tmp_path):
    units = [("clean", "corrupt", ("right", "wrong")), ("c2", "b2", ("r2", "w2"))]
    spec = replace(specimen(), regimes=[ExecutionRegime("interactive", units, aggregate=False)])
    experiment = contract.prepare(spec, tmp_path / "job", seed=8)
    restored, reread = contract.restore_spec(tmp_path / "job")
    assert restored == spec
    assert reread == experiment
    assert not restored.regimes[0].aggregate


def test_wire_record_is_the_spec_as_written(tmp_path):
    from isb.protocol import InterventionSpec

    template = InterventionSpec(semantic_params=("layer",), realization_params=("mode",))
    spec = CellConfig("custom", "custom", "gpt2", "repo",
                      [ExecutionRegime("generation", [("clean", "corrupt")], new_tokens=5,
                                       aggregate=False, data_knobs={"layer": 3})],
                      [TaskSpec("case", {"layer": 4, "mode": "replace"})], BaselineSpec({}),
                      protocol=template)
    experiment = contract.prepare(spec, tmp_path / "job")
    wire = contract.wire_spec(experiment)
    assert wire["tasks"] == [{"label": "case", "params": {"layer": 4, "mode": "replace"}}]
    assert wire["protocol"]["semantic_params"] == ("layer",)
    assert contract.expected_cells(experiment) == {("generation", "case")}
    restored, _ = contract.restore_spec(tmp_path / "job")
    assert restored == spec
    changed = replace(spec, protocol=replace(template, components=("block_output",)))
    assert contract.prepare(changed, tmp_path / "changed")["id"] != experiment["id"]


def test_legacy_descriptor_without_write_targets_restores_without_guessing(tmp_path):
    from isb.protocol import InterventionSpec

    template = InterventionSpec(components=("attention_premix",), operations=("read", "write"),
                                write_components=("attention_premix",), semantic_params=("layers",))
    spec = replace(specimen(), protocol=template)
    experiment = contract.prepare(spec, tmp_path / "job")
    old_template = experiment["spec"]["protocol"]
    old_template.pop("write_components")
    old_template["components"] = contract.pack(("attention_value",))
    experiment.pop("id")
    experiment["id"] = contract.digest(contract.canonical(experiment))
    contract.write_json(tmp_path / "job" / "experiment.json", experiment)
    restored, original = contract.restore_spec(tmp_path / "job")
    assert restored.protocol.components == ("attention_premix",)
    assert restored.protocol.required_capabilities() is None
    assert original == experiment


def test_explicit_protocol_opt_out_roundtrips_and_is_identity_covered(tmp_path):
    spec = replace(specimen(), methodology="custom", protocol=None,
                   protocol_absence_reason="Experimental custom method")
    experiment = contract.prepare(spec, tmp_path / "job")
    assert contract.wire_spec(experiment)["protocol_absence_reason"] == "Experimental custom method"
    assert contract.restore_spec(tmp_path / "job")[0] == spec
    changed = replace(spec, protocol_absence_reason="Revised explanation")
    assert contract.prepare(changed, tmp_path / "changed")["id"] != experiment["id"]


def test_undescribed_custom_method_without_reason_is_rejected_on_restore(tmp_path):
    spec = replace(specimen(), methodology="custom", protocol=None,
                   protocol_absence_reason="fixture")
    experiment = contract.prepare(spec, tmp_path / "job")
    experiment["spec"]["protocol_absence_reason"] = None
    experiment.pop("id")
    experiment["id"] = contract.digest(contract.canonical(experiment))
    contract.write_json(tmp_path / "job" / "experiment.json", experiment)
    with pytest.raises(ValueError, match="requires a protocol descriptor"):
        contract.restore_spec(tmp_path / "job")


def test_prepare_rechecks_protocol_coverage_after_spec_edit(tmp_path):
    spec = specimen()
    spec.protocol = None
    with pytest.raises(ValueError, match="requires a protocol"):
        contract.prepare(spec, tmp_path / "job")
    assert not (tmp_path / "job").exists()


def test_container_worker_preserves_case_requirements_and_backend_identity(tmp_path, monkeypatch):
    import torch
    from types import SimpleNamespace
    import isb.runs
    import isb.sweep.execute as execute
    from isb.jobs import worker
    from isb.runs import EngineConfig, RunConfig

    spec = CellConfig("das", "das", "gpt2", "repo",
                      [ExecutionRegime("interactive", [("clean", "corrupt")], aggregate=False)],
                      [({"train": 0}, "apply"), ({"train": 24}, "train")], BaselineSpec({"train": 0}),
                      warmup=0, n_trials=1)
    experiment = contract.prepare(spec, tmp_path / "job")
    seen = []

    class Backend:
        def discard_exports(self, model):
            pass

        def between_calls(self, model):
            pass

        name = "custom-interface"

        def load(self, repo):
            return SimpleNamespace(config=SimpleNamespace(_commit_hash="revision"),
                                   tokenizer=SimpleNamespace(get_vocab=lambda: {"a": 0, "b": 1}))

        def teardown(self, model):
            seen.append("teardown")

    def get_cell(method, family, interface):
        assert interface == "custom-interface"
        def cell(be, model, prompts, **params):
            seen.append(params["train"])
            return torch.ones(1, 2)
        return cell

    def forbidden(*args, **kwargs):
        raise AssertionError("worker must use the container-supplied backend")

    monkeypatch.setenv("ISB_BACKEND", "independent-package")
    monkeypatch.setattr(execute, "get_cell", get_cell)
    monkeypatch.setattr(execute, "make_backend", forbidden)
    monkeypatch.setattr(isb.runs, "resolve_provenance", lambda run: {})
    worker.main(lambda restored: (Backend(), RunConfig(engine=EngineConfig("transformers"))),
                job=tmp_path / "job", output=tmp_path / "output")
    result = contract.validate_result(tmp_path / "output", experiment, "independent-package")
    assert 0 in seen and 24 in seen and seen[-1] == "teardown"
    cells = {cell["label"]: cell for cell in result["cells"]}
    assert all(cell["state"] == "RAN" for cell in cells.values())
    assert cells["apply"]["semantics"] == {"train": 0}
    assert cells["train"]["semantics"] == {"train": 24}
    prov = result["provenance"]
    assert prov["model_identity"]["revision"] == "revision"
    coords = prov["coordinates"]
    assert coords["interface"] == "custom-interface"
    assert coords["protocol"]["mechanisms"] == ["swap"]
    assert [case["label"] for case in coords["cases"]] == ["apply", "train"]


def test_identity_changes_with_count_params_and_seed(tmp_path):
    spec = specimen()
    variants = [spec, replace(spec, regimes=[ExecutionRegime("interactive", ["one"])]),
                replace(spec, tasks=[({"layers": [3]}, "layers")])]
    identities = {contract.prepare(s, tmp_path / str(i))["id"] for i, s in enumerate(variants)}
    identities.add(contract.prepare(spec, tmp_path / "seed", seed=1)["id"])
    assert len(identities) == 4


def test_experiment_integrity_and_no_overwrite(tmp_path):
    directory = tmp_path / "job"
    contract.prepare(specimen(), directory)
    with pytest.raises(FileExistsError):
        contract.prepare(specimen(), directory)
    (directory / "inputs.jsonl").write_text("tampered\n")
    with pytest.raises(ValueError, match="input checksum"):
        contract.read_experiment(directory)


@pytest.mark.parametrize("change", [
    {"regimes": [ExecutionRegime("interactive", [])]},
    {"regimes": [ExecutionRegime("interactive", ["a"]), ExecutionRegime("interactive", ["b"])]},
    {"tasks": [({}, "same"), ({}, "same")]}, {"n_trials": -1},
])
def test_reject_ambiguous_or_empty_experiment(tmp_path, change):
    with pytest.raises(ValueError):
        contract.prepare(replace(specimen(), **change), tmp_path / "job")


def test_result_must_account_for_all_cells_and_match_inputs(tmp_path):
    experiment = contract.prepare(specimen(), tmp_path / "job")
    output = tmp_path / "output"
    output.mkdir()
    completed(output, experiment, "example")
    assert contract.validate_result(output, experiment, "example")["status"] == "completed"
    with pytest.raises(ValueError):
        contract.validate_result(output, experiment, "different")
    result = json.loads((output / "result.json").read_text())
    result["cells"] = []
    contract.write_json(output / "result.json", result)
    with pytest.raises(ValueError, match="every requested cell"):
        contract.validate_result(output, experiment, "example")
    completed(output, experiment, "example")
    (output / "result.pt").write_bytes(b"partial")
    with pytest.raises(ValueError, match="corrupted"):
        contract.validate_result(output, experiment, "example")


def test_discovery_is_the_catalog_and_rejects_escape(tmp_path):
    system = tmp_path / "backends" / "third-party"
    system.mkdir(parents=True)
    (system / "compose.yml").write_text("services: {runner: {image: example}}")
    (system / "configs.yml").write_text("images: {base: {ENGINE: v1}}\n"
                                        "configs: {default: {image: base, options: {}}, "
                                        "tuned/deep: {image: base, options: {k: 1}, gpus: 2}}\n")
    (tmp_path / "backends" / "stray").mkdir()                      # no configs.yml: not a system
    assert local.discover(tmp_path) == ["third-party/default", "third-party/tuned/deep"]
    assert local.compose_file("third-party/default", tmp_path) == system / "compose.yml"
    assert local.canonical("third-party", tmp_path) == "third-party/default"
    chosen = local.config("third-party/tuned/deep", tmp_path)
    assert chosen.tag == "isb-third-party-base:local" and chosen.build_args == {"ENGINE": "v1"}
    assert chosen.options == {"k": 1} and chosen.gpus == 2 and chosen.ranks == 1
    for name in ("../third-party/default", "/tmp", "missing/default", "third-party/child",
                 "third-party/../third-party/default", "stray", ""):
        with pytest.raises(ValueError):
            local.config(name, tmp_path)


@pytest.fixture
def fake_docker(tmp_path, monkeypatch):
    system = tmp_path / "backends" / "third-party"
    system.mkdir(parents=True)
    (system / "compose.yml").write_text("services: {runner: {image: ${ISB_IMAGE}}}")
    (system / "configs.yml").write_text("images: {base: {}}\n"
                                        "configs: {default: {image: base, options: {}}}\n")
    experiment = contract.prepare(specimen(), tmp_path / "job")
    calls = []
    behavior = {"kind": "success"}

    def run(argv, **kwargs):
        calls.append(argv)
        if "config" in argv:
            return subprocess.CompletedProcess(argv, 0, json.dumps({"services": {"runner": {}}}))
        if "run" in argv:
            if behavior["kind"] == "timeout":
                raise subprocess.TimeoutExpired(argv, 1)
            if behavior["kind"] == "cancel":
                raise KeyboardInterrupt
            if behavior["kind"] == "crash":
                return subprocess.CompletedProcess(argv, 17)
            if behavior["kind"] != "missing":
                completed(Path(kwargs["env"]["ISB_OUTPUT_DIR"]), experiment, "third-party/default")
        if "inspect" in argv:
            return subprocess.CompletedProcess(argv, 0, "sha256:actual-image\n")
        return subprocess.CompletedProcess(argv, 0, "")

    monkeypatch.setattr(local.subprocess, "run", run)
    return experiment, calls, behavior


@pytest.mark.parametrize("kind,status", [("success", "completed"), ("missing", "failed"),
                                        ("timeout", "failed"), ("crash", "failed")])
def test_lifecycle_always_cleans_and_validates(tmp_path, fake_docker, kind, status):
    experiment, calls, behavior = fake_docker
    behavior["kind"] = kind
    record = local.run_job("third-party/default", tmp_path / "job", experiment, tmp_path / "output", root=tmp_path)
    assert record["status"] == status
    assert record["image_id"] == "sha256:actual-image"
    launch = next(cmd for cmd in calls if "run" in cmd)
    assert launch[-1] == "runner"
    assert any("down" in cmd for cmd in calls)
    assert not any("--volumes" in cmd for cmd in calls)
    assert json.loads((tmp_path / "output" / "execution.json").read_text())["status"] == status


@pytest.mark.parametrize("locked", [True, False])
def test_the_execution_record_says_whether_the_timed_lock_was_on(tmp_path, fake_docker, monkeypatch,
                                                                 locked):
    experiment, _, _ = fake_docker
    monkeypatch.setenv("ISB_TIMED_LOCK_PATH", "/stale")           # only ISB_TIMED_LOCK turns it on
    if locked:
        monkeypatch.setenv("ISB_TIMED_LOCK", str(tmp_path / "timed.lock"))
    else:
        monkeypatch.delenv("ISB_TIMED_LOCK", raising=False)
    record = local.run_job("third-party/default", tmp_path / "job", experiment, tmp_path / "output", root=tmp_path)
    assert record["timed_lock"] is locked
    assert json.loads((tmp_path / "output" / "execution.json").read_text())["timed_lock"] is locked
    # a session of several jobs records it on each of them
    second = contract.prepare(replace(specimen(), name="tiny-two"), tmp_path / "job-two")
    items = [(tmp_path / "job", experiment, tmp_path / "session-a"),
             (tmp_path / "job-two", second, tmp_path / "session-b")]
    records = local.run_session("third-party/default", items, tmp_path / "session", root=tmp_path)
    assert [r["timed_lock"] for r in records] == [locked, locked]
    for _, _, output in items:
        assert json.loads((output / "execution.json").read_text())["timed_lock"] is locked


def test_cancel_cleans_before_propagating(tmp_path, fake_docker):
    experiment, calls, behavior = fake_docker
    behavior["kind"] = "cancel"
    with pytest.raises(KeyboardInterrupt):
        local.run_job("third-party/default", tmp_path / "job", experiment, tmp_path / "output", root=tmp_path)
    assert any("down" in cmd for cmd in calls)
    assert json.loads((tmp_path / "output" / "execution.json").read_text())["status"] == "cancelled"


def test_source_changes_invalidate_a_completed_container(tmp_path, fake_docker, monkeypatch):
    experiment, calls, _ = fake_docker
    identities = iter([{"source_sha256": "before"}, {"source_sha256": "after"}])
    monkeypatch.setattr(local, "source_identity", lambda root: next(identities))
    record = local.run_job("third-party/default", tmp_path / "job", experiment, tmp_path / "output", root=tmp_path)
    assert record["status"] == "failed"
    assert "source changed" in record["error"]
    assert any("down" in cmd for cmd in calls)


@pytest.mark.parametrize("service", [{"ports": ["6677:6677"]}, {"container_name": "shared"},
                                     {"network_mode": "host"}])
def test_backend_services_must_be_job_isolated(tmp_path, fake_docker, monkeypatch, service):
    monkeypatch.setattr(local.subprocess, "run", lambda cmd, **kw:
                        subprocess.CompletedProcess(cmd, 0, json.dumps({"services": {"runner": service}})))
    with pytest.raises(ValueError):
        local.configuration("third-party/default", tmp_path)


def test_launcher_and_definitions_do_not_import_torch():
    code = ("import isb.jobs.cli, isb.workloads, isb.models, isb.suites, sys; "
            "assert 'torch' not in sys.modules; assert 'nnsight' not in sys.modules")
    subprocess.run([sys.executable, "-c", code], check=True, cwd=local.ROOT)


def test_requirement_conflicts_are_not_silent():
    assert merge_requirements({"x": 1}, {"y": 2}) == {"x": 1, "y": 2}
    with pytest.raises(ValueError, match="conflicts"):
        merge_requirements({"x": 1}, {"x": 2})


def test_cli_uses_names_and_rejects_nonpositive_counts():
    args = parser().parse_args(["run", "--workload", "logit_lens", "--model", "gpt2",
                                "--backends", "third-party"])
    assert args.backends == ["third-party"]
    with pytest.raises(ValueError, match="positive"):
        parse_data("factual:0")


def test_cli_suite_settings_and_overrides():
    args = parser().parse_args(["run", "--suite", "cross-system", "--backends", "nnsight-hf/default",
                                "--realizations", "all"])
    suite, entries, settings = _recipe(args)
    assert suite == "cross-system" and settings["backends"] == ["nnsight-hf/default"]
    assert settings["realizations"] == "all" and settings["reference"] == "nnsight-hf/default"
    specs, skipped = cases(entries, settings["realizations"])
    assert {s.name for s in specs} == {f"{w}/qwen2.5-7b" for w in (
        "logit_lens", "steering", "ablation", "gen_steering", "activation_patching",
        "activation_harvest", "gen_capture")}
    assert all(s.realizations == "all" for s in specs)
    _, entries, _ = _recipe(parser().parse_args(["run", "--suite", "cross-system", "--workload", "steering"]))
    assert [s.name for s in cases(entries)[0]] == ["steering/qwen2.5-7b"]
    with pytest.raises(ValueError, match="no case"):
        _recipe(parser().parse_args(["run", "--suite", "smoke", "--model", "qwen2.5-7b"]))
    with pytest.raises(ValueError, match="--backends"):
        _recipe(parser().parse_args(["run", "--workload", "steering", "--model", "gpt2"]))


def test_cli_labels_keep_only_the_listed_rows():
    run = ["run", "--suite", "nnsight-load-open", "--model", "qwen2.5-7b"]
    keep = ["add toward ' Rome' at half depth", "every layer, last token",
            "half depth residual stream, every decode step",
            "add toward ' Rome' at half depth, every step, scaled by each token's norm"]
    _, entries, settings = _recipe(parser().parse_args(run))
    full = {s.name: s for s in cases(entries, settings["realizations"])[0]}
    args = parser().parse_args([*run, "--labels", *keep])
    specs, _ = cases(entries, settings["realizations"], labels=args.labels)
    assert {s.name for s in specs} == set(full)
    for spec in specs:
        assert len(spec.tasks) == 1 and spec.tasks[0].label in keep
        assert spec.tasks[0] in full[spec.name].tasks
        # the baseline, effect check and regimes are not rows and stay
        assert (spec.baseline, spec.effect, spec.regimes) == (
            full[spec.name].baseline, full[spec.name].effect, full[spec.name].regimes)
    with pytest.raises(ValueError, match="keeps no row of logit_lens"):
        cases(entries, settings["realizations"], labels=keep[:1] + keep[2:])
    with pytest.raises(ValueError, match="no case has"):
        cases(entries, settings["realizations"], labels=[*keep, "add toward ' Paris' at half depth"])


def test_cli_records_rows_a_model_cannot_express():
    args = parser().parse_args(["run", "--workload", "ablation", "--model", "nemotron3-nano-4b",
                                "--backends", "nnsight-hf/default"])
    specs, skipped = cases(*(lambda r: (r[1], r[2]["realizations"]))(_recipe(args)))
    assert [s.name for s in specs] == ["ablation/nemotron3-nano-4b"]
    assert {row["label"] for row in skipped} == {
        "zero the attention output at layer 1", "zero the MLP output at layer 1",
        "zero the attention output at half depth", "zero the MLP output at half depth"}
    assert all("block component" in row["reason"] for row in skipped)


def _gpu(used, *pids):
    return {"0": {"used_mib": used, "processes": [{"pid": p, "used_mib": used, "name": "python"} for p in pids]}}


def test_job_waits_for_the_previous_job_to_drain(tmp_path, fake_docker, monkeypatch):
    experiment, calls, _ = fake_docker
    readings = iter([_gpu(9000, 41), _gpu(600), _gpu(14)])    # the previous job's memory draining
    monkeypatch.setattr(local, "gpu_state", lambda gpus: next(readings))
    monkeypatch.setattr(local.time, "sleep", lambda seconds: None)
    record = local.run_job("third-party/default", tmp_path / "job", experiment, tmp_path / "output", root=tmp_path)
    assert record["status"] == "completed"
    assert record["gpus_before"]["state"] == _gpu(14)


def test_job_refuses_a_gpu_another_process_holds(tmp_path, fake_docker, monkeypatch):
    experiment, calls, _ = fake_docker
    monkeypatch.setattr(local, "gpu_state", lambda gpus: _gpu(30000, 4242))
    monkeypatch.setattr(local, "wait_idle", lambda gpus: (local.gpu_state(gpus), 120.0))
    record = local.run_job("third-party/default", tmp_path / "job", experiment, tmp_path / "output", root=tmp_path)
    assert record["status"] == "failed" and "pid 4242 python" in record["error"]
    assert not any("run" in cmd for cmd in calls)            # never launched


# ---- NUMA placement and the timed-run lock ------------------------------------------------------

def _two_socket(gpus_per_node=4, cores_per_node=48):
    """A two-node host numbered as a p5.48xlarge is: node n holds cores n*48.., each core's second
    hardware thread 96 above it, and GPUs n*4.. ."""
    total = 2 * cores_per_node
    return {"cores": {n: [(c, c + total) for c in range(n * cores_per_node, (n + 1) * cores_per_node)]
                      for n in (0, 1)},
            "gpus": {g: g // gpus_per_node for g in range(2 * gpus_per_node)}}


def test_numa_placement_confines_a_job_to_its_gpus_node():
    from isb.jobs.local import numa_placement

    host = _two_socket()
    assert numa_placement([str(g) for g in range(8)], host) == ("0-191", "0-1")
    assert numa_placement(["0", "1", "2", "3"], host) == ("0-47,96-143", "0")
    assert numa_placement(["4", "5", "6", "7"], host) == ("48-95,144-191", "1")
    # one or two GPUs: 12 cores and their 12 sibling threads per GPU, never shared between GPUs
    assert numa_placement(["0"], host) == ("0-11,96-107", "0")
    assert numa_placement(["1"], host) == ("12-23,108-119", "0")
    assert numa_placement(["6"], host) == ("72-83,168-179", "1")
    assert numa_placement(["2", "3"], host) == ("24-47,120-143", "0")
    assert numa_placement(["3", "4"], host) == ("36-59,132-155", "0-1")
    # the slot follows the host's own shape: two GPUs and eight cores per node
    small = _two_socket(gpus_per_node=2, cores_per_node=8)
    assert numa_placement(["1"], small) == ("4-7,20-23", "0")
    assert numa_placement(["2", "3"], small) == ("8-15,24-31", "1")
    # an unknown topology, GPU or GPU name confines nothing
    assert numa_placement(["0"], {"cores": {}, "gpus": {}}) == ("", "")
    assert numa_placement(["9"], host) == ("", "") and numa_placement(["GPU-uuid"], host) == ("", "")


def test_host_topology_reads_sysfs_and_is_none_without_it(tmp_path, monkeypatch):
    import subprocess

    from isb.jobs import local

    assert local.host_topology(tmp_path) is None                    # no NUMA nodes
    for node, cpus in ((0, "0-1,4-5"), (1, "2-3,6-7")):
        directory = tmp_path / f"devices/system/node/node{node}"
        directory.mkdir(parents=True)
        (directory / "cpulist").write_text(cpus + "\n")
    for cpu in range(8):
        topology = tmp_path / f"devices/system/cpu/cpu{cpu}/topology"
        topology.mkdir(parents=True)
        (topology / "thread_siblings_list").write_text(f"{cpu % 4},{cpu % 4 + 4}\n")
    for bus, node in (("0000:10:00.0", 0), ("0000:a0:00.0", 1)):
        device = tmp_path / "bus/pci/devices" / bus
        device.mkdir(parents=True)
        (device / "numa_node").write_text(f"{node}\n")
    listed = "0, 00000000:10:00.0\n1, 00000000:A0:00.0\n"
    monkeypatch.setattr(local.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(
        a, 0, stdout=listed, stderr=""))
    host = local.host_topology(tmp_path)
    assert host == {"cores": {0: [(0, 4), (1, 5)], 1: [(2, 6), (3, 7)]}, "gpus": {0: 0, 1: 1}}
    assert local.numa_placement(["1"], host) == ("2-3,6-7", "1")

    def missing(*args, **kwargs):
        raise FileNotFoundError("nvidia-smi")
    monkeypatch.setattr(local.subprocess, "run", missing)
    assert local.host_topology(tmp_path) is None

def test_the_job_environment_carries_the_placement_and_the_lock(tmp_path, monkeypatch):
    from isb.jobs import local

    monkeypatch.setattr(local, "numa_placement", lambda gpus: ("0-11,96-107", "0"))
    monkeypatch.delenv("ISB_CPUSET_CPUS", raising=False)
    monkeypatch.delenv("ISB_TIMED_LOCK", raising=False)
    env = local.environment("vllm-plain/default", tmp_path / "j", tmp_path / "o", "0")
    assert (env["ISB_CPUSET_CPUS"], env["ISB_CPUSET_MEMS"]) == ("0-11,96-107", "0")
    assert "ISB_TIMED_LOCK" not in env and "ISB_TIMED_LOCK_PATH" not in env
    monkeypatch.setenv("ISB_CPUSET_CPUS", "")                       # the caller's choice stands
    monkeypatch.setenv("ISB_TIMED_LOCK", str(tmp_path / "locks" / "timed.lock"))
    env = local.environment("vllm-plain/default", tmp_path / "j", tmp_path / "o", "0")
    assert env["ISB_CPUSET_CPUS"] == "" and (tmp_path / "locks" / "timed.lock").is_file()
    assert env["ISB_TIMED_LOCK_PATH"] == "/run/isb-timed.lock"
    monkeypatch.setenv("ISB_TIMED_LOCK", str(tmp_path))            # a directory cannot be locked
    with pytest.raises(IsADirectoryError):
        local.environment("vllm-plain/default", tmp_path / "j", tmp_path / "o", "0")
    monkeypatch.delenv("ISB_TIMED_LOCK")
    monkeypatch.setenv("ISB_TIMED_LOCK_PATH", "/stale")            # no lock: the mount path goes too
    env = local.environment("vllm-plain/default", tmp_path / "j", tmp_path / "o", "0")
    assert "ISB_TIMED_LOCK_PATH" not in env


def test_timed_lock_is_exclusive_released_on_error_and_absent_when_unset(tmp_path, monkeypatch):
    import fcntl

    from isb.jobs.worker import timed_lock

    path = tmp_path / "timed.lock"
    path.touch()

    def free():
        with open(path) as other:
            try:
                fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return False
            fcntl.flock(other, fcntl.LOCK_UN)
            return True

    monkeypatch.delenv("ISB_TIMED_LOCK", raising=False)
    monkeypatch.delenv("RANK", raising=False)
    with timed_lock():
        assert free()                                               # unset: no lock taken
    monkeypatch.setenv("ISB_TIMED_LOCK", str(path))
    with timed_lock():
        assert not free()
    assert free()
    with pytest.raises(RuntimeError):
        with timed_lock():
            assert not free()
            raise RuntimeError("a timed call failed")
    assert free()                                                   # released by the failure


def _rank_blocks(rank, path, port, barrier, events):
    """One torchrun rank: two timed blocks under the lock, reporting when it was inside each."""
    import os
    import tempfile
    import time

    from isb.jobs import worker

    tempfile.tempdir = str(path.parent)                 # the gate file stays in the test's directory
    os.environ.update(RANK=str(rank), WORLD_SIZE="2", MASTER_PORT=str(port),
                      ISB_TIMED_LOCK=str(path))
    worker.sync_ranks = barrier.wait                    # the rank barrier, as dist.barrier
    for _ in range(2):
        with worker.timed_lock():
            entered = time.monotonic()
            time.sleep(0.05 + 0.25 * rank)              # rank 1 finishes after rank 0
            events.put((entered, time.monotonic()))


def _rank_outcome(rank, path, port, outcomes):
    """One torchrun rank entering one timed block: reports the error it raised, or that it ran."""
    import os
    import tempfile

    from isb.jobs import worker

    tempfile.tempdir = str(path.parent)
    os.environ.update(RANK=str(rank), WORLD_SIZE="2", MASTER_PORT=str(port),
                      ISB_TIMED_LOCK=str(path))
    worker.sync_ranks = lambda: None
    try:
        with worker.timed_lock():
            outcomes.put((rank, "ran"))
    except Exception as error:
        outcomes.put((rank, type(error).__name__))


def test_a_rank_at_the_gate_raises_when_rank_0_cannot_open_the_lock_file(tmp_path):
    """Rank 0 fails on a lock file that does not exist: rank 1, already waiting at the gate, raises
    instead of waiting forever."""
    import multiprocessing
    import os
    import time

    path = tmp_path / "missing.lock"
    fork = multiprocessing.get_context("fork")
    outcomes = fork.Queue()
    ranks = {rank: fork.Process(target=_rank_outcome,
                                args=(rank, path, 20000 + os.getpid() % 20000, outcomes))
             for rank in (1, 0)}
    ranks[1].start()
    time.sleep(0.2)                                     # rank 1 is at the gate
    ranks[0].start()
    found = dict(outcomes.get(timeout=10) for _ in ranks)
    for rank in ranks.values():
        rank.join(10)
    assert found == {0: "FileNotFoundError", 1: "RuntimeError"}


def test_the_ranks_of_one_job_wait_for_the_timed_lock_and_hold_it_until_all_finish(tmp_path):
    """Two ranks behind another job's lock: neither runs a timed block while the other job holds
    the lock, both run every block, and the lock is free only when both ranks have left a block."""
    import fcntl
    import multiprocessing
    import os
    import time

    path = tmp_path / "timed.lock"
    path.touch()
    fork = multiprocessing.get_context("fork")
    barrier, events = fork.Barrier(2, timeout=30), fork.Queue()
    held = []
    with open(path) as other_job:
        fcntl.flock(other_job, fcntl.LOCK_EX)
        start = time.monotonic()
        ranks = [fork.Process(target=_rank_blocks,
                              args=(rank, path, 20000 + os.getpid() % 20000, barrier, events))
                 for rank in (1, 0)]                    # rank 1 reaches the gate first
        for rank in ranks:
            rank.start()
        time.sleep(0.5)
        held.append((start, time.monotonic()))
        fcntl.flock(other_job, fcntl.LOCK_UN)
        time.sleep(0.1)                                 # inside the ranks' first block
        fcntl.flock(other_job, fcntl.LOCK_EX)           # granted once rank 0 lets go
        start = time.monotonic()
        time.sleep(0.1)
        held.append((start, time.monotonic()))
        fcntl.flock(other_job, fcntl.LOCK_UN)
    for rank in ranks:
        rank.join(60)
    assert [rank.exitcode for rank in ranks] == [0, 0]              # no deadlock, no error
    blocks = [events.get(timeout=5) for _ in range(4)]
    for entered, left in blocks:
        assert all(left <= start or entered >= end for start, end in held)


@pytest.mark.parametrize("value, on", [("1", True), ("true", False), (None, False)])
def test_skip_aux_reaches_the_job_and_its_execution_record(tmp_path, fake_docker, monkeypatch, value, on):
    experiment, _, _ = fake_docker
    if value is None:
        monkeypatch.delenv("ISB_SKIP_AUX", raising=False)
    else:
        monkeypatch.setenv("ISB_SKIP_AUX", value)
    env = local.environment("third-party/default", tmp_path / "j", tmp_path / "o", "0", root=tmp_path)
    assert env["ISB_SKIP_AUX"] == ("1" if on else "")
    record = local.run_job("third-party/default", tmp_path / "job", experiment, tmp_path / "output", root=tmp_path)
    assert record["skip_aux"] is on
    assert json.loads((tmp_path / "output" / "execution.json").read_text())["skip_aux"] is on
    second = contract.prepare(replace(specimen(), name="tiny-two"), tmp_path / "job-two")
    items = [(tmp_path / "job", experiment, tmp_path / "session-a"),
             (tmp_path / "job-two", second, tmp_path / "session-b")]
    records = local.run_session("third-party/default", items, tmp_path / "session", root=tmp_path)
    assert [r["skip_aux"] for r in records] == [on, on]


def test_every_compose_file_forwards_skip_aux():
    files = sorted((local.ROOT / "backends").glob("*/compose.yml"))
    assert files
    for path in files:
        assert "ISB_SKIP_AUX: ${ISB_SKIP_AUX:-}" in path.read_text(), path


def test_cli_passes_overrides_every_load_pattern_and_changes_the_experiment_id(tmp_path):
    base = ["run", "--suite", "nnsight-load-concurrent", "--backends", "nnsight-hf/default"]
    assert parser().parse_args(base).passes is None and not parser().parse_args(base).skip_aux
    with pytest.raises(SystemExit):
        parser().parse_args([*base, "--passes", "0"])
    _, default_entries, _ = _recipe(parser().parse_args(base))
    _, entries, _ = _recipe(parser().parse_args([*base, "--passes", "1", "--skip-aux"]))
    assert [load.passes for e in entries for load in e.loads] == [1] * sum(len(e.loads) for e in entries)
    assert [replace(e, loads=()) for e in entries] == [replace(e, loads=()) for e in default_entries]
    for e, d in zip(entries, default_entries):                    # only the pass count moved
        assert [replace(load, passes=d_load.passes) for load, d_load in zip(e.loads, d.loads)] == list(d.loads)
    spec, default = cases(entries)[0][0], cases(default_entries)[0][0]
    assert [r.name for r in spec.regimes] == [r.name for r in default.regimes]
    assert {r.passes for r in spec.regimes if r.kind == "concurrent"} == {1}
    one = contract.prepare(spec, tmp_path / "one")
    three = contract.prepare(default, tmp_path / "three")
    assert {r["passes"] for r in one["spec"]["regimes"] if r["kind"] == "concurrent"} == {1}
    assert one["id"] != three["id"]
