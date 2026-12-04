"""CPU integration of authored jobs, real execution, saved artifacts, and JSON-only browsing."""
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from isb.jobs import contract, schema, worker
from isb.manager import Collection, dispatch, export_html
from isb.methodologies import registry, requirements
from isb.methodologies.observations import record_resolved
from isb.perf import timing
from isb.protocol import InterventionSpec
from isb.runs import EngineConfig, RunConfig
from isb.sweep.spec import BaselineSpec, CellConfig, EffectSpec, ExecutionRegime, TaskSpec


@pytest.mark.parametrize("custom_description", [True, False], ids=["case-hook", "template-fallback"])
@pytest.mark.parametrize("invalid_effect", [False, True], ids=["valid-effect", "nonfinite-effect"])
def test_real_worker_execution_preserves_calls_through_artifact_and_manager(
        tmp_path, monkeypatch, custom_description, invalid_effect):
    import isb.runs

    method, backend_name, interface = "cpu_contract_fixture", "independent-cpu", "cpu-fixture"
    monkeypatch.setenv("ISB_BACKEND", backend_name)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(timing, "force_gc", lambda: None)
    monkeypatch.setattr(isb.runs, "resolve_provenance", lambda run: {
        "engine": {"kind": run.engine.kind}, "client": {}, "host": {}, "deployment": {}})
    monkeypatch.setattr(registry, "CELLS", dict(registry.CELLS))
    monkeypatch.setattr(requirements, "CASE_DESCRIPTIONS", dict(requirements.CASE_DESCRIPTIONS))
    invocations, lifecycle = [], []

    @registry.cell(method, family="gpt2", backend=interface)
    def intervention(be, model, prompts, *, alpha=0, settings=None, mode="fixture", **extra):
        # Every warmup, measured call, aggregate/reference call, and effect invocation owns
        # its nested settings, even when a custom description hook also mutates its input.
        assert not extra
        record_resolved(mode=mode)
        assert settings == {"layers": [1, 2]}
        invocations.append((alpha, len(prompts), mode))
        settings["layers"].append(99)
        if alpha == 7:
            return torch.full((len(prompts), 2), float("nan"))
        return torch.tensor([[4.0 * alpha, -4.0 * alpha]]).repeat(len(prompts), 1)

    if custom_description:
        @requirements.case_description(method)
        def describe(params, *, template, family):
            assert family == "gpt2"
            params["settings"]["layers"].append(-7)
            if params["alpha"] == 0:
                return replace(template, components=("lm_head",), operations=("read",),
                               mechanisms=(), write_components=())
            return template

    class Backend:
        def discard_exports(self, model):
            pass

        def between_calls(self, model):
            pass

        name = interface

        def load(self, repo):
            assert repo == "test/model"
            lifecycle.append("load")
            return SimpleNamespace(config=SimpleNamespace(_commit_hash="fake-cpu-revision"),
                                   tokenizer=SimpleNamespace(get_vocab=lambda: {"a": 0, "b": 1}))

        def teardown(self, model):
            lifecycle.append("teardown")

    template = InterventionSpec(
        components=("block_output", "lm_head"), operations=("read", "write"),
        mechanisms=("add_scaled",), write_components=("block_output",),
        semantic_params=("alpha", "settings"), realization_params=("mode",))
    effect_alpha = 7 if invalid_effect else 3
    spec = CellConfig(
        "cpu-integration", method, "gpt2", "test/model",
        [ExecutionRegime(kind, ["one", "two"], data_name="fixture-data",
                         data_knobs={"alpha": 1, "settings": {"layers": [1, 2]}})
         for kind in ("interactive", "batched")],
        [TaskSpec("control", {"alpha": 0}), TaskSpec("write", {"alpha": 3})],
        BaselineSpec({"alpha": 0}), EffectSpec({"alpha": 0}, {"alpha": effect_alpha}),
        warmup=1, n_trials=2, protocol=template)
    root = tmp_path / "attempt"
    job = root / "experiments" / "exp"
    experiment = contract.prepare(spec, job, seed=17)
    original_job = (job / "experiment.json").read_bytes()
    output = job / backend_name
    restored_specs = []

    def create_backend(restored):
        restored_specs.append(restored)
        return Backend(), RunConfig(engine=EngineConfig("transformers"))

    # Both worker.main and execute_run are the production implementations. Only the model,
    # intervention function, and environment-information collection are CPU fixtures.
    worker.main(create_backend, job=job, output=output)
    result = contract.validate_result(output, experiment, backend_name)
    assert result["status"] == "completed"
    assert lifecycle == ["load", "teardown"]
    assert (job / "experiment.json").read_bytes() == original_job
    assert restored_specs[0].protocol_source == "restored"
    assert all(regime.data_knobs["settings"] == {"layers": [1, 2]}
               for regime in (*spec.regimes, *restored_specs[0].regimes))
    assert {count for _, count, _ in invocations} == {1, 2}
    assert all(mode == "fixture" for _, _, mode in invocations)
    assert len(result["cells"]) == 4
    assert all(cell["state"] == "RAN" for cell in result["cells"])
    assert result["provenance"]["model_identity"]["revision"] == "fake-cpu-revision"
    assert result["provenance"]["model_identity"]["vocab_size"] == 2
    expected_scope = "case" if custom_description else "template"

    for row in result["cells"]:
        alpha = 0 if row["label"] == "control" else 3
        assert row["params"] == {"alpha": alpha, "settings": {"layers": [1, 2]}, "mode": "fixture"}
        assert row["semantics"] == {"alpha": alpha, "settings": {"layers": [1, 2]}}
        assert row["realization"] == {"mode": "fixture"}
        assert row["resolved_params"] == {"mode": "fixture"}
        assert row["protocol_scope"] == expected_scope
        assert row["protocol_coverage"] == {"status": "described"}
        assert ("write" in row["protocol"]["operations"]) == (alpha != 0 or not custom_description)
        assert row["error"] is None and row["error_stage"] is None

    artifact = torch.load(output / "result.pt", map_location="cpu", weights_only=False)
    saved_meta = artifact["outputs"][("__meta__",)]
    auxiliary = {tuple(item["key"]): item["record"] for item in result["auxiliary_calls"]}
    assert auxiliary == {key: value for key, value in saved_meta.items()
                         if key not in contract.expected_cells(experiment)}
    assert artifact["provenance"]["coordinates"] == result["provenance"]["coordinates"]
    for kind in ("interactive", "batched"):
        baseline = saved_meta[("__baseline__", kind)]
        assert baseline["params"]["alpha"] == 0
        assert baseline["resolved_params"] == {"mode": "fixture"}
        assert baseline["params"]["settings"] == {"layers": [1, 2]}
        assert baseline["protocol_scope"] == expected_scope
        assert baseline["error"] is None
    for label, alpha in (("control", 0), ("write", 3)):
        reference = saved_meta[("batched_perprompt", label)]
        assert reference["params"]["alpha"] == alpha
        assert reference["resolved_params"] == {"mode": "fixture"}
        assert reference["protocol_scope"] == expected_scope
        assert reference["error"] is None
        assert artifact["outputs"][("batched_perprompt", label)].shape == (2, 2)
    effect = saved_meta[("__effect__", "interactive")]
    if invalid_effect:
        assert effect["strong"] is False
        assert "finite tensor" in effect["error"]
        assert effect["error_stage"] == "effect"
        assert "tv" not in effect and "top1_agree" not in effect
    else:
        assert effect["strong"] and effect["error"] is None
    for side, alpha in (("baseline", 0), ("perturbed", effect_alpha)):
        assert effect[side]["params"]["alpha"] == alpha
        assert effect[side]["resolved_params"] == {"mode": "fixture"}
        assert effect[side]["params"]["settings"] == {"layers": [1, 2]}
        assert effect[side]["protocol_scope"] == expected_scope
        assert effect[side]["error"] is None

    contract.write_json(root / "plan.json", {
        "version": schema.PLAN_VERSION, "experiments": ["exp"], "backends": [backend_name],
        "reference": None, "comparison": "correctness", "status": "completed"})
    contract.write_json(output / "execution.json", {
        "backend": backend_name, "experiment_id": experiment["id"], "status": "completed",
        "image_id": "sha256:cpu-fixture"})

    def forbidden(*args, **kwargs):
        raise AssertionError("manager browsing must use saved JSON only")

    monkeypatch.setattr(torch, "load", forbidden)
    collection = Collection(str(root))
    key = f"attempt/exp/{backend_name}"
    viewed_outputs, viewed_provenance = collection.entries[key]
    assert viewed_provenance["coordinates"] == result["provenance"]["coordinates"]
    assert viewed_provenance["auxiliary_calls"] == result["auxiliary_calls"]
    assert all(viewed_outputs[("__meta__",)][key] == record for key, record in auxiliary.items())
    assert viewed_provenance["submitted_coordinates"]["inputs_sha256"] == experiment["inputs_sha256"]
    assert all(cell.state == "RAN" for cell in collection.results[key])
    for row in result["cells"]:
        viewed = viewed_outputs[("__meta__",)][(row["regime"], row["label"])]
        for field in ("params", "semantics", "realization", "resolved_params", "protocol", "protocol_scope", "protocol_coverage"):
            assert viewed[field] == row[field]
    page = dispatch(collection, f"/run/{key}")
    exported = export_html(str(root), items_per_source=0)
    assert backend_name in page and backend_name in exported
    if invalid_effect:
        assert "finite tensor" in page and "finite tensor" in exported


def test_declared_unsupported_cell_is_recorded_with_its_reason(tmp_path, monkeypatch):
    import json

    import isb.runs

    method, backend_name, interface = "sampler_override_fixture", "foreign-cpu", "foreign_sys"
    monkeypatch.setenv("ISB_BACKEND", backend_name)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(timing, "force_gc", lambda: None)
    monkeypatch.setattr(isb.runs, "resolve_provenance", lambda run: {
        "engine": {"kind": run.engine.kind}, "client": {}, "host": {}, "deployment": {}})
    monkeypatch.setattr(registry, "CELLS", dict(registry.CELLS))
    reason = "hooks fire only at decoder-layer boundaries; the sampler is not addressable"

    @registry.cell(method, family="gpt2", backend=interface)
    def foreign(be, model, prompts, *, site="residual"):
        if site == "sampler":
            raise registry.Unsupported(reason)
        return torch.ones(len(prompts), 3)

    class Backend:
        def discard_exports(self, model):
            pass

        def between_calls(self, model):
            pass

        name = interface

        def load(self, repo):
            return SimpleNamespace(config=SimpleNamespace(_commit_hash="rev"),
                                   tokenizer=SimpleNamespace(get_vocab=lambda: {"x": 0}))

        def teardown(self, model):
            pass

    spec = CellConfig(
        "foreign-unsupported", method, "gpt2", "test/model",
        [ExecutionRegime("interactive", ["p"])],
        [TaskSpec("read residual", {"site": "residual"}),
         TaskSpec("override sampler", {"site": "sampler"})],
        BaselineSpec({"site": "residual"}), None, warmup=0, n_trials=1,
        protocol_absence_reason="CPU fixture for a foreign system")
    job = tmp_path / "exp"
    experiment = contract.prepare(spec, job)
    output = job / backend_name
    worker.main(lambda restored: (Backend(), RunConfig(engine=EngineConfig("vllm"))),
                job=job, output=output)

    result = contract.validate_result(output, experiment, backend_name)
    cells = {row["label"]: row for row in result["cells"]}
    assert cells["read residual"]["state"] == "RAN"
    assert cells["override sampler"]["state"] == "UNSUPPORTED"
    assert cells["override sampler"]["unsupported"] == reason
    assert cells["override sampler"]["error"] is None

    saved = json.loads((output / "result.json").read_text())
    for row in saved["cells"]:
        row.pop("unsupported", None)
    contract.write_json(output / "result.json", saved)
    with pytest.raises(ValueError, match="missing capability"):
        contract.validate_result(output, experiment, backend_name)


@pytest.mark.parametrize("has_plain_request", [True, False], ids=["plain-request", "no-plain-request"])
def test_plain_request_is_timed_beside_the_cells(tmp_path, monkeypatch, has_plain_request):
    import isb.runs
    from isb.backends.base import Backend as BaseBackend

    method, backend_name, interface = "readout_fixture", "plain-cpu", "plain_sys"
    monkeypatch.setenv("ISB_BACKEND", backend_name)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(timing, "force_gc", lambda: None)
    monkeypatch.setattr(isb.runs, "resolve_provenance", lambda run: {
        "engine": {"kind": run.engine.kind}, "client": {}, "host": {}, "deployment": {}})
    monkeypatch.setattr(registry, "CELLS", dict(registry.CELLS))
    plain_calls = []

    @registry.cell(method, family="gpt2", backend=interface)
    def readout(be, model, prompts, *, depth=1):
        return torch.ones(len(prompts), 3)

    class Backend(BaseBackend):
        name = interface

        def load(self, repo):
            return SimpleNamespace(config=SimpleNamespace(_commit_hash="rev"),
                                   tokenizer=SimpleNamespace(get_vocab=lambda: {"x": 0}))

        if has_plain_request:
            def plain(self, model, units, *, new_tokens=1):
                plain_calls.append((list(units), new_tokens))

    spec = CellConfig("vanilla-denominator", method, "gpt2", "test/model",
                      [ExecutionRegime("interactive", ["first prompt", "second prompt"])],
                      [TaskSpec("read", {"depth": 2})], BaselineSpec({"depth": 1}), None,
                      warmup=1, n_trials=2, protocol_absence_reason="CPU fixture")
    job = tmp_path / "exp"
    experiment = contract.prepare(spec, job)
    output = job / backend_name
    worker.main(lambda restored: (Backend(), RunConfig(engine=EngineConfig("vllm"))),
                job=job, output=output)
    result = contract.validate_result(output, experiment, backend_name)
    records = {tuple(a["key"]): a["record"] for a in result["auxiliary_calls"]}
    record, cell = records[("__vanilla__", "interactive")], result["cells"][0]
    if has_plain_request:
        assert plain_calls == [(["first prompt"], 1)] * 3    # warmup + trials, one forward each
        assert record["median_latency_ms"] > 0 and record["error"] is None
        assert cell["overhead_vs_vanilla"] > 0
    else:
        assert "has no plain request" in record["unavailable"]
        assert cell["overhead_vs_vanilla"] is None


def test_a_failure_after_the_timed_call_keeps_the_measurement(tmp_path, monkeypatch):
    """The per-unit check calls that score an aggregate regime come after the clock: when a later
    unit fails there, the case records that error beside the timing of the unit it measured, so the
    measurement is retained as the validation policy asks."""
    import isb.runs
    from isb.backends.base import Backend as BaseBackend

    method, backend_name, interface = "fragile_fixture", "fragile-cpu", "fragile_sys"
    monkeypatch.setenv("ISB_BACKEND", backend_name)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(timing, "force_gc", lambda: None)
    monkeypatch.setattr(isb.runs, "resolve_provenance", lambda run: {
        "engine": {"kind": run.engine.kind}, "client": {}, "host": {}, "deployment": {}})
    monkeypatch.setattr(registry, "CELLS", dict(registry.CELLS))

    @registry.cell(method, family="gpt2", backend=interface)
    def readout(be, model, units, *, depth=1):
        if "second" in units[0]:
            raise RuntimeError("the second unit's forward failed")
        return torch.ones(len(units), 3)

    class Backend(BaseBackend):
        name = interface

        def load(self, repo):
            return SimpleNamespace(config=SimpleNamespace(_commit_hash="rev"),
                                   tokenizer=SimpleNamespace(get_vocab=lambda: {"x": 0}))

    spec = CellConfig("retained-timing", method, "gpt2", "test/model",
                      [ExecutionRegime("interactive", ["first prompt", "second prompt"])],
                      [TaskSpec("read", {"depth": 2})], BaselineSpec({"depth": 1}), None,
                      warmup=1, n_trials=2, protocol_absence_reason="CPU fixture")
    job = tmp_path / "exp"
    experiment = contract.prepare(spec, job)
    output = job / backend_name
    worker.main(lambda restored: (Backend(), RunConfig(engine=EngineConfig("vllm"))),
                job=job, output=output)
    cell = contract.validate_result(output, experiment, backend_name)["cells"][0]
    assert cell["state"] == "ERROR" and "second unit" in cell["error"]
    assert cell["error_stage"] == "check"
    assert cell["median_latency_ms"] > 0 and cell["overhead_vs_baseline"] > 0


def test_a_system_without_check_output_keeps_its_timed_row(tmp_path, monkeypatch):
    """A cell whose system cannot produce what the check compares raises Unsupported from its check
    calls only: the timed row stands, unchecked, with the reason recorded."""
    import isb.runs
    from isb.backends.base import Backend as BaseBackend
    from isb.methodologies.registry import Unsupported

    method, backend_name, interface = "write_only_fixture", "write-only-cpu", "write_only_sys"
    monkeypatch.setenv("ISB_BACKEND", backend_name)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(timing, "force_gc", lambda: None)
    monkeypatch.setattr(isb.runs, "resolve_provenance", lambda run: {
        "engine": {"kind": run.engine.kind}, "client": {}, "host": {}, "deployment": {}})
    monkeypatch.setattr(registry, "CELLS", dict(registry.CELLS))

    @registry.cell(method, family="gpt2", backend=interface)
    def write(be, model, units, *, depth=1, check=False):
        if check:
            raise Unsupported("this system writes and has no read")
        return torch.zeros(len(units), 1, dtype=torch.long)

    class Backend(BaseBackend):
        name = interface

        def load(self, repo):
            return SimpleNamespace(config=SimpleNamespace(_commit_hash="rev"),
                                   tokenizer=SimpleNamespace(get_vocab=lambda: {"x": 0}))

    spec = CellConfig("write-only", method, "gpt2", "test/model",
                      [ExecutionRegime("interactive", ["first prompt", "second prompt"])],
                      [TaskSpec("write", {"depth": 2})], BaselineSpec({"depth": 1}), None,
                      warmup=1, n_trials=2, protocol_absence_reason="CPU fixture")
    job = tmp_path / "exp"
    experiment = contract.prepare(spec, job)
    output = job / backend_name
    worker.main(lambda restored: (Backend(), RunConfig(engine=EngineConfig("vllm"))),
                job=job, output=output)
    cell = contract.validate_result(output, experiment, backend_name)["cells"][0]
    assert cell["state"] == "RAN" and cell["error"] is None
    assert cell["check_unsupported"] == "this system writes and has no read"
    assert cell["median_latency_ms"] > 0


@pytest.mark.parametrize("realizations", ["default", "all"])
def test_declared_alternative_realizations_run_and_score_against_the_row(tmp_path, monkeypatch,
                                                                        realizations):
    """design.md §12.16: a cell's declared alternatives run as rows of their own when the run asks
    for them, and each is scored against the reference's default realization of the same row."""
    import isb.runs
    from isb.jobs.score import score_experiment

    method = "realization_fixture"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(timing, "force_gc", lambda: None)
    monkeypatch.setattr(isb.runs, "resolve_provenance", lambda run: {
        "engine": {"kind": run.engine.kind}, "client": {}, "host": {}, "deployment": {}})
    monkeypatch.setattr(registry, "CELLS", dict(registry.CELLS))
    monkeypatch.setattr(registry, "REALIZATIONS", dict(registry.REALIZATIONS))

    def onehot(i):
        out = torch.zeros(1, 4)
        out[0, i] = 12.0
        return out

    @registry.cell(method, family="gpt2", backend="ref_sys")
    def reference(be, model, prompts, *, layer=0, mode="replace"):
        return onehot(layer)

    # the candidate's in-place spelling is wrong: it reads the next index
    @registry.cell(method, family="gpt2", backend="cand_sys", realizations=[{"mode": "inplace"}])
    def candidate(be, model, prompts, *, layer=0, mode="replace"):
        return onehot(layer + (mode == "inplace"))

    def backend(interface):
        class Backend:
            def discard_exports(self, model):
                pass

            def between_calls(self, model):
                pass

            name = interface

            def load(self, repo):
                return SimpleNamespace(config=SimpleNamespace(_commit_hash="rev", num_hidden_layers=12),
                                       tokenizer=SimpleNamespace(get_vocab=lambda: {"x": 0}))

            def teardown(self, model):
                pass
        return Backend()

    spec = CellConfig(
        "realization_fixture/gpt2", method, "gpt2", "test/model",
        [ExecutionRegime("interactive", ["p"], aggregate=False)],
        [TaskSpec("layer 1", {"layer": 1})], BaselineSpec({}), None, warmup=0, n_trials=1,
        n_layers=12, realizations=realizations,
        protocol_absence_reason="CPU fixture for realization alternatives")
    run_dir = tmp_path / "attempt"
    job = run_dir / "experiments" / "exp"
    experiment = contract.prepare(spec, job)
    for name, interface in (("ref/default", "ref_sys"), ("cand/default", "cand_sys")):
        monkeypatch.setenv("ISB_BACKEND", name)
        worker.main(lambda restored, i=interface: (backend(i), RunConfig(engine=EngineConfig("vllm"))),
                    job=job, output=job / name)
        contract.write_json(job / name / "execution.json", {
            "status": "completed", "source": "s", "backend": name, "experiment_id": experiment["id"]})
        contract.validate_result(job / name, experiment, name)

    report = score_experiment(job, ["ref/default", "cand/default"], "ref/default")
    rows = {(row["backend"], row["label"]): row for row in report["cells"]}
    assert rows[("cand/default", "layer 1")]["state"] == "SUPPORTED"
    alternative = ("cand/default", "layer 1 [mode=inplace]")
    if realizations == "default":
        assert alternative not in rows
        return
    assert rows[alternative]["row"] == "layer 1"
    assert rows[alternative]["alternative"] == {"mode": "inplace"}
    assert rows[alternative]["state"] == "NUMERICAL_MISMATCH"
    assert ("ref/default", "layer 1 [mode=inplace]") not in rows   # the reference declares none

    # the manager browses the alternative rows from the saved JSON
    backends = ["ref/default", "cand/default"]
    contract.write_json(run_dir / "plan.json", {
        "version": schema.PLAN_VERSION, "experiments": ["exp"], "backends": backends,
        "reference": "ref/default", "comparison": "correctness", "status": "completed"})
    contract.write_json(run_dir / "report.json", {
        "version": schema.REPORT_VERSION, "run": run_dir.name, "experiments": [report]})
    collection = Collection(str(tmp_path))
    assert not [w for w in collection.warnings if "invalid" in w or "unavailable" in w], collection.warnings
    states = {cell.label: cell.state for cell in collection.results["attempt/exp/cand/default"]}
    assert states == {"layer 1": "SUPPORTED", "layer 1 [mode=inplace]": "NUMERICAL_MISMATCH"}


def test_a_model_with_a_different_layer_count_fails_the_job(tmp_path, monkeypatch):
    import isb.runs

    monkeypatch.setenv("ISB_BACKEND", "layers/default")
    monkeypatch.setattr(isb.runs, "resolve_provenance", lambda run: {
        "engine": {"kind": run.engine.kind}, "client": {}, "host": {}, "deployment": {}})

    class Backend:
        def discard_exports(self, model):
            pass

        def between_calls(self, model):
            pass

        name = "hf"

        def load(self, repo):
            return SimpleNamespace(config=SimpleNamespace(_commit_hash="rev", n_layer=6),
                                   tokenizer=SimpleNamespace(get_vocab=lambda: {"x": 0}))

        def teardown(self, model):
            pass

    spec = CellConfig("x/gpt2", "custom", "gpt2", "test/model", [ExecutionRegime("interactive", ["p"])],
                      [TaskSpec("t", {})], BaselineSpec({}), warmup=0, n_trials=1, n_layers=12,
                      protocol_absence_reason="CPU fixture")
    job = tmp_path / "exp"
    contract.prepare(spec, job)
    with pytest.raises(ValueError, match="6 layers"):
        worker.main(lambda restored: (Backend(), RunConfig(engine=EngineConfig("vllm"))),
                    job=job, output=job / "out")


@pytest.mark.parametrize("mode,fails", [("plain", True), ("async", False)],
                         ids=["plain-vllm-job", "another-system"])
def test_a_plain_vllm_job_whose_plain_request_raised_is_a_failed_job(tmp_path, monkeypatch, mode,
                                                                     fails):
    """The plain-vLLM job is the floor of every other system's rows, so a plain request that
    raised leaves it nothing to publish; another system keeps its cells and records the error."""
    import json

    import isb.runs
    from isb.backends.base import Backend as BaseBackend

    method, backend_name, interface = "dead_plain_fixture", "dead-plain-cpu", "dead_plain_sys"
    monkeypatch.setenv("ISB_BACKEND", backend_name)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(timing, "force_gc", lambda: None)
    monkeypatch.setattr(isb.runs, "resolve_provenance", lambda run: {
        "engine": {"kind": run.engine.kind, "mode": run.engine.mode}, "client": {}, "host": {},
        "deployment": {}})
    monkeypatch.setattr(registry, "CELLS", dict(registry.CELLS))

    @registry.cell(method, family="gpt2", backend=interface)
    def readout(be, model, prompts, *, depth=1):
        return torch.ones(len(prompts), 3)

    class Backend(BaseBackend):
        name = interface

        def load(self, repo):
            return SimpleNamespace(config=SimpleNamespace(_commit_hash="rev"),
                                   tokenizer=SimpleNamespace(get_vocab=lambda: {"x": 0}))

        def plain(self, model, units, *, new_tokens=1):
            raise RuntimeError("EngineDeadError: the engine core process died")

    spec = CellConfig("dead-plain", method, "gpt2", "test/model",
                      [ExecutionRegime("interactive", ["first prompt"])],
                      [TaskSpec("read", {"depth": 2})], BaselineSpec({"depth": 1}), None,
                      warmup=0, n_trials=1, protocol_absence_reason="CPU fixture")
    job = tmp_path / "exp"
    experiment = contract.prepare(spec, job)
    output = job / backend_name

    def create(restored):
        return Backend(), RunConfig(engine=EngineConfig("vllm", mode=mode))

    if not fails:
        worker.main(create, job=job, output=output)
        result = contract.validate_result(output, experiment, backend_name)
        records = {tuple(a["key"]): a["record"] for a in result["auxiliary_calls"]}
        assert "EngineDeadError" in records[("__vanilla__", "interactive")]["error"]
        return
    with pytest.raises(RuntimeError, match="the plain request failed"):
        worker.main(create, job=job, output=output)
    result = json.loads((output / "result.json").read_text())
    assert result["status"] == "failed" and "EngineDeadError" in result["error"]
    assert not (output / "result.pt").exists()
