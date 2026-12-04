"""The bundled backend catalog (backends/README.md): one Dockerfile, compose.yml, configs.yml and
backend.py per system; a backend name is `<system>/<config>`, an entry of that system's catalog."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from isb.jobs import apptainer, entry, layout  # noqa: E402

BACKENDS = layout.ROOT / "backends"
SYSTEMS = {"dmi-lib", "interp-engine-vllm", "nnsight-hf", "nnsight-vllm", "transformer-lens-vllm", "vllm-hook",
           "vllm-lens", "vllm-plain"}


def test_every_system_holds_the_contract_files_and_no_nested_configs():
    assert set(layout.systems()) == SYSTEMS
    for system in SYSTEMS:
        directory = BACKENDS / system
        files = {p.name for p in directory.iterdir() if p.is_file()}
        assert {"Dockerfile", "compose.yml", "configs.yml", "backend.py"} <= files, system
        nested = [p.name for p in directory.iterdir() if p.is_dir() and p.name != "__pycache__"]
        assert nested == [], system


def test_names_are_catalog_entries_and_a_bare_system_is_its_default():
    names = layout.discover()
    for name in ("nnsight-vllm/default", "nnsight-vllm/async", "nnsight-vllm/0-8-1/opt/taps/tp4",
                 "nnsight-hf/0-8-1/tp2", "vllm-plain/0-19-1/eager", "interp-engine-vllm/static"):
        assert name in names
    assert not any("byref" in name for name in names)
    assert layout.canonical("nnsight-vllm") == "nnsight-vllm/default"
    assert layout.canonical("vllm-plain") == "vllm-plain/default"
    # the default nnsight-vllm realization is the sync engine; async is selected by name
    assert "mode" not in layout.config("nnsight-vllm/default").options
    assert layout.config("nnsight-vllm/0-8-1").options == layout.config("nnsight-vllm/default").options
    assert layout.config("nnsight-vllm/async").options["mode"] == "async"
    assert layout.config("nnsight-vllm/0-8-1/opt/taps").options["taps"] == "auto"
    tp2 = layout.config("nnsight-hf/0-8-1/tp2")
    assert (tp2.gpus, tp2.ranks, tp2.tag) == (2, 2, "isb-nnsight-hf-0-8-1-tf5-19:local")
    assert tp2.build_args["NNSIGHT_REF"] == "de7fec4d207fc8e0deacaa44fb68f8d0412506ef"
    assert layout.config("nnsight-vllm/0-8-1/tp4").options["tensor_parallel_size"] == 4
    for bad in ("nnsight-vllm/missing", "missing", "nnsight-vllm/../nnsight-hf/default", ""):
        with pytest.raises(ValueError):
            layout.canonical(bad)


def test_each_image_is_built_one_way_from_its_dockerfile():
    for system in SYSTEMS:
        args_of = {}
        dockerfile = (BACKENDS / system / "Dockerfile").read_text()
        for chosen in layout.catalog(system).values():
            assert args_of.setdefault(chosen.tag, chosen.build_args) == chosen.build_args, chosen.name
            for arg in chosen.build_args:
                assert f"ARG {arg}" in dockerfile, (chosen.name, arg)
            recipe = apptainer.definition(chosen.directory / "Dockerfile", chosen.build_args)
            assert recipe.startswith("Bootstrap: docker\nFrom: "), chosen.name
    assert layout.config("nnsight-vllm/0-8-1").tag == layout.config("nnsight-vllm/0-8-1/async/tp2").tag
    assert "From: vllm/vllm-openai:v0.27.1" in apptainer.definition(
        BACKENDS / "nnsight-vllm/Dockerfile", layout.config("nnsight-vllm/0-8-1").build_args)


@pytest.mark.parametrize("system", sorted(SYSTEMS))
def test_compose_is_parameterized_by_the_launcher_environment(system):
    env = {"ISB_IMAGE": "probe:local", "ISB_BACKEND": f"{system}/x", "ISB_ENGINE_OPTIONS": '{"a":1}',
           "ISB_GPUS": "4,5", "ISB_RANKS": "2", "ISB_JOB_DIR": "/j", "ISB_OUTPUT_DIR": "/o"}
    service, volumes = apptainer.load_service(BACKENDS / system / "compose.yml", env)
    assert service["image"] == "probe:local" and "build" not in service
    assert service["entrypoint"] == ["python3", "-m", "isb.jobs.entry"]
    workspace = [v.split(":")[0] for v in service["volumes"] if v.split(":")[1] == "/workspace"]
    assert [Path(s) for s in workspace] == [layout.ROOT.resolve()]
    assert "/j:/job:ro" in service["volumes"] and "/o:/output" in service["volumes"]
    environment = service["environment"]
    assert environment["ISB_BACKEND"] == f"{system}/x" and environment["ISB_ENGINE_OPTIONS"] == '{"a":1}'
    assert environment["ISB_RANKS"] == "2"
    assert apptainer.gpus(service, env) == ["4,5"]
    assert "model-cache" in volumes


def test_entry_resolves_the_system_code_without_importing_engines():
    create_backend, cells = entry.load("transformer-lens-vllm/opt")
    assert callable(create_backend) and cells == BACKENDS / "transformer-lens-vllm/cells.py"
    _, cells = entry.load("nnsight-vllm/0-8-1/opt")
    assert cells is None            # nnsight's cells register through isb.methodologies and the mode
    with pytest.raises(ValueError):
        entry.load("")
    assert layout.module_name(BACKENDS / "vllm-lens/cells_opt.py") == "backends.vllm-lens.cells_opt"


@pytest.mark.parametrize("config,cls,pp,tp", [
    ("paper/async/opt/taps", "NnsightAsyncOptBackend", 1, 1),
    ("paper/async/opt/taps/tp4", "NnsightAsyncOptBackend", 1, 4),
    ("paper/opt/taps/pp2-tp4", "NnsightOptBackend", 2, 4),
    ("paper/pp4-tp2", "VLLMSyncBackend", 4, 2),
])
def test_paper_configs_build_their_backend_and_forward_parallel_sizes(monkeypatch, config, cls,
                                                                       pp, tp):
    import importlib
    import json
    from types import SimpleNamespace

    options = layout.config(f"nnsight-vllm/{config}").options
    monkeypatch.setenv("ISB_ENGINE_OPTIONS", json.dumps(options))
    backend = importlib.import_module("backends.nnsight-vllm.backend")
    spec = SimpleNamespace(vllm_kwargs={})
    monkeypatch.setattr(importlib.import_module("backends.nnsight-vllm.backend_opt"),
                        "spec_taps", lambda spec: ["decoder_blocks.*.output"])
    be, run = backend.create_backend(spec)
    assert type(be).__name__ == cls
    assert be._engine_kwargs().get("pipeline_parallel_size", 1) == pp
    assert be.tensor_parallel_size == tp
    assert run.engine.params.get("pipeline_parallel_size", 1) == pp
    if "async" in config:
        assert be.concurrent_requests and be.name == "nnsight_opt"
        assert be.taps == ("decoder_blocks.*.output",)
        assert be._model_kwargs()["taps"] == ["decoder_blocks.*.output"]



@pytest.mark.parametrize("config,cls,export,engine", [
    ("paper", "VLLMSyncBackend", True, {}),
    ("paper/opt/taps/pp2-tp4/no-elision", "NnsightOptBackend", False,
     {"pipeline_parallel_size": 2, "max_model_len": 8192}),
    ("paper/opt/taps/pp4-tp2", "NnsightOptBackend", True,
     {"pipeline_parallel_size": 4, "max_model_len": 8192}),
    ("paper/tp8", "VLLMSyncBackend", True, {"max_model_len": 8192}),
    ("paper/opt/taps/tp8", "NnsightOptBackend", True, {"max_model_len": 8192}),
    ("paper/ep4", "VLLMSyncBackend", True, {"enable_expert_parallel": True}),
    ("paper/opt/taps/ep8", "NnsightOptBackend", True, {"enable_expert_parallel": True}),
    ("0-8-2", "VLLMSyncBackend", False, {}),
])
def test_paper_configs_forward_the_export_store_and_engine_options(monkeypatch, config, cls,
                                                                   export, engine):
    """The paper engines export to the job's output directory, except a no-elision config, which
    keeps the reply path; EP and tp8 options reach vLLM's engine arguments."""
    import importlib
    import json
    from types import SimpleNamespace

    monkeypatch.setenv("ISB_ENGINE_OPTIONS", json.dumps(layout.config(f"nnsight-vllm/{config}").options))
    monkeypatch.setattr(importlib.import_module("backends.nnsight-vllm.backend_opt"),
                        "spec_taps", lambda spec: ["decoder_blocks.3.output"])
    be, _ = importlib.import_module("backends.nnsight-vllm.backend").create_backend(
        SimpleNamespace(vllm_kwargs={}))
    kwargs = be._engine_kwargs()
    assert type(be).__name__ == cls
    assert kwargs.get("export_dir") == ("/output/export" if export else None) == be.export_dir
    assert {k: kwargs.get(k) for k in engine} == engine


def test_plain_vllm_ep_and_tp8_configs():
    for n in (2, 4, 8):
        options = layout.config(f"vllm-plain/0-33-0/ep{n}").options
        assert options["tensor_parallel_size"] == n and options["enable_expert_parallel"] is True
        assert layout.config(f"vllm-plain/0-33-0/ep{n}").gpus == n
    for name in ("0-33-0/tp8", "0-33-0/eager/tp8"):
        assert layout.config(f"vllm-plain/{name}").options["max_model_len"] == 8192


def test_hf_fp8_tp_patches_transformers_before_loading_and_finalizes_after(monkeypatch):
    """`nnsight-hf/0-8-1/fp8/tp8` reaches HFBackend as `fp8_tp`, whose load installs the FP8 scale
    patch and passes compressed-tensors' optimized-inference config before LanguageModel builds
    the model, then removes the decompression hook from the loaded module."""
    import types

    from isb.backends import hf, hf_ct_fp8_tp

    chosen = layout.config("nnsight-hf/0-8-1/fp8/tp8")
    assert chosen.tag == "isb-nnsight-hf-0-8-1-tf5-19-fp8:local"
    assert (chosen.gpus, chosen.ranks) == (8, 8)
    calls = []
    monkeypatch.setattr(hf_ct_fp8_tp, "install", lambda: calls.append("install"))
    monkeypatch.setattr(hf_ct_fp8_tp, "finalize", lambda module: calls.append(("finalize", module)))

    class LanguageModel:
        def __init__(self, repo, **kw):
            calls.append(("load", repo, type(kw["quantization_config"]).__name__,
                          kw["quantization_config"].use_optimized_inference,
                          kw["distributed_config"].tp_size, kw["dtype"]))
            self._module = "the transformers model"

    class CompressedTensorsConfig:          # the real one needs compressed-tensors (the image has it)
        def __init__(self, use_optimized_inference=False):
            self.use_optimized_inference = use_optimized_inference

    import transformers
    monkeypatch.setattr(transformers, "CompressedTensorsConfig", CompressedTensorsConfig)
    monkeypatch.setitem(sys.modules, "nnsight", types.SimpleNamespace(LanguageModel=LanguageModel))
    monkeypatch.setenv("LOCAL_RANK", "0")
    import torch
    monkeypatch.setattr(torch.cuda, "set_device", lambda index: None)
    be = hf.HFBackend(**chosen.options)
    be.load("org/fp8-checkpoint")
    assert calls == ["install",
                     ("load", "org/fp8-checkpoint", "CompressedTensorsConfig", True, 8, torch.bfloat16),
                     ("finalize", "the transformers model")]
    with pytest.raises(ValueError, match="fp8_tp needs tp_size > 1"):
        hf.HFBackend(fp8_tp=True)


@pytest.mark.parametrize("config,coalesce", [
    ("paper", True), ("paper/no-coalesce", False), ("paper/opt/taps/no-coalesce", False)])
def test_no_coalesce_configs_turn_off_the_engines_coalescer(monkeypatch, config, coalesce):
    import importlib
    import json
    from types import SimpleNamespace

    monkeypatch.delenv("NNSIGHT_VLLM_COALESCE", raising=False)
    monkeypatch.setenv("ISB_ENGINE_OPTIONS", json.dumps(layout.config(f"nnsight-vllm/{config}").options))
    monkeypatch.setattr(importlib.import_module("backends.nnsight-vllm.backend_opt"),
                        "spec_taps", lambda spec: ["decoder_blocks.3.output"])
    be, run = importlib.import_module("backends.nnsight-vllm.backend").create_backend(
        SimpleNamespace(vllm_kwargs={}))
    # the workers read the switch from the environment they inherit
    assert ("NNSIGHT_VLLM_COALESCE" not in __import__("os").environ) == coalesce
    assert be.coalesce is coalesce and run.engine.params["coalesce"] is coalesce
    assert "coalesce" not in be._engine_kwargs()


def test_async_opt_installs_and_clears_edits_on_the_engine_loop():
    import asyncio
    import importlib
    import threading
    from types import SimpleNamespace

    opt = importlib.import_module("backends.nnsight-vllm.backend_opt")
    calls = []

    class Registration:
        async def ainstall(self, payload):
            calls.append(("install", payload, asyncio.get_running_loop()))

        async def auninstall(self):
            calls.append(("uninstall", None, asyncio.get_running_loop()))

        def install(self, payload):
            raise NotImplementedError("a plain install on an async engine")

        def clear(self):            # nnsight's clear calls uninstall
            self.uninstall()

    async def aattach(name, module, rows=None):
        calls.append(("attach", (name, rows), asyncio.get_running_loop()))
        return module

    model = SimpleNamespace(edit=lambda **kw: SimpleNamespace(_handle=Registration),
                            aattach=aattach)
    be = opt.NnsightAsyncOptBackend()
    be._install_on_loop(model)
    assert model.attach("sum", "module", rows="token") == "module"      # awaited on the loop
    assert calls.pop() == ("attach", ("sum", "token"), be._loop)

    def first_call(key):
        handle = model.edit(name=opt.EDIT)._handle()      # what the tracer's exit installs with
        handle.install(b"block")
        be.remember_edit(key, handle)

    first_call("k")
    with be.concurrent_session():                            # a client thread beside the loop
        worker = threading.Thread(target=first_call, args=("k",))
        worker.start()
        worker.join()
    assert be.edit_installed("k")
    be.clear_edit()
    assert [c[0] for c in calls] == ["install", "install", "uninstall", "uninstall"]
    assert all(c[2] is be._loop for c in calls)              # the duplicate is cleared, the first kept


def test_opt_taps_name_each_family_blocks_where_vllm_mounts_them():
    import importlib

    from isb.sweep.spec import instantiate
    from isb.workloads import WORKLOADS

    spec_taps = importlib.import_module("backends.nnsight-vllm.backend_opt").spec_taps
    lens, _ = instantiate(WORKLOADS["jacobian_lens"], "qwen3.5-4b")    # behind `language_model.`
    assert spec_taps(lens) == ["language_model.model.layers.*.output"]
    steer, _ = instantiate(WORKLOADS["steering"], "gpt2")
    assert spec_taps(steer) and all(t.startswith("transformer.h.") for t in spec_taps(steer))
    ablate, _ = instantiate(WORKLOADS["ablation"], "gpt2")               # gpt2 names it `attn`
    assert any(t.endswith(".attn.output") for t in spec_taps(ablate))


@pytest.mark.parametrize("text,error", [
    ("images: {a: {}}\nconfigs: {default: {image: b}}\n", "names image"),
    ("images: {a: {}}\nconfigs: {default: {image: a, extra: 1}}\n", "takes"),
    ("images: {a: {}}\nconfigs: {default: {image: a, options: {}, gpus: 0}}\n", "positive integer"),
    ("images: {a: {}}\nconfigs: {default: {image: a}}\n", "options mapping"),
    ("images: {a: {}}\nconfigs: {'bad name': {image: a}}\n", "config name"),
    ("images: {a: [x]}\nconfigs: {default: {image: a}}\n", "ARG names"),
    ("images: {a: {}}\n", "mappings"),
])
def test_catalog_rejects_malformed_entries(tmp_path, text, error):
    system = tmp_path / "backends" / "probe"
    system.mkdir(parents=True)
    (system / "configs.yml").write_text(text)
    with pytest.raises(ValueError, match=error):
        layout.catalog("probe", tmp_path)


@pytest.mark.parametrize("config,vectorized", [
    ("paper/opt/vectorized", True), ("paper/opt/taps", True), ("paper/async/opt/taps", True),
    ("paper/opt/taps/tp4", True), ("paper/opt/taps/tp8", True), ("paper/async/opt/taps/tp4", True),
    ("paper/opt/taps/pp2-tp4", True), ("paper/opt/taps/pp4-tp2", True),
    ("paper/opt/taps/pp2-tp4/no-elision", True), ("paper/opt/taps/pp4-tp2/no-elision", True),
    ("paper/opt/taps/ep2", True), ("paper/opt/taps/ep4", True), ("paper/opt/taps/ep8", True),
    ("paper/opt", False), ("paper/opt/no-coalesce", False), ("paper/opt/inline", False),
    ("paper/opt/inline/no-coalesce", False), ("paper/opt/taps/inline", False),
    ("0-8-2/opt/taps", False)])
def test_vectorized_configs_hand_the_cells_a_vectorized_backend(monkeypatch, config, vectorized):
    import importlib
    import json
    from types import SimpleNamespace

    monkeypatch.delenv("NNSIGHT_VLLM_COALESCE", raising=False)
    monkeypatch.setenv("ISB_ENGINE_OPTIONS", json.dumps(layout.config(f"nnsight-vllm/{config}").options))
    monkeypatch.setattr(importlib.import_module("backends.nnsight-vllm.backend_opt"),
                        "spec_taps", lambda spec: ["decoder_blocks.3.output"])
    be, run = importlib.import_module("backends.nnsight-vllm.backend").create_backend(
        SimpleNamespace(vllm_kwargs={}))
    assert be.vectorized is vectorized
    assert "vectorized" not in be._model_kwargs()           # a cell option, never an engine one
    assert run.engine.params.get("vectorized", False) is vectorized
    assert ("vectorized" in run.engine.params) is vectorized    # the other records keep their keys


def test_the_trace_configs_and_the_eager_vectorized_config_are_as_eq2_runs_them():
    from isb.suites import _EQ2_PAPER

    for name in ("paper", "paper/tp4", "paper/tp8", "paper/async/tp4"):
        assert "vectorized" not in layout.config(f"nnsight-vllm/{name}").options
    eager = layout.config("nnsight-vllm/paper/opt/vectorized").options
    assert eager["mode"] == "opt" and eager["vectorized"] is True and "taps" not in eager
    assert "nnsight-vllm/paper/opt/vectorized" in _EQ2_PAPER
