"""CPU-only unit tests for `nnsight-vllm` `opt/taps/async` backend, session planning, and cells."""
import asyncio
import importlib
import pickle
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from isb.jobs import contract, layout, session  # noqa: E402
from isb.jobs.cli import _recipe, parser  # noqa: E402
from isb.methodologies import registry  # noqa: E402
from isb.suites import cases  # noqa: E402
from isb.sweep.spec import BaselineSpec, CellConfig, ExecutionRegime, TaskSpec  # noqa: E402


def _load_opt_modules(monkeypatch):
    """Import `backend`, `backend_opt`, and `cells_opt` into an isolated `registry.CELLS`."""
    isolated = {k: v for k, v in registry.CELLS.items()
                if k[2] not in ("nnsight_opt", "nnsight_opt_async")}
    monkeypatch.setattr(registry, "CELLS", isolated)
    for mod in ("backends.nnsight-vllm.cells_opt",
                "backends.nnsight-vllm.backend_opt",
                "backends.nnsight-vllm.backend"):
        sys.modules.pop(mod, None)
    return (
        importlib.import_module("backends.nnsight-vllm.backend"),
        importlib.import_module("backends.nnsight-vllm.backend_opt"),
        importlib.import_module("backends.nnsight-vllm.cells_opt"),
    )


def test_opt_async_configs_and_session_tap_grouping(tmp_path):
    for cfg_name, expected_gpus, expected_taps in (
        ("nnsight-vllm/0-8-1/opt/async", 1, None),
        ("nnsight-vllm/0-8-1/opt/async/tp2", 2, None),
        ("nnsight-vllm/0-8-1/opt/async/tp4", 4, None),
        ("nnsight-vllm/0-8-1/opt/taps/async", 1, "auto"),
        ("nnsight-vllm/0-8-1/opt/taps/async/tp2", 2, "auto"),
        ("nnsight-vllm/0-8-1/opt/taps/async/tp4", 4, "auto"),
    ):
        cfg = layout.config(cfg_name)
        assert cfg.gpus == expected_gpus
        assert cfg.ranks == 1
        assert cfg.options["mode"] == "opt"
        assert cfg.options["drive"] == "async"
        assert cfg.options.get("taps") == expected_taps

    # Legacy configs stay untouched.
    assert "drive" not in layout.config("nnsight-vllm/0-8-1/opt/taps").options
    assert layout.config("nnsight-vllm/0-8-1/async").options == {
        "dtype": "bfloat16", "gpu_memory_utilization": 0.85,
        "enable_prefix_caching": False, "mode": "async",
    }

    keep = [
        "every layer, last token",
        "add toward ' Rome' at half depth",
        "half depth residual stream, every decode step",
        "add toward ' Rome' at half depth, every step, scaled by each token's norm",
    ]
    args = parser().parse_args([
        "run", "--workload", "logit_lens", "steering", "gen_capture", "gen_steering",
        "--model", "qwen2.5-7b",
        "--backends", "nnsight-vllm/0-8-1/opt/taps/async", "nnsight-vllm/0-8-1/opt/async",
        "--labels", *keep,
    ])
    _, entries, settings = _recipe(args)
    specs, _ = cases(entries, settings["realizations"], labels=args.labels)
    jobs = []
    for idx, spec in enumerate(specs):
        job_dir = tmp_path / f"exp-{idx}"
        exp = contract.prepare(spec, job_dir)
        jobs.append((job_dir, exp, spec))

    plans = session.plan_sessions(jobs, [layout.canonical(b) for b in settings["backends"]])
    by_backend = {}
    for p in plans:
        by_backend.setdefault(p.backend, []).append(len(p.items))
    # steering + gen_capture + gen_steering all tap layer 14 -> 1 load; logit_lens taps all -> 1 load.
    assert sorted(by_backend["nnsight-vllm/0-8-1/opt/taps/async"]) == [1, 3]
    # opt/async without taps shares 1 load across all 4 workloads.
    assert by_backend["nnsight-vllm/0-8-1/opt/async"] == [4]


def test_create_backend_preserves_sync_and_selects_opt_async(monkeypatch):
    nnsight_be, _, _ = _load_opt_modules(monkeypatch)

    spec = CellConfig(
        "s1", "steering", "llama", "Qwen/Qwen2.5-7B-Instruct",
        [ExecutionRegime("interactive", ["p1"])],
        [TaskSpec("r1", {"layer": 14, "alpha": 6.0})],
        BaselineSpec({"layer": 14, "alpha": 0.0}),
        n_layers=28, warmup=0, n_trials=1,
    )

    monkeypatch.setenv("ISB_ENGINE_OPTIONS", '{"mode":"opt","drive":"async","taps":"auto"}')
    be, run = nnsight_be.create_backend(spec)
    assert be.name == "nnsight_opt_async"
    assert be.concurrent_requests is True
    assert be.taps == ("model.layers.14.output",)
    assert run.engine.mode == "nnsight-opt-async"
    assert run.engine.params["enforce_eager"] is False
    assert run.engine.params["taps"] == ["model.layers.14.output"]
    # Picklable (__getstate__ drops loop/thread/edit/lock).
    assert pickle.dumps(be)

    monkeypatch.setenv("ISB_ENGINE_OPTIONS", '{"mode":"opt_async","taps":"auto"}')
    be_alias, run_alias = nnsight_be.create_backend(spec)
    assert be_alias.name == "nnsight_opt_async"
    assert run_alias.engine.mode == "nnsight-opt-async"

    monkeypatch.setenv("ISB_ENGINE_OPTIONS", '{"mode":"opt","taps":"auto"}')
    be_sync, run_sync = nnsight_be.create_backend(spec)
    assert be_sync.name == "nnsight_opt"
    assert run_sync.engine.mode == "nnsight-opt"
    assert be_sync.taps == ("model.layers.14.output",)

    monkeypatch.setenv("ISB_ENGINE_OPTIONS", '{"mode":"async"}')
    be_plain_async, run_plain_async = nnsight_be.create_backend(spec)
    assert be_plain_async.name == "vllm_async"
    assert run_plain_async.engine.params["enforce_eager"] is True

    workloads = (
        "logit_lens", "residual_readout", "activation_harvest", "gen_capture",
        "steering", "gen_steering", "activation_patching", "ablation", "jacobian_lens",
    )
    for fam in ("llama", "qwen3_5", "nemotron"):
        for w in workloads:
            assert registry.get_cell(w, fam, "nnsight_opt") is not None, (w, fam)
            assert registry.get_cell(w, fam, "nnsight_opt_async") is not None, (w, fam)


def test_opt_async_concurrent_edit_install_and_clear_are_thread_safe(monkeypatch):
    _, backend_opt, cells_opt = _load_opt_modules(monkeypatch)

    # Stub checkpoint_direction + resolve_token + nnsight error helper for CPU-only test.
    monkeypatch.setattr(cells_opt, "checkpoint_of", lambda model: "fake/repo")
    monkeypatch.setattr(cells_opt, "checkpoint_direction", lambda repo, tok: torch.ones(4))
    monkeypatch.setattr(cells_opt, "resolve_token", lambda tok, target: 1)

    class _FakeTensor(torch.Tensor):
        def save(self):
            return self

    def _raise_deferred(err):
        if err is not None:
            raise err

    monkeypatch.setitem(sys.modules, "nnsight", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "nnsight.intervention", SimpleNamespace())
    monkeypatch.setitem(
        sys.modules, "nnsight.intervention.errors",
        SimpleNamespace(raise_deferred=_raise_deferred),
    )

    install_calls = []
    clear_calls = []
    generate_calls = []
    install_loops = []

    class FakeEditContext:
        def __init__(self, name):
            self.name = name
            self.handle = SimpleNamespace(aclear=self._aclear)

        async def _aclear(self):
            clear_calls.append(self.name)

        async def __aenter__(self):
            await asyncio.sleep(0.01)  # widen race window if unguarded!
            install_loops.append(asyncio.get_running_loop())
            install_calls.append(self.name)
            return SimpleNamespace(all=lambda: []), self.handle

        async def __aexit__(self, *exc):
            return False

    class FakeTraceContext:
        def __init__(self, model, prompt, **kwargs):
            self.model = model
            self.prompt = prompt
            self.backend = self._finish()

        async def _finish(self):
            await asyncio.sleep(0.001)
            return SimpleNamespace(
                saves={
                    "ca": torch.full((2, 4), 3.0),
                    "row": torch.tensor([[5]]) if self.model._next_is_tokens else torch.ones(1, 8),
                }
            )

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    class FakeLayer(SimpleNamespace):
        pass

    class FakeModel:
        def __init__(self):
            self.tokenizer = SimpleNamespace(eos_token_id=2)
            self.model = SimpleNamespace(
                layers=[FakeLayer(output=(_FakeTensor(torch.ones(2, 4)), _FakeTensor(torch.zeros(2, 4))))
                        for _ in range(4)],
                norm=lambda x: x,
            )
            self.lm_head = SimpleNamespace(weight=torch.ones(8, 4))
            self.logits_processor = lambda head, x: x
            self.logits = _FakeTensor(torch.ones(1, 8))
            self.samples = _FakeTensor(torch.tensor([[5]]))
            self.vllm_entrypoint = SimpleNamespace(shutdown=lambda: None)
            self._next_is_tokens = True

        def edit(self, *, name=None):
            return FakeEditContext(name)

        def trace(self, prompt, **kwargs):
            return FakeTraceContext(self, prompt, **kwargs)

        async def generate(self, prompts, **kwargs):
            generate_calls.append((list(prompts), kwargs.get("edits")))
            await asyncio.sleep(0.002)
            return [
                SimpleNamespace(
                    outputs=[SimpleNamespace(token_ids=[7] * kwargs.get("max_tokens", 1))],
                    saves={"logits": torch.ones(1, 8)},
                    nnsight_error=None,
                )
                for _ in prompts
            ]

    be = backend_opt.NnsightOptAsyncBackend(taps=("model.layers.2.output",))
    model = FakeModel()
    steer_cell = registry.get_cell("steering", "llama", "nnsight_opt_async")
    assert steer_cell is not None

    with be.concurrent_session():
        def worker(i):
            return steer_cell(be, model, [f"prompt-{i}"], layer=2, alpha=6.0, check=False)

        with ThreadPoolExecutor(max_workers=16) as pool:
            outs = list(pool.map(worker, range(32)))

    assert len(outs) == 32
    assert all(torch.equal(o, torch.tensor([[7]])) for o in outs)
    # Concurrent callers must install the edit ONCE and run generate 32 times with edits=["isb-cell"].
    assert install_calls == ["isb-cell"]
    assert install_loops == [be._loop]
    assert len(generate_calls) == 32
    assert all(edits == ["isb-cell"] for _, edits in generate_calls)

    # Switching to check=True clears previous edit and installs check edit once.
    out_check = steer_cell(be, model, ["p0"], layer=2, alpha=6.0, check=True)
    assert out_check.shape == (1, 8)
    assert clear_calls == ["isb-cell"]
    assert len(install_calls) == 2

    # activation_patching_async clears the active edit and runs gathered per-pair async traces.
    patch_cell = registry.get_cell("activation_patching", "llama", "nnsight_opt_async")
    model._next_is_tokens = True
    patch_toks = patch_cell(be, model, [("c0", "x0"), ("c1", "x1")], layer=2, patch=True, check=False)
    assert patch_toks.shape == (2, 1)
    assert clear_calls == ["isb-cell", "isb-cell"]
    model._next_is_tokens = False
    patch_logits = patch_cell(be, model, [("c0", "x0"), ("c1", "x1")], layer=2, patch=True, check=True)
    assert patch_logits.shape == (2, 8) and patch_logits.dtype == torch.float32

    # Deferred worker error in output.nnsight_error surfaces instead of returning corrupt saves.
    class BadError(RuntimeError):
        pass

    async def bad_generate(prompts, **kwargs):
        return [SimpleNamespace(outputs=[SimpleNamespace(token_ids=[1])], saves={},
                                nnsight_error=BadError("worker boom"))]

    model.generate = bad_generate
    with pytest.raises(BadError, match="worker boom"):
        be.run_edit(model, ["p0"])

    be.teardown(model)
