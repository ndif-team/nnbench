"""nnsight on vLLM in its fastest documented realization (the optimal-performance axis).

Same nnsight release and engine as `nnsight-vllm/default`, but each workload uses the form nnsight
0.8 documents as cheapest for repeated calls (docs/models/vllm-editing.md, vllm.md):

- a block whose parameters are fixed per task is installed on the engine once with
  `model.edit(name=...)` (or `async with model.edit(name=...)` on AsyncLLM) and every timed call
  that intervenes is a plain request that selects it with `edits=[name]`, so the block is not
  serialized per request (a call with nothing to write or read, such as steering at alpha 0,
  selects none);
- a block that needs a per-call value (patching's clean activation) stays a trace, bound to the
  layer handles it touches rather than the root model, which would ship the whole envoy tree;
- writes land in place, and readout reads only the last row.

With `taps` in the engine options (`"auto"` derives them from the spec) the engine replays CUDA
graphs and serves only those locations (vLLM's breakable graphs; vLLM 0.27 or newer): the
`*/opt/taps` configs. `drive: async` (or `mode: opt_async`) runs the same realized edits on
nnsight's `VLLM(mode="async")` AsyncLLM engine (`*/opt/taps/async`) for concurrent serving.
The cells are in cells_opt.py, registered for `nnsight_opt` and `nnsight_opt_async`;
backend.py hands `mode: opt` here.
"""
import contextlib
import importlib.util
import os
import shutil
import tempfile
import threading

from isb.backends.base import prompts_of
from isb.backends.vllm_async import VLLMAsyncBackend, clock_engine
from isb.backends.vllm_sync import VLLMSyncBackend
from isb.perf.load import record_engine_stats
from isb.jobs.session import spec_taps
from isb.runs import EngineConfig, RunConfig

EDIT = "isb-cell"                       # the one installed edit's name; every request names it


class _OptEditMixin:
    """Shared taps loading and installed-edit tracking across sync and async opt backends."""

    def _init_opt(self, taps=(), export_dir=None):
        self.taps = tuple(taps)
        self._edit = None               # (key, handle) of the edit installed on the engine
        self._owns_export_dir = False
        if export_dir == "auto":
            root = os.environ.get("ISB_EXPORT_DIR") or None
            export_dir = tempfile.mkdtemp(prefix="isb-nnsight-export-", dir=root)
            self._owns_export_dir = True
        self.export_dir = export_dir

    @property
    def has_export_store(self) -> bool:
        """True when an export directory is configured and this nnsight release provides
        `nnsight.modeling.vllm.store` (worker-side O_DIRECT bulk export)."""
        return bool(self.export_dir) and importlib.util.find_spec("nnsight.modeling.vllm.store") is not None

    def _load_vllm(self, repo: str, *, mode: str):
        from nnsight.modeling.vllm import VLLM

        kw = self._engine_kwargs()
        if self.tensor_parallel_size > 1:
            kw["tensor_parallel_size"] = self.tensor_parallel_size
        if self.taps:
            kw["taps"] = list(self.taps)
        if self.has_export_store:
            kw["export_dir"] = self.export_dir
        if mode == "async":
            kw.setdefault("disable_log_stats", True)
        return VLLM(repo, mode=mode, dispatch=True,
                    gpu_memory_utilization=self.gpu_memory_utilization, **kw)

    def edit_installed(self, key) -> bool:
        return self._edit is not None and self._edit[0] == key

    def remember_edit(self, key, handle) -> None:
        self._edit = (key, handle)

    @staticmethod
    def _format_outputs(outputs, *, tokens: bool):
        import torch

        if tokens:
            return torch.tensor([list(output.outputs[0].token_ids) for output in outputs])
        return [output.saves for output in outputs]

    def reset_experiment(self, model) -> None:
        with contextlib.suppress(Exception):
            self.clear_edit()
        super().reset_experiment(model)

    def teardown(self, model) -> None:
        with contextlib.suppress(Exception):
            self.clear_edit()
        if getattr(self, "_owns_export_dir", False) and getattr(self, "export_dir", None):
            shutil.rmtree(self.export_dir, ignore_errors=True)
        super().teardown(model)


class NnsightOptBackend(_OptEditMixin, VLLMSyncBackend):
    name = "nnsight_opt"

    def __init__(self, taps=(), export_dir=None, **kwargs):
        super().__init__(**kwargs)
        self._init_opt(taps, export_dir=export_dir)

    def load(self, repo: str):
        return self._load_vllm(repo, mode="sync")

    def flush_exports(self, model) -> None:
        """Wait for all worker-side store exports to reach disk (os.fsync completed)."""
        model.export_flush()

    def clear_edit(self) -> None:
        if self._edit is not None:
            _, handle = self._edit
            self._edit = None
            handle.clear()

    def _finish(self, result):
        record_engine_stats(result)     # the blocking engine's own token times, where it keeps them
        return result

    def run_edit(self, model, prompts, *, max_tokens=1, tokens=False):
        """One plain request per prompt in one `generate` call, each running the installed edit,
        or none when no edit is installed; returns each request's saves in prompt order, or with
        `tokens` the ids each request generated, `[B, max_tokens]` (a plain `generate` returns
        vLLM's request outputs, nnsight 0.8.1 and 0.8.2 `VLLM._generate`)."""
        outputs = self._finish(model.generate(
            list(prompts), max_tokens=max_tokens, min_tokens=max_tokens,
            temperature=0.0, top_p=1, edits=[EDIT] if self._edit else []))
        return self._format_outputs(outputs, tokens=tokens)

    def plain(self, model, units, *, new_tokens=1):
        """Plain requests with no edit selected (named edits run only when asked for)."""
        self._finish(model.generate(
            prompts_of(units), max_tokens=new_tokens, min_tokens=new_tokens,
            temperature=0.0, top_p=1, edits=[]))


class NnsightOptAsyncBackend(_OptEditMixin, VLLMAsyncBackend):
    """Installed-edit + breakable-CUDA-graph backend on nnsight's `AsyncLLM` (`mode="async"`)."""

    name = "nnsight_opt_async"
    concurrent_requests = True

    def __init__(self, taps=(), export_dir=None, **kwargs):
        super().__init__(**kwargs)
        self._init_opt(taps, export_dir=export_dir)
        self.edit_lock = threading.RLock()

    def flush_exports(self, model) -> None:
        """Wait for all worker-side store exports on AsyncLLM to reach disk."""
        async def _flush():
            if hasattr(model, "aexport_flush"):
                await model.aexport_flush()
            else:
                await model.vllm_entrypoint.collective_rpc("nnsight_export_flush")

        self._run_coro(_flush())

    def __getstate__(self):
        state = super().__getstate__()
        state["_edit"] = None
        state["edit_lock"] = None
        return state

    def load(self, repo: str):
        return clock_engine(self._load_vllm(repo, mode="async"))

    def clear_edit(self) -> None:
        with self.edit_lock:
            if self._edit is not None:
                _, handle = self._edit
                self._edit = None
                self._run_coro(handle.aclear())

    def run_edit(self, model, prompts, *, max_tokens=1, tokens=False):
        """Submit plain requests onto AsyncLLM selecting the installed edit (if any) on `self._loop`."""
        from nnsight.intervention.errors import raise_deferred

        with self.edit_lock:
            edits = [EDIT] if self._edit is not None else []
        prompt_list = list(prompts)

        async def _gen():
            return await model.generate(
                prompt_list,
                max_tokens=max_tokens,
                min_tokens=max_tokens,
                temperature=0.0,
                top_p=1,
                edits=edits,
            )

        outputs = self._run_coro(_gen())
        for output in outputs:
            raise_deferred(getattr(output, "nnsight_error", None))
        return self._format_outputs(outputs, tokens=tokens)

    def plain(self, model, units, *, new_tokens=1):
        """Plain AsyncLLM requests with no edit selected."""
        import uuid

        from vllm import SamplingParams

        params = SamplingParams(
            temperature=0.0,
            top_p=1,
            max_tokens=new_tokens,
            min_tokens=new_tokens,
            extra_args={"nnsight_edits": []},
        )

        async def one(prompt):
            async for _ in model.vllm_entrypoint.generate(prompt, params, uuid.uuid4().hex):
                pass

        self._gather([one(p) for p in prompts_of(units)])


def create(spec, params):
    """The opt backend and its run record for the engine options `params` (mode removed)."""
    from . import cells_opt  # noqa: F401  (registers the nnsight_opt and nnsight_opt_async cells)

    drive = params.pop("drive", "sync")
    if drive not in ("sync", "async"):
        raise ValueError(f"opt drive must be sync or async, not {drive!r}")
    taps = params.pop("taps", ())
    if taps == "auto":
        taps = spec_taps(spec)
    export_dir = params.pop("export_dir", None)
    if export_dir is None and getattr(spec, "methodology", None) == "activation_harvest":
        if importlib.util.find_spec("nnsight.modeling.vllm.store") is not None:
            export_dir = "auto"

    # nnsight builds LLM / AsyncLLM with enforce_eager=not taps (modeling/vllm/vllm.py).
    mode = "nnsight-opt-async" if drive == "async" else "nnsight-opt"
    cls = NnsightOptAsyncBackend if drive == "async" else NnsightOptBackend
    run = RunConfig(EngineConfig("vllm", mode=mode, params={
        **params, "enforce_eager": not taps, "taps": list(taps)}))
    return cls(taps=taps, export_dir=export_dir, **params), run
