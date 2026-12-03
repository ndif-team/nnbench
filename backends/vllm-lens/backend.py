"""The vLLM-Lens backend: UK AISI's vLLM plugin as a system under comparison.

The shared worker drives the cells in cells.py through this backend object; `mode: opt` in the
engine options selects the fastest documented realization (cells_opt.py), and `async_llm: true`
runs the same cells on vLLM's serving engine, AsyncLLM, one request per prompt (`_AsyncLLMEngine`).
vLLM-Lens registers through vLLM's general_plugins entry point and forces enforce_eager on every
engine. 1.3.0 (the `1-3-0` configs, on vLLM 0.30.0) also selects vLLM's V1 model runner, whose
state its hooks read: it sets VLLM_USE_V2_MODEL_RUNNER=0 unless the environment already names a
runner (`_activations_plugin.py`).
"""
import contextlib
import threading
from dataclasses import dataclass, field
from importlib import metadata

from isb.backends.base import Backend, SerialTokenizer, prompts_of
from isb.jobs.worker import merge_requirements, options
from isb.perf.load import clocked_stream, record_blocking_engine
from isb.runs import EngineConfig, RunConfig


@dataclass
class LensModel:
    llm: object
    tokenizer: object
    config: object             # the checkpoint's HF config; model identity reads its revision
    n_layers: int
    dtype: object              # the engine's activation dtype (vLLM's resolved model_config.dtype)
    directions: dict = field(default_factory=dict)   # token id -> unit unembedding row, fetched once
    transports: dict = field(default_factory=dict)   # J-lens transport spec -> maps, built once
    steers: dict = field(default_factory=dict)       # steering row -> the extra_args that steer it
    persistent_key: object = None                    # active LLM.register_hooks key on vllm_lens_opt
    pp_size: int = 1                                 # the engine's pipeline_parallel_size
    # concurrent clients of one engine register a persistent hook once (register_hooks appends)
    persist_lock: object = field(default_factory=threading.Lock)


def prefetched(engine_options):
    """The parameters every rank needs whole before its hooks read them (README "Accessing model
    parameters from hooks"): the head under tensor parallelism, which `ctx.get_parameter` would
    all-gather on every call, and under pipeline parallelism also the final norm, since a stage
    other than the last holds neither (`prefetch_parameters` broadcasts them over the PP group)."""
    if engine_options.get("pipeline_parallel_size", 1) > 1:
        return ["lm_head.weight", "model.norm.weight"]
    if engine_options.get("tensor_parallel_size", 1) > 1:
        return ["lm_head.weight"]
    return []


def clear_persistent_hooks(model) -> None:
    """Remove any persistent hooks registered on `model.llm` (`LLM.register_hooks`) and drop
    accumulated worker contexts."""
    if model.persistent_key is not None and hasattr(model.llm, "clear_hooks"):
        model.llm.clear_hooks()
        model.persistent_key = None


def _with_hooks(model):
    """`model` after one untimed captured request. The plugin installs its decoder-layer hooks on
    the first request that captures, steers or hooks and keeps them for every later forward
    (`_activations_plugin.py`, `install_hooks`), so every timed call, a plain request included, runs
    on the engine in that state whatever ran before it. 1.3.0's Q/K hooks are a second such state,
    installed by the first `output_qk` request (`install_qk_hooks`): the attention case's first
    warm-up call."""
    from vllm import SamplingParams

    model.llm.generate(["The"], SamplingParams(max_tokens=1, extra_args={"output_residual_stream": [0]}),
                       use_tqdm=False)
    return model


class VLLMLensBackend(Backend):
    name = "vllm_lens"

    def __init__(self, **engine_options):
        self.engine_options = engine_options

    def load(self, repo: str):
        import vllm_lens  # noqa: F401  (registers the plugin before the engine is built)
        from transformers import AutoConfig
        from vllm import LLM

        # Request stats on (`vllm.LLM` turns them off unless told): the finished outputs then carry
        # the engine's own token times, reported from every `generate` call on this engine.
        llm = LLM(model=repo, enforce_eager=True,
                  **{"disable_log_stats": False, **self.engine_options})
        record_blocking_engine(llm)
        if prefetched(self.engine_options):
            # ctx.get_parameter all-gathers a vocab-sharded lm_head on every call unless it was
            # prefetched (_helpers/types.py, HookContext.get_parameter); the logit-lens and
            # jacobian-lens examples prefetch it once before generating.
            llm.prefetch_params(prefetched(self.engine_options))
        config = AutoConfig.from_pretrained(repo)
        return _with_hooks(LensModel(llm, llm.get_tokenizer(), config, config.num_hidden_layers,
                                     llm.llm_engine.model_config.dtype,
                                     pp_size=self.engine_options.get("pipeline_parallel_size", 1)))

    def plain(self, model, units, *, new_tokens=1):
        """A plain generate on the plugin's engine: no extra_args and no persistent hooks, so the
        layer hooks installed at load find nothing to capture, steer or call."""
        from vllm import SamplingParams

        clear_persistent_hooks(model)
        model.llm.generate(
            prompts_of(units),
            SamplingParams(max_tokens=new_tokens, min_tokens=new_tokens, temperature=0.0, top_p=1.0),
            use_tqdm=False)

    def between_calls(self, model) -> None:
        super().between_calls(model)
        if model.persistent_key is not None and hasattr(model.llm, "collective_rpc"):
            model.llm.collective_rpc("clear_persistent_hook_results")

    def reset_experiment(self, model) -> None:
        clear_persistent_hooks(model)
        super().reset_experiment(model)

    def collective_rpc(self, model, method, args=()):
        """Through the plugin's `vllm.LLM`, whose `collective_rpc` is vLLM's own (vLLM 0.19.1
        `entrypoints/llm.py`, `LLM.collective_rpc`; vLLM-Lens patches only generate and chat)."""
        return model.llm.collective_rpc(method, args=args)

    def teardown(self, model) -> None:
        clear_persistent_hooks(model)
        model.llm.llm_engine.engine_core.shutdown()


class VLLMLensOptBackend(VLLMLensBackend):
    name = "vllm_lens_opt"


_inner_stream = None        # the clocked stream this process installed under the plugin


def clock_inner_stream() -> None:
    """Report token times from vLLM's own `AsyncLLM.generate`, the stream vLLM-Lens's patch reads
    (`_activations_plugin.py`: `_original_generate`, called inside `_patched_generate`). The patch
    collects captures and hook results over RPC before it yields the finished output, so a clock
    on the patched stream would count that collection in the last token's time; the other systems'
    engines are clocked on the same unpatched stream. Installed once per process."""
    global _inner_stream
    from vllm_lens import _activations_plugin as plugin

    if plugin._original_generate is not _inner_stream:
        _inner_stream = plugin._original_generate = clocked_stream(plugin._original_generate)


class AsyncRequests:
    """`LLM.generate`'s call form over an AsyncLLM, so the cells run unchanged: each prompt is its
    own request under a fresh id, all submitted together on the backend's persistent loop, and the
    finished outputs return in prompt order. vLLM-Lens's AsyncLLM patch attaches `hook_results` and
    `activations` to each finished output (`_activations_plugin.py`, `_patched_generate`)."""

    def __init__(self, engine, gather):
        self.engine = engine                 # vllm.v1.engine.async_llm.AsyncLLM
        self._gather = gather

    def collective_rpc(self, method, args=()):
        return self._gather([self.engine.collective_rpc(method, args=args)])[0]

    def register_hooks(self, hooks):
        """Persistent hooks on the serving engine: the two RPCs vLLM-Lens's own server sends for
        `POST /v1/hooks/register` (`_hooks_router.py`, `register_hooks`), and the flag its
        `AsyncLLM.generate` patch reads to run them on every request (`_patched_generate`:
        `_has_persistent_hooks`). Write-only: results stay on the workers, since collecting them
        drains every request's, so readouts keep per-request hooks."""
        import cloudpickle

        if not getattr(self.engine, "_hooks_installed", False):
            self.collective_rpc("install_hooks")
            self.engine._hooks_installed = True
        self.collective_rpc("set_persistent_hooks", (cloudpickle.dumps(hooks),))
        self.engine._has_persistent_hooks = True

    def clear_hooks(self):
        """`POST /v1/hooks/clear`: remove the persistent hooks and their accumulated contexts."""
        self.collective_rpc("clear_persistent_hooks")
        self.engine._has_persistent_hooks = False

    def generate(self, prompts, params, use_tqdm=False):
        import uuid

        # The patch pops `apply_hooks` and `apply_steering_vectors` off the request's own
        # SamplingParams, so a list-wide params object is copied per request.
        if not isinstance(params, list):
            params = [params.clone() for _ in prompts]

        async def one(prompt, request_params):
            # token times are clocked on the stream underneath the plugin (`clock_inner_stream`)
            async for out in self.engine.generate(prompt, request_params, uuid.uuid4().hex):
                pass
            return out

        return self._gather([one(prompt, p) for prompt, p in zip(prompts, params)])


class _AsyncLLMEngine:
    """vLLM-Lens on vLLM's serving engine, AsyncLLM, in-process: the plugin patches
    `AsyncLLM.generate` for online use (`_activations_plugin.py`, module docstring and
    `_patched_generate`; its tests build `AsyncLLMEngine.from_engine_args`, an alias of AsyncLLM in
    vLLM 0.19.1 `engine/async_llm_engine.py`). The worker matches a request's hooks, steering
    vectors and captures by its external id followed by vLLM's random suffix (`_worker_ext.py`,
    `get_hook_results`; vLLM 0.19.1 `v1/engine/input_processor.py`, `assign_request_id`).
    Concurrent and open-loop clients submit to one engine, which batches them, as a vLLM server
    does. The persistent loop and its session follow backends/vllm-plain/backend.py."""
    # Several client threads may submit at once: AsyncLLM is a serving engine.
    concurrent_requests = True

    def __init__(self, **engine_options):
        # Stats logging is off unless a config asks for it, as `vllm.LLM` and vllm-plain set it.
        super().__init__(**{"disable_log_stats": True, **engine_options})
        self._loop = None
        self._loop_thread = None         # set while a concurrent session runs the loop

    def load(self, repo: str):
        from transformers import AutoConfig, AutoTokenizer
        from vllm.engine.arg_utils import AsyncEngineArgs
        from vllm.usage.usage_lib import UsageContext
        from vllm.v1.engine.async_llm import AsyncLLM

        # AsyncEngineArgs loads the general plugins (vLLM 0.19.1 `engine/arg_utils.py`,
        # `EngineArgs.__post_init__`), so vLLM-Lens patches the engine before it is built.
        # LLM_CLASS: the scheduler defaults `vllm.LLM` derives, as on vllm-plain.
        engine = AsyncLLM.from_engine_args(
            AsyncEngineArgs(model=repo, enforce_eager=True, **self.engine_options),
            usage_context=UsageContext.LLM_CLASS)
        clock_inner_stream()
        if prefetched(self.engine_options):
            # The RPC `LLM.prefetch_params` sends (`_activations_plugin.py`,
            # `_llm_prefetch_params`); AsyncLLM has no such method.
            self._gather([engine.collective_rpc("prefetch_parameters",
                                                args=(prefetched(self.engine_options),))])
        config = AutoConfig.from_pretrained(repo)
        return _with_hooks(LensModel(AsyncRequests(engine, self._gather),
                                     SerialTokenizer(AutoTokenizer.from_pretrained(repo)), config,
                                     config.num_hidden_layers, engine.model_config.dtype,
                                     pp_size=self.engine_options.get("pipeline_parallel_size", 1)))

    def _gather(self, coros):
        """Run the coroutines together on the one persistent loop (a fresh loop per call would close
        the engine's output handler): on this thread, or on a concurrent session's loop thread."""
        import asyncio

        async def every():
            return await asyncio.gather(*coros)

        if self._loop is None:
            self._loop = asyncio.new_event_loop()
        if self._loop_thread is not None:
            return asyncio.run_coroutine_threadsafe(every(), self._loop).result()
        return self._loop.run_until_complete(every())

    @contextlib.contextmanager
    def concurrent_session(self):
        """Run the persistent loop on its own thread while clients submit from theirs."""
        import asyncio
        import threading

        if self._loop_thread is not None:
            raise RuntimeError("a concurrent session is already open")
        if self._loop is None:
            self._loop = asyncio.new_event_loop()
        loop = self._loop
        thread = threading.Thread(target=loop.run_forever, name="isb-vllm-lens-loop", daemon=True)
        thread.start()
        self._loop_thread = thread
        try:
            yield
        finally:
            loop.call_soon_threadsafe(loop.stop)
            thread.join()
            self._loop_thread = None

    def plain(self, model, units, *, new_tokens=1):
        """No extra_args and no persistent hooks, so the patch installs and sends nothing for the
        request."""
        from vllm import SamplingParams

        clear_persistent_hooks(model)
        model.llm.generate(prompts_of(units),
                           SamplingParams(max_tokens=new_tokens, min_tokens=new_tokens,
                                          temperature=0.0, top_p=1.0))

    def collective_rpc(self, model, method, args=()):
        """Through the AsyncLLM's own `collective_rpc`, on the persistent loop."""
        return self._gather([model.llm.engine.collective_rpc(method, args=args)])[0]

    def teardown(self, model) -> None:
        import asyncio

        model.llm.engine.shutdown()
        loop, self._loop = self._loop, None
        if loop is None:
            return

        async def drain():                       # let the engine's cancelled tasks finish
            pending = [task for task in asyncio.all_tasks() if task is not asyncio.current_task()]
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)

        loop.run_until_complete(drain())
        loop.close()


class VLLMLensAsyncBackend(_AsyncLLMEngine, VLLMLensBackend):
    pass


class VLLMLensOptAsyncBackend(_AsyncLLMEngine, VLLMLensOptBackend):
    pass


def create_backend(spec):
    params = merge_requirements(spec.vllm_kwargs, options())
    mode = params.pop("mode", "default")
    if mode not in ("default", "opt"):
        raise ValueError(f"mode must be default or opt, not {mode!r}")
    # async_llm: the engine is vLLM's AsyncLLM, one request per prompt, instead of `vllm.LLM`.
    async_llm = params.pop("async_llm", False)
    if mode == "opt":
        from . import cells_opt  # noqa: F401  (registers the vllm_lens_opt cells)
    cls = {("default", False): VLLMLensBackend, ("opt", False): VLLMLensOptBackend,
           ("default", True): VLLMLensAsyncBackend, ("opt", True): VLLMLensOptAsyncBackend}
    backend = cls[mode, async_llm](**params)
    name = "vllm-lens-opt" if mode == "opt" else "vllm-lens"
    run = RunConfig(EngineConfig("vllm", mode=f"{name}-async" if async_llm else name, params={
        **backend.engine_options, "enforce_eager": True,
        "vllm_lens": metadata.version("vllm-lens")}))
    return backend, run
