"""The interp-engine backend: Neuronpedia / Decode Research's engine on vLLM.

The shared worker drives the cells in cells.py through this backend object. interp-engine's
methods are async and bound to one event loop; `sync_model` is its documented synchronous facade,
holding one loop for the model's life.
"""
import contextlib
import threading
from dataclasses import dataclass, field
from importlib import metadata

from isb.backends.base import Backend, SerialTokenizer, prompts_of
from isb.jobs.worker import merge_requirements, options
from isb.perf.load import clocked_stream
from isb.runs import EngineConfig, RunConfig


@dataclass
class EngineModel:
    engine: object             # interp_engine SyncModel over the vLLM backend
    tokenizer: object          # the checkpoint's HF tokenizer, used exactly as the nnsight cells
                               # do, one call at a time across client threads (SerialTokenizer)
    config: object             # the checkpoint's HF config; model identity reads its revision
    n_layers: int
    maps: dict = field(default_factory=dict)      # J-lens transport maps, built once per model
    directions: dict = field(default_factory=dict)  # unit unembedding rows by token id, read once
    steer_lock: threading.Lock = field(default_factory=threading.Lock)
    global_steer_key: object = None


def clear_global_steering(model) -> None:
    """Release any process-global `set_steering` lease active on `model`."""
    with model.steer_lock:
        if model.global_steer_key is not None:
            model.engine.runner.run(model.engine.model.clear_steering())
            model.global_steer_key = None


class InterpEngineBackend(Backend):
    name = "interp_engine"

    # The sync facade submits every call to one event loop on its own thread
    # (`interp_engine/_loop.py`, LoopRunner.run: one submission per call, from any thread; from
    # 1.13 it carries the caller's context, so an open `steer()` block reaches the request), and
    # `capture` and the per-request lens ops are documented as safe to call concurrently with
    # other requests (`vllm_backend.py`), so client threads calling the cells at once overlap on
    # the engine's scheduler (design.md §12.17); nothing to open.
    concurrent_requests = True

    @contextlib.contextmanager
    def concurrent_session(self):
        yield

    def __init__(self, backend="vllm", **engine_options):
        # backend: interp-engine's engine choice (load.py). "vllm" hooks the eager forward and
        # serves every point; "vllm-static" replays CUDA graphs over the taps it bakes in
        # (resid_post at every layer by default), its documented fast mode.
        self.backend = backend
        self.engine_options = engine_options

    def load(self, repo: str):
        from interp_engine import load_model, sync_model
        from transformers import AutoConfig, AutoTokenizer

        engine = sync_model(load_model(repo, backend=self.backend, **self.engine_options))
        engine.warmup()
        # Token times of every generating request, clocked on the AsyncLLM stream `warmup` built
        # (vllm_backend.py: `generate_steps`, `capture_generation` and the steered generations all
        # read `self.engine.generate`), the boundary the other systems' engines are clocked at.
        served = engine.model.engine
        served.generate = clocked_stream(served.generate)
        config = AutoConfig.from_pretrained(repo)
        model = EngineModel(engine, SerialTokenizer(AutoTokenizer.from_pretrained(repo)), config,
                            config.num_hidden_layers)
        # The engine wraps its runner's input preparation on the first capture, steer or attention
        # registration and keeps the wrapper (vllm_capture/_demux.py, `_ensure_patched`); one
        # untimed captured request puts every timed call, a plain one included, on the engine in
        # that state.
        engine.runner.run(engine.model.capture(model.tokenizer("The")["input_ids"],
                                               [self.warmup_point(config.num_hidden_layers)]))
        return model

    def warmup_point(self, n_layers: int) -> str:
        """The point the load's untimed capture reads: the first static read tap the config
        declares, since a static engine serves only its taps; the last layer's `resid_post` on an
        engine that serves every point (eager, or `static_points="auto"`)."""
        points = self.engine_options.get("static_points")
        if isinstance(points, (list, tuple)) and points:
            return points[0]
        return f"resid_post.{n_layers - 1}"

    def plain(self, model, units, *, new_tokens=1):
        """`generate_steps` with no capture points and no steering spec, one request per prompt,
        issued concurrently on the facade's loop and checked for full `new_tokens` completion."""
        from .cells import _ids, _next_tokens

        clear_global_steering(model)
        return _next_tokens(model, _ids(model, prompts_of(units)), max_tokens=new_tokens)

    def reset_experiment(self, model) -> None:
        with contextlib.suppress(Exception):
            clear_global_steering(model)
        super().reset_experiment(model)

    def collective_rpc(self, model, method, args=()):
        """`AsyncLLM.collective_rpc` of the engine interp-engine builds, one result per rank: the
        facade's `model` property gives the VLLMModel, whose `engine` attribute holds the AsyncLLM
        once `warmup` (in `load`) has built it (vllm_backend.py, `_ensure_engine`); the call runs on
        the facade's loop, the one that engine is bound to. `engine` is backend surface outside
        the sync protocol (as `unembed_rows` is on 1.12.0); the same attribute serves `default`
        and `vllm-static`."""
        return model.engine.runner.run(model.engine.model.engine.collective_rpc(method, args=args))

    def teardown(self, model) -> None:
        with contextlib.suppress(Exception):
            clear_global_steering(model)
        model.engine.shutdown()


#: A static engine with at least this many read taps runs at `STATIC_CAPPED_TOKENS` batched tokens.
STATIC_SITES_CAPPED = 64
STATIC_CAPPED_TOKENS = 2048


def create_backend(spec):
    from isb.jobs.session import spec_static_points, spec_static_writes

    params = merge_requirements(spec.vllm_kwargs, options())
    if params.get("static_points") == "spec":
        # Scope both read taps and write sites to the spec's layers, symmetric with SOMNA's
        # `spec_taps`: read-only specs pass `static_writes=[]` so idle Triton write kernels are
        # not baked into every CUDA graph replay.
        params["static_points"] = spec_static_points(spec)
        params.setdefault("static_writes", spec_static_writes(spec))
    points = params.get("static_points", "auto")
    sites = len(points) if isinstance(points, (list, tuple)) else spec.n_layers   # "auto": every layer
    if params.get("backend") == "vllm-static" and sites >= STATIC_SITES_CAPPED:
        # A static read tap is a per-token buffer of max_num_batched_tokens rows on every rank.
        # At 80 taps of width 8192, 16384 rows are 20 GiB per rank, which interp-engine's own fit
        # approves and the capture then runs out of memory inside a collective; 2048 rows are 2.5 GiB.
        extra = dict(params.get("extra_vllm_kwargs") or {})
        extra["max_num_batched_tokens"] = min(int(extra.get("max_num_batched_tokens", 16384)),
                                              STATIC_CAPPED_TOKENS)
        params["extra_vllm_kwargs"] = extra
    backend = InterpEngineBackend(**params)
    run =RunConfig(EngineConfig("vllm", mode="interp-engine", params={
        **params, "enforce_eager": backend.backend == "vllm",
        # load_model's `num_gpus` is vLLM's tensor_parallel_size (load.py), default 1
        "tensor_parallel_size": int(params.get("num_gpus", 1)),
        "interp_engine": metadata.version("interp-engine")}))
    return backend, run
