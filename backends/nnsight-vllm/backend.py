"""nnsight on vLLM. `mode` in the engine options selects the realization: `sync` (the default)
runs nnsight's `VLLM(mode="sync")`, the units of a call as one trace of several invokes; `async`
runs its AsyncLLM with one request per unit; `opt` runs installed edits and plain requests
(backend_opt.py, cells_opt.py); `serve` sends the sync form's traces to a separately started
nnsight-serve at `ISB_SERVE_URL` (with `ISB_SERVE_API_KEY` when the server requires one)."""
import os

from isb.backends.vllm_async import VLLMAsyncBackend
from isb.backends.vllm_serve import VLLMServeBackend
from isb.backends.vllm_sync import VLLMSyncBackend
from isb.jobs.worker import merge_requirements, options
from isb.runs import DeploymentConfig, EngineConfig, RunConfig


def create_backend(spec):
    params = merge_requirements(spec.vllm_kwargs, options())
    mode = params.pop("mode", "sync")
    if mode == "opt":
        from . import backend_opt

        return backend_opt.create(spec, params)
    # nnsight builds the engine with enforce_eager=not taps (nnsight modeling/vllm/vllm.py); no taps here.
    engine = {**params, "enforce_eager": True}
    if mode == "serve":
        url = os.environ.get("ISB_SERVE_URL")
        if not url:
            raise ValueError("mode serve needs ISB_SERVE_URL, the endpoint of a running nnsight-serve")
        key = os.environ.get("ISB_SERVE_API_KEY") or None
        backend = VLLMServeBackend(url, api_key=key, **params)
        # The options are the engine settings the server was started with, recorded as given; the
        # server's engine is nnsight's async VLLM (nnsight-serve's cli.py).
        return backend, RunConfig(EngineConfig("vllm", mode="async", params=engine),
                                  DeploymentConfig(kind="serve", host=backend.url,
                                                   api_key_env="ISB_SERVE_API_KEY" if key else None))
    if mode == "async":
        cls = VLLMAsyncBackend
    elif mode == "sync":
        cls = VLLMSyncBackend
    else:
        raise ValueError(f"mode must be sync, async, opt or serve, not {mode!r}")
    return cls(**params), RunConfig(EngineConfig("vllm", mode=mode, params=engine))
