"""nnsight on vLLM. `mode` in the engine options selects the realization: `sync` (the default)
runs nnsight's `VLLM(mode="sync")`, the units of a call as one trace of several invokes; `async`
runs its AsyncLLM with one request per unit; `opt` runs installed edits and plain requests
(backend_opt.py, cells_opt.py, with `drive: async` or `mode: opt_async` on AsyncLLM)."""
from isb.backends.vllm_async import VLLMAsyncBackend
from isb.backends.vllm_sync import VLLMSyncBackend
from isb.jobs.worker import merge_requirements, options
from isb.runs import EngineConfig, RunConfig


def create_backend(spec):
    params = merge_requirements(spec.vllm_kwargs, options())
    mode = params.pop("mode", "sync")
    if mode == "opt_async":
        params.setdefault("drive", "async")
        mode = "opt"
    if mode == "opt":
        from . import backend_opt

        return backend_opt.create(spec, params)
    if mode == "async":
        cls = VLLMAsyncBackend
    elif mode == "sync":
        cls = VLLMSyncBackend
    else:
        raise ValueError(f"mode must be sync, async, opt or opt_async, not {mode!r}")
    # nnsight builds the engine with enforce_eager=not taps (nnsight modeling/vllm/vllm.py); no taps here.
    run = RunConfig(EngineConfig("vllm", mode=mode, params={**params, "enforce_eager": True}))
    return cls(**params), run
