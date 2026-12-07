"""nnsight on vLLM. `mode` in the engine options selects the realization: `sync` (the default)
runs nnsight's `VLLM(mode="sync")`, the units of a call as one trace of several invokes; `async`
runs its AsyncLLM with one request per unit; `opt` runs installed edits and plain requests
(backend_opt.py, cells_opt.py).

On SOMNA (`nnsight` paper branch), `taps` (`"auto"` -> `spec_taps(spec)` or an explicit list) is a
first-class `VLLM(...)` constructor option on `sync`, `async`, and `opt` alike, enabling piecewise
CUDA graph replay around tapped module and `.kernel` sites for per-request traces as well as
installed edits.
"""
from isb.backends.vllm_async import VLLMAsyncBackend
from isb.backends.vllm_sync import VLLMSyncBackend
from isb.jobs.worker import merge_requirements, options
from isb.runs import EngineConfig, RunConfig


def create_backend(spec):
    params = merge_requirements(spec.vllm_kwargs, options())
    mode = params.pop("mode", "sync")
    if mode == "opt":
        from . import backend_opt

        return backend_opt.create(spec, params)
    if mode == "async":
        cls = VLLMAsyncBackend
    elif mode == "sync":
        cls = VLLMSyncBackend
    else:
        raise ValueError(f"mode must be sync, async or opt, not {mode!r}")
    taps = params.pop("taps", ())
    if taps == "auto":
        from . import backend_opt

        taps = backend_opt.spec_taps(spec)
    run = RunConfig(EngineConfig("vllm", mode=mode, params={
        **params,
        "enforce_eager": not bool(taps),
        **({"taps": list(taps)} if taps else {}),
    }))
    return cls(taps=taps, **params), run
