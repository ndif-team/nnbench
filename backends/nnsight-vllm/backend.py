"""nnsight on vLLM. `mode` in the engine options selects the realization: `sync` (the default)
runs nnsight's `VLLM(mode="sync")`, the units of a call as one trace of several invokes; `async`
runs its AsyncLLM with one request per unit; `opt` runs installed edits and plain requests
(backend_opt.py, cells_opt.py), and `async-opt` runs them on the AsyncLLM engine.
`coalesce: false` builds the engine with nnsight's site-level coalescing off
(`NNSIGHT_VLLM_COALESCE=0`, which the engine's workers inherit): every module call a request makes
runs for that request alone. `batched: true` (opt modes only) installs the cells' edits with
`model.edit(batched=True)`: one worker per engine step over all the requests running the edit."""
import os

from isb.backends.vllm_async import VLLMAsyncBackend
from isb.backends.vllm_sync import VLLMSyncBackend
from isb.jobs.worker import merge_requirements, options
from isb.runs import EngineConfig, RunConfig


def create_backend(spec):
    params = merge_requirements(spec.vllm_kwargs, options())
    mode = params.pop("mode", "sync")
    coalesce = params.pop("coalesce", True)
    batched = params.pop("batched", False)
    if not coalesce:
        os.environ["NNSIGHT_VLLM_COALESCE"] = "0"
    if mode in ("opt", "async-opt"):
        from . import backend_opt

        be, run = backend_opt.create(spec, params, engine="async" if mode == "async-opt" else "sync")
        be.coalesce = coalesce
        be.batched = batched
        run.engine.params["coalesce"] = coalesce
        run.engine.params["batched"] = batched
        return be, run
    if batched:
        raise ValueError(f"batched: true installs the opt cells' edits; mode {mode!r} installs none")
    if mode == "async":
        cls = VLLMAsyncBackend
    elif mode == "sync":
        cls = VLLMSyncBackend
    else:
        raise ValueError(f"mode must be sync, async, opt or async-opt, not {mode!r}")
    # nnsight builds the engine with enforce_eager=not taps (nnsight modeling/vllm/vllm.py); no taps here.
    run = RunConfig(EngineConfig("vllm", mode=mode, params={
        **params, "enforce_eager": True, "coalesce": coalesce}))
    be = cls(**params)
    be.coalesce = coalesce          # probe_readout runs a span probe inline without the coalescer
    return be, run
