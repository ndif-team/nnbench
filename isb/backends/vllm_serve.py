"""nnsight's served vLLM client: the sync backend's traces sent to a separately started nnsight-serve
with `model.trace(..., serve=url)` (nnsight docs/models/vllm-serving.md). The model is nnsight's
GPU-less meta `VLLM`, built with the engine settings the server was started with; the server runs
each trace on its engine and returns the saved values, which bind back into the trace frame, so
every primitive is the sync backend's. A timed call lasts from building the trace to its saves
being usable here, the request's transfer included.
"""
from __future__ import annotations

import time
import urllib.request

from .base import prompts_of
from .vllm_sync import VLLMSyncBackend


class VLLMServeBackend(VLLMSyncBackend):
    name = "vllm_serve"

    HEALTH_TIMEOUT = 120.0   # seconds a job waits for the server to answer /health

    def __init__(self, url: str, api_key: str | None = None, **engine):
        super().__init__(**engine)
        self.url = url.rstrip("/")
        self.remote = {"serve": self.url, **({"api_key": api_key} if api_key else {})}

    def load(self, repo: str):
        import nnsight
        from nnsight.modeling.vllm import VLLM

        # The cells' traces call helpers from `isb`, which a server does not have; nnsight ships a
        # registered module's source with each request (nnsight.register).
        nnsight.register("isb")
        self._wait_for_health()
        return VLLM(repo, **self._engine_kwargs())   # the module tree only, never dispatched

    def _wait_for_health(self) -> None:
        deadline = time.monotonic() + self.HEALTH_TIMEOUT
        while True:
            try:
                with urllib.request.urlopen(f"{self.url}/health", timeout=5) as response:  # noqa: S310
                    if response.status == 200:
                        return
                    error = f"HTTP {response.status}"
            except OSError as failure:
                error = failure
            if time.monotonic() > deadline:
                raise RuntimeError(f"nnsight-serve at {self.url} did not answer /health within "
                                   f"{self.HEALTH_TIMEOUT:.0f} s: {error}")
            time.sleep(1.0)

    def plain(self, model, units, *, new_tokens=1):
        """nnsight-serve's plain request: a trace whose invokes save only `tracer.result`, one
        invoke per prompt (docs/models/vllm-serving.md)."""
        prompts = prompts_of(units)
        with model.trace(temperature=0.0, top_p=1, max_tokens=new_tokens, min_tokens=new_tokens,
                         **self.remote) as tracer:
            results = [None] * len(prompts)
            results = results.save()
            for i, p in enumerate(prompts):
                with tracer.invoke(p):
                    results[i] = tracer.result

    def collective_rpc(self, model, method, args=()):
        raise NotImplementedError("the engine runs in a separately started nnsight-serve, whose "
                                  "client has no handle on its worker processes")

    def teardown(self, model) -> None:
        """Nothing to release: the server outlives the job."""
