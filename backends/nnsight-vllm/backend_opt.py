"""nnsight on vLLM in its fastest documented realization (the optimal-performance axis).

Same nnsight release and engine as `nnsight-vllm/default`, but each workload uses the form nnsight
0.8 documents as cheapest for repeated calls (docs/models/vllm-editing.md, vllm.md):

- a block whose parameters are fixed per task is installed on the engine once with
  `model.edit(name=...)` and every timed call that intervenes is a plain request that selects it
  with `edits=[name]`, so the block is not serialized per request (a call with nothing to write
  or read, such as steering at alpha 0, selects none);
- a block that needs a per-call value (patching's clean activation) stays a trace, bound to the
  layer handles it touches rather than the root model, which would ship the whole envoy tree;
- writes land in place, and readout reads only the last row.

With `taps` in the engine options (`"auto"` derives them from the spec) the engine replays CUDA
graphs and serves only those locations (vLLM's breakable graphs; vLLM 0.27 or newer): the
`*/opt/taps` configs. `mode: async-opt` runs the same cells on nnsight's AsyncLLM engine, one
request per prompt, so concurrent and open-loop clients submit together. The cells are in
cells_opt.py, registered for the `nnsight_opt` interface; backend.py hands both modes here.
`vectorized: true` (the paper branch) has the cells install their blocks with
`model.edit(vectorized=True)`: one worker per engine step runs the block for every request.
"""
import contextlib
import threading

from isb.backends.base import prompts_of
from isb.backends.vllm_async import VLLMAsyncBackend, clock_engine
from isb.backends.vllm_sync import VLLMSyncBackend, blocking_stats
from isb.jobs.session import spec_taps
from isb.runs import EngineConfig, RunConfig

EDIT = "isb-cell"                       # the one installed edit's name; every request names it


class _InstalledEdits:
    """The installed-edit state and plain requests both opt engines share. `_finish` completes what
    the engine call returns (the sync engine's value itself, the async engine's awaitable) and
    `_clear` takes one edit off the engine."""
    name = "nnsight_opt"
    attach = True                       # attach small token-wise nn.Module ops via model.attach

    def _setup(self, taps, vectorized):
        self.taps = tuple(taps)
        self.vectorized = vectorized    # cells install `model.edit(vectorized=True)` blocks
        self._edit = None               # (key, handle) of the edit installed on the engine
        self._attached = {}             # key -> attached Envoy on the currently loaded model
        self._attach_lock = threading.Lock()

    def __getstate__(self):
        # A trace cell's build closure captures `be.last`, so this backend travels inside the
        # mediator; the lock is not picklable and the worker never attaches.
        state = dict(super().__getstate__())
        state["_attach_lock"] = None
        return state

    def _model_kwargs(self) -> dict:
        kw = self._engine_kwargs()
        if self.tensor_parallel_size > 1:
            kw["tensor_parallel_size"] = self.tensor_parallel_size
        if self.taps:
            kw["taps"] = list(self.taps)
        return kw

    def ensure_attached(self, model, key, build_fn, *, rows="token"):
        """Attach `build_fn()` once per loaded model under a fresh valid identifier name."""
        envoy = self._attached.get(key)
        if envoy is not None:
            return envoy
        with self._attach_lock:
            envoy = self._attached.get(key)
            if envoy is not None:
                return envoy
            name = f"isb_op_{len(self._attached)}"
            envoy = model.attach(name, build_fn(), rows=rows)
            self._attached[key] = envoy
            return envoy

    # -- installed edits: one at a time, keyed by the task's parameters -------------------------
    def edit_installed(self, key) -> bool:
        return self._edit is not None and self._edit[0] == key

    def remember_edit(self, key, handle) -> None:
        if self._edit is not None:
            # concurrent first calls each installed one; a second copy would run beside the first
            self._clear(handle)
            if self._edit[0] != key:
                raise RuntimeError(f"an edit is already installed for {self._edit[0]!r}; "
                                   f"refusing a second for {key!r}")
            return
        self._edit = (key, handle)

    def clear_edit(self) -> None:
        if self._edit is not None:
            self._clear(self._edit[1])
            self._edit = None

    def run_edit(self, model, prompts, *, max_tokens=1, tokens=False):
        """One plain request per prompt in one `generate` call, each running the installed edit,
        or none when no edit is installed; returns each request's saves in prompt order, or with
        `tokens` the ids each request generated, `[B, max_tokens]` (a plain `generate` returns
        vLLM's request outputs, nnsight 0.8.1 and 0.8.2 `VLLM._generate`)."""
        import torch

        outputs = self._finish(model.generate(
            list(prompts), max_tokens=max_tokens, min_tokens=max_tokens, temperature=0.0, top_p=1,
            edits=[EDIT] if self._edit else []))
        if tokens:
            return torch.tensor([list(output.outputs[0].token_ids) for output in outputs])
        return [output.saves for output in outputs]

    def plain(self, model, units, *, new_tokens=1):
        """The plain requests the trace configs send, with no edit installed: nnsight collects
        every finished request's saves while any edit is installed, selected or not (nnsight
        `NNsightLLMEngine.step`, `VLLM._generate_async`)."""
        self.clear_edit()
        super().plain(model, units, new_tokens=new_tokens)

    def reset_experiment(self, model) -> None:
        with contextlib.suppress(Exception):
            self.clear_edit()
        super().reset_experiment(model)

    def teardown(self, model) -> None:
        with contextlib.suppress(Exception):
            self.clear_edit()
        super().teardown(model)


class NnsightOptBackend(_InstalledEdits, VLLMSyncBackend):
    def __init__(self, taps=(), vectorized=False, **kwargs):
        super().__init__(**kwargs)
        self._setup(taps, vectorized)

    def load(self, repo: str):
        from nnsight.modeling.vllm import VLLM

        self._attached = {}
        return blocking_stats(VLLM(repo, mode="sync", dispatch=True, disable_log_stats=False,
                                   gpu_memory_utilization=self.gpu_memory_utilization,
                                   **self._model_kwargs()))

    def _finish(self, result):
        return result       # token times are reported where the engine returns (`blocking_stats`)

    def _clear(self, handle) -> None:
        handle.clear()


class NnsightAsyncOptBackend(_InstalledEdits, VLLMAsyncBackend):
    """The same cells on nnsight's `VLLM(mode="async")`: each `generate` is one AsyncLLM request
    per prompt, driven on the persistent event loop, so concurrent clients share the engine."""

    def __init__(self, taps=(), vectorized=False, **kwargs):
        super().__init__(**kwargs)
        self._setup(taps, vectorized)

    def __getstate__(self):
        state = super().__getstate__()
        state["_edit"] = None           # the handle's install closures stay with the client
        state["_attached"] = {}
        state["_attach_lock"] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        if self._attach_lock is None:
            self._attach_lock = threading.Lock()

    def load(self, repo: str):
        from nnsight.modeling.vllm import VLLM

        self._attached = {}
        model = clock_engine(VLLM(repo, mode="async", dispatch=True, disable_log_stats=True,
                                  gpu_memory_utilization=self.gpu_memory_utilization,
                                  **self._model_kwargs()))
        self._install_on_loop(model)
        return model

    def _install_on_loop(self, model) -> None:
        """Make a cell's plain `with model.edit(...)` and `model.attach(...)` install as `async with`
        and `await model.aattach(...)` do on the loop that drives the engine."""
        edit, aattach, run = model.edit, model.aattach, self._run_coro

        def loop_edit(**kwargs):
            tracer = edit(**kwargs)
            handle = tracer._handle

            def loop_handle():
                registration = handle()

                def install(payload):
                    run(registration.ainstall(payload))

                def uninstall():
                    run(registration.auninstall())

                def check():
                    # a vectorized edit's trial run, which the tracer's `__exit__` calls after
                    # the install; `acheck` is read here, where only such an edit arrives
                    run(registration.acheck())

                registration.install, registration.uninstall = install, uninstall
                registration.check = check
                return registration

            tracer._handle = loop_handle
            return tracer

        def loop_attach(name, module, rows=None):
            return run(aattach(name, module, rows=rows))

        model.edit = loop_edit
        model.attach = loop_attach

    def _finish(self, result):
        return self._run_coro(result)

    def _clear(self, handle) -> None:
        handle.clear()                  # uninstall runs on the loop (`_install_on_loop`)


def create(spec, params, *, engine="sync"):
    """The opt backend on nnsight's `engine` ("sync" or "async") and its run record for the engine
    options `params` (mode removed)."""
    from . import cells_opt  # noqa: F401  (registers the nnsight_opt cells)

    taps = params.pop("taps", ())
    if taps == "auto":
        taps = spec_taps(spec)
    vectorized = params.pop("vectorized", False)

    # nnsight builds the engine with enforce_eager=not taps (modeling/vllm/vllm.py, _load_sync
    # and _load_async).
    mode = "nnsight-opt" if engine == "sync" else "nnsight-async-opt"
    run = RunConfig(EngineConfig("vllm", mode=mode, params={
        **params, "enforce_eager": not taps, "taps": list(taps)}))
    if vectorized:                      # recorded only when on: the other configs' records keep their keys
        run.engine.params["vectorized"] = True
    cls = NnsightOptBackend if engine == "sync" else NnsightAsyncOptBackend
    return cls(taps=taps, vectorized=vectorized, **params), run
