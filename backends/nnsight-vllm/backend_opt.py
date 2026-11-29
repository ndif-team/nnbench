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
`*/opt/taps` configs. The cells are in cells_opt.py, registered for the `nnsight_opt` interface;
backend.py hands `mode: opt` here.
"""
import contextlib

from isb.backends.base import prompts_of
from isb.backends.vllm_sync import VLLMSyncBackend
from isb.jobs.session import spec_taps
from isb.runs import EngineConfig, RunConfig

EDIT = "isb-cell"                       # the one installed edit's name; every request names it


class NnsightOptBackend(VLLMSyncBackend):
    name = "nnsight_opt"

    def __init__(self, taps=(), **kwargs):
        super().__init__(**kwargs)
        self.taps = tuple(taps)
        self._edit = None               # (key, handle) of the edit installed on the engine

    def load(self, repo: str):
        from nnsight.modeling.vllm import VLLM

        kw = self._engine_kwargs()
        if self.tensor_parallel_size > 1:
            kw["tensor_parallel_size"] = self.tensor_parallel_size
        if self.taps:
            kw["taps"] = list(self.taps)
        return VLLM(repo, mode="sync", dispatch=True,
                    gpu_memory_utilization=self.gpu_memory_utilization, **kw)

    # -- installed edits: one at a time, keyed by the task's parameters -------------------------
    def edit_installed(self, key) -> bool:
        return self._edit is not None and self._edit[0] == key

    def remember_edit(self, key, handle) -> None:
        self._edit = (key, handle)

    def clear_edit(self) -> None:
        if self._edit is not None:
            self._edit[1].clear()
            self._edit = None

    def run_edit(self, model, prompts, *, max_tokens=1, tokens=False):
        """One plain request per prompt in one `generate` call, each running the installed edit,
        or none when no edit is installed; returns each request's saves in prompt order, or with
        `tokens` the ids each request generated, `[B, max_tokens]` (a plain `generate` returns
        vLLM's request outputs, nnsight 0.8.1 and 0.8.2 `VLLM._generate`)."""
        import torch

        outputs = model.generate(list(prompts), max_tokens=max_tokens, min_tokens=max_tokens,
                                 temperature=0.0, top_p=1, edits=[EDIT] if self._edit else [])
        if tokens:
            return torch.tensor([list(output.outputs[0].token_ids) for output in outputs])
        return [output.saves for output in outputs]

    def plain(self, model, units, *, new_tokens=1):
        """Plain requests with no edit selected (named edits run only when asked for)."""
        model.generate(prompts_of(units), max_tokens=new_tokens, min_tokens=new_tokens,
                       temperature=0.0, top_p=1, edits=[])

    def reset_experiment(self, model) -> None:
        with contextlib.suppress(Exception):
            self.clear_edit()
        super().reset_experiment(model)

    def teardown(self, model) -> None:
        with contextlib.suppress(Exception):
            self.clear_edit()
        super().teardown(model)


def create(spec, params):
    """The opt backend and its run record for the engine options `params` (mode removed)."""
    from . import cells_opt  # noqa: F401  (registers the nnsight_opt cells)

    taps = params.pop("taps", ())
    if taps == "auto":
        taps = spec_taps(spec)

    # nnsight builds vllm.LLM with enforce_eager=not taps (modeling/vllm/vllm.py, _load_sync).
    run = RunConfig(EngineConfig("vllm", mode="nnsight-opt", params={
        **params, "enforce_eager": not taps, "taps": list(taps)}))
    return NnsightOptBackend(taps=taps, **params), run
