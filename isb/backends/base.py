"""Backend infrastructure `be`: the primitives a cell hands its trace closures to.

A cell hands every primitive the units of one call, always as a list (`prompts`, or one list per
side of a pair), and the backend runs them in the form its engine documents: HF pads several
prompts into one batch, the sync vLLM engine runs one invoke per prompt in one trace, the async
engine one request per prompt, gathered. A trace closure runs in the same frame as the backend's
`with model.trace(...)`; nnsight compiles that frame, so the backend owns the `with` and calls the
closure inside it. Closures are named functions, never lambdas: under tensor or pipeline
parallelism nnsight source-serializes them to the worker.

Outputs carry the unit axis at dim -2 (`[B, vocab]`, `[L, B, vocab]`, `[T, B, vocab]`), so a
call over one unit returns the `[.., 1, ..]` slice of the same call over several.
"""
from __future__ import annotations


class FormError(TypeError):
    """A cell handed a primitive something other than the unit lists it takes."""


def prompts_of(units):
    """The prompts a list of units runs: a prompt unit is itself, a pair unit (clean, corrupt[,
    labels]) runs both sides."""
    out = []
    for unit in units:
        out.extend(unit[:2] if isinstance(unit, tuple) else [unit])
    return out


class SerialTokenizer:
    """The clients' own tokenizer, one call at a time. A Hugging Face fast tokenizer raises
    "Already borrowed" when two threads call it at once (each call sets its truncation state), so
    concurrent clients cannot share one instance with each other (or, where an engine renders
    prompts with the same instance, with it). Every method call goes through one lock."""

    def __init__(self, tokenizer):
        import threading

        self._tokenizer = tokenizer
        self._lock = threading.Lock()

    def __call__(self, *args, **kwargs):
        with self._lock:
            return self._tokenizer(*args, **kwargs)

    def __getattr__(self, name):
        attr = getattr(self._tokenizer, name)
        if not callable(attr):
            return attr

        def serial(*args, **kwargs):
            with self._lock:
                return attr(*args, **kwargs)
        return serial


class Backend:
    name = "base"

    def many(self, prompts, primitive):
        """The unit list a primitive takes; anything but a nonempty list of units raises."""
        if not isinstance(prompts, list) or not prompts:
            raise FormError(f"{self.name}.{primitive} takes a nonempty list of units, got "
                            f"{type(prompts).__name__}")
        return prompts

    def paired(self, sources, bases, primitive):
        """Both sides of a pairwise primitive as equally long lists."""
        sources, bases = self.many(sources, primitive), self.many(bases, primitive)
        if len(sources) != len(bases):
            raise FormError(f"{self.name}.{primitive} takes one base per source; the cell passed "
                            f"{len(sources)} source and {len(bases)} base prompts.")
        return sources, bases

    def load(self, repo: str, **kw):
        raise NotImplementedError

    def run(self, model, prompts, build, *, keep_dtype=False):
        """One forward over `prompts`. `build(rows)` runs inside the trace with the indices (into
        `prompts`) of the units that trace holds and returns the proxy to save. Returns the saved
        value as a CPU tensor with the units along dim -2: in fp32 (a check call's form), or with
        `keep_dtype` in the dtype the trace saved (a timed call's result)."""
        raise NotImplementedError

    def patch(self, model, clean_prompts, corrupted_prompts, capture, patch, *, keep_dtype=False):
        """Two-trace activation patching over pairs: `capture()` runs in the clean trace and returns
        the proxy to snapshot; `patch(clean)` runs in the corrupted trace with that snapshot (the
        trace's own units) in the dtype it was saved in and returns the proxy to observe, returned
        as `run` returns it."""
        raise NotImplementedError

    def session(self, model, build):
        """Run `build()`, a job of several traces with Python between them, in the form nnsight
        documents for a multi-trace job. Returns what `build()` returns."""
        raise NotImplementedError

    def train_patch(self, model, source_prompts, base_prompts, capture, step):
        """One gradient step over the pairs `zip(source_prompts, base_prompts)`: trace 1 captures
        the source activation (in the dtype it was saved in), trace 2 calls `step(src, rows)` for the
        loss over the pairs `rows` the trace holds (summed over them) and runs its backward. Returns
        the loss summed over all pairs as a CPU scalar."""
        raise NotImplementedError

    def vjp_batch(self, model, prompts, acts_of, target_of, make_cotangent, n):
        """One VJP sweep over `prompts`: inside each trace `make_cotangent(target_of(model), rows)`
        builds the cotangent for the units `rows` the trace holds and the backward of
        `(target * cot).sum()` populates grads on the `n` proxies from `acts_of(model)`. Returns
        the `n` per-layer gradients as CPU tensors in the batch layout."""
        raise NotImplementedError

    def attribute(self, model, clean_prompts, corrupt_prompts, acts_of, metric_of, n):
        """Attribution patching over pairs: `acts_of(model)` returns the `n` activation proxies,
        `metric_of(model, i)` the scalar metric proxy of pair `i`. Returns a CPU `[B, n]` tensor of
        `((act_clean - act_corrupt) * grad).sum()` per pair and layer. Needs autograd."""
        raise NotImplementedError

    def generate(self, model, prompts, build_step, *, new_tokens, bounded=True, keep_dtype=False,
                 tokens=False):
        """Greedy decode of `new_tokens` steps over `prompts`; `build_step(step)` runs once per
        decode step and returns that step's proxy (`[B_trace, ...]`). Returns `[new_tokens, B, ...]`
        on the host, fp32 unless `keep_dtype` (as `run`). `bounded` selects `tracer.iter[0:N]`
        (True) or `tracer.iter[:]` (False). With `tokens`, `build_step` returns nothing and the call
        returns the tokens the decode produced, `[new_tokens, B, 1]`, read as the engine documents
        them (HF: the ids `generate` returns; vLLM: the sampled token at each step).
        `build_step=None` is a decode with no per-step work. An unbounded loop ends only when a
        step asks for a forward the run does not make, so its `build_step` touches the model at
        every step."""
        raise NotImplementedError

    def generate_patch(self, model, source_prompts, base_prompts, capture, inject, build_step,
                       *, new_tokens, bounded=True, keep_dtype=False, tokens=False):
        """`patch` composed with `generate`: `capture()` runs in a forward over the sources, then
        `inject(clean)` on the first forward of the bases (the prefill) with the snapshot in the
        dtype it was saved in, and `build_step(step)` once per decode step. Returns what
        `generate` returns."""
        raise NotImplementedError

    def plain(self, model, units, *, new_tokens=1):
        """The system's own request with no intervention attached over `units` (`prompts_of`): one
        forward when `new_tokens` is 1, else a greedy generation. Only its timing is recorded."""
        raise NotImplementedError(f"{self.name} has no plain request")

    def last(self, t):
        """Last-token row of a per-position tensor (residual stream or logits)."""
        raise NotImplementedError

    def collective_rpc(self, model, method, args=()):
        """Run `method(worker, *args)` in every engine worker process through the engine's own
        `collective_rpc` and return the per-rank results. Only a backend whose engine runs in
        separate worker processes (vLLM) has one; the harness reads the workers' peak memory with
        it (isb/perf/worker_memory.py). A backend that does not override this records why."""
        raise NotImplementedError(f"{self.name} gives the harness no handle on engine worker "
                                  f"processes (no collective_rpc override)")

    def between_calls(self, model) -> None:
        """Untimed work run as each call is prepared: the benchmark's own housekeeping that no user
        call does (vLLM-Hook removes the disk runs earlier calls read back). A load pass prepares all
        its calls before it starts, so one pass's runs stay until the next pass is prepared."""
        import sys

        torch = sys.modules.get("torch")
        if torch is not None and not torch.is_inference_mode_enabled() and not torch.is_grad_enabled():
            torch.set_grad_enabled(True)

    def discard_exports(self, model) -> None:
        """Untimed: remove what the calls since the last discard wrote out of band (`Exported`
        results), once the harness has read back the outputs it keeps. Nothing by default."""

    def reset_experiment(self, model) -> None:
        """Untimed cleanup between experiments that share a loaded model in one worker session:
        runs `between_calls`, clears per-experiment GPU/task caches on wrapper models (`weights`,
        `maps`, `transports`, `steers`, `directions`), and releases unused caching-allocator blocks
        so subsequent experiments observe clean memory baselines."""
        import gc

        import torch

        self.between_calls(model)
        for attr in ("weights", "maps", "transports", "steers", "directions"):
            cache = getattr(model, attr, None)
            if isinstance(cache, dict):
                cache.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def teardown(self, model) -> None:
        pass
