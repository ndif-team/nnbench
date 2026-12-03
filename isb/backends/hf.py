"""HF Transformers backend: the per-family control. Several units run as one left-padded batch."""
from __future__ import annotations

from time import perf_counter

from ..perf.load import TokenClock
from .base import Backend, prompts_of


class StepClock:
    """A transformers streamer that only timestamps: `generate` hands it the prompt ids once, then
    each step's tokens for the whole batch, then `end()`, which reports one first-token and
    per-token time per unit. The clock starts when `generate` hands over the prompt, the moment
    the decode begins, so a traced generation and a plain one are timed from the same point: what
    runs between building the arguments and that call (tokenization, compiling the trace) is in
    neither's time to first token. It keeps no tensor."""

    def __init__(self, units: int):
        self.units, self.clock, self.steps = units, TokenClock(), -1

    def put(self, value) -> None:
        self.steps += 1                 # the first call carries the prompt
        if self.steps == 0:
            self.clock.start = perf_counter()
        self.clock.seen(self.steps)

    def end(self) -> None:
        for _ in range(self.units):
            self.clock.finish()


def greedy(new_tokens, units=None):
    """`generate` arguments for a greedy decode held to exactly `new_tokens` tokens: no sampling,
    and no repetition penalty from the checkpoint's generation config (Qwen2.5-Instruct sets 1.05),
    the rule vLLM's explicit sampling parameters decode by. With `units`, the batch size, a decode
    of several tokens also clocks its steps (`StepClock`)."""
    kwargs = {"max_new_tokens": new_tokens, "min_new_tokens": new_tokens, "do_sample": False,
              "repetition_penalty": 1.0}
    if units is not None and new_tokens > 1:
        kwargs["streamer"] = StepClock(units)
    return kwargs


def generated(ids, new_tokens):
    """The last `new_tokens` columns of `generate`'s ids `[B, prompt + new]` as each step's token,
    `[new_tokens, B, 1]` on the host."""
    return ids[:, -new_tokens:].T.unsqueeze(-1).cpu()


def _takes_automodel(language_model) -> bool:
    """Whether this nnsight's LanguageModel picks its auto class from `automodel` (0.7, whose
    multimodal-wrapper guard a non-default class opts out of). 0.8 loads through the text-generation
    pipeline, which already resolves AutoModelForCausalLM, and forwards an unknown `automodel` into
    the model constructor."""
    import inspect

    return "automodel" in inspect.signature(language_model.__init__).parameters


def _last_logits_kw(model) -> dict:
    """`{"logits_to_keep": 1}` when the wrapped module's forward takes it, else `{}`: the head then
    projects the last position only, the one `run`, `patch` and `plain` read, where the logits of
    every position of a large batch do not fit (70B, B=256). Block outputs keep every position."""
    import inspect

    try:
        parameters = inspect.signature(model._module.forward).parameters
    except (AttributeError, TypeError, ValueError):     # no wrapped module, or no readable signature
        return {}
    return {"logits_to_keep": 1} if "logits_to_keep" in parameters else {}


class HFBackend(Backend):
    name = "hf"
    _last_logits_kw = staticmethod(_last_logits_kw)

    def __init__(self, force_text_causal: bool = False, dtype: str | None = None,
                 attn_implementation: str = "eager", device_map: str | None = None,
                 tp_size: int = 1, fp8_tp: bool = False):
        # force_text_causal: load through AutoModelForCausalLM for a text-only checkpoint of a
        # multimodal-wrapper architecture (Qwen/Qwen3.5-4B), which nnsight's guard otherwise refuses.
        self.force_text_causal = force_text_causal
        self.dtype = dtype          # None loads the checkpoint's own dtype
        self.attn_implementation = attn_implementation
        # None places the model on `load`'s one device; "auto" lets accelerate split its layers
        # across every visible GPU
        self.device_map = device_map
        # >1 shards every layer over that many torchrun ranks with transformers tensor parallelism
        self.tp_size = tp_size
        if tp_size > 1 and device_map is not None:
            raise ValueError("tp_size and device_map are mutually exclusive")
        # a compressed-tensors per-tensor FP8 checkpoint on the FP8 kernel, sharded with tp_size
        # (hf_ct_fp8_tp.py)
        self.fp8_tp = fp8_tp
        if fp8_tp and tp_size < 2:
            raise ValueError("fp8_tp needs tp_size > 1")

    def load(self, repo: str, device: str = "cuda:0"):
        import torch
        from nnsight import LanguageModel

        kw = {} if self.dtype is None else {"dtype": getattr(torch, self.dtype)}
        if self.force_text_causal and _takes_automodel(LanguageModel):
            from transformers import AutoModelForCausalLM

            class _TextCausal(AutoModelForCausalLM):    # a non-default automodel: the guard opts out
                pass

            kw["automodel"] = _TextCausal
        if self.tp_size > 1:
            import os

            from transformers.distributed import DistributedConfig

            # this rank's GPU, so the timer's CUDA sync and peak memory read the device it runs on
            torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
            kw["distributed_config"] = DistributedConfig(tp_size=self.tp_size)
            if self.fp8_tp:
                from transformers import CompressedTensorsConfig

                from isb.backends import hf_ct_fp8_tp

                hf_ct_fp8_tp.install()
                kw["quantization_config"] = CompressedTensorsConfig(use_optimized_inference=True)
        else:
            kw["device_map"] = self.device_map or device
        model = LanguageModel(repo, dispatch=True, attn_implementation=self.attn_implementation, **kw)
        if self.fp8_tp:
            hf_ct_fp8_tp.finalize(model._module)
        return model

    def run(self, model, prompts, build, *, keep_dtype=False):
        import torch

        prompts = self.many(prompts, "run")
        with torch.no_grad():
            # the prompts as one left-padded batch
            with model.trace(prompts, **self._last_logits_kw(model)):
                saved = build(list(range(len(prompts)))).save()
        return saved.detach().cpu() if keep_dtype else saved.detach().float().cpu()

    def patch(self, model, clean_prompts, corrupted_prompts, capture, patch, *, keep_dtype=False):
        import torch

        clean_prompts, corrupted_prompts = self.paired(clean_prompts, corrupted_prompts, "patch")
        last = self._last_logits_kw(model)
        with torch.no_grad():
            with model.trace(clean_prompts, **last):     # trace 1: snapshot the clean activations
                ca = capture().save()
            clean_act = ca.detach()                      # stays where the trace saved it
            with model.trace(corrupted_prompts, **last):  # trace 2: inject them, observe the batch
                res = patch(clean_act).save()
        return res.detach().cpu() if keep_dtype else res.detach().float().cpu()

    def session(self, model, build):
        out = [None]                     # index-assign: the compiled session body shares the list
        with model.session():
            out[0] = build()
        return out[0]

    def train_patch(self, model, source_prompts, base_prompts, capture, step):
        import torch

        sources, bases = self.paired(source_prompts, base_prompts, "train_patch")
        rows = list(range(len(sources)))
        with torch.no_grad():
            with model.trace(sources):       # trace 1: source activations, no grad
                s = capture().save()
        src = s.detach()
        with model.trace(bases):             # trace 2: intervened forward + backward on the loss
            loss = step(src, rows)
            lv = loss.save()
            with loss.backward():
                pass                         # grads land on step's external trainables
        return lv.detach().float().cpu()

    def vjp_batch(self, model, prompts, acts_of, target_of, make_cotangent, n):
        prompts = self.many(prompts, "vjp_batch")
        grads = [None] * n
        with model.trace(prompts):
            a = acts_of(model)
            for L in range(n):
                a[L].requires_grad_(True)            # retain grad on the intermediate residuals
            target = target_of(model)
            cot = make_cotangent(target, list(range(len(prompts))))
            metric = (target * cot).sum()
            with metric.backward():
                for L in range(n - 1, -1, -1):       # grads in reverse module order
                    grads[L] = a[L].grad.save()
        return [g.detach().float().cpu() for g in grads]

    def attribute(self, model, clean_prompts, corrupt_prompts, acts_of, metric_of, n):
        """One pair per trace pair: the metric is a per-pair scalar, so pairs do not batch."""
        import torch

        pairs = list(zip(*self.paired(clean_prompts, corrupt_prompts, "attribute")))
        scores = []
        for i, (clean_prompt, corrupt_prompt) in enumerate(pairs):
            clean = [None] * n          # index-assign into lists made outside the compiled body
            with torch.no_grad():
                with model.trace(clean_prompt):              # pass 1: clean activations
                    a = acts_of(model)
                    for L in range(n):
                        clean[L] = a[L].save()
            corrupt, grads = [None] * n, [None] * n
            with model.trace(corrupt_prompt):                # pass 2: corrupt forward + backward
                a = acts_of(model)
                for L in range(n):
                    a[L].requires_grad_(True)
                for L in range(n):
                    corrupt[L] = a[L].save()
                metric = metric_of(model, i)
                with metric.sum().backward():
                    for L in range(n - 1, -1, -1):
                        grads[L] = a[L].grad.save()
            scores.append(torch.stack([
                ((clean[L].float() - corrupt[L].float()) * grads[L].float()).sum().detach().cpu()
                for L in range(n)]))
        return torch.stack(scores)                                   # [B, n]

    def generate(self, model, prompts, build_step, *, new_tokens, bounded=True, keep_dtype=False,
                 tokens=False):
        """The units decode in one invoke; with `tokens`, a second, empty invoke reads the ids
        `generate` returns (`tracer.result`), where the read still runs after an unbounded loop
        (nnsight docs/usage/iteration.md, "When the step count is unknown")."""
        import torch

        prompts = self.many(prompts, "generate")
        it = slice(0, new_tokens) if bounded else slice(None)
        with torch.no_grad():
            with model.generate(**greedy(new_tokens, len(prompts))) as tracer:
                with tracer.invoke(prompts):
                    rows = list().save()
                    if build_step is not None:
                        for step in tracer.iter[it]:
                            rows.append(build_step(step))
                if tokens:
                    with tracer.invoke():
                        ids = tracer.result.save()
        if tokens:
            return generated(ids, new_tokens)
        return self._steps(rows, new_tokens, "generation", keep_dtype)

    def generate_patch(self, model, source_prompts, base_prompts, capture, inject, build_step,
                       *, new_tokens, bounded=True, keep_dtype=False, tokens=False):
        import torch

        sources, bases = self.paired(source_prompts, base_prompts, "generate_patch")
        it = slice(0, new_tokens) if bounded else slice(None)
        with torch.no_grad():
            with model.trace(sources):              # trace 1: snapshot the source activations
                ca = capture().save()
            clean_act = ca.detach()                 # stays where the trace saved it
            with model.generate(**greedy(new_tokens, len(bases))) as tracer:
                with tracer.invoke(bases):
                    rows = list().save()
                    inject(clean_act)               # outside the loop: the first forward
                    if build_step is not None:
                        for step in tracer.iter[it]:
                            rows.append(build_step(step))
                if tokens:
                    with tracer.invoke():
                        ids = tracer.result.save()
        if tokens:
            return generated(ids, new_tokens)
        return self._steps(rows, new_tokens, "generate_patch", keep_dtype)

    def _steps(self, rows, new_tokens, what, keep_dtype=False):
        """Per-step `[B, ...]` rows -> `[new_tokens, B, ...]` on the host, fp32 unless `keep_dtype`."""
        import torch

        if len(rows) != new_tokens:
            raise RuntimeError(f"hf {what} collected {len(rows)} per-step rows, expected {new_tokens}")
        return torch.stack([(r.detach() if keep_dtype else r.detach().float()).cpu() for r in rows],
                           dim=0)

    def plain(self, model, units, *, new_tokens=1):
        """The wrapped transformers module called directly on one left-padded batch, no trace. Ends
        with the user's result copied to the host: the greedy next token, or the generated ids."""
        import torch

        inputs = model.tokenizer(prompts_of(units), return_tensors="pt", padding=True)
        inputs = inputs.to(model._module.device)
        with torch.no_grad():
            if new_tokens == 1:
                out = model._module(**inputs, **self._last_logits_kw(model)).logits[:, -1, :].argmax(
                    -1, keepdim=True)
            else:
                out = model._module.generate(**inputs, **greedy(new_tokens, len(units)))
        return out.cpu()

    def last(self, t):
        return t[:, -1, :]                  # [B, S, vocab] -> [B, vocab]

    def teardown(self, model) -> None:
        import gc

        import torch

        try:
            del model
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
