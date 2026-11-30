"""Shared engine-config base for the vLLM backends.

The two vLLM backends, in-process async and in-process sync, differ only in how they run a trace
(on an event loop or in the caller's frame). They share the same vLLM *engine config*: the
precision `dtype`, and `trust_remote_code` (which permits vLLM to READ an auto_map repo's config,
e.g. NemotronH — the native impl runs, no remote modeling is executed). The driver splats a case's
`vllm_kwargs` into ANY of their constructors, so they must accept ONE signature for that config —
defining it here means a new shared knob can't be added to one backend and silently rejected by the
others (the inconsistency this base exists to prevent).
"""
from __future__ import annotations

from .base import Backend


class VLLMBackend(Backend):
    def session(self, model, build):
        # nnsight documents `model.session()` for transformers and remote models only; on vLLM
        # the job's traces are issued as they are reached, which is what a local session does
        return build()

    def __init__(self, dtype: str | None = None, trust_remote_code: bool = False,
                 max_model_len: int | None = None, tokenizer: str | None = None,
                 enable_prefix_caching: bool | None = None, pipeline_parallel_size: int = 1):
        # dtype: None runs vLLM's default (bf16 for GPT-2); "float32" matches HF's precision.
        self.dtype = dtype
        # trust_remote_code: lets vLLM read a repo whose config declares custom code (auto_map). The
        # remote modeling is never executed (vLLM uses its native impl) — needed by NemotronH, arrives
        # via the model row's vllm_kwargs (isb/models.py).
        self.trust_remote_code = trust_remote_code
        # max_model_len: caps the KV reservation so big weights + KV fit; a per-model requirement
        # (the model row) or per-run choice (RunConfig), meaningful to every vLLM venue, so it lives here
        # per this base's one-signature rule.
        self.max_model_len = max_model_len
        # tokenizer: an explicit path/repo for the tokenizer when it differs from the weights repo
        # (e.g. a shared weights cache whose tokenizer files are unwritable-by-us); forwarded to
        # vLLM's own `tokenizer=` engine arg.
        self.tokenizer = tokenizer
        # enable_prefix_caching: None keeps vLLM's default (on). vLLM keys cached KV blocks by token
        # content only, so a prompt of 17+ tokens seen before skips its cached prefix — nnsight hooks
        # never see those positions, and the KV may come from an earlier *intervened* run.
        self.enable_prefix_caching = enable_prefix_caching
        # pipeline_parallel_size: vLLM's pipeline stages; forwarded only above 1.
        self.pipeline_parallel_size = pipeline_parallel_size

    def _engine_kwargs(self) -> dict:
        """vLLM engine kwargs shared by the in-process backends — fed to nnsight's `VLLM(...)`."""
        kw: dict = {}
        if self.dtype is not None:
            kw["dtype"] = self.dtype
        if self.trust_remote_code:
            kw["trust_remote_code"] = True
        if self.max_model_len is not None:
            kw["max_model_len"] = self.max_model_len
        if self.tokenizer is not None:
            kw["tokenizer"] = self.tokenizer
        if self.enable_prefix_caching is not None:
            kw["enable_prefix_caching"] = self.enable_prefix_caching
        if self.pipeline_parallel_size > 1:
            kw["pipeline_parallel_size"] = self.pipeline_parallel_size
        return kw
