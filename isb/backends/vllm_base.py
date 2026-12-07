"""Shared engine-config base for the vLLM backends.

The two vLLM backends, in-process async and in-process sync, differ only in how they run a trace
(on an event loop or in the caller's frame). They share the same vLLM *engine config*: precision,
parallelism (`tensor_parallel_size`, `pipeline_parallel_size`, `enable_expert_parallel`), and
SOMNA runtime options (`taps`, `coalesce`, `export_store`, `compilation_config`).

An `export_store` engine writes exports to a fresh directory under `export_dir`, else under
`$ISB_EXPORT_DIR`, else `/scratch/isb-exports` when `/scratch` is writable, else the system
temporary directory; the directory is removed at teardown.
"""
from __future__ import annotations

import os
import shutil
import tempfile

from .base import Backend


def _fresh_export_dir(base: str | None) -> str:
    """A new directory for one engine's export files, under `base` or the module's fallbacks."""
    base = base or os.environ.get("ISB_EXPORT_DIR")
    if base is None:
        for candidate in ("/scratch", "/output"):
            if os.access(candidate, os.W_OK):
                base = f"{candidate}/isb-exports"
                break
    if base is not None:
        os.makedirs(base, exist_ok=True)
    return tempfile.mkdtemp(prefix="isb-exports-", dir=base)


class VLLMBackend(Backend):
    def session(self, model, build):
        # nnsight documents `model.session()` for transformers and remote models only; on vLLM
        # the job's traces are issued as they are reached, which is what a local session does
        return build()

    def __init__(self, dtype: str | None = None, trust_remote_code: bool = False,
                 max_model_len: int | None = None, tokenizer: str | None = None,
                 enable_prefix_caching: bool | None = None,
                 pipeline_parallel_size: int = 1,
                 enable_expert_parallel: bool = False,
                 taps: tuple[str, ...] | list[str] = (),
                 coalesce: bool | None = None,
                 export_store: bool = False,
                 export_dir: str | None = None,
                 materialize_exports: bool = False,
                 compilation_config: dict | None = None):
        self.dtype = dtype
        self.trust_remote_code = trust_remote_code
        self.max_model_len = max_model_len
        self.tokenizer = tokenizer
        self.enable_prefix_caching = enable_prefix_caching
        self.pipeline_parallel_size = pipeline_parallel_size
        self.enable_expert_parallel = enable_expert_parallel
        self.taps = tuple(taps) if taps else ()
        self.coalesce = coalesce
        self.export_store = export_store
        self.export_dir = export_dir
        self.materialize_exports = materialize_exports
        self.compilation_config = compilation_config
        self._export_dir: str | None = None

    def _apply_runtime_env(self) -> None:
        """Apply worker-inherited SOMNA environment toggles before `VLLM(...)` spawns workers."""
        if self.coalesce is not None:
            os.environ["NNSIGHT_VLLM_COALESCE"] = "1" if self.coalesce else "0"

    def _cleanup_export_dir(self) -> None:
        if self._export_dir is not None:
            shutil.rmtree(self._export_dir, ignore_errors=True)
            self._export_dir = None

    def _engine_kwargs(self) -> dict:
        """vLLM engine kwargs shared by the in-process backends — fed to nnsight's `VLLM(...)`."""
        self._apply_runtime_env()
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
        if self.enable_expert_parallel:
            kw["enable_expert_parallel"] = True
        if self.taps:
            kw["taps"] = list(self.taps)
        if self.export_store:
            if self._export_dir is None:
                self._export_dir = _fresh_export_dir(self.export_dir)
            kw["export_dir"] = self._export_dir
        if self.compilation_config is not None:
            kw["compilation_config"] = dict(self.compilation_config)
        return kw
