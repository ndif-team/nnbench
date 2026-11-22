"""The vLLM backends share one engine-config signature (isb/backends/) — no GPU.

A system's `create_backend` splats a spec's `vllm_kwargs` (e.g. trust_remote_code for the NemotronH
auto_map repo) into either vLLM backend constructor, so both must accept the same engine config.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from isb.backends import VLLMAsyncBackend, VLLMSyncBackend  # noqa: E402
from isb.backends.vllm_base import VLLMBackend  # noqa: E402


def _vllm_backends(**kw):
    return [VLLMAsyncBackend(**kw), VLLMSyncBackend(**kw)]


def test_all_vllm_backends_accept_the_shared_engine_config():
    for be in _vllm_backends(dtype="float32", trust_remote_code=True):
        assert isinstance(be, VLLMBackend)
        assert be.dtype == "float32"
        assert be.trust_remote_code is True


def test_trust_remote_code_splat_does_not_raise_on_any_backend():
    # the regression: create_backend does Backend(**spec.vllm_kwargs) with {"trust_remote_code": True}.
    for be in _vllm_backends(trust_remote_code=True):
        assert be.trust_remote_code is True


def test_engine_kwargs_built_only_from_set_config():
    assert VLLMAsyncBackend()._engine_kwargs() == {}                      # default GPT-2 spec: no overrides
    assert VLLMSyncBackend(dtype="float32")._engine_kwargs() == {"dtype": "float32"}
    assert VLLMSyncBackend(trust_remote_code=True)._engine_kwargs() == {"trust_remote_code": True}


class _Refused(Exception):
    pass


class _RecordingModel:
    """Records the keywords of each `model.trace` and refuses to run it."""

    def __init__(self):
        self.traces = []

    def trace(self, *args, **kwargs):
        self.traces.append(kwargs)
        raise _Refused


def test_served_traces_carry_the_endpoint_and_local_ones_do_not():
    from isb.backends.vllm_serve import VLLMServeBackend

    served = VLLMServeBackend("http://server:6677/", api_key="k")
    for be, remote in ((VLLMSyncBackend(), {}),
                       (served, {"serve": "http://server:6677", "api_key": "k"})):
        model = _RecordingModel()
        calls = [("run", (["a"], None), {}), ("patch", (["a"], ["b"], None, None), {}),
                 ("generate", (["a"], None), {"new_tokens": 2}),
                 ("generate_patch", (["a"], ["b"], None, None, None), {"new_tokens": 2})]
        if be is served:
            calls.append(("plain", (["a"],), {}))
        for method, args, kwargs in calls:
            with pytest.raises(_Refused):
                getattr(be, method)(model, *args, **kwargs)
        assert len(model.traces) == len(calls)
        assert all({k: t[k] for k in ("serve", "api_key") if k in t} == remote for t in model.traces)


def test_serve_mode_takes_its_endpoint_from_the_environment_and_records_no_key(monkeypatch):
    from types import SimpleNamespace

    from isb.jobs import entry

    create_backend, _ = entry.load("nnsight-vllm/0-8-2/serve")
    monkeypatch.setenv("ISB_ENGINE_OPTIONS", '{"mode": "serve", "dtype": "bfloat16"}')
    monkeypatch.delenv("ISB_SERVE_URL", raising=False)
    with pytest.raises(ValueError, match="ISB_SERVE_URL"):
        create_backend(SimpleNamespace(vllm_kwargs={}))
    monkeypatch.setenv("ISB_SERVE_URL", "http://server:6677")
    monkeypatch.setenv("ISB_SERVE_API_KEY", "secret-key")
    be, run = create_backend(SimpleNamespace(vllm_kwargs={}))
    assert be.name == "vllm_serve" and be.remote["serve"] == "http://server:6677"
    assert (run.deployment.kind, run.deployment.host, run.deployment.api_key_env) == (
        "serve", "http://server:6677", "ISB_SERVE_API_KEY")
    assert run.engine.params["dtype"] == "bfloat16" and "secret-key" not in repr(run)


def test_async_teardown_drains_pending_handlers():
    import asyncio
    from types import SimpleNamespace

    backend = VLLMAsyncBackend()
    loop = backend._loop = asyncio.new_event_loop()
    finished = []

    async def handler():
        try:
            await asyncio.Future()
        finally:
            finished.append(True)

    task = loop.create_task(handler())
    loop.run_until_complete(asyncio.sleep(0))
    backend.teardown(SimpleNamespace(vllm_entrypoint=SimpleNamespace(shutdown=lambda: None)))
    assert task.done() and finished == [True]
    assert loop.is_closed() and backend._loop is None


def test_text_causal_load_passes_automodel_only_to_an_nnsight_that_takes_it(monkeypatch):
    # nnsight 0.7 picks its auto class from `automodel` and refuses a multimodal wrapper unless the
    # class is non-default; 0.8 has no such parameter and would forward it into the model constructor
    import types

    from isb.backends.hf import HFBackend

    AutoModelForCausalLM = type("AutoModelForCausalLM", (), {})
    transformers = types.ModuleType("transformers")
    transformers.AutoModelForCausalLM = AutoModelForCausalLM
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    seen = {}

    class AutomodelTaking:                     # nnsight 0.7's LanguageModel signature
        def __init__(self, repo, *args, automodel=AutoModelForCausalLM, **kwargs):
            seen["automodel"] = automodel

    class PipelineLoading:                     # nnsight 0.8's LanguageModel signature
        def __init__(self, repo_id, *args, task=None, **kwargs):
            seen["kwargs"] = kwargs

    for language_model in (AutomodelTaking, PipelineLoading):
        fake = types.ModuleType("nnsight")
        fake.LanguageModel = language_model
        monkeypatch.setitem(sys.modules, "nnsight", fake)
        HFBackend(force_text_causal=True).load("org/text-tower-of-a-wrapper", device="cpu")
    assert issubclass(seen["automodel"], AutoModelForCausalLM)
    assert seen["automodel"] is not AutoModelForCausalLM
    assert "automodel" not in seen["kwargs"] and seen["kwargs"]["device_map"] == "cpu"


def _run_all():
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn()
        print(f"  PASS {fn.__name__}")
    print(f"\n{len(fns)} tests passed.")


if __name__ == "__main__":
    _run_all()
