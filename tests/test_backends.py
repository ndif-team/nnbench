"""The vLLM backends share one engine-config signature (isb/backends/) — no GPU.

A system's `create_backend` splats a spec's `vllm_kwargs` (e.g. trust_remote_code for the NemotronH
auto_map repo) into either vLLM backend constructor, so both must accept the same engine config.
"""
import sys
from pathlib import Path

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


def test_hf_keeps_only_the_last_positions_logits_when_the_forward_takes_logits_to_keep():
    # run, patch and plain read the last position's logits only; a forward without the parameter
    # (GPT-2) is called as before
    import contextlib
    import types

    import torch

    from isb.backends.hf import HFBackend, _last_logits_kw

    class Tokens(dict):
        def to(self, device):
            return self

    def model(forward):
        seen = []

        @contextlib.contextmanager
        def trace(prompts, **kwargs):
            seen.append(kwargs)
            yield

        def call(**kwargs):
            seen.append({k: v for k, v in kwargs.items() if k != "input_ids"})
            return types.SimpleNamespace(logits=torch.zeros(2, 1, 5))

        module = type("Module", (), {"forward": staticmethod(forward), "device": "cpu",
                                     "__call__": lambda self, **kw: call(**kw)})()
        tokenizer = lambda prompts, **kw: Tokens(input_ids=torch.zeros(2, 3))   # noqa: E731
        return types.SimpleNamespace(_module=module, trace=trace, tokenizer=tokenizer), seen

    def keeping(input_ids=None, logits_to_keep=0, **kwargs): ...
    def plain(input_ids=None, attention_mask=None): ...
    saved = types.SimpleNamespace(save=lambda: torch.zeros(2, 5))
    be = HFBackend()
    for forward, expected in ((keeping, {"logits_to_keep": 1}), (plain, {})):
        fake, seen = model(forward)
        assert _last_logits_kw(fake) == expected
        be.run(fake, ["a", "b"], lambda rows: saved)
        be.patch(fake, ["a", "b"], ["c", "d"], lambda: saved, lambda clean: saved)
        assert be.plain(fake, ["a", "b"]).shape == (2, 1)
        assert seen == [expected] * 4                  # run, patch's two traces, plain's call
    assert _last_logits_kw(types.SimpleNamespace()) == {}                  # no wrapped module
    assert _last_logits_kw(types.SimpleNamespace(_module=types.SimpleNamespace(forward=7))) == {}


def _run_all():
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn()
        print(f"  PASS {fn.__name__}")
    print(f"\n{len(fns)} tests passed.")


if __name__ == "__main__":
    _run_all()
