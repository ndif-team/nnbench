"""What each patched request carries to the vLLM workers. nnsight ships an invoke's body with the
enclosing-scope names it reads (`ast.Name` loads, `nnsight/intervention/serialization.py`,
`_referenced_names`), so a body that reads the list of clean activations sends all B of them with
every request: B x B tensors per call. No GPU."""
import ast
import importlib
import inspect
import textwrap

import pytest
import torch

from isb.backends.vllm_sync import VLLMSyncBackend


def _invoke_reads(fn):
    """The names each `with tracer.invoke(...)` body in `fn` reads, in source order."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
    reads = []
    for node in sorted(ast.walk(tree), key=lambda node: getattr(node, "lineno", 0)):
        if isinstance(node, ast.With) and any(
                isinstance(item.context_expr, ast.Call)
                and isinstance(item.context_expr.func, ast.Attribute)
                and item.context_expr.func.attr == "invoke" for item in node.items):
            reads.append({n.id for stmt in node.body for n in ast.walk(stmt)
                          if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)})
    return reads


def _payload_bytes(fn, scope):
    """Bytes of tensors each invoke body of `fn` would ship, given its enclosing `scope`."""
    def size(value):
        if isinstance(value, torch.Tensor):
            return value.numel() * value.element_size()
        if isinstance(value, (list, tuple)):
            return sum(size(v) for v in value)
        return 0

    return [sum(size(scope[name]) for name in names if name in scope)
            for names in _invoke_reads(fn)]


def _opt_patching():
    return importlib.import_module("backends.nnsight-vllm.cells_opt").activation_patching


@pytest.mark.parametrize("fn,listed,bound", [
    (lambda: VLLMSyncBackend.patch, "clean_acts", "clean_act"),
    (_opt_patching, "clean", "clean_i"),
])
@pytest.mark.parametrize("B", [4, 64])
def test_each_patched_request_ships_only_its_own_clean_activation(fn, listed, bound, B):
    """The second trace's invoke, the last in the source, injects the clean activation; the first
    fills a list of Nones by index."""
    acts = [torch.zeros(5, 8) for _ in range(B)]
    one = acts[0].numel() * acts[0].element_size()
    assert _payload_bytes(fn(), {listed: acts, bound: acts[0]})[-1] == one    # the same for every B
