"""Cell registry.

A cell is a fixed, explicit function for one (methodology, family, backend). It is keyed
by exactly those three; *variances* (prompts, which layers/sites to observe, idiomatic vs
portable formulation) are runtime PARAMS the cell accepts, not separate registrations.

    @cell("logit_lens", family="gpt2", backend="hf")
    def _(be, model, prompts, *, layers="all", unembed="module"): ...

The family-generic form: a cell registered `family="*"` serves ANY family that
has a ModelProfile, receiving the profile as its third argument:

    @cell("logit_lens", family="*", backend="hf")
    def _(be, model, m, prompts, *, layers="all", unembed="module"): ...

`get_cell` binds the profile at lookup (partial application), so callers see the same
`fn(be, model, prompts, **params)` surface either way. An exact per-family registration
always wins over the generic one: that is the override hatch for a family whose
intervention code genuinely differs (the case worth keeping explicit).

A cell returns the user's result. One whose correctness check compares something else takes a
keyword `check=False`, and returns that check output when the executor passes `check=True` for its
untimed check calls (isb/sweep/execute.py); `check` is the kind of call, never a case parameter.
"""
from __future__ import annotations

import functools
import inspect
from copy import deepcopy

from ..profiles import PROFILES

CELLS = {}  # (methodology, family, backend) -> fn(be, model, prompts, **params)
REALIZATIONS = {}  # same key -> alternative realization params, in declaration order

# nnsight's other vLLM interfaces, which share the vllm_async cells: the sync engine and its traces
# sent to an nnsight-serve. A foreign system on vLLM (e.g. vllm_lens) never inherits nnsight
# intervention code.
NNSIGHT_VLLM_VARIANTS = frozenset({"vllm_sync", "vllm_serve"})


class Unsupported(Exception):
    """Raised by a cell whose system cannot express the workload; the message names the missing
    capability. Recorded as UNSUPPORTED, distinct from ERROR."""


def cell(methodology: str, family: str, backend: str, realizations=()):
    """Register a cell. `realizations` lists this system's alternative spellings of every row, as
    realization params (`{"mode": "inplace"}`); the cell's own defaults are the documented
    realization, and the alternatives run when a run asks for them."""
    from ..protocol import protocol_for

    protocol = protocol_for(methodology)
    for alternative in realizations:
        if not alternative or (protocol is not None
                               and set(alternative) - set(protocol.realization_params)):
            raise ValueError(f"{methodology}/{family}/{backend}: realization {alternative!r} must set "
                             "only the methodology's realization params")

    def deco(fn):
        key = (methodology, family, backend)
        if key in CELLS:
            raise ValueError(f"{key} is already registered by {CELLS[key].__module__}."
                             f"{CELLS[key].__qualname__}")
        CELLS[key] = fn
        REALIZATIONS[(methodology, family, backend)] = tuple(dict(a) for a in realizations)
        return fn

    return deco


def _registered(methodology: str, family: str, backend: str):
    """The (methodology, family, backend) key a lookup resolves to, or None."""
    for fam in (family, "*"):
        if fam == "*" and PROFILES.get(family) is None:
            break
        for name in (backend, "vllm_async") if backend in NNSIGHT_VLLM_VARIANTS else (backend,):
            if (methodology, fam, name) in CELLS:
                return methodology, fam, name
    return None


def get_realizations(methodology: str, family: str, backend: str) -> tuple:
    """The alternative realizations declared by the cell `get_cell` resolves to."""
    key = _registered(methodology, family, backend)
    return deepcopy(REALIZATIONS.get(key, ())) if key else ()


def get_cell(methodology: str, family: str, backend: str):
    def lookup(fam):
        fn = CELLS.get((methodology, fam, backend))
        if fn is None and backend in NNSIGHT_VLLM_VARIANTS:
            # The sync engine runs the same vLLM model through the same intervention code as the
            # async one; only the `be` object differs. An explicit registration takes precedence.
            fn = CELLS.get((methodology, fam, "vllm_async"))
        return fn

    fn = lookup(family)
    if fn is None:
        generic, profile = lookup("*"), PROFILES.get(family)
        if generic is not None and profile is not None:
            view = profile.for_backend(backend)         # engine view (e.g. a vLLM wrapper prefix)

            @functools.wraps(generic)                   # callers can reach the shared underlying fn
            def bound(be, model, units, *args, **params):      # bind the family's profile as `m`
                return generic(be, model, view, units, *args, **params)
            signature = inspect.signature(generic)
            bound.__signature__ = signature.replace(
                parameters=[p for i, p in enumerate(signature.parameters.values()) if i != 2])
            fn = bound
    return fn


def families_for(methodology: str, backend: str = "hf") -> list:
    fams = {f for (m, f, b) in CELLS if m == methodology and b == backend}
    if "*" in fams:                                     # a generic cell serves every profiled family
        fams.discard("*")
        fams.update(PROFILES)
    return sorted(fams)
