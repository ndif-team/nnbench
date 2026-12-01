"""DMI-Lib's cell: activation harvesting, the read-only collection DMI is built for.

A call's units go out as one `LLM.generate` with DMI capturing the sites its engine was built for
(backend.py, `capture_plan`); each request's rows are then read back from ClickHouse through
integration API v1 (`make_lazy_internal`, one handle per request, `hidden_states` a tuple by
layer of `[1, seq, d]`, `final_residual` `[1, seq, d]`). Persistence is asynchronous, so a read
waits until every captured layer holds the prompt's tokens. The timed call returns those rows: the
activations are the user's result once they are on the host. Every other methodology has no cell.
"""
import time

import torch

from isb.methodologies.registry import cell

READBACK_S = 120.0          # longest wait for one request's rows to land
POLL_S = 0.002


def _complete(handle, field, tokens, deadline):
    """`field` once every tensor in it holds `tokens` rows; re-read until then."""
    while True:
        value = getattr(handle, field)
        held = [t.shape[-2] for t in (value if isinstance(value, tuple) else (value,))]
        if all(rows == tokens for rows in held):
            return value
        if time.monotonic() > deadline:
            raise RuntimeError(f"DMI holds {held} rows of {field} for a {tokens}-token prompt "
                               f"after {READBACK_S:.0f} s")
        handle.clear_cache(field)
        time.sleep(POLL_S)


def _read_back(model, outputs, layers):
    """Each listed (0-based) layer's stream at every token of every request: per layer, the
    requests' `[tokens, d]` rows in request order."""
    from dmi.api.v1 import InternalRequirements, make_lazy_internal

    plan, n = model.plan, model.n_layers
    start, end = plan["layers"] if plan is not None and plan["layers"] else (None, None)
    final = plan is not None and "resid_final" in plan["hooks"].split(",")
    missing = [i for i in layers
               if not (final if i == n - 1 else start is not None and start <= i + 1 <= end)]
    if missing:
        raise RuntimeError(f"this engine captures {plan}, not the stream after layers {missing}")
    requirements = InternalRequirements()
    if start is not None:
        requirements.require("hidden_states", count=end - start + 1, retry=True,
                             timeout_s=READBACK_S, poll_s=POLL_S)
    if final:
        requirements.require("final_residual", count=1, retry=True, timeout_s=READBACK_S,
                             poll_s=POLL_S)
    per_layer = [[] for _ in layers]
    for out in outputs:
        handle = make_lazy_internal(model.model_id, model.reader, requirements,
                                    request_ids=[out.request_id])
        tokens, deadline = len(out.prompt_token_ids), time.monotonic() + READBACK_S
        pre = _complete(handle, "hidden_states", tokens, deadline) if start is not None else None
        last = _complete(handle, "final_residual", tokens, deadline) if final else None
        for rows, i in zip(per_layer, layers):
            rows.append(last[0] if i == n - 1 else pre[i + 1 - start][0])
    return per_layer


@cell("activation_harvest", family="llama", backend="dmi_lib")
def activation_harvest(be, model, units, *, layer=None, layers=None, export=True, check=False):
    """The stream after `layer` at every prompt token, `[tokens, d]` in prompt order, or for
    `layers` `[len(layers), tokens, d]`, in the engine's dtype; a check call returns a single
    layer's in fp32. `export=False` is the same generate with DMI's capture off, returning each
    prompt's greedy token `[B, 1]`."""
    if not export:
        be.set_capture(model, False)
        outs = be.generate(model, units)
        return torch.tensor([[out.outputs[0].token_ids[0]] for out in outs])
    read = [i % model.n_layers for i in (layers if layers is not None else [layer])]
    be.set_capture(model, True)
    rows = [torch.cat(per_request) for per_request in
            _read_back(model, be.generate(model, units), read)]
    if layers is not None:
        return torch.stack(rows)
    return rows[0].float() if check else rows[0]
