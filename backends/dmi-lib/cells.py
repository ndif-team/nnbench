"""DMI-Lib's cell: activation harvesting, the read-only collection DMI is built for.

A call's units go out as one `LLM.generate` with DMI capturing the sites its engine was built for
(backend.py, `capture_plan`); the requests' rows are then read back from ClickHouse with the
integration's reader (`CHClickhouseDriverReadOnly.custom_select`, two queries over this call's
request ids, since earlier calls stay in the table until the harness discards them):
a count of each request's captured tokens per site, polled until every request holds its prompt's
tokens (persistence is asynchronous), then the rows themselves, keyed by `request_id`, `act_name`,
`layer_no` and `start_token_idx` (DMI's table, storage/clickhouse.py), decoded with the reader's
`torch_decode`, joined per request and site in token order and put in the outputs' order by request
id. The timed call ends once every request's rows are in ClickHouse, where DMI leaves a user's
activations; it returns them as an `Exported` result, which the harness reads back (the select and
decode) outside the timer where it scores the rows, before the backend empties the table
(`discard_exports`). Every other methodology has no cell.
"""
import time

import torch

from isb.methodologies.registry import cell
from isb.perf.core import Exported

READBACK_S = 120.0          # longest wait for a call's rows to land
POLL_S = 0.002
PRE, FINAL = "blocks.hook_resid_pre", "hook_resid_final"     # DMI's act names (storage/internals.py)


def _sites(model, layers):
    """Where DMI holds the stream after each listed (0-based) layer: `(act_name, layer_no)`, the
    global `resid_final` with no layer number."""
    plan, n = model.plan, model.n_layers
    start, end = plan["layers"] if plan is not None and plan["layers"] else (None, None)
    final = plan is not None and "resid_final" in plan["hooks"].split(",")
    missing = [i for i in layers
               if not (final if i == n - 1 else start is not None and start <= i + 1 <= end)]
    if missing:
        raise RuntimeError(f"this engine captures {plan}, not the stream after layers {missing}")
    return [(FINAL, None) if i == n - 1 else (PRE, i + 1) for i in layers]


def _text(value):
    return bytes(value).decode() if isinstance(value, (bytes, bytearray, memoryview)) else value


def _site(act, layer_no):
    return (act, None if act == FINAL else int(layer_no))


def _select(model, columns, tokens, tail=""):
    """`columns` of this engine's rows for the requests in `tokens` at DMI's two stream sites."""
    reader = model.reader
    return reader.custom_select(
        f"SELECT {columns} FROM `{reader.database}`.`{reader.table}` WHERE model_id = %(model_id)s"
        f" AND request_id IN %(request_ids)s AND act_name IN %(acts)s{tail}",
        {"model_id": model.model_id, "request_ids": tuple(tokens), "acts": (PRE, FINAL)})


def _wait_landed(model, sites, tokens):
    """Poll the captured token count of every (request, site) until each holds its prompt's
    tokens; a count past it means the same tokens were captured twice."""
    deadline = time.monotonic() + READBACK_S
    while True:
        held = {(_text(rid), _site(_text(act), layer)): int(count)
                for rid, act, layer, count in _select(
                    model, "request_id, act_name, layer_no, sum(end_token_idx - start_token_idx)",
                    tokens, " GROUP BY request_id, act_name, layer_no")}
        short = {(rid, site): held.get((rid, site), 0)
                 for rid, n in tokens.items() for site in sites if held.get((rid, site), 0) != n}
        if not short:
            return
        over = {key: count for key, count in short.items() if count > tokens[key[0]]}
        if over:
            raise RuntimeError(f"DMI holds more rows than the prompt has tokens: {over}")
        if time.monotonic() > deadline:
            (rid, site), count = next(iter(short.items()))
            raise RuntimeError(f"DMI holds {count} rows of {site} for request {rid!r}, a "
                               f"{tokens[rid]}-token prompt, after {READBACK_S:.0f} s "
                               f"({len(short)} request-sites short)")
        time.sleep(POLL_S)


def _read_back(model, outputs, sites, tokens):
    """Each site's stream at every token of every request, its rows already landed: per site,
    the requests' `[tokens, d]` rows in request order."""
    chunks = {}
    for rid, act, layer, start, dtype, shape, payload in _select(
            model, "request_id, act_name, layer_no, start_token_idx, dtype, shape, bytes", tokens):
        chunks.setdefault((_text(rid), _site(_text(act), layer)), []).append(
            (int(start), model.reader.torch_decode(dtype, shape, payload)))
    return [[torch.cat([t for _, t in sorted(chunks[out.request_id, site], key=lambda c: c[0])])
             for out in outputs] for site in sites]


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
    sites = _sites(model, [i % model.n_layers for i in (layers if layers is not None else [layer])])
    be.set_capture(model, True)
    outputs = be.generate(model, units)
    model.dirty = True
    tokens = {out.request_id: len(out.prompt_token_ids) for out in outputs}
    _wait_landed(model, set(sites), tokens)

    def read():
        rows = [torch.cat(per_request) for per_request in _read_back(model, outputs, sites, tokens)]
        if layers is not None:
            return torch.stack(rows)
        return rows[0].float() if check else rows[0]

    return Exported(read)
