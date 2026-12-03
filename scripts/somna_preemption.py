"""SOMNA's step-aligned resume after a scheduler preemption, checked on nnsight's paper branch over
vLLM 0.33.0 with Llama-3.1-8B on one GPU.

One engine with a KV cache sized (`num_gpu_blocks_override`) to hold the prompts of every request
of the contended batch and a few spare blocks, so the batch cannot decode to its end without the
scheduler preempting a request. vLLM preempts the request that arrived last, so the request under
test is submitted last.

  reference   the request under test alone: an installed edit steers half depth at every forward
              and saves the newest fused row at three quarters depth per decode step, 64 tokens.
              It must report 0 preemptions.
  contended   the same request after `contenders` long-prompt plain requests, all decoding 64
              tokens. It must report at least one preemption (`RequestOutput.metrics`, kept
              because the engine is built with stats on).

The reference follows one untimed run of the same request. The check runs twice, each engine in
its own container: nnsight's eager engine, and the engine with the two layers declared taps,
which replays CUDA graphs.

The check passes when the contended request generated exactly the reference's tokens, both saved
exactly one row per decode step, and each row is within `tolerance` of the reference's (relative
to the reference rows' largest magnitude; a preempted request is recomputed in a different batch,
so bf16 rows differ in their last bits). It reports the preemption count and the recovery
overhead: the contended request's time from arrival to its last token minus the reference's, which
includes the time it waited for blocks.

  python scripts/somna_preemption.py run --gpu 0 --out runs/somna-preemption     # Docker
  python scripts/somna_preemption.py point --spec '{...}' --out F.json           # in-container

`run` launches one `point` per engine in the nnsight-vllm/paper image (`bench.py build
nnsight-vllm/paper`), writes `preemption-eager.json` and `preemption-taps.json`, and exits nonzero
when either check fails. Entry points run under a main guard (vLLM spawns its engine
core).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

EDIT = "preemption"
# The engines `run` checks, by whether the two layers are declared taps: nnsight's eager engine,
# and the tapped engine replaying CUDA graphs.
ENGINES = {"eager": False, "taps": True}
BLOCK_TOKENS = 16                       # vLLM's KV block size


def plan(model="llama3.1-8b", *, contenders=4, contender_tokens=512, prompt_tokens=32,
         new_tokens=64, spare_blocks=3, tolerance=0.05, taps=False):
    """The check's spec: the request, its contenders and the KV block budget. With `taps` the
    engine declares the two layers taps and replays CUDA graphs; without, it is eager."""
    from isb.models import MODELS

    m = MODELS[model]
    return {"model": model, "repo": m.repo, "steer_layer": m.n_layers // 2,
            "read_layer": 3 * m.n_layers // 4, "taps": taps, "contenders": contenders,
            "contender_tokens": contender_tokens, "prompt_tokens": prompt_tokens,
            "new_tokens": new_tokens, "tolerance": tolerance,
            "kv_blocks": kv_blocks(contenders, contender_tokens, prompt_tokens, spare_blocks)}


def blocks(tokens):
    return -(-tokens // BLOCK_TOKENS)


def kv_blocks(contenders, contender_tokens, prompt_tokens, spare_blocks):
    """The KV blocks that admit every prompt of the contended batch with `spare_blocks` left."""
    return contenders * blocks(contender_tokens) + blocks(prompt_tokens) + spare_blocks


def must_preempt(spec):
    """Whether the contended batch's KV demand at its last decode step exceeds the budget, so the
    scheduler has to preempt before the batch finishes."""
    end = (spec["contenders"] * blocks(spec["contender_tokens"] + spec["new_tokens"])
           + blocks(spec["prompt_tokens"] + spec["new_tokens"]))
    return end > spec["kv_blocks"]


def verdict(reference, contended, tolerance, *, steps):
    """Compare the contended request with its reference, each `{"tokens", "rows", "preemptions",
    "latency_ms"}` with `rows` a `[steps, d]` tensor. Returns the report; `passed` needs no
    preemption in the reference, at least one in the contended run, equal tokens, exactly `steps`
    rows in both (one per decode step: a reference that saved too few or too many rows is no
    reference) and rows within `tolerance` of the reference's largest magnitude, the difference
    finite (a NaN or infinite row fails)."""
    import math

    rows, other = reference["rows"].float(), contended["rows"].float()
    aligned = rows.shape == other.shape and rows.shape[0] == steps
    diff = float((rows - other).abs().max() / rows.abs().max()) if aligned else None
    report = {
        "reference_preemptions": reference["preemptions"],
        "contended_preemptions": contended["preemptions"],
        "tokens_equal": reference["tokens"] == contended["tokens"],
        "steps_expected": steps,
        "steps_saved": [int(rows.shape[0]), int(other.shape[0])],
        "state_exact": bool(aligned and (rows == other).all()),
        "state_max_relative_diff": diff,
        "recovery_overhead_ms": contended["latency_ms"] - reference["latency_ms"],
        "reference_latency_ms": reference["latency_ms"],
        "contended_latency_ms": contended["latency_ms"]}
    report["passed"] = bool(
        reference["preemptions"] == 0 and contended["preemptions"] > 0 and report["tokens_equal"]
        and aligned and math.isfinite(diff) and diff <= tolerance)
    return report


def docker_argv(image, gpu, out_dir, spec_json, out_name):
    import somna_eq5

    return somna_eq5.docker_argv(image, gpu, out_dir, spec_json, out_name,
                                 script="scripts/somna_preemption.py")


# ---- the check (in the container) ---------------------------------------------------------------

def _observed(output):
    """What the check compares of one finished request. `metrics` is vLLM's `RequestStateStats`
    (vllm/v1/metrics/stats.py): the first token's latency from arrival, the engine-core times of
    the first and last token, and the scheduler's preemption count."""
    import torch

    stats = output.metrics
    if stats is None:
        raise RuntimeError("the request output carries no metrics: the engine was built with "
                           "stats logging off")
    return {"tokens": list(output.outputs[0].token_ids),
            "rows": torch.cat(output.saves["rows"], dim=0),
            "preemptions": stats.num_preemptions,
            "latency_ms": (stats.first_token_latency
                           + stats.last_token_ts - stats.first_token_ts) * 1e3}


def run_point(spec):
    import types

    import nnsight
    from nnsight.modeling.vllm import VLLM
    from vllm import SamplingParams

    import somna_eq5

    if not must_preempt(spec):
        raise ValueError(f"{spec['kv_blocks']} KV blocks hold the whole contended batch: no "
                         f"preemption would be needed")
    n = spec["new_tokens"]
    # the context window fits a contender's prompt and decode; vLLM refuses a window the KV
    # cache cannot hold. nnsight builds a tapped engine with piecewise CUDA graphs and an untapped
    # one eagerly.
    taps = ([f"model.layers.{i}.output" for i in sorted({spec["steer_layer"], spec["read_layer"]})]
            if spec["taps"] else [])
    model = VLLM(spec["repo"], mode="sync", dispatch=True, dtype="bfloat16", taps=taps,
                 gpu_memory_utilization=0.85, enable_prefix_caching=False,
                 enable_chunked_prefill=False, disable_log_stats=False,
                 max_model_len=spec["contender_tokens"] + n + BLOCK_TOKENS,
                 num_gpu_blocks_override=spec["kv_blocks"])
    tok = model.tokenizer
    direction = somna_eq5._direction(spec, tok)
    steer_block = model.model.layers[spec["steer_layer"]]
    read_block = model.model.layers[spec["read_layer"]]
    held = types.SimpleNamespace(v=direction, moved=None)
    with model.edit(name=EDIT) as (tracer, edit):
        rows = nnsight.save([])
        for _ in tracer.all():
            out = steer_block.output
            if held.moved is None or held.moved.device != out[0].device or held.moved.dtype != out[0].dtype:
                held.moved = held.v.to(device=out[0].device, dtype=out[0].dtype)
            out[0].add_(held.moved)
            read = read_block.output
            rows.append((read[0][-1:] + read[1][-1:]).cpu())

    def params(edits):
        return SamplingParams(max_tokens=n, min_tokens=n, temperature=0.0, ignore_eos=True,
                              extra_args={"nnsight_edits": edits})

    request = {"prompt_token_ids": somna_eq5._ids(tok, somna_eq5._TEXT, spec["prompt_tokens"])}
    others = [{"prompt_token_ids": somna_eq5._ids(tok, somna_eq5._OTHER, spec["contender_tokens"],
                                                  offset=5 * i)}
              for i in range(spec["contenders"])]
    # one untimed generation first: the reference's latency then holds no first-call compilation
    # or allocation, which the contended run, made later, would not pay
    model.vllm_entrypoint.generate([request], [params([EDIT])], use_tqdm=False)
    alone = model.vllm_entrypoint.generate([request], [params([EDIT])], use_tqdm=False)
    reference = _observed(alone[0])
    # the request under test last: the scheduler preempts the latest arrival
    batch = model.vllm_entrypoint.generate(
        others + [request], [params([])] * len(others) + [params([EDIT])], use_tqdm=False)
    contended = _observed(batch[-1])
    report = verdict(reference, contended, spec["tolerance"], steps=n)
    report["contender_preemptions"] = [o.metrics.num_preemptions for o in batch[:-1]]
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument("--model", default="llama3.1-8b")
    run.add_argument("--gpu", default="0")
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--contenders", type=int, default=4)
    run.add_argument("--contender-tokens", type=int, default=512)
    run.add_argument("--spare-blocks", type=int, default=3)
    run.add_argument("--tolerance", type=float, default=0.05)
    run.add_argument("--dry-run", action="store_true", help="print the spec and the command")
    point = sub.add_parser("point")
    point.add_argument("--spec", required=True)
    point.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    if args.command == "point":
        spec = json.loads(args.spec)
        record = {"spec": spec, "result": run_point(spec)}
        args.out.write_text(json.dumps(record, indent=1))
        print(json.dumps(record["result"], indent=1))
        return 0 if record["result"]["passed"] else 1

    from isb.jobs.layout import config

    args.out.mkdir(parents=True, exist_ok=True)
    failed = 0
    for name, taps in ENGINES.items():          # each engine in its own container
        spec = plan(args.model, contenders=args.contenders,
                    contender_tokens=args.contender_tokens, spare_blocks=args.spare_blocks,
                    tolerance=args.tolerance, taps=taps)
        command = docker_argv(config("nnsight-vllm/paper").tag, args.gpu, args.out,
                              json.dumps(spec), f"preemption-{name}.json")
        print(f"[preemption] {name}: {' '.join(command) if args.dry_run else 'running'}",
              flush=True)
        if not args.dry_run and subprocess.run(command).returncode != 0:
            failed += 1
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
