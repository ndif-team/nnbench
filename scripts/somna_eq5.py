"""SOMNA EQ5 (nnsight-paper docs/evaluation-plan.md, Experiment 5) on nnsight's paper branch over
vLLM 0.33.0, Llama-3.1-8B on one GPU.

Parts, each a list of measurement points; every point loads one engine in its own container:
  taps    decode TPOT (ms) at B=1 and B=16 against the number of tapped layers (0, 1, 2, 4, 8, all):
          SOMNA with an installed steering edit on the first k layers, each layer's output
          declared a tap (piecewise CUDA graphs), beside plain vLLM compiled and eager. A tapped
          engine needs at least one tap, so the k=0 point declares layer 0's output and installs
          no edit.
  prefix  warm-cache TTFT (ms) on a shared 2,048-token system prompt plus a distinct 64-token user
          suffix per request, prefix caching on: Unhooked, Same-Template (the W1 steering edit
          installed with `model.edit(name=...)`) and Ad-Hoc Trace (a `model.trace`, which nnsight
          gives a request-unique cache salt) interleaved, after one Unhooked and one
          Same-Template warm-up request; under Global Cache Off (prefix caching off), SOMNA
          (Salted) and plain vLLM (Cache On, Unhooked only). The salted engine and an unsalted
          control (nnsight's `bind_edits` with the salt removed) also run the pollution check:
          per fresh system prompt, a Same-Template request first, then an Unhooked request on the
          same prefix, whose greedy tokens and token logprobs must equal that request's
          unperturbed run in a cache namespace of its own.
  ast     intra-module AST instrumentation on the dynamic (eager) engine: the client-side
          `.source` build time, the edit install time, the first request's excess over steady
          state, and decode TPOT of requests running an edit that reads the attention's
          `self_qkv_proj_0` every step, against Unhooked requests before and after the module
          was instrumented.
  mixed   Unhooked TPOT in a continuous batch of 20 requests on the tapped engine when 0%, 10% and
          50% of them run the installed steering edit (TPOT is per decode step of the whole batch,
          which every request in it shares).

  python scripts/somna_eq5.py sweep --gpu 0 --out runs/somna-eq5      # every part, Docker
  python scripts/somna_eq5.py sweep --parts taps --local ...          # in this environment
  python scripts/somna_eq5.py point --spec '{...}' --out F.json       # one point (in-container)

`sweep` runs each point in the nnsight-vllm/paper image (vLLM 0.33.0 with the paper branch; plain
vLLM points run that image's vLLM), writes `<out>/<point>.json` and `<out>/eq5.json`.
`bench.py build nnsight-vllm/paper` builds the image. Entry points run under a main guard (vLLM
spawns its engine core).
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TAP_COUNTS = (0, 1, 2, 4, 8, "all")
EDIT = "eq5"
SYSTEM_TOKENS, SUFFIX_TOKENS = 2048, 64
MIXED_BATCH, MIXED_FRACTIONS = 20, (0.0, 0.1, 0.5)
_TEXT = ("The history of the printing press begins in the fifteenth century, when movable type "
         "spread from Mainz across Europe and changed how knowledge was copied, sold and read. ")
_OTHER = ("Rivers carve valleys over millions of years; sediment settles in deltas, and the "
          "shape of a coastline records every flood the river carried to the sea. ")


# ---- the plan (host side, torch-free) ----------------------------------------------------------

def tap_layers(k, n_layers):
    """The layers a k-tap point steers and declares: the first k (all n for "all")."""
    k = n_layers if k == "all" else k
    if not 0 <= k <= n_layers:
        raise ValueError(f"{k} taps on a {n_layers}-layer model")
    return list(range(k))


def points(model="llama3.1-8b", parts=("taps", "prefix", "ast", "mixed"), *, batch_sizes=(1, 16),
           new_tokens=64, trials=5, rounds=8, probes=8):
    """Every measurement point of the selected parts, each a JSON-able spec naming its engine."""
    from isb.models import MODELS

    m = MODELS[model]
    common = {"model": model, "repo": m.repo, "n_layers": m.n_layers}
    half = m.n_layers // 2
    out = []
    if "taps" in parts:
        timing = {"batch_sizes": list(batch_sizes), "new_tokens": new_tokens, "trials": trials}
        for engine in ("vllm", "vllm-eager"):
            out.append({**common, **timing, "part": "taps", "name": f"taps-{engine}",
                        "engine": engine})
        for k in TAP_COUNTS:
            out.append({**common, **timing, "part": "taps", "name": f"taps-somna-{k}",
                        "engine": "somna-taps", "taps": k})
    if "prefix" in parts:
        for engine, pollution in (("somna-cache-off", False), ("somna-salted", True),
                                  ("somna-unsalted", True), ("vllm-cache-on", False)):
            out.append({**common, "part": "prefix", "name": f"prefix-{engine}", "engine": engine,
                        "layer": half, "rounds": 0 if engine == "somna-unsalted" else rounds,
                        "probes": probes if pollution else 0, "alpha": 6.0})
    if "ast" in parts:
        out.append({**common, "part": "ast", "name": "ast-somna-dynamic", "engine": "somna-dynamic",
                    "layer": half, "batch_size": 16, "new_tokens": 32, "trials": trials})
    if "mixed" in parts:
        out.append({**common, "part": "mixed", "name": "mixed-somna-taps", "engine": "somna-taps",
                    "layer": half, "batch": MIXED_BATCH, "fractions": list(MIXED_FRACTIONS),
                    "new_tokens": 32, "trials": trials})
    return out


def tpot_ms(long_s, short_s, new_tokens):
    """Time per output token: the decode steps beyond the first token, from two medians (s)."""
    if new_tokens < 2:
        raise ValueError("TPOT needs at least two generated tokens")
    return (long_s - short_s) / (new_tokens - 1) * 1e3


def hooked_count(fraction, batch):
    return round(fraction * batch)


def pollution(reference, observed):
    """Percent of requests whose (tokens, logprobs) differ from their unperturbed reference."""
    if len(reference) != len(observed) or not reference:
        raise ValueError("one observed output per reference output")
    return 100.0 * sum(r != o for r, o in zip(reference, observed)) / len(reference)


def docker_argv(image, gpu, out_dir, spec_json, out_name):
    """One point in its own container: the repo read-only, the model cache volume, one GPU."""
    env = {"PYTHONPATH": "/workspace", "PYTHONDONTWRITEBYTECODE": "1", "HF_HOME": "/models",
           "HF_HUB_CACHE": "/models/hub", "XDG_CACHE_HOME": "/tmp/cache", "VLLM_CACHE_ROOT":
           "/tmp/vllm", "TORCHINDUCTOR_CACHE_DIR": "/tmp/torchinductor",
           "TRITON_CACHE_DIR": "/tmp/triton", "FLASHINFER_WORKSPACE_BASE": "/tmp"}
    for key in ("HF_TOKEN", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        if key in os.environ:
            env[key] = os.environ[key]
    argv = ["docker", "run", "--rm", "--gpus", f"device={gpu}", "--shm-size", "8gb",
            "--user", f"{os.getuid()}:{os.getgid()}", "--workdir", "/workspace",
            "-v", f"{ROOT}:/workspace:ro", "-v", f"{Path(out_dir).resolve()}:/output",
            "-v", f"{os.environ.get('ISB_MODEL_CACHE', 'isb-model-cache')}:/models"]
    for key, value in env.items():
        argv += ["-e", f"{key}={value}"]
    return argv + ["--entrypoint", "python3", image, "scripts/somna_eq5.py", "point",
                   "--spec", spec_json, "--out", f"/output/{out_name}"]


# ---- one point (in the container) --------------------------------------------------------------

def _median_s(fn, trials):
    fn()                                                           # warm-up
    times = []
    for _ in range(trials):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    return statistics.median(times)


def _ids(tokenizer, text, n, offset=0):
    """`n` token ids of `text` repeated, starting `offset` tokens in."""
    base = tokenizer(text, add_special_tokens=False)["input_ids"]
    reps = (n + offset) // len(base) + 1
    return (base * reps)[offset:offset + n]


def _prompt(tokenizer, system, i):
    """System prompt `system` plus the i-th distinct user suffix, as a TokensPrompt dict."""
    return {"prompt_token_ids": system + _ids(tokenizer, _OTHER, SUFFIX_TOKENS, offset=7 * i)}


def _engine(spec, *, taps=(), prefix_caching=False):
    common = {"dtype": "bfloat16", "gpu_memory_utilization": 0.85, "max_model_len": 4096,
              "enable_prefix_caching": prefix_caching, "enable_chunked_prefill": False}
    if spec["engine"].startswith("vllm"):
        from vllm import LLM

        return LLM(spec["repo"], enforce_eager=spec["engine"] == "vllm-eager", **common)
    from nnsight.modeling.vllm import VLLM

    # nnsight builds a tapped engine with piecewise CUDA graphs and an untapped one eagerly
    return VLLM(spec["repo"], mode="sync", dispatch=True, taps=list(taps), **common)


def _tokenizer(engine):
    """nnsight's VLLM holds the tokenizer vLLM resolved; vLLM's LLM hands it out."""
    from nnsight.modeling.vllm import VLLM

    return engine.tokenizer if isinstance(engine, VLLM) else engine.get_tokenizer()


def _direction(spec, tokenizer):
    from isb.methodologies.readout import checkpoint_direction
    from isb.methodologies.steering import resolve_token

    return checkpoint_direction(spec["repo"], resolve_token(tokenizer, " Rome"))


def _install_steer(model, layers, vector):
    """The W1 template: `vector` added in place to the fused stream after each of `layers`, at
    the prefill and every decode step, installed on the engine under EDIT (pure single-request)."""
    import types

    targets = [model.model.layers[i] for i in layers]
    held = types.SimpleNamespace(v=vector, moved=None)
    with model.edit(name=EDIT) as (tracer, edit):
        for _ in tracer.all():
            for block in targets:
                out = block.output
                if held.moved is None or held.moved.device != out[0].device or held.moved.dtype != out[0].dtype:
                    held.moved = held.v.to(device=out[0].device, dtype=out[0].dtype)
                out[0].add_(held.moved)
    return edit


def _stream_norm(model, prompt, layer):
    """Mean fused-stream norm after `layer` over one prompt, from an ad-hoc trace."""
    block = model.model.layers[layer]
    with model.trace(prompt, max_tokens=1, temperature=0.0):
        out = block.output
        norm = (out[0] + out[1]).norm(dim=-1).mean().float().cpu().save()
    return float(norm)


def _plain(model, prompts, n, *, edits=None, logprobs=False):
    """Greedy `n`-token generation, ignoring EOS; nnsight's `edits=` selects installed edits."""
    kwargs = {"max_tokens": n, "min_tokens": n, "temperature": 0.0, "ignore_eos": True}
    if logprobs:
        kwargs["logprobs"] = 0
    if hasattr(model, "vllm_entrypoint"):
        return model.generate(prompts, edits=edits, **kwargs)
    from vllm import SamplingParams

    return model.generate(prompts, SamplingParams(**kwargs), use_tqdm=False)


def _fingerprint(output):
    """A request's greedy tokens and each token's logprob, compared exactly."""
    out = output.outputs[0]
    lps = tuple(next(iter(step.values())).logprob for step in out.logprobs) if out.logprobs else ()
    return list(out.token_ids), list(lps)


def run_taps(spec):
    n = spec["n_layers"]
    layers = tap_layers(spec["taps"], n) if spec["engine"] == "somna-taps" else []
    declared = layers or [0]
    taps = [f"model.layers.{i}.output" for i in declared] if spec["engine"] == "somna-taps" else []
    model = _engine(spec, taps=taps)
    tok = _tokenizer(model)
    edits = None
    if layers:
        _install_steer(model, layers, _direction(spec, tok))
        edits = [EDIT]
    elif spec["engine"] == "somna-taps":
        edits = []                                          # k=0: declared tap, no edit
    result = {"tapped_layers": len(layers), "declared_taps": len(taps), "tpot_ms": {}}
    for b in spec["batch_sizes"]:
        prompts = [{"prompt_token_ids": _ids(tok, _TEXT, 32, offset=3 * i)} for i in range(b)]
        long_s = _median_s(lambda: _plain(model, prompts, spec["new_tokens"], edits=edits),
                           spec["trials"])
        short_s = _median_s(lambda: _plain(model, prompts, 1, edits=edits), spec["trials"])
        result["tpot_ms"][str(b)] = tpot_ms(long_s, short_s, spec["new_tokens"])
    return result


def _unsalt():
    """The unsalted control: nnsight's `bind_edits` with the salt it derives removed, so a
    templated request's KV blocks hash as an unhooked request's do. A request running no edit
    keeps whatever salt it was submitted with."""
    from nnsight.modeling.vllm.engines import engine as engine_mod

    salted = engine_mod.bind_edits

    def unsalted(prompt, params, installed):
        prompt, params = salted(prompt, params, installed)
        if isinstance(prompt, dict) and params.extra_args.get("nnsight_registrations"):
            prompt = {k: v for k, v in prompt.items() if k != "cache_salt"}
        return prompt, params

    engine_mod.bind_edits = unsalted


def run_prefix(spec):
    import uuid

    somna = spec["engine"].startswith("somna")
    layer = spec["layer"]
    if spec["engine"] == "somna-unsalted":
        _unsalt()
    model = _engine(spec, taps=[f"model.layers.{layer}.output"] if somna else [],
                    prefix_caching=spec["engine"] != "somna-cache-off")
    tok = _tokenizer(model)
    system = _ids(tok, _TEXT, SYSTEM_TOKENS)
    result = {"ttft_ms": {}, "pollution": None}
    if somna:
        alpha_norm = spec["alpha"] * _stream_norm(model, _prompt(tok, system, 999), layer)
        _install_steer(model, [layer], _direction(spec, tok) * alpha_norm)

    def adhoc(prompt):
        block = model.model.layers[layer]
        with model.trace(prompt, max_tokens=1, temperature=0.0):
            block.output[0][-1:].clone().save()

    classes = {"unhooked": lambda p: _plain(model, [p], 1, edits=[] if somna else None)}
    if somna:
        classes["same_template"] = lambda p: _plain(model, [p], 1, edits=[EDIT])
        classes["adhoc_trace"] = adhoc
    if spec["rounds"]:
        warm = 10_000
        for name in ("unhooked", "same_template"):       # populate both namespaces
            if name in classes:
                classes[name](_prompt(tok, system, warm))
                warm += 1
        times = {name: [] for name in classes}
        for r in range(spec["rounds"]):
            for j, (name, run) in enumerate(classes.items()):
                prompt = _prompt(tok, system, 100 * r + j)
                start = time.perf_counter()
                run(prompt)
                times[name].append(time.perf_counter() - start)
        result["ttft_ms"] = {name: statistics.median(t) * 1e3 for name, t in times.items()}
    if spec["probes"]:
        reference, observed, steered = [], [], 0
        for j in range(spec["probes"]):
            # a fresh system prompt per probe: a header no other probe shares, then the shared text
            fresh = _ids(tok, _OTHER, 16, offset=3 * j + 1) + system[16:]
            a, b = _prompt(tok, fresh, 1), _prompt(tok, fresh, 2)
            ref_a = _fingerprint(_plain(model, [{**a, "cache_salt": uuid.uuid4().hex}], 16,
                                        edits=[], logprobs=True)[0])
            ref_b = _fingerprint(_plain(model, [{**b, "cache_salt": uuid.uuid4().hex}], 16,
                                        edits=[], logprobs=True)[0])
            templ = _fingerprint(_plain(model, [a], 16, edits=[EDIT], logprobs=True)[0])
            steered += templ[0] != ref_a[0]
            reference.append(ref_b)
            observed.append(_fingerprint(_plain(model, [b], 16, edits=[], logprobs=True)[0]))
        result["pollution"] = {"probes": spec["probes"], "polluted_pct": pollution(reference, observed),
                               "template_changed_tokens_pct": 100.0 * steered / spec["probes"]}
    return result


def run_ast(spec):
    model = _engine(spec)                                   # untapped: the dynamic, eager engine
    tok = _tokenizer(model)
    layer, b, n = spec["layer"], spec["batch_size"], spec["new_tokens"]
    prompts = [{"prompt_token_ids": _ids(tok, _TEXT, 32, offset=3 * i)} for i in range(b)]

    def tpot(edits):
        long_s = _median_s(lambda: _plain(model, prompts, n, edits=edits), spec["trials"])
        short_s = _median_s(lambda: _plain(model, prompts, 1, edits=edits), spec["trials"])
        return tpot_ms(long_s, short_s, n)

    before = tpot([])
    attn = model.model.layers[layer].self_attn
    start = time.perf_counter()
    source = attn.source                                    # builds the instrumented forward
    client_build_ms = (time.perf_counter() - start) * 1e3
    if "self_qkv_proj_0" not in source.names:
        raise RuntimeError(f"no self_qkv_proj_0 among {source.names}")
    op = source.self_qkv_proj_0
    import nnsight

    start = time.perf_counter()
    with model.edit(name=EDIT) as (tracer, edit):
        rows = nnsight.save([])
        for _ in tracer.all():
            rows.append(op.output[0][-1:].clone())
    install_ms = (time.perf_counter() - start) * 1e3
    one = prompts[:1]
    start = time.perf_counter()
    _plain(model, one, 1, edits=[EDIT])
    first_s = time.perf_counter() - start
    steady_s = _median_s(lambda: _plain(model, one, 1, edits=[EDIT]), spec["trials"])
    return {"client_source_build_ms": client_build_ms, "edit_install_ms": install_ms,
            "first_request_excess_ms": (first_s - steady_s) * 1e3,
            "tpot_ms": {"unhooked_before": before, "instrumented_edit": tpot([EDIT]),
                        "unhooked_after": tpot([])}}


def run_mixed(spec):
    from vllm import SamplingParams

    layer, batch, n = spec["layer"], spec["batch"], spec["new_tokens"]
    model = _engine(spec, taps=[f"model.layers.{layer}.output"])
    tok = _tokenizer(model)
    _install_steer(model, [layer], _direction(spec, tok))
    prompts = [{"prompt_token_ids": _ids(tok, _TEXT, 32, offset=3 * i)} for i in range(batch)]
    result = {"tpot_ms": {}}
    for fraction in spec["fractions"]:
        hooked = hooked_count(fraction, batch)

        def run(tokens):
            params = [SamplingParams(max_tokens=tokens, min_tokens=tokens, temperature=0.0,
                                     ignore_eos=True,
                                     extra_args={"nnsight_edits": [EDIT] if i < hooked else []})
                      for i in range(batch)]
            model.vllm_entrypoint.generate(prompts, params, use_tqdm=False)

        result["tpot_ms"][str(fraction)] = tpot_ms(_median_s(lambda: run(n), spec["trials"]),
                                                   _median_s(lambda: run(1), spec["trials"]), n)
    return result


RUNNERS = {"taps": run_taps, "prefix": run_prefix, "ast": run_ast, "mixed": run_mixed}


# ---- command line -------------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="command", required=True)
    sweep = sub.add_parser("sweep")
    sweep.add_argument("--model", default="llama3.1-8b")
    sweep.add_argument("--parts", default="taps,prefix,ast,mixed")
    sweep.add_argument("--gpu", default="0")
    sweep.add_argument("--out", type=Path, required=True)
    sweep.add_argument("--local", action="store_true", help="run points in this environment")
    sweep.add_argument("--dry-run", action="store_true", help="print the points and commands")
    point = sub.add_parser("point")
    point.add_argument("--spec", required=True)
    point.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    if args.command == "point":
        spec = json.loads(args.spec)
        record = {"spec": spec, "result": RUNNERS[spec["part"]](spec)}
        args.out.write_text(json.dumps(record, indent=1))
        return 0

    from isb.jobs.layout import config

    image = config("nnsight-vllm/paper").tag
    plan = points(args.model, tuple(args.parts.split(",")))
    args.out.mkdir(parents=True, exist_ok=True)
    records, failed = [], []
    for spec in plan:
        name = f"{spec['name']}.json"
        if args.local:
            argv_ = [sys.executable, str(Path(__file__).resolve()), "point", "--spec",
                     json.dumps(spec), "--out", str(args.out / name)]
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": args.gpu}
        else:
            argv_, env = docker_argv(image, args.gpu, args.out, json.dumps(spec), name), None
        print(f"[eq5] {spec['name']}: {' '.join(argv_) if args.dry_run else 'running'}", flush=True)
        if args.dry_run:
            continue
        if subprocess.run(argv_, env=env).returncode != 0:
            failed.append(spec["name"])
            continue
        records.append(json.loads((args.out / name).read_text()))
    if not args.dry_run:
        (args.out / "eq5.json").write_text(json.dumps({"image": image, "points": records,
                                                        "failed": failed}, indent=1))
        print(f"[eq5] {len(records)} points, {len(failed)} failed: {args.out / 'eq5.json'}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
