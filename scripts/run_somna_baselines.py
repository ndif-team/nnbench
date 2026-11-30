"""Run SOMNA's EQ1-EQ3 suites (isb/suites.py, `somna-eq1-*`, `somna-eq2-*`, `somna-eq3-*`) with the
baselines first and nnsight's paper branch last.

Each suite runs as `bench.py run --suite <suite>`: one Docker Compose project per engine load, and
the experiments that share an engine configuration share one container and one model load
(isb/jobs/session.py, `plan_sessions`; the reference loads first, then the backends in the order
given). The backend order this script passes is the suite's baselines (the reference, the external
systems, the plain vLLM denominators) followed by its `nnsight-vllm/paper*` configs.

`--phase baselines` runs only the baselines, `--phase paper` only the paper configs plus the
suite's reference (scoring needs it, so it runs again), `--phase all` (the default) both in one run
directory. Before anything starts, every config is checked against the evaluation's fairness rules:
bf16 engine precision (the 405B checkpoint keeps its stored FP8 weights) and prefix caching off.

  python scripts/run_somna_baselines.py --gpu 0 --eq 1 2 3 --dry-run
  python scripts/run_somna_baselines.py --gpu 0 --suite somna-eq1-offline-8b --phase baselines
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from isb.jobs.layout import config  # noqa: E402
from isb.jobs.session import engine_signature  # noqa: E402
from isb.suites import SUITES, suite_cases  # noqa: E402

PAPER = "nnsight-vllm/paper"


def somna_suites(eqs):
    """The selected EQs' suites in catalog order."""
    return [name for name in SUITES if any(name.startswith(f"somna-eq{eq}-") for eq in eqs)]


def is_paper(backend):
    return backend == PAPER or backend.startswith(PAPER + "/")


def phase_backends(suite, phase):
    """The backends one phase of `suite` runs, baselines before paper configs, and its reference."""
    reference = suite.reference
    baselines = [b for b in suite.backends if not is_paper(b) or b == reference]
    paper = [b for b in suite.backends if is_paper(b) and b != reference]
    chosen = {"baselines": baselines, "paper": ([reference] if reference else []) + paper,
              "all": baselines + paper}[phase]
    return [b for b in chosen if b], reference


def fairness_violations(backends):
    """The configs among `backends` whose options break the EQ1-EQ3 rules: engine precision other
    than bf16, or prefix caching not explicitly off on a vLLM engine."""
    problems = []
    for name in backends:
        chosen = config(name)
        options = chosen.options
        if options.get("dtype", "bfloat16") != "bfloat16":
            problems.append(f"{name}: dtype {options['dtype']}")
        if chosen.system == "nnsight-hf":
            continue                                   # HF has no prefix cache
        caching = options.get("enable_prefix_caching",
                              options.get("extra_vllm_kwargs", {}).get("enable_prefix_caching"))
        if caching is not False:
            problems.append(f"{name}: enable_prefix_caching {caching!r}")
    return problems


def engine_loads(suite_name, backends):
    """Engine loads per backend under session sharing: the distinct engine signatures of the
    suite's cases (`plan_sessions` groups by the same signature)."""
    specs = suite_cases(suite_name)
    return {b: len({engine_signature(config(b), spec) for spec in specs}) for b in backends}


def command(suite_name, backends, reference, args):
    argv = [sys.executable, str(ROOT / "scripts" / "bench.py"), "run", "--suite", suite_name,
            "--backends", *backends, "--reference", reference or "", "--gpu", args.gpu,
            "--out", str(args.out)]
    return argv + (["--check"] if args.check else [])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--eq", nargs="+", type=int, default=[1, 2, 3], choices=[1, 2, 3])
    ap.add_argument("--suite", nargs="+", help="only these somna-eq* suites")
    ap.add_argument("--phase", choices=["all", "baselines", "paper"], default="all")
    ap.add_argument("--gpu", default="0", help="first host GPU (bench.py run --gpu)")
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "somna")
    ap.add_argument("--check", action="store_true", help="one untimed call per case (bench --check)")
    ap.add_argument("--dry-run", action="store_true", help="print the plan, run nothing")
    args = ap.parse_args(argv)

    names = somna_suites(args.eq)
    if args.suite:
        unknown = set(args.suite) - set(names)
        if unknown:
            raise SystemExit(f"not an EQ{args.eq} suite: {sorted(unknown)}")
        names = [n for n in names if n in args.suite]
    plan = [(name, *phase_backends(SUITES[name], args.phase)) for name in names]
    problems = fairness_violations({b for _, backends, _ in plan for b in backends})
    if problems:
        raise SystemExit("fairness check failed:\n  " + "\n  ".join(sorted(problems)))

    failed = []
    for name, backends, reference in plan:
        loads = engine_loads(name, backends)
        print(f"[somna] {name} ({args.phase}): {len(suite_cases(name))} cases, "
              f"{sum(loads.values())} engine loads", flush=True)
        for b in backends:
            print(f"  {b}{'  (reference)' if b == reference else ''}: {loads[b]} loads", flush=True)
        argv_ = command(name, backends, reference, args)
        if args.dry_run:
            print("  " + " ".join(argv_), flush=True)
            continue
        if subprocess.run(argv_, cwd=ROOT).returncode != 0:
            failed.append(name)
    if failed:
        print(f"[somna] failed: {', '.join(failed)}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
