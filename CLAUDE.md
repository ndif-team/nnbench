# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Current validation policy (2026-09-15, design §8.1): report measurements with validation
state, including unvalidated results. Numerical differences alone produce
NUMERICAL_MISMATCH with correctness unresolved and remain performance-eligible.
Only execution failures or demonstrated contract violations exclude a case from performance
comparison; retain diagnostic measurements. This supersedes older oracle-as-correctness
language below. Persistent matched-precision differences also remain unresolved.

Output comparison (the scorers, the oracle metrics, `scripts/row_diff.py`) is low priority until
it is refactored as a whole (design §8.1): reviews raise no findings about it and other changes do
not extend it. Review effort goes to what workloads, cells and engines compute.

nnbench: a **systems performance + coverage benchmark** for interpretability workloads on serving backends: nnsight on HuggingFace and on vLLM, and the other interpretability systems on vLLM (vLLM-Lens, vLLM-Hook, interp-engine, the TransformerLens bridge), beside plain vLLM. It measures whether a workload **runs** and **how fast**, and compares each row's output with a reference run under the validation policy above; it is *not* a faithfulness benchmark. The headline deliverable is the applicability map with its performance table.

## Environment & commands

The main benchmark reads each system's catalog, `backends/<system>/configs.yml`: its `images`
(Dockerfile build arguments keyed by image name) and its `configs`, each naming an image, its engine
options and the GPUs and ranks it reserves. A backend name is `<system>/<config>`, configs are named
`<version>[/<mode>][/<flags>][/<tp>]`, and a bare system name means its `default` config. The system
directory holds exactly one `Dockerfile`, `compose.yml` (the runner service, parameterized by
`ISB_IMAGE`, `ISB_ENGINE_OPTIONS`, `ISB_GPUS`, `ISB_RANKS`), `configs.yml`, `backend.py` and
`cells.py` (the nnsight systems' cells are the `hf` / `vllm_async` registrations in
`isb/methodologies/`, so they have none), plus the modules they import (`cells_opt.py`); a realization that needs
different code is an option `backend.py` dispatches on (`mode`), never a subdirectory
(`isb/jobs/layout.py`). The host runner in `isb/jobs/` is backend-agnostic: do not add engine
switches, backend registries, Conda paths, or shared-Compose override selection. See
`backends/README.md` for the file contract.

```bash
# Unit tests — all no-GPU (fake backends, torch-only logic)
python -m pytest tests/ -q
python -m pytest tests/test_sweep.py -q

# Benchmark (needs GPU): build images, then the host script launches one container per run
python scripts/bench.py build nnsight-hf/default nnsight-vllm/default
python scripts/bench.py run --workload steering --model gpt2 --backends nnsight-hf/default nnsight-vllm/default --reference nnsight-hf/default --gpu 0
python scripts/bench.py run --suite smoke --gpu 0
# Workloads in isb/workloads/ (one per methodology), models in isb/models.py, suites (run recipes)
# in isb/suites.py; `bench.py list workloads|models|suites`. A case is named <workload>/<model>.
```

The construct probes (`scripts/constructs.py`) and the perf tool (`scripts/perf.py`) are not on
the Compose launcher; they run in the current environment and write `.pt` run files.

vLLM EngineCore uses spawn: every entrypoint must run under an `if __name__ == "__main__"` guard.

## Architecture

The core unit is a **cell**: an explicit function for `(methodology, family, backend)`, registered
with `@cell(...)` in `isb/methodologies/`. `TaskSpec` holds a case label and params;
`ExecutionRegime` owns the input shape; the torch-free `InterventionSpec` template classifies
semantic values and realization selectors. The worker binds effective params to the resolved
cell signature, records case requirements through `methodologies/requirements.py`, and gives
each invocation fresh nested values prepared outside the timer. Protocol metadata indexes cells
and provenance. Protocol metadata must never construct intervention programs. Backend selection
belongs to the independent Compose launcher. The `vllm_sync` and `vllm_serve` interfaces fall back
to the `vllm_async` cell when no exact registration exists. Current contracts
and acceptance checks live in `docs/design.md` §12.13.

Main data flow: `scripts/bench.py` → frozen experiment/inputs → `isb.jobs.entry` (the system's
`backend.py`/`cells.py`) in its own Compose project → validated artifacts →
`isb/jobs/score.py`. The worker runs the executor (`isb/sweep/execute.py`) inside the container.
The manager reads saved job reports; the construct-probe and performance `.pt` run files of the
standalone tools are browsed after an explicit `scripts/manager.py --import-run-files`.
Jobs are written at wire version 3 and coordinate version 4 (`isb/jobs/schema.py`); readers also accept wire version 2, report version 1 and coordinate version 3, the October and November 2026 runs. Older artifacts must be rerun.

1. **Workload × model** (`isb/workloads/`, `isb/models.py`, design §12.16): a workload is a methodology's semantic rows, data, regimes and effect check, naming no model and no system; layers are `Depth` fractions. `instantiate` resolves it on a model into the frozen `CellConfig` (`InterventionSpec × TaskSpec × ExecutionRegime`). Realizations (nnsight's in-place vs replacement write, the naive plain-residual port) are declared on the cell registration, never written in a workload. Suites (`isb/suites.py`) are run recipes. Batching is a *coverage axis* — each case is oracle-checked in its own regime, not just timed.
2. **Backend** (`isb/backends/`): `be` objects: `hf`, `vllm_sync` (nnsight's documented LLM path, the default vLLM realization) and `vllm_async` (AsyncLLM, one request per unit); the other systems' backends live in `backends/<system>/backend.py`. One model load per backend, amortized across all tasks; an intervention error is isolated (engine survives, later tasks still run).
3. **Oracle** (`isb/oracle/equivalence.py`): compares outputs via top-1 agreement and softmax TV. The main runner takes an explicit reference and comparison axis, with no implicit precision-control jobs.
4. **Perf** (`isb/perf/`): warm timing (warmup + N trials, CUDA-synced, median±std, peak mem). A cell that declares `check` returns the user's result from its timed calls (a write's generated tokens, a read as the system returns it) and what the scorer compares from untimed check calls in the same regime and call form (logits, mostly a read in fp32); a cell whose two forms coincide declares no `check` and returns one value for both (residual readout, attribution patching and Jacobian collection everywhere, and the per-system reads design §12.13 lists).
5. **Report** (`isb/jobs/score.py`): `report.json` holds each row's state, its validation state (`isb/validation.py`) and its timing; the manager (`isb/manager/`) renders it.

The **construct probes** (`isb/constructs/`, `scripts/constructs.py`) probe individual nnsight primitives per backend. A probe that times out is recorded `HANG` and **aborts that backend's remaining probes**: the stuck thread still owns the engine loop, so anything after it would measure a poisoned engine. Probe registration order is safest-first for this reason.

## Conventions & constraints

- **Every new cell follows `docs/writing-workloads.md`.** Read the system's documentation at the pinned version, establish what each read and write site denotes (from engine or interp-system source when the docs leave doubt), make the documented form the default, and test the denotation before scoring against a reference.
- **The cell never chooses the engine form** (`isb/backends/base.py`, design §12.13 "Unit form"). Every cell takes `units: list[Unit]` and hands a primitive the whole list of one call; the backend runs it as its engine documents (HF pads one left-padded batch, the sync vLLM engine runs one `tracer.invoke` per unit inside one trace, the async engine one request per unit gathered together). `run` and `generate` take a nonempty list, `patch`, `generate_patch`, `attribute`, `train_patch` and `vjp_batch` one list per side of equal length; every backend and the test spy raise `FormError` on a bare prompt, an empty list or unequal sides (`Backend.many()` / `Backend.paired()`). Closures receive `rows`, the indices of the units the current trace holds, and `step(index)` per decode step. A reduction over the sequence honors the batch (HF's `mean_norm` masks pad positions and keeps one scale per unit). Never drop units from a list (taking `prompts[0]`) or wrap one unit differently from several: B=1 is `[unit]`.
- **Before pushing a change to a cell or a backend primitive, run what the diff changed** (`docs/writing-workloads.md` §8): each changed cell on each backend that executes the changed code, before and after the change, on gpt2 or the smallest registered model of the cell's family. Code several backends share (a cell body registered for HF and vLLM) runs on each of them; one backend's primitive runs on that backend only. A row whose recorded error text changed is a cell-form change until the commit message says otherwise. The no-GPU tests use fakes that accept any shape beyond the unit-list checks, so passing them says nothing about the engine form.
- **An error on a row you changed is reported as a form question first.** State what the cell passed, what the primitive takes (quote the contract in `base.py`), and what the engine's message asked for. Only after the cell is in the documented form on every backend is an error an engine limit, a finding or a frontier marker. The applicability map's `ERROR` rows mean the engine's answer to the documented form; a harness-chosen form is a cell bug and never recorded as a result.
- **The trace body must live in the same frame as `with model.trace(...)`** — this nnsight dev branch compiles the captured body, so splitting it across a generator/`@contextmanager` yields an empty body and deadlocks. `be.run` owns the `with` and calls the cell's `build()` closure inside it.
- **The trace-body closure must be a named function, not a `lambda`.** Under pipeline/tensor parallelism nnsight *source-serializes* the closure to the vLLM worker, and a `lambda` has no recoverable source on Py3.10 — it would reach the worker empty. So every cell passes a `def build()` (or `def capture()`/`def step()`/…) to `be.run`/`be.patch`/`be.attribute`/`be.generate`, never a `lambda`. Lambdas happen to work on hf/vllm_async (no serialization there), which is exactly why the convention is enforced uniformly rather than per-backend.
- `docs/design.md` is the living design doc; when changing design-relevant code, update its section. Docstrings and comments state the contract they implement in one to three sentences and do not cite design sections or recount history (the 2026-10-24 refactor removed those citations from the refactored modules). Measured results go in `docs/findings.md` (dated records); `docs/results.md` is the report of the October 2026 evaluation, generated from the saved runs, so change it through its generator and template (kept with the evaluation's run tree), never by hand; the per-context primitive status inventory lives only in `docs/interp-methods-catalog.md` (single copy, so lists can't diverge).
- The corpus deliberately includes non-portable workloads as frontier markers — an `ERROR` cell on vLLM is a *result*, not a gap to "fix" by deleting the cell. Methodologies often come as matched pairs: the naive port (frontier marker) and the documented-correct form for the backend.
- **A TP/PP divergence is a finding to classify and document, NOT a cell bug to patch.** By default tensor/pipeline parallelism is assumed to share the *same behavior and same interface* as single-GPU — identical intervention code runs identically on 1 and N GPUs. When an equivalence run of a multi-GPU config (`--backends nnsight-vllm/0-8-1 nnsight-vllm/0-8-1/tp2 --reference nnsight-vllm/0-8-1 --comparison equivalence`) finds a cell that is correct on single-GPU but `DIVERGENT` (the GT2 oracle scores parallel-vs-single vLLM, not vs HF — see design §12.2), that is the benchmark *working*. Classify the divergence as either an interface change users must be made aware of, or — the **default for parallelism** — a translation gap **nnsight** should fix, because an interp user must not have to handle the underlying sharding/distribution. Do NOT rewrite the cell to work around it (that hides the finding and pushes distribution onto users). Check the cell against the system's pinned docs first: a cell off the documented form is a cell bug. E.g. nnsight 0.8.1 documents a vLLM parameter as this rank's slice under TP, so `head.weight[token_id]` or a weight-matmul unembed is off-form; the cells read `model.logits` and build vectors before the trace (`isb/methodologies/readout.py`). (Distinct from a cell using a *known-wrong* pattern like reading the plain residual on a fused-residual family, which IS a suite bug to fix in the cell.)
- Tests are no-GPU by design: cell logic, oracle, execute/score invariants run against fake backends. GPU behavior is exercised by `scripts/bench.py`, not the test suite.
