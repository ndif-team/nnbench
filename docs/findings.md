# Findings (living)

Each section is a smoke run of one methodology; the table is the applicability-map row(s)
with the oracle's measured top1/TV per cell. Where a cell's behavior reflects a known
HF↔vLLM representational difference, the note describes the relevant intervention-gaps
mechanism for context (`nnsight/src/nnsight/modeling/vllm/intervention-gaps/`).

Sections before 2026-10-10 cite the spec names and `isb/specs/` files they ran (`steering_gpt2`,
`cmp_steering`, ...). Those specs were replaced by model-free workloads (`isb/workloads/`), models
(`isb/models.py`) and suites (design.md §12.16); their rows and layer choices changed, so the saved
runs keep the old names as the record of what ran.

Sections before 2026-10-24 name backends in the form of 2026-10-10, one directory per config
(`nnsight-vllm/sync`, `nnsight-vllm/sync/0-8-1`, `nnsight-hf/sdpa/0-8-1`,
`nnsight-vllm/opt/0-8-1/taps`). Sections written before 2026-10-10 were renamed to that form on
that date (commit `c0cf8bf`); the 2026-09-29 section keeps the flat system names of its time
(`nnsight-vllm`, `vllm-lens`, `interp-engine`, `transformer-lens`) in its tables. The catalog
that design.md §12.15 dates 2026-10-24 (commit `d360918`, committed 2026-10-25) renames those four
per-config directories to the configs `nnsight-vllm/default`, `nnsight-vllm/0-8-1`,
`nnsight-hf/0-8-1` and `nnsight-vllm/0-8-1/opt/taps`. Some names changed meaning with the catalog:
`nnsight-vllm/default`, `nnsight-vllm/fp32`, `nnsight-vllm/<version>` and their `/tp*` variants
switched from the async engine to the sync engine, and `nnsight-hf/0-7` switched from eager
attention to SDPA. Command lines in a section are those of its date (`bench.py --spec`, `--tp`).

Five sections dated 2026-10-20 to 2026-10-22 report numbers measured with an envoy-by-reference
prototype of nnsight 0.8.1 on vLLM (`backends/nnsight-vllm/envoy_byref` and the `*/byref`
configs). The catalog commit removed the prototype; each of those sections carries a removal note
that gives the date as 2026-10-24.

The October 2026 evaluation of the pinned releases (workload support, single requests, offline and
online load, and model scale from Qwen2.5-7B to Llama-3.3-70B) is reported in
[results.md](results.md).

## Smoke tier — logit lens, GPT-2, HF vs vLLM-async (2026-06)

Result (`results/smoke_gpt2.txt`):

| workload | hf | vllm_async | note |
|---|---|---|---|
| `logit_lens` (idiomatic: `lm_head(ln_f(h))`) | SUPPORTED | **ERROR** | vLLM `ParallelLMHead.forward()` guards: *"LMHead's weights should be used in the sampler."* |
| `logit_lens.weight` (unembed via weight matmul) | SUPPORTED | **SUPPORTED** | top1=1.00 / TV=0.021 across 12 layers (maxabs=0.89 is kernel/dtype drift, diagnostic only) |

### vLLM intermediates are inference-mode tensors
Applying a grad-enabled sub-module (e.g. `ln_f`) to a vLLM activation raises
*"Inference tensors cannot be saved for backward."* Fix that keeps one methodology for both
backends: wrap forward-only aux compute in `torch.no_grad()` (harmless on HF, required
on vLLM). → `isb/methodologies/logit_lens.py`.

### `lm_head` cannot be called directly on vLLM
vLLM's `ParallelLMHead.forward()` deliberately raises; its weights are consumed by the
sampler. So the *idiomatic* logit lens (`model.lm_head(...)`) is a genuine frontier
marker on vLLM. The portable form does `F.linear(normed, lm_head.weight)`, which works.

### Intervention errors are isolated; the engine survives (corrects an earlier claim)
A worker intervention error (e.g. the guarded `lm_head` call) surfaces as a clean per-cell
`ERROR` via nnsight's deferred-exception mechanism and does **not** kill the EngineCore. With
one engine amortized across all cells, an `lm_head`-guard ERROR is immediately followed by a
`SUPPORTED` cell on the *same* engine (verified by the bench run). An earlier version of this
note claimed the opposite, generalizing from a single observed `EngineDeadError`; that was a
misattribution — ordinary intervention errors are contained, so the benchmark amortizes one
model load across all cells rather than reloading per cell. (Separately: driving one async
engine with repeated `asyncio.run` calls *does* kill it by closing the loop its background task
runs on — the benchmark avoids that with a persistent event loop. → `isb/backends/vllm_async.py`.)

### vLLM pads the vocab (harness, not nnsight)
`ParallelLMHead` pads vocab (50257→50304). The oracle must align the last dim to the
real vocab before comparing, or padding positions skew argmax/max-abs and a correct
result is mislabeled `SILENTLY_WRONG`. This near-miss is why the equivalence oracle +
honest verification is load-bearing (§8.1). → `isb/oracle/equivalence.py`.

## Smoke tier — steering (ActAdd), GPT-2, HF vs vLLM-async (2026-06)

First *write* methodology — adds `α·‖resid‖·unit(W[" Rome"])` into block 8's residual,
reads the final-layer portable-unembed next-token distribution. `α=0` is the unsteered
baseline; the effect-size guard measured **HF unsteered vs steered top1=0.00 / TV=0.994**,
so the write genuinely moves the control and the verdicts below are not vacuous. Result
(`results/smoke_steering.txt`):

| workload | hf | vllm_async | note |
|---|---|---|---|
| `steering` (`mode=inplace`, `hidden[:] += vec`) | SUPPORTED | **ERROR** | vLLM: *"Inplace update to inference tensor outside InferenceMode is not allowed."* |
| `steering` (`mode=replace`, whole-tuple new tensor) | SUPPORTED | **SUPPORTED** | top1=1.00 / TV=0.000 / maxabs=0.32 — steered logits match HF exactly |

### vLLM residual writes: in-place raises, replacement works
In-place (`output[0][:] += v`) raises on vLLM (`Inplace update to inference tensor outside
InferenceMode`); whole-tuple replacement is applied faithfully (TV=0.000 vs HF). On vLLM, steer/patch
by replacement. (vLLM activations are inference tensors; cf. the clone-on-save inference-tensor
protection in nnsight's intervention-gaps.) → `isb/methodologies/steering.py`.

### A write cell's verdict needs an effect-size guard (methodology)
A backend that silently no-ops a write would score `SUPPORTED` against a control whose own
output barely moved — a false pass. So a write methodology must first prove the write moves
the control (here TV=0.994 unsteered-vs-steered) before any `SUPPORTED`/`SILENTLY_WRONG`
label is trustworthy. The self-calibrating `α·‖resid‖` strength makes this robust across
layers/models without a hard-coded magnitude. → `scripts/smoke_steering.py` `_effect_size`.

## Smoke tier — logit lens, LLAMA architecture, HF vs vLLM-async (2026-06)

Second family (`HuggingFaceTB/SmolLM2-135M-Instruct`, a `LlamaForCausalLM`; meta-llama is
gated + tokenizer not in local cache). The per-family control is HF-llama, never GPT-2.
Result (`results/smoke_llama.txt`):

| workload | hf | vllm_async | note |
|---|---|---|---|
| `logit_lens` (idiomatic `lm_head(...)`) | SUPPORTED | **ERROR** | `ParallelLMHead.forward` guarded — same frontier as GPT-2 |
| `logit_lens.weight` + `residual=fused` (backend-aware) | SUPPORTED | **SUPPORTED** | top1=0.97 / TV=0.017 — matches HF |
| `logit_lens.weight` + `residual=plain` (naive GPT-2 port) | SUPPORTED | **SILENTLY_WRONG** | top1=0.13 / TV=0.897 / maxabs=78.55 |

### vLLM-Llama logit lens needs the dual residual stream
On vLLM, decoder layers expose a dual residual stream `(hidden, residual)` whose sum is the residual
stream (the dual-residual-stream issue documented in nnsight's intervention-gaps). The single-tensor
form (`output[0]` only) is `SILENTLY_WRONG`: top1=0.13, TV=0.897 — no error. Combining the streams
(`residual="fused"` = `out[0]+out[1]`) gives top1=0.97, TV=0.017, matching HF. Applies to any
fused-residual-RMSNorm vLLM model (Llama/Mistral/Qwen2/Gemma). → `isb/methodologies/logit_lens.py`
`_resid`.

## Smoke tier — activation patching (causal tracing), GPT-2, HF vs vLLM-async (2026-06)

Cross-prompt write: capture block-L residual from a CLEAN run ("...France...") and transplant it
into a CORRUPTED run ("...Russia...", a length-matched minimal pair) via two single-prompt traces
(`be.patch`), then read the corrupted run's next-token logits. Two separate traces avoid the
cross-invoke barrier (not shared across invokes on vLLM). Result (`results/smoke_patching.txt`,
layers 3 & 9 identical):

| backend | state | note |
|---|---|---|
| hf | SUPPORTED | per-family control; non-vacuity guard TV(unpatched, patched)=0.753 |
| vllm_async (default bf16) | **SUPPORTED_DEGRADED** | top1=0.00 TV=0.083 vs HF; at fp32, top1=1.00 TV=0.0006 |

### Activation patching: a dtype control separates precision from a bug
The two-trace patch matches HF at fp32 (top1=1.00, TV=0.0006); at vLLM's default bf16 the patched
top-1 flips (top1=0.00) with TV=0.083 — a near-tie precision effect, so `SUPPORTED_DEGRADED`, not
`SILENTLY_WRONG`. The strict gate alone can't tell these apart, so the smoke re-runs the failing
backend at the control's dtype: matches → `SUPPORTED_DEGRADED`, persists → `SILENTLY_WRONG`.
→ `scripts/smoke_patching.py` (dtype control), vLLM `dtype` knob. Shared helper:
`isb/runner/disambiguate_precision`.

## Smoke tier — ablation (zero-knockout), GPT-2, HF vs vLLM-async (2026-06)

Zero a submodule's output at block 6 (whole-tuple replacement) and read the next-token distribution.
Effect-size guard (HF un-ablated vs ablated): `mlp` top1=1.00/TV=0.115 (WEAK — knocking out one mid
MLP barely moves the top-1, so this cell mostly measures baseline backend precision), `attn`
top1=0.00/TV=0.100 (flips the top-1 — a substantive ablation). Result (`results/smoke_ablation.txt`):

| workload | hf | vllm_async | note |
|---|---|---|---|
| ablation `target=mlp` | SUPPORTED | **SUPPORTED_DEGRADED** | bf16 top1=1.00/TV=0.081; fp32 matches HF |
| ablation `target=attn` | SUPPORTED | **SUPPORTED_DEGRADED** | bf16 top1=1.00/TV=0.061; fp32 matches HF |

### Ablation ports to vLLM; default bf16 is a near-tie precision divergence
The replacement-form knockout is applied faithfully on vLLM (matches HF at fp32, top-1 agrees). At
default bf16 the ablated distribution diverges from HF-fp32 by TV≈0.06–0.08 — the same precision
near-tie as the single-forward patch, resolved to `SUPPORTED_DEGRADED` by the dtype control. In-place
zeroing would raise on vLLM (in-place writes raise; replacement works); the cell uses replacement.
→ `isb/methodologies/ablation.py`.

## Smoke tier — attention-pattern read, GPT-2, HF vs vLLM-async (2026-06)

Read the post-softmax attention probability matrix for the last query token across all heads of every
layer, via `.source` (a block's `.output` is the value-weighted result, not the probabilities). HF
eager exposes the weights as `attn.source.attention_interface_0.output[1]` (`[B, heads, q, k]`); the
cell emits `log(A)` for the last-query row so the oracle's softmax recovers the true attention
distribution. Result (`isb/specs/attention_pattern.py`):

| workload | hf | vllm_async | note |
|---|---|---|---|
| attention-pattern `layers=all` | SUPPORTED | **ERROR** | `AttributeError: 'SourceEnvoy' has no attribute 'attention_interface_0'` |

### Reading attention weights is HF-only; vLLM's paged attention exposes no probability matrix
This is the `attn-weights` frontier. HF eager computes `attn_output, attn_weights = attention_interface(...)`,
so `.source.attention_interface_0` returns the matrix. vLLM runs a different forward (paged/flash
attention) that computes attention implicitly and never materializes the probability matrix, and has
no `attention_interface` op — so the `.source` read raises (`AttributeError`, surfaced as a clean
per-cell `ERROR`). This is an architectural limit of the serving backend, not a missing nnsight
feature: there is no probability matrix to read on the vLLM path. → `isb/methodologies/attention_pattern.py`.

## Smoke tier — attribution patching, GPT-2, HF vs vLLM-async (2026-06)

Gradient-based linear approximation of activation patching: one clean forward, one corrupt
forward+backward, attribution per layer = `((resid_clean - resid_corrupt) * grad_corrupt).sum()`,
metric = `logit[" Paris"] - logit[" Moscow"]` on the corrupt run (length-matched France/Russia pair,
portable unembed). New backend primitive `be.attribute` (clean trace + corrupt trace with
`metric.sum().backward()`). Result (`isb/specs/attribution_patching.py`):

| workload | hf | vllm_async | note |
|---|---|---|---|
| attribution `residual=plain` | SUPPORTED (overhead 3.4× fwd) | **ERROR** | `Inference tensors cannot be saved for backward … created in inference mode` |

### Gradient-based attribution is HF-only; vLLM is inference-mode (no autograd)
This is the `grad` frontier — a whole class of methods (attribution patching, edge attribution
patching, any gradient saliency) is HF-only. HF runs the forward with autograd, so
`requires_grad_` + `with metric.sum().backward(): act.grad` works and the per-layer attribution is
produced (overhead ≈3.4× a single forward: clean fwd + corrupt fwd + backward). vLLM creates
activations under `torch.inference_mode()`, so any attempt to track them for backward raises
(`Inference tensors cannot be saved for backward`), surfaced as a clean per-cell `ERROR`. The cell's
`grad=False` baseline (forward-only metric) runs on both backends — it's specifically the backward
that vLLM cannot do. → `isb/methodologies/attribution_patching.py`, `isb/backends/{hf,vllm_async}.py`
(`be.attribute`).

## Micro tier — Level 0/1 primitive probes, GPT-2, HF vs vLLM-async (2026-06-11)

One minimal probe per previously-UNTESTED inventory row (design.md §3.7; `isb/constructs/`,
`scripts/constructs.py`), each with a self-contained denotation check. The statuses are the construct rows
of `docs/interp-methods-catalog.md`. **Refined 2026-06-11** after the per-construct root-cause
diagnosis (nnsight `docs/developing/vllm-construct-gaps.md`; all construct failures verified
identical on vllm 0.19.1 and 0.15.1): iteration split by realization (bounded/unbounded) and
session split by flow (saved/un-saved). **HF: 13/13 SUPPORTED** (all checks exact or ≤1e-3
rel-dev). **vLLM-async: 7 SUPPORTED / 6 ERROR**:

| probe | hf | vllm_async |
|---|---|---|
| boundary `.input` | SUPPORTED | SUPPORTED (exact) |
| engine `logits` | SUPPORTED | SUPPORTED (== portable unembed) |
| engine `samples` | SUPPORTED | SUPPORTED (== greedy argmax) |
| derived head | SUPPORTED | SUPPORTED (recon in-trace) |
| derived neuron | SUPPORTED | SUPPORTED (rel-dev 3e-3, bf16) |
| `.source` non-attention | SUPPORTED | SUPPORTED (exact) |
| iteration — bounded `iter[0:3]` | SUPPORTED | SUPPORTED (3 steps; step-0 == single-step trace) |
| iteration — unbounded `iter[:]` | SUPPORTED | **ERROR** (all saves dropped) |
| scan | SUPPORTED | **ERROR** (`hook` kwarg) |
| edit | SUPPORTED | **ERROR** (mediator pickling) |
| barrier | SUPPORTED | **ERROR** async; **SILENTLY_WRONG on the sync engine** (clean exit, saved dict empty — construct-gaps repros; sync is not yet a bench backend) |
| session — saved flow | SUPPORTED | **ERROR** async (no drain point); works on the sync engine (construct-gaps repros) |
| session — un-saved cross-trace flow | SUPPORTED | **ERROR** (both engines) |

### Level-1 sites are portable on vLLM; weight-using checks must run in the worker
Boundary `.input`, engine `logits`/`samples`, derived head/neuron views, and non-attention
`.source` all hold on vLLM with exact (or bf16-roundoff) denotation checks — the vLLM MLP forward
is plain Python, so `.source` rewriting works there; reading attention weights stays the only
absent internal site. Gotcha: the client-side envoy is the META model — a reconstruction that
touches `.weight` must run INSIDE the trace (in the worker), else `Cannot copy out of meta tensor`.
→ `isb/constructs/probes.py` (`derived_head_vllm`).

### Unbounded `tracer.iter[:]` drops all saves on vLLM; bounded slices work
The documented multi-token idiom (`for step in tracer.iter[:]: rows.append(model.logits)` —
nnsight `docs/models/vllm.md`) yields a finished output that carries **no saves at all**, while
the identical trace without `iter` collects fine. The split is a realization (Level 1.5)
distinction: **bounded `iter[0:3]` is SUPPORTED on both engines** (measured); only the unbounded
forms (`iter[:]`, `.all()`) fail, on sync (UnboundLocalError) and async (no `.saves`) alike.
Root cause (diagnosed upstream, nnsight `docs/developing/vllm-construct-gaps.md` §1): the vLLM
path never sets a stop bound, so the loop overruns the last step, blocks, and is unwound by
`Cancelation` before the body's single final `push()` — the only thing that publishes saves.
Blocks the generation-time workload class on vLLM until fixed; the bounded realization is the
working recipe meanwhile. → `isb/constructs/probes.py` (`_iter_vllm`).

### Barrier on vLLM: loud on async, SILENT on the sync engine
The cross-invoke barrier patch (HF: matches the two-trace patch exactly) fails on vLLM with a
per-engine split. **Async**: no saves at all — two documented causes stack (the async
multi-prompt submission gate and the Barrier object not being shared across invokes, nnsight
`docs/developing/barrier-vllm-not-shared.md`) — a clean ERROR. **Sync engine** (measured via the
construct-gaps repros; a plain two-invoke trace works there): the trace **exits cleanly with the
saved dict EMPTY** — silent post-barrier data loss, the SILENTLY_WRONG state, with no error
signal of any kind. The two-trace `be.patch` recipe remains the working cross-prompt form (the
activation-patching recipe). Note: the sync engine is **now a bench backend**
(`isb/backends/vllm_sync.py`); on the construct-bugs fix branch this barrier cell flips
SILENTLY_WRONG→SUPPORTED, bench-measured (see the sync-backend section below).

### Session on vLLM: only the UN-SAVED cross-trace flow is broken (plus async entirely)
On HF both flows work (saved read-after-exit, and un-saved trace-1 → trace-2 reuse, |Δ|=0).
On vLLM the row splits (nnsight `docs/developing/vllm-construct-gaps.md` §3):
- **saved flow** (`.save()` in a session trace, read after exit): **works on the sync engine**
  (measured); ERROR on async — there is no drain point inside a captured session body (`async
  for` cannot compile there, and tracer handles don't survive to the caller frame).
- **un-saved cross-trace flow** (the session contract): ERROR on BOTH engines — only values in
  `Globals.saves` ship back from the worker, so the un-saved trace-1 variable never materializes
  client-side; trace 2 dies and the surfaced `UnboundLocalError` misleadingly names the
  *downstream* saved variable.

### Edit and scan error cleanly on the vLLM path
`model.edit()` stores its mediator, but replaying it into a vLLM worker trace fails to serialize
(`PicklingError: ... source code unavailable`). `model.scan()` fails earlier — the scan machinery
passes a `hook=` kwarg the vLLM execution path rejects. Both are per-cell ERRORs (clear signal, no
silent wrongness), matching `docs/models/vllm.md`'s "not validated on the vLLM path" caveat — now
measured rather than presumed.

## Method tier — generation-time steering, GPT-2, HF vs vLLM-async (2026-06-12)

Result (`results/gen_steering_gpt2.txt`), the first **generation-regime** methodology: the
steering write applied at EVERY decode step of an 8-token greedy generation, per-step logits
oracle-checked row-per-step over 8 probe prompts (64 rows):

| realization | hf | vllm_async | note |
|---|---|---|---|
| bounded `iter[0:N]` | SUPPORTED | **SUPPORTED** | top1=1.00 / TV=0.000 at default bf16 (maxabs=1.18 diagnostic only) |
| unbounded `iter[:]` | SUPPORTED | **ERROR** | all per-step saves dropped (unbounded iter[:] drops them on vLLM) — the frontier marker for the upstream fix |

Effect-size on the control: the per-step steer flips EVERY step's top-1 (top1=0.00, TV=0.999) —
the verdict is maximally non-vacuous. Perf: vLLM 176 ms / 45.4 tok/s vs HF 197 ms / 40.6 tok/s;
the per-step write costs ≈1.05× over the no-intervention generation baseline.

### The WRITE × bounded-iteration composition holds on vLLM, exactly
First method-tier cell measuring a COMPOSITION of two separately measured inventory rows: the
replacement WRITE (in-place raises on vLLM, replacement works) inside the bounded iteration
construct (bounded `iter[0:N]` works while unbounded drops saves). The composed statuses
predict SUPPORTED, and the measurement agrees — *exactly*: per-step logits match HF with
top1=1.00 / TV=0.000 across the full greedy trajectory, i.e. the steered decode follows the
identical token path on both backends, with no precision degradation even at vLLM's default
bf16. This is the first method-tier confirmation of the "statuses compose upward" claim
(design.md §3.6) — and it converts the causalab portability audit's "composition unmeasured"
flag on the path_steering footprint into a measured cell
(`docs/causalab-portability-audit.md` §4). The unbounded realization rides along as a predicted
ERROR (the unbounded-iteration saves-drop), so the spec doubles as the flip-detector for the
upstream saves fix. → `isb/methodologies/gen_steering.py`, `isb/specs/gen_steering.py`.

## Method tier — generation-time cross-prompt patching, GPT-2, HF vs vLLM-async (2026-06-15)

Result (`results/gen_patching_gpt2.txt`): the cross-prompt transplant (activation patching) run
UNDER a 5-step greedy decode — capture the clean residual at layer 9, inject it at the corrupted
prompt's prefill, score per-step logits. The transplant is decisive (effect-size on the HF control:
top1=0.00, TV=0.896 — it changes the whole generated continuation).

| realization | hf | vllm_async | note |
|---|---|---|---|
| bounded `iter[0:N]` | SUPPORTED | **SUPPORTED_DEGRADED** | bf16 top1=0.00 / TV=0.711; fp32 re-run matches HF |
| unbounded `iter[:]` | SUPPORTED | **ERROR** | all per-step saves dropped (the unbounded-iteration saves-drop) — the frontier marker |

### The transplant edge step-lifts correctly, but bf16 forks the whole decode trajectory
The transplant-edge analogue of the generation-time steering result: does a cross-prompt patch stay
valid run during a decode loop? The single verdict "SUPPORTED_DEGRADED" carries two distinct facts
that must be read apart:

- **Mechanism: confirmed.** At the control's precision (fp32) the vLLM patched *generation* matches
  HF — the dtype control's match is what makes the verdict DEGRADED, not SILENTLY_WRONG. So the
  step-lift law holds for the transplant edge: injecting at prefill and letting the request's own
  (intra-request) KV cache carry it through the decode steps reproduces HF exactly at matched
  precision. No new primitive, no KV-propagation gap — the composition is sound.
- **bf16 product: a full trajectory fork, not a near-tie.** At vLLM's bf16 default the per-step
  divergence is top1=0.00 / TV=0.711 — an order of magnitude past the single-forward patch's bf16
  degradation (TV=0.083). The cause is greedy-decode compounding: one early step's bf16
  near-tie flips a token, that token is the next step's input, and the two engines' generations
  diverge completely from there. This is **precision, attributed by the dtype control** — but the
  consequence is sharper than the single-forward patch's: at the production default the patched vLLM
  run emits *different text* than HF even though the patch is mechanically correct.

The methodology point this makes concrete: **comparing HF and vLLM generated trajectories is fragile
by construction** — two engines that differ by a bf16 epsilon fork at the first near-tie and stop
being comparable, for reasons unrelated to the intervention. The mechanism verdict must come from
the matched-precision (fp32) run; the bf16 trajectory comparison measures engine divergence, not
patch correctness. (Contrast the generation-time steering result, where a *dominant* steering effect
kept the bf16 trajectory identical, TV=0.000 — so whether bf16 generation diverges is
effect-strength-dependent, not a fixed property.) The unbounded realization ERRORs as predicted (the
unbounded-iteration saves-drop). → `isb/methodologies/gen_patching.py`, `isb/specs/gen_patching.py`,
`be.generate_patch`.

## Micro + method tiers — vLLM **sync** engine backend (2026-06-14)

vLLM exposes two engine modes — async (the continuous-batching server) and sync (in-process). The
bench sweeps serving backends, and **engine mode is an explicit context coordinate** (design §3.6);
the L3 sweep matrix (§6) named `vllm-sync` as a planned backend, deferred in v1. This adds it as a
first-class backend (`isb/backends/vllm_sync.py`) — the same workloads, now run on the sync engine
alongside HF and vLLM-async. The sync engine runs the trace in-process and binds saved values
in-frame (HF's access pattern), so the backend mirrors `hf.py` with vLLM module semantics
(`model.logits`/`.samples`, `_untuple`, RowParallelLinear, greedy sampling kwargs) — no async drain.
The full micro tier (13 probes, parity with async) and all 7 method cells run on it; the micro tier
gains an `EXPECTED` baseline map + a SURPRISE column (the regression detector,
`isb/constructs/{probes,run}.py`).

The maps below were measured on the nnsight `vllm-construct-bugs` fix branch (vLLM 0.19.1), where the
sync-engine construct-gaps (barrier, session, unbounded-iter — the iteration / barrier / session
sections above, previously measured only via standalone repros) are fixed. nnsight's own gap suite
corroborates — `tests/test_vllm.py` 11/11 gap tests pass (sync + async).

**Micro sync map — 10/13 SUPPORTED, 2 surprises vs the documented pre-fix baseline:**

| probe | expected (pre-fix sync) | fix branch | |
|---|---|---|---|
| barrier (cross-invoke patch) | SILENTLY_WRONG | **SUPPORTED** | ⚠ patch == two-trace patch, top1=1.00 tv=0.000 |
| iteration unbounded `iter[:]` | ERROR | **SUPPORTED** | ⚠ 3 steps, step0 == single-step trace |
| session — un-saved cross-trace | ERROR | ERROR | now the real `NameError: name 'v'` (clean), not the pre-fix misleading `UnboundLocalError` |
| edit / scan | ERROR | ERROR | clean `NotImplementedError` gates |
| session — saved · iter bounded · 6 data-op sites | SUPPORTED | SUPPORTED | no regressions |

**Method sync map — every cell matches its declared expectation except the one flip:**

| methodology (sync) | result | note |
|---|---|---|
| gen_steering `iter[:]` (write × unbounded-iter) | **SUPPORTED** ⚠ (exp ERROR) | top1=1.00 tv=0.000 — the composition flip |
| gen_steering `iter[0:N]` · steering replace · logit_lens weight (gpt2/llama-fused) | SUPPORTED | top1 0.93–1.00 |
| steering in-place · logit_lens idiomatic · attention_pattern · attribution grad | ERROR | in-place write / lm_head guard / attention-weights / grad — engine-WIDE frontiers |
| logit_lens llama naive-plain residual | SILENTLY_WRONG | dual-residual denotation — engine-wide |
| activation_patching · ablation | SUPPORTED_DEGRADED | bf16 near-tie; fp32-sync rerun matches HF (the dtype control) |
| **batched** (steering replace · logit_lens weight · ablation) | SUPPORTED / SUPPORTED_DEGRADED | per-prompt `tracer.invoke`, no left-padding — matches the per-prompt truth where HF's padded batch is SILENTLY_WRONG (see the batched finding below) |
| batched idiomatic-unembed · in-place | ERROR | engine-wide guards (lm_head guard / in-place write) |

### Barrier and unbounded-iter flip to SUPPORTED on the fix branch
On the sync engine `barrier` (the cross-invoke patch) goes SILENTLY_WRONG→SUPPORTED: pre-fix the
trace exited clean with an empty saved dict (no error); on the fix branch the cross-invoke value
flows and the barrier patch matches the two-trace `be.patch` (top1=1.00 tv=0.000). `iteration_unbounded`
goes ERROR→SUPPORTED. `session_unsaved` surfaces the real `NameError` naming the un-saved variable,
instead of the pre-fix misleading `UnboundLocalError`. These are sync-side fixes — on async the same
probes stay ERROR (barrier and session are fixed only on sync; re-confirmed — only unbounded-iter
flips on async).
→ `isb/backends/vllm_sync.py`, `isb/constructs/probes.py` (sync probes + `EXPECTED`), `isb/constructs/run.py`.

### The write × unbounded-iteration composition holds on sync once iter is fixed; other cells are engine-mode-independent
gen_steering's unbounded `iter[:]` realization (per-step steering write inside the unbounded decode
loop) dropped all saves pre-fix on both engines (the unbounded-iter saves-drop); on the fix branch's sync engine it flips
ERROR→SUPPORTED and matches HF token-for-token (top1=1.00 tv=0.000) — the method-tier manifestation
of the iteration fix composing with the replacement write (the bounded-iter × write composition). Every other method cell on sync
matches its async/HF baseline exactly (in-place ERROR, grad ERROR, attn-weights ERROR,
idiomatic-unembed ERROR, llama dual-residual SILENTLY_WRONG, patch/ablation SUPPORTED_DEGRADED),
confirming those mechanisms are engine-WIDE, not engine-MODE-specific. The dtype control reruns on a
fresh fp32 **sync** engine (`_fp32_rerun` is backend-aware), so the SUPPORTED_DEGRADED verdicts are
validated on the same mode. Caveat: run **one spec per process** for vLLM (repeated EngineCore
`spawn`s leak semaphores within a single process — the project's standing convention, see the
`scripts/constructs.py` header); `--spec all` in one process is not the supported path for vLLM.
→ `isb/methodologies/*` (vllm_sync cells), `isb/sweep/driver.py`, `isb/specs/*` (sync `expected`).

### Sync batched (per-prompt multi-invoke): SUPPORTED where HF's padded batch is SILENTLY_WRONG
The sync backend's batched path runs N prompts as N independent `tracer.invoke`s in one trace
(`VLLMSyncBackend.run_batched`) — a sync multi-invoke trace (the construct `barrier` also uses, but
simpler: independent invokes, no cross-invoke value hand-off, so it needs none of the barrier
machinery). **This is engine-MODE-independent, not a construct-gap fix**: re-measured on dev
(pre-fix `944c805`), the sync batched map is identical (logit_lens weight SUPPORTED top1=0.92,
ablation SUPPORTED_DEGRADED, steering replace SUPPORTED, llama naive-plain SILENTLY_WRONG,
idiomatic/in-place ERROR — all "no surprises"). What the *async* engine cannot do is submit a
multi-prompt trace at all (the async submission gate); the sync engine submits every
invoke. Because vLLM runs each invoke as its **own request with no left-padding**, the batched
output carries no absolute-position artifact — so it matches the per-prompt HF reference where HF's
**own** padded batch is SILENTLY_WRONG:

| batched cell | HF (padded batch) | vLLM-sync (per-prompt invoke) |
|---|---|---|
| logit_lens gpt2, weight unembed | **SILENTLY_WRONG** (top1=0.50, position artifact) | **SUPPORTED** (top1=0.92) |
| ablation gpt2, mlp / attn | **SILENTLY_WRONG** (top1=0.25) | **SUPPORTED_DEGRADED** (top1=0.50 / 1.00, bf16 near-tie) |
| steering gpt2, replace | SUPPORTED (steer dominates) | SUPPORTED (top1=1.00 tv=0.000) |
| logit_lens llama, weight-fused / naive-plain | SUPPORTED / SUPPORTED | SUPPORTED (top1=0.98) / **SILENTLY_WRONG** (dual-residual denotation, engine-wide) |
| idiomatic unembed; in-place write | — | ERROR (lm_head guard / inference-tensor in-place) |

On GPT-2 (absolute positions) the sync batched cells match the per-prompt HF reference, while HF's
own padded batch diverges from it — the documented left-pad position artifact; the oracle scores both
against the per-prompt truth (§8.1). The denotation/guard outcomes (idiomatic-unembed ERROR, llama
naive-plain SILENTLY_WRONG) are engine-WIDE, identical to the interactive cells. → `isb/backends/vllm_sync.py` (`run_batched`),
`isb/specs/{logit_lens,ablation,steering}.py` (batched sync `expected`).

## Family tier — Nemotron 30B-A3B MoE under tensor parallelism, vLLM tp=2 vs tp=1 (2026-06-20)

The 30B-A3B MoE (the headline §12.7 target — `n_routed_experts=128`, top-6 + 1 shared) needs ≥2 GPUs,
so it is the first member measured under the **parallel-equivalence axis** (§12.2): the GT2 oracle
scores the **tp=2 vLLM cell against the same cell on single-GPU vLLM** (not vs HF — HF can't shard), so
a verdict is `EQUIVALENT`/`DIVERGENT` with `vs-HF` carried as a second display dimension. Run on two
A100s (`CUDA_VISIBLE_DEVICES=2,7`), `bench.py --spec {logit_lens,steering,ablation}_nemotron --tp 2
--executor mp --max-model-len 4096`, vLLM 0.19.1, benchmark importing nnsight `dev` (has TP). The
residual reads ported unchanged; the manual-unembed write did not:

| cell (tp=2 vs tp=1 vLLM) | nnsight `dev` | metric |
|---|---|---|
| logit_lens, residual=fused | **EQUIVALENT** | top1≥0.94, tv≤0.035 |
| ablation mixer (L16/L32) | **EQUIVALENT** | top1=1.00, tv=0.031 |
| steering replace (`head.weight[token_id]`) | **DIVERGENT** ⚠ | top1=0.50, tv=0.355, maxabs=7.50 |

### The steering DIVERGENT was a tensor-parallel parameter-gather bug in nnsight, not a model limit
`bench.py --spec steering_nemotron --tp 2` scored the steering-replace cell DIVERGENT (top1=0.50,
tv=0.355) where tp=1 was EQUIVALENT. The cell reads `head.weight[token_id]` to build the steering
vector — correct single-GPU code. Under TP, vLLM **vocab-shards** `lm_head` (`weight.shape[0]` 151936 →
75968 at tp=2), so on the rank that does not own `token_id` the same index returns a **shard-local
row** — a different token's embedding. At tp=2 the cell steered toward `97686 = 75968 + 21718` (the
owning-rank offset of the intended id). The save still ships from TP-rank-0, so it ran with no error:
SILENTLY_WRONG — exactly the state the benchmark exists to catch, surfaced only because the
parallel-equivalence oracle compared it against tp=1. (`model.logits` is unaffected: vLLM's
LogitsProcessor gathers it; only a *manual* weight read like this one is shard-local.)

Per the design rule (§12.2): a TP divergence of correct single-GPU code is **nnsight's to fix
transparently**, not a cell rewrite — an interp user must not have to know vLLM shards the vocab. Fixed
in nnsight (`fix/vllm-tp-param-gather`, PR #677): a parameter gather (`tensor_model_parallel_all_gather`
on read, shard dim keyed off the module class — RowParallelLinear→1, Column/Vocab→0) so a sharded
weight read inside a trace returns the full logical tensor on every rank. Re-running the same spec with
that nnsight: **tv 0.355 → 0.040 (≈9×), top1 0.50 → 0.88**.

### The residual tv=0.040 flip is within-noise (MoE router reduction order) → EQUIVALENT_DEGRADED
After the gather fix the steering cell still flagged DIVERGENT — but on a single near-tie argmax, not a
systematic shift (top1=0.88, tv=0.040, far under the SILENTLY_WRONG band). TP changes the reduction
order of the MoE router / all-reduce, so a few near-degenerate top-1 tokens flip non-deterministically.
The within-noise band `EQUIVALENT_DEGRADED` (distributions match, tv ≤ tol, a few argmax ties flip)
classifies this — the same role bf16 precision plays vs HF. An alpha sweep confirmed it is a fragile
tie, not a trend: α=2 EQUIVALENT (tv=0.021), α=12 EQUIVALENT (tv=0.011), only α=6 flips.

**PP=2 not validly testable here.** The benchmark imports nnsight `dev`, which implements TP but **not
pipeline parallelism** (PP lives on the `pp-on-dev` branch); `--pp 2` on every spec died with
`EngineDeadError`. That is an artifact of exercising an unimplemented path, not a frontier marker —
retracted, to be measured against a PP-capable nnsight. → nnsight PR #677; `isb/states.py`,
`isb/runner/run.py`, `isb/sweep/driver.py`, `isb/report/applicability.py`.

## Client tier: the batched-HF verdict depends on the nnsight commit (2026-07-24)

The GPT-2 batched-HF cells are `expected: SILENTLY_WRONG` on the left-pad absolute-position
artifact: the tokenizer left-pads a multi-row batch, a bare `forward` defaults `position_ids` to
`0..seq_len-1`, so every padded row's learned position embeddings shift by its pad count. That
verdict is a property of the **client** (which nnsight the interpreter imports), not of GPT-2:
nnsight `pp-on-dev` (5166eb12) added `_supply_left_pad_position_ids`
(`src/nnsight/modeling/language.py`), which derives `position_ids` from the attention mask on the
bare-forward trace path, while `dev` (944c8056) passes the padded batch through unchanged.

Measured (2026-07-24, GPT-2 fp32 on one GPU, 4 prompts of 1–18 words left-padded to one batch,
final-position logits vs each prompt's own single-prompt forward;
`scripts/repro_padded_batch.py`):

| client | padded rows (3 of 4) | unpadded longest row |
|---|---|---|
| raw transformers 5.12.1, and 4.57.6 | max-abs 59.3–99.9, TV 0.88–0.99, top-1 flips | max-abs 6e-5 |
| nnsight `dev` (944c8056), tf 5.12.1 | identical to raw (76.4 / 59.3 / 99.9) | max-abs 6e-5 |
| nnsight `pp-on-dev` (5166eb12), tf 4.57.6 | max-abs ≤ 3e-4, TV ≤ 3.2e-5, top-1 all match | same |

Raw transformers shows the identical artifact on both 4.57.6 and 5.12.1, so the healing is the
nnsight fix, not the transformers version. Consequence for the map: the same cell, model, and
data score `SILENTLY_WRONG` at nnsight 944c8056 and `SUPPORTED` at 5166eb12, so a batched-HF
verdict means nothing without the resolved nnsight commit next to it. This is the motivating case
for run provenance (§12.10): a 07-24 batched-HF run scored an "impossible" tv=0.000 against the
per-prompt reference because the run inherited an interpreter whose editable nnsight was the
fixed branch while the intended client was the unfixed one: a real measurement of the other
branch, invisible until the run record carried the resolved commit. It is also why verdict
baselines are stored runs rather than spec fields (§12.11): a hardcoded expectation would pin
this verdict to whatever a branch name pointed at on measurement day. Change detection is
`score` over (new run, stored baseline run), commits named in the header.
→ `isb/runs.py` (provenance), `scripts/repro_padded_batch.py` (repro).

## Client tier: GPT-2 block outputs lost their tuple wrapper on nnsight main + transformers 5 (2026-07-30)

Measured with `scripts/repro_output_wrapper.py` (GPT-2 on CPU, env nnsight-tf: nnsight main,
transformers 5.12.1): inside a trace, `model.transformer.h[5].output` is a bare tensor of shape
(1, 7, 768). On the 2026-06 stack the same read returned a tuple with the hidden states at [0].
Consequence: code written for the tuple wrapper misreads silently, because `output[0]` on a bare
tensor selects the batch row (7, 768) instead of the hidden states, and a whole-tuple replacement
write `(hs, *out[1:])` hands the next module a tuple
(`TypeError: layer_norm(): argument 'input' must be Tensor, not tuple`).

Two micro probes carried the tuple assumption and mis-scored this client (scan compared against a
hardcoded batched shape; barrier indexed and wrote through [0]): fixed by normalizing through
`_hidden`/`_with_hidden` in `isb/constructs/probes.py`, after which all 13 hf probes pass (scan
matches the traced shape; barrier patch equals the two-trace patch, top1=1.00 tv=0.000). The
method cells were unaffected: their reads already normalize the wrapper.
→ `scripts/repro_output_wrapper.py` (repro), `isb/constructs/probes.py` (probe fix).

## Method tier — the gradient class: DAS training and jacobian collection, GPT-2, HF vs vLLM-async (2026-08-20)

The `grad` frontier had one measured realization (attribution patching's single backward). This
adds the other two shapes gradient-based interpretability takes, so the frontier is now a measured
class, and it closes the loop on the train-on-HF / apply-on-serving split.

| workload | hf | vllm_async | note |
|---|---|---|---|
| attribution patching, 20 labeled MIB pairs | SUPPORTED ([20, 12] stack, 63 ms) | **ERROR** | per-item answers from `mib/ioi_labeled` feed the logit-diff metric; `requires_grad_` raises on the inference-tensor residuals |
| DAS apply (seeded orthogonal rotation, k=64, layer 6) | BASELINE | **SUPPORTED_DEGRADED** (top1=1.00, tv=0.056; fp32 control matches) | rotated interchange = COMPUTE + replacement WRITE: the DAS program shape ports wherever activation patching does |
| DAS train (24 AdamW steps on the rotation) | SUPPORTED (5.2 s median) | **ERROR** | held-out interchange accuracy 0.0 (seeded) -> 1.0 (trained), loss 5.16 -> 0.006; vLLM raises "Inference tensors cannot be saved for backward" at the first grad-tracking op (the rotation matmul), before any backward |
| jacobian collection (4 wikitext prompts x 8 batched VJPs) | SUPPORTED ([11, 768, 768], 26.6 s median; forward-only baseline 63 ms) | **ERROR** | the upstream fitting estimator (jlens/fitting.py): one-hot cotangents at all valid target positions, grads at all 11 source layers per backward |

### The gradient loop reaches the trainable through the frozen model
The DAS step's loss is measured at the model output, so its backward crosses the frozen downstream
layers to reach the external rotation parameter. On HF that works inside a trace: the parameter is
closed over by the trace body, `loss.backward()` runs in the trace frame, and the gradient lands on
the parameter outside (`be.train_patch`; the optimizer stays with the caller). This is the whole
mechanism DAS/DBM-class methods need, and it is exactly the part vLLM's inference mode removes:
every realization dies at the first op that would record a graph on an inference tensor, not at
`backward()` itself.

### Collected maps apply cleanly across engines
`scripts/export_jacobian.py` turns the collection run's [11, 768, 768] stack into the fitted-lens
.pt layout, consumed by the jacobian_lens `transport="file:..."` scheme. Applying the collected J
on both engines over 10 multihop prompts (per-prompt traces, the driver's regime): top1=1.00
tv=0.001 at fp32; top1=0.95 tv=0.044 at the bf16 default (near-tie flips, the usual precision
class). So the full pipeline — collect on HF, export, apply on vLLM — holds, which is the
practical recipe for every gradient-trained artifact on a serving backend.

## Client tier — the nnsight 0.8 line vs the dev line, 12 specs x 3 backends (2026-08-26)

The same sweep (all 12 specs; hf, vllm_async, vllm_sync; fp32 controls) on both client lines:
runs/status = dev (pp-on-dev, 5166eb12/944c8056 era), runs/status08 = origin/0.8 (b8e00166).
Setup note: a PYTHONPATH source checkout of 0.8 must build its C extension per python version
(`setup.py build_ext --inplace`), or the `.save()` method form is missing and every cell dies
with `'Tensor' object has no attribute 'save'`; with the extension built, the harness runs 0.8
unmodified. 54 of 62 scored cells have the same state on both lines. The differences:

| cell | dev line | 0.8 line |
|---|---|---|
| steering, in-place write (async interactive; sync both regimes) | ERROR (in-place write raises on inference tensors) | **SUPPORTED** (top1=1.00) — the in-place-write restriction is gone |
| generation steering, unbounded `iter[:]` (both engines) | ERROR (all per-step saves dropped) | **SUPPORTED** (top1=1.00) |
| generation patching, unbounded `iter[:]` (async) | ERROR (saves dropped) | **SUPPORTED_DEGRADED** (the same bf16 decode fork as the bounded form) |
| async batched multi-prompt (logit lens, steering, ablation) | ERROR: finished output carried no saves (silent submission gap) | ERROR: explicit `NotImplementedError("Async tracing takes a single prompt...")` — same state, honest surface |
| the gradient class (attribution, DAS train, jacobian collection) | ERROR at `requires_grad_` on the inference tensor | ERROR at the backward session: "This tensor does not require grad ... forward runs under torch.inference_mode" — same frontier, moved refusal |

The unbounded-iteration flip is the flip-detector working as designed: the gen_steering spec's
unbounded task was documented as "the flip-detector for the upstream saves fix", and on 0.8 it
flipped to SUPPORTED.

### The moved gradient refusal exposed a probe assumption (harness fix)
The vLLM gradient backends were forward-only fail-fast probes that relied on `requires_grad_`
raising. On 0.8 it is tolerated, so the probes fell through and returned raw activations: the
first 0.8 sweep scored attribution patching SILENTLY_WRONG (top1=0.00, output [317, 768]
activations instead of the [20, 12] attribution stack), and DAS train died in its own accuracy
guard instead of at the engine. The backends (`attribute`, `train_patch`, `vjp_batch`, async and
sync) now attempt the REAL gradient computation, so the recorded error is each engine's own
first refusal on every client line, and a line that supports gradients would simply produce the
result. Two portable-layout cell bugs fixed en route, both previously masked because dev raised
before reaching them: the attribution metric sliced logits as `[:, -1, :]` (breaks on vLLM's
flattened [tokens, vocab] layout), and the jacobian-collection cotangent hard-coded the
replicated batch count (vLLM traces carry one prompt, so the probe-row count now comes from the
traced tensor's shape).

## Cross-system comparison — Qwen2.5-1.5B-Instruct, five backends (2026-09-29)

Specs `cmp_*` (design §12.14), GPU 2 (A100 80GB), bf16, scored against `nnsight-hf/default`. Run
`runs/comparison-v1/20260929T165939Z-a319d0e8`; fp32 ablation `20260929T173459Z-bfd1ca65`.
Systems: nnsight 260c555 on HF (transformers 5.12.1) and on vLLM 0.19.1; vLLM-Lens 1.2.1 on vLLM
0.19.1; interp-engine 1.12.0 on vLLM 0.28.0; TransformerLens 4.0.0 `RemoteBridge.boot_vllm` on vLLM
0.20.2 (torch.compile and CUDA graphs; the others run eager). Latency is the median single-prompt call.

| workload | nnsight-vllm | vllm-lens | interp-engine | transformer-lens |
|---|---|---|---|---|
| logit lens, every layer | top1 0.82, TV 0.136; 73 ms | same; 585 ms | top1 0.82, TV 0.136; 55 ms | top1 0.82, TV 0.136; 148 ms |
| steering, layer 7 and 14 | SUPPORTED, TV 0.000; 42 ms | SUPPORTED; 29 ms | SUPPORTED; 64–77 ms | SUPPORTED; 65 ms |
| steering at every decode step | SUPPORTED, TV 0.000; 344 ms | SUPPORTED; 342 ms | UNSUPPORTED | UNSUPPORTED |
| patching, layer 7 and 21 | top1 1.00, TV 0.09; 82 ms | top1 1.00, TV 0.09; 49 ms | UNSUPPORTED | UNSUPPORTED |
| ablation, MLP / attention at layer 1 | TV 0.19 / 0.43 | UNSUPPORTED | UNSUPPORTED | TV 0.20 / 0.43 |
| ablation at fp32 (vs `nnsight-hf/fp32`) | SUPPORTED, TV 0.004 / 0.016 | — | — | SUPPORTED, TV 0.004 / 0.016 |

### The gap to HF belongs to the engine
nnsight-vllm and vLLM-Lens logit-lens outputs are bitwise identical (same vLLM 0.19.1).
interp-engine and TransformerLens differ from them by TV 0.016, against TV 0.136 from HF. The
bf16 ablation gap closes at fp32 on both systems that express ablation, so it is precision.

### Unsupported cells, checked against each system's source (corrected 2026-09-29)
- vLLM-Lens 1.2.1: hooks are registered only on decoder layers (`_worker_ext.py`,
  `install_hooks`), and a post-hook sees the summed stream, so attention and MLP outputs inside a
  layer are not addressable through its API. A `Hook` function does receive the whole model
  (`HookContext.model`), so user code could install raw PyTorch hooks on submodules; that is
  outside the documented API and was not tested.
- interp-engine 1.12.0, patching: each write op carries one `d_model` vector and a request has one
  position mask (`steer.py`, `_merge_steering`), so a different value at every position is not
  expressible. A single-position patch is expressible as a masked `AddSpec` of clean minus corrupt.
- interp-engine, ablation: `mlp_out` and `attn_out` are writable per request
  (`vllm_capture/requests.py`, `_write_site`), but every op acts along one direction; zeroing a whole
  output would take `d_model` single-direction removals. Not attempted.
- interp-engine, generation steering: the per-request lens `steer` op computes its strength live,
  `(strength * ||h||) * d`, at every decode step with `steer_generated`
  (`vllm_capture/lens/intervene.py`). It scales by each token's own norm, capped at
  `max_fraction` (default 1.0); this spec scales by the mean norm over the forward's tokens, which
  is the same at decode steps and differs at the prefill step. The run recorded an earlier, wrong
  reason ("a strength relative to the live residual norm is not expressible").
- TransformerLens 4.0.0, generation: `VLLMDriver.forward` raises unless `max_new_tokens == 1`
  (`sources/vllm/driver.py`), and `RemoteBridge` has no `generate()`.
- TransformerLens, patching: an intervention carries one width-shaped value per hook
  (`intervention_specs.validate_spec`, `worker_extension._write_rows`), so a different value at
  every position in one forward is not expressible. `set` with `pos` patches a single position when
  booted with `enable_position_interventions=True`.

### Norm-relative steering costs a second request on fixed-vector systems
interp-engine's `AddSpec` and TransformerLens's `add` take a fixed vector, so steering by a
multiple of the stream's own norm captures the stream first, then steers: two requests per call.

### In-place writes on vLLM now work
On nnsight 260c555 (0.8.0rc1), GPT-2 steering with `mode=inplace` scores SUPPORTED against HF
(run `runs/comparison-v0/20260929T033215Z-d98b90af`), superseding the June result above.

### Fused-residual cells fixed (2026-09-28)
The vLLM ablation and patching cells read only the first element of the layer output, and steering
scaled by its norm; on Llama-family vLLM that element is the layer's sub-block output. Before the
fix, nnsight-vllm patching and ablation matched no top-1 token (TV 0.92–0.98) and steering showed
TV 0.08–0.10. See `docs/writing-workloads.md`.

### Native-form rows: token-norm steering and last-token patching (2026-09-29)
Run `runs/comparison-v2/20260929T182300Z-f0beafb6`, same setup; supersedes the table above for
every row it repeats. Top-1 agreement / TV against `nnsight-hf/default`; median single-prompt latency.

| workload | nnsight-vllm | vllm-lens | interp-engine | transformer-lens |
|---|---|---|---|---|
| steering, mean norm | 1.00 / 0.000; 40 ms | 1.00 / 0.000; 29 ms | 1.00 / 0.000; 77 ms (two requests) | 1.00 / 0.000; 76 ms (two forwards) |
| steering, each token's norm | 1.00 / 0.000; 40 ms | 1.00 / 0.000; 31 ms (`norm_match`) | 1.00 / 0.000; 53 ms (lens `steer`) | UNSUPPORTED |
| every-step steering, mean norm | 1.00 / 0.000; 357 ms | 1.00 / 0.000; 352 ms | UNSUPPORTED | UNSUPPORTED |
| every-step steering, each token's norm | 1.00 / 0.000; 434 ms | 1.00 / 0.000; 398 ms | 1.00 / 0.000; 222 ms | UNSUPPORTED |
| patching, every position | 1.00 / 0.09; 84 ms | 1.00 / 0.09; 54 ms | UNSUPPORTED | UNSUPPORTED |
| patching, last token | 0.88 / 0.07–0.10; 85 ms | 0.88–0.94 / 0.07–0.09; 52 ms | 0.88 / 0.07–0.10; 112 ms | 0.88 / 0.07–0.10; 80 ms |

The last-token patch lands at the same distance from HF on all four vLLM systems, so that gap is
the engine's as well. The TransformerLens ablation latencies in this run overlap another
benchmark container on GPU 2 (`isb-nnsight-vllm-inband`), recorded in each job's `gpu_release`.

## Client tier — nnsight 0.7.0 vs 0.8.0rc1, HF and vLLM, Qwen2.5-7B-Instruct on Delta (2026-10-01)

Specs `cmp_*`, one A100-SXM4-40GB per job (NCSA Delta, Apptainer launcher), bf16. nnsight 0.7.0 (tag
`v0.7.0`) on HF with the same torch 2.11 / transformers 5.12.1 as 0.8.0rc1 (`v0.8.0.rc1`, 260c555);
on vLLM 0.7 runs on 0.15.1 (its validated pin) and 0.8 on 0.19.1, both eager. Runs
`runs/nnsight-versions-delta/20261001T164003Z-27269935` (all five specs) and
`runs/nnsight-versions-diag/20261001T174400Z-01ef8e5b` (logit lens and patching with prefix caching
off, plus `nnsight-hf/fp32` as reference). Model is 7B, not the 1.5B of the cross-system section.

| workload (median ms) | HF 0.8 | HF 0.7 | vLLM 0.8 | vLLM 0.7 |
|---|---|---|---|---|
| no intervention | 31.6 | 33.7 | 16.1 | 17.0 |
| steering | 33.7 | 41.7 | 29.8 | 38.0 |
| logit lens, every layer | 46.7 | 50.4 | 59.3 | 79.8 |
| ablation | 33.7 | 40.3 | 31.3 | 36.8 |
| steering at every decode step (8 tokens) | 243–260 | 269–272 | 150 | 173 |
| patching, prefix caching off | 65–74 | ~81 | 61–62 | 73–75 |

### Correctness: identical once 0.7 runs as documented
HF 0.7 and 0.8 outputs are bitwise identical on all 13 rows. On vLLM, logit lens, steering and
ablation are bitwise identical across the two versions despite the different vLLM releases;
every-step steering is bitwise identical at the prefill step for all 16 prompts and drifts over the
decode steps (16 → 3 prompts still identical by step 8; up to 2.1 logits with no token change on
these saturated alpha-6 rows; the graded alpha-0.5 rows added on 2026-10-02 fork at a near-tie,
top-1 0.89). Both versions select `FLASH_ATTN` with CUDA graphs off, so the decode drift sits in the
attention kernels each vLLM release bundles (not isolated further).

### nnsight 0.7 on vLLM reads the prefix cache, contrary to its own guide
nnsight 0.7's `intervention-gaps/VLLM_GUIDE.md` says nnsight disables prefix caching by default.
0.7.0 leaves vLLM's default (`enable_prefix_caching=True` in the engine log) and its trace requests
do not opt out, so a prompt whose first 16-token block was seen before skips the forward on that
block: the hooks never see those positions, and the reused KV can come from an earlier intervened
run of the same prompt. The patching cell's shape check does not catch it, because clean and
corrupt prompts lose the same cached block. Measured on the 16 IOI pairs: exactly the six pairs of
17+ tokens (0, 3, 9, 10, 12, 15) differ from 0.8 (TV up to 0.99, max |Δlogit| 19); the ten pairs of
16 tokens or fewer are bitwise identical. With `enable_prefix_caching=false`, 0.7 matches 0.8
bitwise on every patching row. CounterFact prompts are 4–13 tokens, below one block, so the other
specs never hit the cache. nnsight 0.8 sets `skip_reading_prefix_cache=True` on every trace request
(`modeling/vllm/vllm.py`), so its output with the engine cache on equals its output with it off,
bitwise. The cache hit also made 0.7 patching look faster (58–60 ms against 73–75 ms with the cache
off). `backends/nnsight-vllm/0-7` now runs with the cache off, the documented form.

### Against fp32, HF bf16 is the outlier on this model
Scored against `nnsight-hf/fp32`: vLLM bf16 is SUPPORTED on logit lens (top-1 0.97, TV 0.020;
final layer 0.015) and patching (TV 0.025–0.028); HF bf16 (eager attention) is NUMERICAL_MISMATCH
(logit lens TV 0.18, final layer 0.16, top-1 0.69; patching TV 0.28–0.33). So the large
vLLM-vs-`nnsight-hf/default` gaps on these rows, in this run and in the Delta cross-system run, measure HF
bf16's own distance from fp32. On 1.5B (section above) the vLLM systems agreed with each other at
TV 0.136 from HF bf16; no fp32 logit-lens anchor was taken there. The cause on the HF side is not
isolated.

### Where 0.8's speed comes from
0.7 wraps every module at load (a forward wrapper plus a sentinel `register_forward_hook`, 373 on
this model) so PyTorch takes the hook-dispatch path even outside a trace, and runs each mediator on
an OS thread with queue hand-offs (`intervention/interleaver.py`). 0.8 installs no forward hooks
(0 counted) and switches greenlets on one thread. Measured on HF in each image
(`slurm/diag_overhead.py`; raw transformers 28.6 ms): the wrapped model called directly costs 31.7 ms
on 0.7 against 29.4 ms on 0.8; a one-read trace adds about 6 ms on both; 27 further reads add 3.7 ms
on 0.7 and 1.9 ms on 0.8 (about 0.14 against 0.07 ms per event). On vLLM (prefix caching off,
vLLM 0.15.1 against 0.19.1): no-intervention request 16.1 against 15.1 ms; a one-read trace adds
9.5 ms on both; 27 further reads add 4.2 ms on 0.7 and 2.3 ms on 0.8 (0.16 against 0.08 ms per
event); a read plus a whole-output write costs the same as one read. These fixed and per-event
costs account for 1–4 ms of the gaps in the table; the rest of the 0.7 cost on the heavier cells
(8 ms on steering, 20 ms on logit lens, which do vocab-width tensor work in the trace) is not
isolated.

## Cross-system comparison on Delta, with fairness controls (2026-10-02)

Specs `cmp_*` on Qwen2.5-7B-Instruct, one A100-SXM4-40GB per job (NCSA Delta, Apptainer launcher).
Runs `runs/fair-delta/20261002T043817Z-ef7473cf` (logit lens, steering, ablation) and
`runs/fair-delta/20261002T043817Z-1e4cb4fb` (every-step steering, patching): 17 backends, 85 jobs,
all completed, each starting on an idle GPU. Reference `nnsight-hf/fp32`. Changes from the first
Delta pass, each because it skewed the comparison: an eager and a compiled plain vLLM for every
release, with each system divided by plain vLLM in its own execution mode
(`overhead_vs_plain_vllm`) and eager systems also by the compiled default
(`overhead_vs_plain_vllm_default`); engine-wide prefix caching off everywhere (every system already
kept its intervened requests off the cache; the plain and no-intervention requests did not);
HF fp32 as the reference; graded steering rows (alpha 0.1 and 0.5); nnsight also through its sync
engine (`nnsight-vllm/sync`); TransformerLens's transformers pinned.

### Against fp32, every vLLM system is supported; HF bf16 is the outlier

TV against HF fp32 (mean over the workload's prompts):

| workload | HF bf16 | nnsight 0.8 | vLLM-Lens | interp-engine | TransformerLens |
|---|---|---|---|---|---|
| logit lens, every layer | 0.181 | 0.019 | 0.019 | 0.018 | 0.016 |
| patching, last token, layer 21 | 0.327 | 0.025 | 0.026 | 0.027 | 0.024 |
| patching, all positions, layer 7 | 0.280 | 0.028 | 0.026 | – | – |
| ablation, MLP at layer 1 | 0.228 | 0.026 | – | – | 0.023 |
| ablation, attention at layer 1 | 0.240 | 0.028 | – | – | 0.022 |
| steering, layer 14, alpha 0.1 | 0.117 | 0.002 | 0.001 | 0.001 | 0.001 |
| steering, token norm, alpha 0.5 | 0.144 | 0.014 | 0.015 | 0.014 | – |

Every vLLM cell above is SUPPORTED; HF bf16 (eager attention, both nnsight releases identically) is
NUMERICAL_MISMATCH. The NUMERICAL_MISMATCH verdicts of the vLLM systems in the first Delta pass and in
the 1.5B section above measured HF bf16's distance from fp32. The HF-side cause is not isolated.

### Graded steering rows discriminate, and the systems agree
At alpha 6 the reference puts probability 1.0000 on ' Rome' for every prompt, so those rows cannot
tell strengths apart. At alpha 0.1, and at alpha 0.5 with token-norm scaling, every system that
expresses the operation is within TV 0.015 of fp32 (top-1 0.94 or better). Mean-norm scaling at
alpha 0.5 still saturates: the mean over the forward's tokens includes the first token's outsized
norm. On every-step steering at alpha 0.5 every engine drifts from fp32 over the decode steps
(nnsight on vLLM: TV 0.015 at the prefill, 0.43 by step 8), while vLLM-Lens and interp-engine match
nnsight on vLLM to TV 0.012–0.015 at every step (token norm). On the mean-norm row vLLM-Lens and
nnsight agree exactly at the prefill and fork after a near-tie flips (top-1 0.92).

### Running eager costs more on generation, and more on newer vLLM
Plain vLLM, eager over compiled: one 9-token forward +0.5 ms (0.15.1), +1.4 (0.19.1), +2.6 (0.20.2),
+1.8 (0.28.0); an 8-token generation +7%, +15%, +25%, +33% (compiled stays near 101 ms on every
release). Against the eager baseline, the eager-only systems' ratios come out 2–19% lower on single
forwards and 13–25% lower on generation than against the compiled default.

### nnsight's sync and async engines
Bitwise-identical outputs on all 19 rows. Steering at layer 14: 31.5 ms async, 31.2 ms sync; logit
lens 68.5 and 63.4 ms; patching 60.5 and 61.1 ms.

### TransformerLens's latency is its readout
A steering call takes 313.6 ms, 1.04× the same call with no intervention that still returns logits
(301.9 ms), against 17.9 ms for a request that returns none. The driver rebuilds logits for every
position on the CPU in fp32 for every call that returns them.

### Construct probes, nnsight 0.7.0 vs 0.8.0rc1 (GPT-2)
Run with each release's documented form (0.8's `edit` binds `(tracer, edited)`; on vLLM it is an
engine-wide registration, `async with` on the async engine). Supported of 13: HF 13 / 13 on both;
vLLM async 7 (0.7) / 8 (0.8); vLLM sync 8 plus one SILENTLY_WRONG `barrier` (0.7) / 9 (0.8).
0.8 newly passes `edit` and unbounded `tracer.iter[:]` on vLLM (0.7 drops every per-step save under
its own documented idiom) and raises with a reason for `scan` and `barrier`. Neither release
bridges sessions across traces on vLLM.

vLLM builds activation modules through a cached registry (`get_act_fn`, a `LazyDict`), so every
GPT-2 MLP holds the same `act` module; Llama/Qwen's `SiluAndMul` comes from the same kind of cache.
0.8 gives a shared module one location (`docs/concepts/envoy.md`, "Shared modules"), so
`h[6].mlp.act.output` after reading layer 6's `c_fc` raises `OutOfOrderError` naming
`h.0.mlp.act`. 0.7 passed the same probe because its one-shot hook caught the shared module's next
call, which followed layer 6's `c_fc`; whether 0.7 returns layer 0's value when `act` is read alone
was not tested. Reading each layer's activation through the MLP's `.source` call site was not
probed either (the `source_mlp` probe reads `c_fc` that way, supported on both releases).

### Perf microbenchmark on Delta: nnsight 0.8, vLLM-Lens, nnsight 0.7 (2026-10-02)
`plans/delta_perf_vllm0191.json` (plain vLLM, nnsight 0.8, vLLM-Lens on vLLM 0.19.1) and
`plans/delta_perf_vllm0151.json` (plain vLLM, nnsight 0.7 on 0.15.1): Qwen2.5-7B-Instruct, 128
synthetic tokens, batch 1 and 4, prefill and a 64-token decode, eager, prefix caching off, 5
warm-ups and 10 reps. The read cells were rerun (`plans/delta_perf_read_*.json`) after the nnsight
cell was found returning nothing: its reads were saved inside a helper, and the worker returns only
the trace scope's saved names, so they never left the engine (a 28-layer read cost it about what a
1-layer read did). In the rerun every read cell records the bytes it returned; nnsight and vLLM-Lens
return identical volumes on every cell (0.9 MB to 153 MB per call). Overhead is latency over plain
vLLM at the same release, from the same sweep. Runs under `runs/micro-delta/perf/`.

| cell | nnsight 0.8 | vLLM-Lens | nnsight 0.7 |
|---|---|---|---|
| steer 1 layer, prefill, batch 1 | +56% | +0% | +75% |
| steer 28 layers, decode, batch 4 | +86% | +9% | +199% |
| read 1 layer, prefill, batch 1 (0.9 MB) | +66% | +20% | +82% |
| read 28 layers, prefill, batch 1 (25.7 MB) | +242% | +293% | +597% |
| read 28 layers, prefill, batch 4 (103 MB) | +878% | +326% | +2175% |
| read 28 layers, decode, batch 1 (38 MB) | +75% | +76% | +121% |
| read 28 layers, decode, batch 4 (153 MB) | +309% | +122% | +546% |

vLLM-Lens adds a fixed steering vector inside the engine's forward and steers for close to nothing;
nnsight pays a fixed cost per trace plus a cost per layer and decode step for running an intervention
block. Reads at batch 1 cost the two about the same; at batch 4 nnsight's per-invoke save
collection costs about twice vLLM-Lens's at large volumes. nnsight 0.8 is cheaper than 0.7 in every
cell.

## Each system's fastest public realization, and headroom beyond it, Delta (2026-10-02)

Each system's general cells beside its fastest realization inside its public interface
(`docs/writing-workloads.md` §4a): nnsight installed edits (`nnsight-vllm/opt`) and `taps`
(`nnsight-vllm/opt/taps`, vLLM 0.28.0), interp-engine `vllm-static`, vLLM-Lens's `Hook` API composed for
a batched readout and hook-built ablation (`vllm-lens/opt`). TransformerLens has no documented
faster mode at batch 1; its GPU readout (`transformer-lens-vllm/opt`) steps outside the public interface
and is reported as headroom, not as its score. All timed in the same job on one node (gpua017,
A100-40GB), Qwen2.5-7B-Instruct bf16, prefix caching off, scored vs `nnsight-hf/fp32`. Runs:
`runs/optimal-delta/20261003T000226Z-612bf792` (logit lens, steering, ablation) and `-7905a82b`
(generation steering, patching); `slurm/delta-compare.slurm optimal`.

| Workload (median ms) | nnsight general → edits / taps | vLLM-Lens general → composed | interp-engine hooked → static | TransformerLens general (headroom: GPU readout) | plain vLLM compiled |
|---|---|---|---|---|---|
| Logit lens, all layers | 69.7 → 39.0 / 34.5 | 74.1 → 52.3 | 39.6 → 29.7 | 411.8 (25.6) | 15.0–16.3 |
| Steering L14 (mean norm) | 29.6 → 20.7 / 19.1 | 30.6 → 30.4 | 43.6 → 40.5 | 317.7 (38.4) | 15.1–16.3 |
| Steering L14 (token norm) | 30.1 → 20.5 / 19.1 | 32.8 → 32.6 | 25.1 → 22.9 | unsupported | |
| Zero MLP, layer 1 | 29.4 → 19.2 / 19.1 | unsupported → 31.2 | unsupported | 302.0 (19.9) | 15.3–16.1 |
| Gen steering, 8 tokens | 145.4 → 141.4 / 112.6 | 206.7 → 210.2 | 144.4 → *wrong* | unsupported | 100.9–101.5 |
| Last-token patching L7 | 60.6 → 42.2 / 42.1 | 50.2 → 49.6 | 64.1 → 55.9 | 490.9 (39.7) | 2 × ~16 |

- **TransformerLens (headroom, not its score)**: its general cost is its logit rebuild, which runs on the CPU. Whenever a call returns
  logits, the driver ships the post-norm stream for every prompt position to its own process and
  multiplies it there by an fp32 copy of the unembedding fetched over RPC (`driver.py`
  `probe_logit_reconstruction` / `_reconstruct_logits`; `worker_extension.encode_tensor` moves
  everything through CPU bytes). The same steering call costs 302.0 ms with logits and 18.1 ms
  without (plain vLLM 15.6 ms). On the A100 nodes' CPU (EPYC 7763, 16 threads) that matmul alone
  measures 208 ms for 9 rows and still 108 ms for 1 row: a matrix-vector product against a
  2.2 GB fp32 matrix is memory-bandwidth bound. Placing the matmul on the GPU is what removes the
  cost; taking the last row only roughly halves it. The optimal cells call with
  `return_logits=False`, capture the final block, and apply norm + unembedding to the last row on
  the GPU (fp32 weights fetched once with `get_param`). Result: 19–32× plain vLLM → 1.3–2.6×,
  outputs unchanged (TV vs HF fp32 within 0.001 of the general cells). With that change it would be the fastest on
  the logit lens and last-token patching. Cost: the driver process holds its own CUDA context
  and a 2.2 GB fp32 unembedding outside vLLM's memory budget (peak 38.9 GB vs 36.2–36.8 GB), and the
  projection is our code on top of the bridge, not a TransformerLens option; the other systems
  project inside the engine's worker with the model's own bf16 `lm_head` (nnsight `F.linear` in the
  trace, vLLM-Lens in the readout hook, interp-engine `decode_residuals` via vLLM `compute_logits`).
  TransformerLens rebuilds every position because its bridge promises sequence logits
  (`provides_sequence_logits`, enough to back a loss) and vLLM computes logits only at sampled
  positions. Its interventions already run inside vLLM's compiled graph (affine buffers swapped
  between forwards, `plugin.py`).
- **nnsight**: installed named edits (`model.edit(name=...)`, `edits=[name]` per request) remove
  10–30 ms per single-forward call. Taps (vLLM 0.28.0 breakable CUDA graphs) matter on decode:
  generation 141 → 112 ms, 1.11× compiled plain vLLM.
- **vLLM-Lens** is already at its optimum for steering (native `SteeringVector`); its plugin forces
  eager on every engine, ~2× a compiled forward. Composing its `Hook` API differently gains the
  logit lens (one batched readout, 74 → 52 ms) and coverage: ablation runs through hooks alone
  (pre-hook zero on layer+1 for the MLP; recompute the MLP branch for attention).
- **interp-engine static** is faster on single forwards, but see below.
- Correctness: the faster realizations match their general cells' states except at the tolerance edge (TV
  0.02–0.03) and the interp-engine static generation rows.

### interp-engine `vllm-static` drops decode-step lens writes (SILENTLY_WRONG)

`capture_generation(..., lens_intervention={"specs": [steer], "steer_generated": True})` on
`backend="vllm-static"` applies the write on the prompt forward only. Diagnostic
(`slurm/diag_ie_static.py`, `runs/ie-static-diag/`, 3 prompts, strength 6 at layer 14): with no
steering and with prompt-only steering, static and hooked agree (top-1 1.00); with steering at every
forward, static's output is bitwise equal to its prompt-only output on 3/3 prompts and diverges from
hooked from the first decode step (top-1 agreement 0.12–0.25). No error or warning. The oracle scored the
row NUMERICAL_MISMATCH (TV 0.78); the diagnostic demonstrates a contract violation, so the row is
excluded from performance comparison. `_apply_lens_scope` in `vllm_capture/static.py` honours
`steer_generated`; the drop is on the decode path under graph replay, exact site not isolated.
Single-forward static writes (steering, patching) are correct.

## vLLM-Hook (IBM) in the Delta comparison and perf microbenchmark (2026-10-03)

IBM/vLLM-Hook at 0e34fdd on vLLM 0.19.1, built-in workers only (`backends/vllm-hook/default`, rpc storage,
the `HookLLM` default; `backends/vllm-hook/disk`, `disk-st-async`, the storage `docs/configs.md`
recommends). Run `runs/vllm-hook-delta/20261003T033445Z-b9314734` (gpua008, with nnsight and
vLLM-Lens general cells in the same job) and `runs/micro-delta/perf/delta_perf_vllmhook_0191.json`.

- **Coverage: the logit lens only.** Its plugin forces `enforce_eager` on every engine
  (`_hook_plugin._patched_create_engine_config`). An engine carries one worker extension, so it
  either reads (`probe_hidden_states`) or steers (`steer_hook_act`). The steer worker adds a fixed
  vector at the last row of each forward only (`_apply_steer`, `slice_view[-1:]`; commit afdf36a:
  the last prompt token, then each decoded token). Steering at every prompt position, norm-scaled
  strengths, generation steering, patching (needs a read and a write) and ablation (no zero op) are
  unsupported.
- **Logit lens: 38.0 ms (rpc), 33.8 ms (disk-st-async)**, TV 0.018 vs HF fp32; nnsight 66.8 ms and
  vLLM-Lens 73.3 ms general cells in the same job; plain vLLM 0.19.1 16.1 ms. It captures the last
  token in the worker, the plugin's documented strength. The readout is user code: vLLM-Hook
  returns hidden states without an unembedding, so the cell loads the final norm and `lm_head`
  from the checkpoint and projects on the GPU in fp32 (the other systems project in the engine
  in bf16).
- **Perf microbenchmark, equal bytes (prefill reads, all tokens):** one layer 22–24% over plain
  vLLM (vLLM-Lens 13–16%, nnsight 40–50%); all 28 layers 84–88% (vLLM-Lens 75–77%, nnsight 71–90%).
  `last_token` mode, its documented fast path, moves 1/128 the bytes and costs 6–42%; not an
  equal-work row. Steering at one layer costs 0.7–9.6%, but writes one row per forward where the
  others write every row.
- **Decode reads are not comparable, for two reasons in the plugin.** The rpc path pads every
  decode forward's capture to the prompt length (`get_captured_states`, `pad_sequence`), so a
  one-layer batch-1 decode read returns 58.7 MB where nnsight and vLLM-Lens return 1.37 MB. And for a
  batch, `HookLLM.generate` merges probes onto `outputs[0]` keeping only each request's first
  forward (`p[cache_key][layer][tensor_key][0]`): decode steps are captured on the GPU, then silently
  dropped from what the caller receives (batch-4 decode bytes equal batch-4 prefill bytes). The
  second is a silent data loss in vLLM-Hook's batched rpc path.

## Client tier — nnsight 0.4.6 / 0.7.0 / 0.8.1 on HF and vLLM, and the per-invoke serialization cost (2026-10-20)

> Removal note (2026-11-11): the item "Prototype, envoys by reference" below ran an
> envoy-by-reference prototype that was removed on 2026-10-24. No current config reproduces it;
> `slurm/diag_cost.py`, cited below, still installs the same patch in its `inproc` mode.

Suite `nnsight-versions` (`isb/suites.py`): HF sdpa bf16 and vLLM's sync engine (eager, prefix
caching off) at each release, nnsight 0.4.6 (2025-04-24) on HF on the current stack and on its own
(torch 2.6, transformers 4.51), HF 0.8.1 the reference. Qwen2.5-7B-Instruct on an A100-40GB,
Qwen3-32B on an H200. Runs `runs/nnsight-versions-perf/20261020T195742Z-b61d9448` (7B),
`…195848Z-6eefb2f4` (32B), `…205318Z-4be797a1` / `…205620Z-0dd7f6d9` (0.4.6 beside 0.8.1),
`…212148Z-a142c1a4` / `…212452Z-35654681` (two cases rerun after a source-change guard rejected
them); page `nnsight-versions-perf.html`. Medians of 7 warm calls; engine load excluded.

- **Every cell ran; nothing scored worse than NUMERICAL_MISMATCH.** vLLM drifts on two of four
  steered-generation rows (top-1 0.67–0.96), bf16 decode divergence. Interactive ablation is
  INVALID_REFERENCE on every backend: on the timed prompt the reference's own ablation barely moves
  the output, so the effect guard rejects the reference.
- **One prompt per call: HF ≤ vLLM at each release** (7B steering 28.5 vs 33.4 ms at 0.8.1, 34.9 vs
  38.6 at 0.7). **Generation: vLLM 20–30% faster** (7B, 8 steered tokens: 162 vs 209 ms).
  **Batch of 16: HF 4–8× faster** (7B steering 35–40 vs 191 ms at 0.8.1, 358 ms at 0.7); see below.
- **0.4.6 vs 0.8.1 on HF:** 0.8.1 is 1.3–1.6× faster on single-prompt calls (7B steering 28.5 vs
  46.3 ms) and within 5–30% on batches and generation; 0.4.6's own stack is another 5–10% slower.
  Outputs match 0.8.1 at the reference's precision on the current stack. 0.4.6 opens `nnsight.log`
  in its package directory at import, which fails in a read-only image; `backends/nnsight-hf/Dockerfile`
  points the file at /tmp.
- **The largest cached checkpoint, Qwen2.5-72B-Instruct-AWQ (4-bit), loads on vLLM 0.8.1 only.**
  HF needs `gptqmodel` (transformers 5) or `autoawq` (4.51), absent from the images; vLLM 0.15.1
  (nnsight 0.7) fails in AWQ-Marlin weight setup on a meta-device tensor. The shared cache
  (`/work/nvme/bdnh/shared/hf_cache/hub`) also holds Llama-3.1-405B and Qwen2.5-72B in bf16; neither
  fits one GPU, and the backends take no multi-GPU settings yet.

### vLLM's batch cost is nnsight serializing every invoke with the whole envoy tree

`slurm/diag_batch.py`, `diag_cost.py`, `diag_hf_invokes.py`; `runs/nnsight-versions-diag/{batch,cost,byref}`.
Qwen2.5-7B, A100, nnsight 0.8.1 / vLLM 0.27.1, 16 CounterFact prompts, one invoke each saving
last-token logits; medians of 10, no profiler unless noted.

- **Plain vLLM is not slow:** 16 prompts, one token, 38.9 ms (HF plain 31.9 ms); an empty
  16-invoke trace adds 4 ms. Saving per invoke takes it to 165–170 ms (0.7: 602 ms).
- **Client side, about 90 ms:** `VLLM._attach_mediators` pickles each invoke's mediator into its
  request's `extra_args` (`modeling/vllm/vllm.py:1067`), 45 KB and 5.7 ms each. The body
  references `model`, so the pickle carries all 317 envoys of the tree; torch modules travel as
  persistent ids (`envoy.py:331`) but each envoy's state is serialized.
- **Engine side, about 35 ms over plain** (split with the engine in-process): unpickling 16.4 ms
  (`GPUModelRunner.py:224`, one `loads` per request rebuilding the tree), saves pickled back 5 ms,
  hooks 2.5 ms; the rest is the 730 KB moved to the engine process.
- **HF pays none of it:** 16 invokes cost 39.0 ms against 35.0 ms for one invoke over the 16 prompts.
- **Prototype, envoys by reference** (`backends/nnsight-vllm/envoy_byref`, persistent id `Envoy:<path>`
  resolved to the receiver's envoy at that path): payload 45 KB → 325 B; 16 invokes 165 → 60 ms in
  vLLM's own process layout (4 invokes 68 → 27 ms). In-process A/B logits are bit-identical; across
  two engine launches they agree on top-1 everywhere with TV ≤ 0.028 (bf16 drift; launch-to-launch
  noise not separately measured). Untested where client and engine envoy state can differ
  (`model.edit`, client-side aliases) and on NDIF's remote path.
- **Where it applies:** local vLLM pickles per invoke; nnsight's vLLM server (`serve/server.py:177`)
  rebuilds the tracer once and then calls the same `_attach_mediators`, so a served vLLM model pays
  it per invoke on the server, synchronously before the request's first await, blocking admission of
  other requests meanwhile. The remote request itself (`RequestModel.serialize`) pickles once per
  trace. Whether NDIF's production vLLM path goes through `_attach_mediators` is unchecked.
- **Upstream finding (nnsight), not a cell fix.**

## Load patterns — offline and concurrent, nnsight 0.8.1 HF vs vLLM, Qwen2.5-7B (2026-10-21)

Suites `nnsight-load-offline` / `nnsight-load-concurrent` (design.md §12.17) on an A100-40GB; runs
`runs/nnsight-load/20261021T020325Z-26e2426b`, `…020333Z-d612624c`, and the three cases rerun after
a source-identity rejection, `…025923Z-0f7fdd66`, `…025956Z-68a4af7e`, `…025959Z-cfd76a9a`; page
`nnsight-load.html`. Units/s; request latency p50. Every scored vLLM cell is SUPPORTED
(top-1 0.94–1.00).

| Case | HF | vLLM sync | vLLM async |
|---|---|---|---|
| steering, offline, 1 / 16 / 64 / all 256 per call | 37 / 473 / 768 / 789 | 33 / 83 / 95 / 89 | — |
| ablation, offline, same | 37 / 376 / 514 / 538 | 34 / 83 / 92 / 89 | — |
| logit lens, offline, 1 / 16 / 64 per call | 23 / 155 / 189 | 18 / 21 / 22 | — |
| steering, concurrent, 1 / 4 / 16 / 64 clients | 36 / 35 / 35 / 35 | 33 / 33 / 33 / 33 | 33 / 64 / 97 / 110 |
| activation patching, concurrent, same | 17 / 17 / 17 / 17 | 17 / 17 / 17 / 17 | 17 / 29 / 47 / 57 |
| steered generation (8 tokens), concurrent, same | 5 / 5 / 5 / 5 | 6 / 6 / 6 / 6 | 6 / 17 / 43 / 58 |

- **Offline favours HF.** A chunk is one padded forward on HF; on vLLM each unit is an invoke that
  pays the per-invoke serialization of the section above, so the sync engine levels off near
  90 units/s whatever the chunk size. All 256 at once runs out of GPU memory on both engines for the
  all-layer logit lens.
- **Concurrency favours the async engine.** HF and the sync engine take one request at a time: flat
  throughput, latency growing with the clients (steered generation p50 13.6 s on HF at 64). The
  async engine overlaps them: 110 units/s for steering at 64 clients (p50 491 ms), 10× HF on steered
  generation.

## Envoys by reference through the benchmark — stock vs prototype nnsight 0.8.1 on vLLM, Qwen2.5-7B (2026-10-21)

> Removal note (2026-11-11): the byref side of each comparison ran an envoy-by-reference
> prototype that was removed on 2026-10-24. No current config reproduces it. The stock side is
> upstream 0.8.1.

The prototype of the 2026-10-20 section as backend configs (`nnsight-vllm/sync/0-8-1/byref`,
`nnsight-vllm/0-8-1/byref`: the stock 0.8.1 image with `backends/nnsight-vllm/envoy_byref` on
`PYTHONPATH`), run beside stock 0.8.1 and HF 0.8.1 in the same job, on one A100-SXM4-40GB per job
(gpua079, gpua077, gpua052). Runs: `runs/nnsight-byref/20261021T060429Z-6f6d2531` (fixed shapes),
`…060429Z-c20ebf1a` (offline), `…060746Z-24bd158f` (concurrent), `…090405Z-cb562a0c` (logit-lens
offline without `all`). Stock → byref; HF for scale.

- **Correctness unchanged:** every vLLM cell's top-1/TV against HF is identical stock and byref,
  with the same states (SUPPORTED; ablation interactive INVALID and two generation rows
  NUMERICAL_MISMATCH on both).
- **Fixed shapes (ms):** steering batch of 16 190 → 85 (HF 35); ablation batch 186 → 81 (HF 43);
  logit lens batch 746 → 641 (HF 104). Single prompt: steering 32.7 → 25.6 (HF 29.2), patching
  61 → 48 (HF 58), so one-prompt vLLM now beats HF. Steered generation 168 → 159 (HF 204).
- **Offline, 256 units (units/s at B = 1, 16, 64, all):** steering sync 33, 85, 94, 90 → 43, 193,
  273, 294 (HF 36, 481, 780, 798); ablation 34, 84, 93, 90 → 44, 198, 252, 271 (HF 37, 374, 523,
  551). Logit lens at B = 1, 16, 64: 17, 22, 22 → 19, 24, 26 (HF 23, 155, 185).
- **Concurrent, 128 single-unit requests (units/s at C = 1, 4, 16, 64):** steering async 34, 63,
  100, 109 → 43, 83, 192, 276 (p50 at 64 clients 489 → 215 ms; HF flat 36); patching async 17, 29,
  49, 58 → 22, 43, 95, 142 (HF 17–18); steered generation async 6, 18, 42, 59 → 6, 19, 46, 83 (HF 5).
  The sync engine stays flat under the lock (steering 33 → 43).
- **Reading it:** removing the envoy tree from each invoke's payload roughly triples offline
  throughput and multiplies async throughput at 64 clients by 2.5, but HF's padded batch is still
  2.7× faster offline for steering. What remains per invoke is the mediator itself and the engine's
  per-request work. The logit lens hardly moves: its cost is the `layers × vocab` values saved per
  prompt and returned, not the request payload.
- **Robustness, both engines:** the all-layer lens over 256 prompts in one call runs out of memory
  on HF and stock vLLM (a cell error). With byref the call ran its warm-up and three timed passes,
  then a later call ran out of memory inside EngineCore's forward; the engine shut down and the
  worker never returned, so the job waited out its 7200 s timeout. An engine death that leaves the
  client blocked is a harness/nnsight finding (to classify), not specific to the prototype.

## Cell readouts unembedded every position; saved slices do not ship their storage (2026-10-21)

- **The waste.** The all-layer logit lens (`logit_lens._lens_proxy`, the 0.4.6 `cells.py`) ran the
  final norm and unembedding over every position at every layer and kept the last row; the steering,
  ablation, activation-patching, attribution-patching and DAS readouts (and 0.4.6 `_final_logits`)
  did the same once on the final block. The values were right (both ops act per position) but the
  work was not the workload's: about `seq`× the unembedding needed, and on HF a second full-sequence
  unembedding beside the model's own head. The lens also kept each layer's `[B, seq, vocab]` tensor
  alive behind its last-row view until the stack, about 0.9 GB per layer at 256 prompts on
  Qwen2.5-7B: the out-of-memory at `offline/all` on both engines.
- **Fix:** take the last token's residual first, then norm and unembed (`be.last` before `norm`),
  in every nnsight cell. Timings of these workloads before this change overstate their cost and are
  not comparable with later ones; the logit lens most (one unembedding per layer).
- **Saved views on vLLM** (`slurm/diag_view_save.py`, `runs/nnsight-versions-diag/view-save`,
  stock 0.8.1 sync engine, Qwen2.5-7B, A100): a saved `[1, vocab]` view of `[seq, vocab]` reaches
  the client with a 304 KB storage, the row only, at 9 and 576 tokens; nnsight's return path does
  not ship the whole storage (a CPU `pickle` of the same view would, 3.6 MB at 12 tokens). Readout
  first vs view: 16 invokes of 576 tokens 690 → 654 ms; at 9 tokens no difference.

## Qwen2.5-72B over two GPUs: smoke (2026-10-21)

`runs/nnsight-large/smoke/20261021T181821Z-53fbcf8d` (worktree run), steering on 4 prompts, two
H200s. Every config loads and runs; two failures stopped scoring, both **cell bugs** (the cells were
off nnsight 0.8.1's documented forms), not nnsight findings:

- **HF `device_map="auto"`:** steering at quarter depth raised `Expected all tensors to be on the
  same device ... cuda:0 and cuda:1`: the cell took its direction from `lm_head.weight` (last GPU)
  inside the trace and added it at a layer on the first. Documented: build the vector outside and
  move it onto the stream (`docs/patterns/steering.md`, `docs/models/vllm.md`).
- **vLLM tensor parallel:** every output was `[4, 76032]`, half the vocabulary: the cells unembedded
  with `head.weight`, which nnsight 0.8.1 documents as this rank's slice
  (`docs/models/vllm-parallelism.md`); the steering row was rank-local too (" Rome" is 21718, so the
  second rank would read global row 97750). Documented: read `model.logits`, lens through
  `model.logits_processor`.
- **Fix:** every nnsight cell now reads the model's own next-token logits at the documented site (HF
  `lm_head.output[:, -1]`, vLLM `model.logits`); the lens uses `head(norm(h))` on HF and
  `logits_processor(lm_head, norm(h))` on vLLM; the steering direction is built before the trace
  (HF from the loaded head, vLLM from the checkpoint) and moved onto the stream in the block
  (`isb/methodologies/readout.py`). The weight-matmul unembed remains a declared alternative. These
  reads also drop the second full-sequence unembedding of the section above.

## Where nnsight's vLLM time goes: prompts × sites (2026-10-21)

> Removal note (2026-11-11): the `vLLM byref` rows ran an envoy-by-reference prototype that was
> removed on 2026-10-24. No current config reproduces them. The `vLLM stock` rows are upstream
> 0.8.1.

`slurm/diag_scaling.py`, `runs/nnsight-versions-diag/scaling` (worktree), Qwen2.5-7B bf16, one A100,
nnsight 0.8.1, short CounterFact prompts, one token; median ms. Per prompt, the body reads the
last-token residual of the first K blocks and saves the last-token logits; vLLM runs one invoke per
prompt.

| | N=1 | 4 | 16 | 64 |
|---|---|---|---|---|
| vLLM plain `generate` | 18.3 | 34.8 | 38.5 | 66.7 |
| vLLM empty trace | 20.0 | 38.1 | 42.6 | 75.7 |
| vLLM stock, K=0 | 28.3 | 70.2 | 167.4 | 599.8 |
| vLLM stock, K=28 | 30.5 | 77.2 | 188.3 | 654.4 |
| vLLM byref, K=0 | 21.5 | 43.1 | 62.5 | 164.4 |
| vLLM byref, K=28 | 23.7 | 50.1 | 82.1 | 217.6 |
| HF empty trace (≈ plain) | 29.8 | 34.0 | 35.2 | 59.8 |
| HF one batched invoke, K=28 | 31.3 | 36.6 | 37.2 | 60.4 |
| HF one invoke per prompt, K=28 | 31.4 | 41.5 | 60.3 | 133.0 |

- **The engines follow the usual rules.** A short-prompt one-token batch is bound by reading the
  weights: plain vLLM and HF both stay near 35–40 ms up to 16 prompts and reach 60–67 ms at 64.
- **Stock nnsight on vLLM pays about 8.5 ms per invoke that has a body**, whatever the body does:
  K=0 and K=28 differ by under 1 ms per invoke. That is the per-invoke request (the mediator pickled
  with the envoy tree, 2026-10-20). Envoys by reference cut it to about 1.4 ms.
- **Reads are cheap on both engines:** about 0.04–0.05 ms per read per invoke (vLLM byref K=28 vs
  K=0 at N=64; HF per-prompt invokes the same).
- **HF's batched invoke pays per batch, not per prompt:** 28 reads over 64 prompts cost under 1 ms.
- So on vLLM the trace's cost grows with prompts × (fixed request cost + sites), on HF's batch with
  sites only; nnsight's request cost, not the engine, sets the batched and offline gaps. The
  per-invoke cost also grows with the module tree (about 3× from 7B to 72B, as the layer count).
- The `plain` HF row errored in the script (`AttributeError`); the empty trace stands in for it.
## nnsight 0.8.1's fastest realizations, with envoys by reference, Delta (2026-10-21)

> Removal note (2026-11-11): the nnsight-on-vLLM columns of both tables ran an
> envoy-by-reference prototype that was removed on 2026-10-24. No current config reproduces
> them. [results.md](results.md) has the same realizations on upstream 0.8.1.

The 2026-10-02 best-realization comparison rerun for nnsight 0.8.1 after the cell rewrite to the
documented read sites, with the envoy-by-reference prototype as the vLLM baseline. General cells
(`nnsight-vllm/sync/0-8-1/byref`), installed named edits (`opt/0-8-1/byref`) and edits with taps
(`opt/0-8-1/taps/byref`, vLLM 0.27.1 breakable CUDA graphs) beside plain vLLM 0.28.0 compiled
and eager, all in one job per workload group on gpua027 (A100-40GB), Qwen2.5-7B-Instruct bf16, prefix
caching off, scored vs `nnsight-hf/fp32`. Runs (worktree copy `nnbench-opt081b`):
`runs/optimal-081-byref/20261021T220946Z-93154ec5` (lens, steering, ablation) and `-02b84a0a`
(generation steering, patching). Stock-envoy runs of the same configs: `nnbench-opt081`
`runs/optimal-081/20261021T213324Z-08f9a206`, `-20261021T213504Z-b356805e` (gpua006/gpua046).

| Workload (median ms) | HF fp32 (reference, not a timing peer) | general | edits | edits + taps | plain vLLM compiled / eager | taps ÷ plain |
|---|---|---|---|---|---|---|
| Logit lens, all layers | 89.3 | 53.5 | 45.3 | 41.6 | 15.8 / 18.0 | 2.6× |
| Steering (8 rows) | 43.4 | 25.5 | 23.8 | 18.4 | 15.8 / 19.1 | 1.17× |
| Ablation (4 rows) | 43.0 | 24.6 | 23.2 | 18.5 | 15.4 / 18.8 | 1.20× |
| Gen steering, 8 tokens | 240.4 | 160.7 | 157.9 | 113.2 | 101.3 / 135.0 | 1.12× |
| Patching (2 forwards) | 86.0 | 48.2 | 46.6 | 39.3 | 2 × 15.8 | 1.24× |

- HF runs fp32 here because it is the correctness reference; every vLLM column is bf16, so the HF
  column is not a timing comparison. The bf16 comparison is the next table.
- Correctness: every lens, steering and patching row NUMERICAL_CHECK_PASSED on all three nnsight
  realizations; gen steering passes its two alpha-6 rows, the alpha-0.5 rows stay unresolved (as on
  the general cells). Ablation is unresolved everywhere, including HF ("missing or weak intervention
  effect", predates the rewrite).
- Byref vs stock on the same configs: the general cells gain 8–11 ms per single-forward call
  (steering 33.0 → 25.5, lens 64.2 → 53.5, patching 61.6 → 48.2) and 9 ms on generation; edits and
  taps change by ≤ 2 ms except patching (54.0 → 46.6, 46.1 → 39.3), whose two traces each pay the
  per-invoke cost. Installed edits already avoid most of what byref removes.
- Taps are the realization that matters: 1.1–1.25× compiled plain vLLM on everything except the
  logit lens, which still reads and projects 28 layers per call.
- The lens is slower than the 2026-10-02 nnsight build (260c555, edits 39.0 / taps 34.5 there; the
  same build measured 34.5 / 32.7 on gpua013 today, `nnbench-mgpu runs/optimal-delta/20261021T210805Z-e1bc02c2`).
  Confounded: nnsight version and vLLM 0.27.1 vs 0.19.1 (edits) / 0.28.0 (taps), on different
  nodes. Not isolated.
- Not covered on 0.8.1: activation harvest and generation capture (opt registers no cell for
  them; the general cells' results are in the 2026-10-21 optimal-delta run above).

Same configs rerun with HF bf16 sdpa (`nnsight-hf/sdpa/0-8-1`) timed beside them, reference still HF
fp32, one job per group on gpua013: `nnbench-opt081b runs/optimal-081-byref-bf16/20261022T012754Z-18a616ea`
(lens, steering, ablation) and `-494cf1e1` (generation steering, patching). All columns bf16.

| Workload (median ms) | plain HF | nnsight HF | nnsight vLLM general | edits | edits + taps | plain vLLM compiled / eager |
|---|---|---|---|---|---|---|
| Logit lens, all layers | 26.1 | 47.5 | 60.4 | 46.8 | 38.6 | 15.3 / 17.9 |
| Steering (8 rows) | 26.1 | 27.5 | 24.6 | 23.7 | 19.1 | 16.2 / 18.7 |
| Ablation (4 rows) | 26.2 | 27.6 | 24.7 | 23.3 | 19.2 | 16.7 / 17.8 |
| Gen steering, 8 tokens | 194.9 | 205.4 | 163.5 | 159.5 | 112.1 | 101.7 / 134.0 |
| Patching (2 forwards) | 2 × 26.0 | 55.8 | 48.0 | 46.0 | 38.8 | 2 × 16.0 |

- At batch 1 on 7B, nnsight's general vLLM cells are 10–15% faster than nnsight HF on single
  forwards, 1.27× slower on the lens, and 1.26× faster on 8-token generation. Edits + taps make vLLM
  1.2–1.45× faster than nnsight HF on single forwards and 1.8× on generation; the gap to plain vLLM
  compiled is then 1.1–1.2×, except the lens (2.5×).
- nnsight's own HF overhead is small (1.05× plain HF) except the lens (1.8×); plain HF bf16 is 26 ms
  per forward against plain vLLM's 15–16 ms compiled.
- HF bf16 passes the numerical check against HF fp32 on the same rows as the vLLM realizations.


## nnsight 0.8.1's fastest realizations at 72B over two H200s, bf16 (2026-10-22)

> Removal note (2026-11-11): the nnsight-on-vLLM columns ran an envoy-by-reference prototype
> that was removed on 2026-10-24. No current config reproduces them. [results.md](results.md)
> has upstream 0.8.1 on two and four GPUs.

The 7B comparison of the previous section repeated on Qwen2.5-72B-Instruct, every column bf16 over
two H200s (gpue02, job 23110478, `nnbench-l72opt`; runs `runs/large-opt/20261022T151806Z-460acb26`
for lens, steering, ablation and steered generation, `runs/large-opt/20261022T163216Z-9037ebc0` for
patching; one prompt per call, 16 units scored; page `optimal-72b-report.html`,
`scripts/report/optlarge.py`). HF is run two ways: accelerate `device_map="auto"`
(`nnsight-hf/sdpa/0-8-1/gpu2`, the reference) and nnsight's transformers tensor parallelism
(`nnsight-hf/sdpa/0-8-1/tp2`, transformers 5.19, `torchrun` with one rank per GPU). vLLM 0.27.1 runs
with `tensor_parallel_size=2` and envoys by reference: the general cell
(`nnsight-vllm/sync/0-8-1/byref/tp2`), installed edits (`opt/0-8-1/byref/tp2`) and edits with taps
(`opt/0-8-1/taps/byref/tp2`); plain vLLM 0.28.0 compiled TP2 for the engine alone. Medians in ms;
plain engines from each backend's `__vanilla__` call.

| Workload | HF device_map, no trace | nnsight HF, device_map | nnsight HF, TP | vLLM general | edits | edits + taps | plain vLLM TP2 |
|---|---|---|---|---|---|---|---|
| Logit lens, every layer | 49.3 | 111.0 | 141.2 | 131.9 | 158.4 | 154.2 | 26.2 |
| Steering, half depth | 50.9 | 49.7 | 64.8 | 37.1 | 39.2 | 31.3 | 26.2 |
| Ablation, MLP at layer 1 | 48.8 | 49.4 | 63.6 | 35.7 | 35.1 | 31.2 | 26.1 |
| Gen steering, 8 tokens, every step | 381.3 | 384.2 | 460.5 | 271.0 | 276.3 | 245.4 | 168.2 |
| Patching, last token, quarter depth (2 fwd) | 2 × 58.3 | 139.3 | 253.9 | 80.7 | 77.1 | 62.5 | 2 × 26.5 |

- **At 72B the general cells favour vLLM.** vLLM's general cell runs at 0.58–0.81× HF device_map on
  the single-forward rows (steering 0.69–0.81, ablation 0.72–0.73, patching 0.58–0.62) and 0.71× on
  8-token generation; the logit lens is the exception at 1.19× (131.9 against 111.0 ms). At 7B the
  same cells were 0.83–0.93× HF.
- **Taps widen it:** 0.45–0.63× HF on single forwards, 0.61–0.64× on generation (245 against
  384 ms), and within 1.16–1.20× of plain compiled vLLM on single forwards, 1.41–1.46× on
  generation. On the lens taps are slower than the general cell (154.2 against 131.9 ms, 5.9× plain
  vLLM): the graph is broken at each of the 80 read sites and one forward has nothing to replay.
- **nnsight's HF tensor parallelism is slower than device_map at this size:** 1.17–1.36× on steering
  and ablation, 1.49–1.84× on patching, 1.18–1.20× on generation, 1.27× on the lens; its plain forward
  is 60.4 ms against 50.9 on the steering job (83.7 against 49.3 on the lens job). A single prompt gains nothing
  from splitting each layer across two cards while paying a collective per layer; vLLM's TP forward on
  the same cards is 26.2 ms. As at 7B, TP is the path for a model that does not fit one card, not a
  speed-up.
- **nnsight's own cost on HF** (device_map column over its plain forward): 0.98–1.05× on steering,
  1.01–1.02× on ablation and generation, 1.07–1.19× on patching (two forwards), 2.25× on the lens
  (80 layers read and projected).
- **Installed edits alone gain nothing with envoys by reference:** 0.91–1.11× the general cell on
  single forwards, 1.01–1.04× on generation, 1.20× on the lens. The gain of the `opt` configs is the
  taps.
- **Correctness.** Lens and steering pass on every column against HF device_map (top-1 0.94–1.00,
  TV ≤ 0.017; HF TP 0.97/0.017 on the lens, so bf16 rounding between the two HF paths is of that
  size). Ablation is unresolved on every column, HF TP included (effect too weak to score). The two
  alpha-0.5 generation rows are unresolved on the vLLM columns (top-1 0.90–0.94, TV 0.07–0.11) and
  pass on HF TP (0.95–0.98). Patching: the general cell passes all four rows (top-1 0.94–1.00) and
  HF TP passes all four; the installed-edit realizations pass only "last-token residual at quarter
  depth" (1.00/0.030) and are wrong on the other three (last token at three quarters 0.69/0.263; the
  full-residual rows 0.25/0.62), identically with and without taps. The same `opt` cells pass all
  four rows at 7B on one GPU, so this is the installed-edit patching cell's in-place write under
  vLLM tensor parallelism, a finding to classify (nnsight TP transparency, or the cell's write form
  under TP), not a cell to patch here. 17 of 21 HF TP rows, 15 of 21 vLLM general rows and 12 of 21
  edit rows pass.
- **Budget:** 1 h 31 min for both jobs on two H200s, most of it six loads of the 145 GB checkpoint.
- Handoff for rerunning this elsewhere, with the open lens diagnosis: `docs/large-model-handoff.md`.

## Llama-3.3-70B on four A100s: request patterns on HF and vLLM, nnsight 0.5.15, 0.7.0 and 0.8.1 (2026-10-22)

Llama-3.3-70B-Instruct in bf16 (snapshot `6f6073b4`, from the group's model cache) on hakone,
four A100-SXM4-80GB per job, under the request patterns of `docs/request-patterns.md` (design.md
§12.17). HF runs accelerate `device_map="auto"` over the four GPUs (`nnsight-hf/sdpa/<version>/gpu4`;
torch 2.11.0, transformers 5.12.1). vLLM runs with `tensor_parallel_size=4`,
`gpu_memory_utilization` 0.85 and no prefix caching: the sync engine for the offline pattern
(`nnsight-vllm/sync/<version>/tp4`), the async engine for the concurrent and open-loop ones
(`nnsight-vllm/<version>/tp4`). Each nnsight release runs on the vLLM it is installed with: 0.8.1
(`de7fec4d`) on vLLM 0.27.1, 0.7.0 (`884bd1c7`) on 0.15.1, 0.5.15 (`79e18487`) on 0.13.0. Docker's
disk on this host is full, so the jobs ran under the repo's rootless Apptainer launcher
(`ISB_LAUNCHER=apptainer`), with CUDA's forward-compatibility libraries first on the vLLM images'
library path (driver 570, CUDA 12.8). Suites `llama70b-*` in `isb/suites.py` on branch
`eval/llama70b-patterns` (221f76c configs and suites; ea4c01e, 879110e and de3eb0c the nnsight 0.5.15
forms; 4ca6b60 open loop). Runs under `/disk/u/zikai/isb-runs/llama70b/`: offline
`20261022T201215Z-99c41be4`, concurrent `20261022T212312Z-c840be9d`, open loop
`20261022T230125Z-0806cc04`, the vLLM 0.7.0 lens rerun `20261022T233350Z-9c003561`; coverage
`20261022T211132Z-2d707fa1` (offline) and `20261022T224619Z-47432573` (serving). The speed suites
send 256 units offline in chunks of 1, 16 or 64 per call, 3 passes (activation patching: 64 units,
one per call); 128 single-unit requests from 1, 16 or 64 closed-loop clients (steered generation:
64); and 128 steering requests at 4, 16 or 64 per second (seeded Poisson). HF and the sync engine
serve one request at a time, the async engine takes them together. Every pattern scores its first 16
units against HF 0.8.1.

**Speed where both sides run the pattern.** Units/s, the median over the workload's rows
(activation patching 4, logit lens 1, steering 8, steered generation 4 rows of 8 tokens).

| Workload, pattern | HF 0.7.0 | HF 0.8.1 | vLLM 0.7.0 | vLLM 0.8.1 | vLLM ÷ HF, 0.8.1 | 0.8.1 ÷ 0.7.0, HF | 0.8.1 ÷ 0.7.0, vLLM |
|---|---|---|---|---|---|---|---|
| Activation patching, offline, 1 per call | 4.09 | 4.14 | 8.31 | 8.76 | 2.12 | 1.01 | 1.05 |
| Logit lens, offline, 1 per call | 4.25 | 4.24 | engine stalled | 5.50 | 1.30 | 1.00 | |
| Logit lens, offline, 16 per call | 22.38 | 22.24 | engine stalled | 5.46 | 0.25 | 0.99 | |
| Logit lens, offline, 64 per call | 27.53 | 27.49 | engine stalled | 5.40 | 0.20 | 1.00 | |
| Steering, 1 client | 8.85 | 9.12 | 14.36 | 18.09 | 1.98 | 1.03 | 1.26 |
| Steering, 16 clients | 8.90 | 9.11 | 35.28 | 47.04 | 5.16 | 1.02 | 1.33 |
| Steering, 64 clients | 8.88 | 9.09 | 37.15 | 53.14 | 5.85 | 1.02 | 1.43 |
| Steered generation, 1 client | 1.17 | 1.18 | 2.58 | 3.23 | 2.74 | 1.01 | 1.25 |
| Steered generation, 16 clients | 1.17 | 1.18 | 3.75 | 20.37 | 17.3 | 1.01 | 5.43 |
| Steered generation, 64 clients | 1.15 | 1.15 | out of memory on 3 of 4 rows | 32.94 | 28.6 | 1.00 | |

Without nnsight, under the same patterns (each backend's `__vanilla__` call): HF serves 9.2 steering
and 1.19 generation requests/s at every client count; vLLM 0.15.1 serves 31, 185 and 389 steering
requests/s at 1, 16 and 64 clients and 4.3, 47 and 144 generations/s, vLLM 0.27.1 30, 154 and 338 and
4.0, 48 and 144.

Open loop, steering: request latency p50 / p99 in ms. The seeded schedule offers 3.5, 13.9 and
54.5–54.9 requests/s over its span (plain vLLM's throughput under it).

| Arrival rate | HF 0.7.0 | HF 0.8.1 | vLLM 0.7.0 | vLLM 0.8.1 |
|---|---|---|---|---|
| 4 per second | 113 / 272 | 111 / 266 | 64 / 720 | 61 / 117 |
| 16 per second | 2,743 / 5,237 | 2,553 / 4,931 | 101 / 518 | 73 / 154 |
| 64 per second | 6,207 / 12,130 | 5,984 / 11,726 | 1,790 / 2,471 | 318 / 531 |
| Units/s served at 64 per second | 8.83 | 9.09 | 38.70 | 51.42 |

- **vLLM over HF at 0.8.1.** vLLM is faster wherever a call carries one prompt or requests overlap:
  1.30× on the lens and 2.12× on patching at one prompt per call, 1.98× on steering and 2.74× on
  steered generation at one client, 5.2–5.9× on steering and 17–29× on steered generation at 16 and
  64 clients, where HF still serves one request at a time (9.1 steering requests/s at every client
  count) and the async engine overlaps them. Under open-loop arrivals vLLM answers in 61 ms against
  HF's 111 at 4 per second; at 16 and 64 per second HF is past its capacity and its requests queue
  for seconds while vLLM 0.8.1 keeps its p50 at 73 and 318 ms. vLLM is slower on the batched logit
  lens, 0.25× at 16 per call and 0.20× at 64. HF runs a chunk as one padded forward; the vLLM path
  runs each prompt as its own invoke (`isb/backends/vllm_sync.py`, `run_batched`), so the 80-layer
  read runs once per prompt and throughput stays at 5.4–5.5 units/s at every chunk size while plain
  vLLM goes from 30 to 374. The workload's baseline row, a one-layer lens, reaches 18.7, 38.6 and 40.7
  units/s, so most of the gap is the per-prompt layer reads. The 7B offline curves of "Load patterns"
  above flatten the same way.
- **0.8.1 over 0.7.0 on HF: 0.99–1.03×.** Both versions run steering and steered generation within
  4% of the plain forward.
- **0.8.1 over 0.7.0 on vLLM.** 1.05× on offline patching (sync engine). On the async engine
  1.25–1.26× at one client, 1.33× and 1.43× on steering at 16 and 64 clients, 5.43× on steered
  generation at 16 clients; at 64 clients 0.7.0 runs out of memory on 3 of the 4 generation rows. In
  open loop at 64 per second 0.7.0 serves 38.7 of the offered 54.9 requests/s with p50 1.8 s, 0.8.1
  serves 51.4 with p50 318 ms. The engine underneath is slower on 0.8.1 (vLLM 0.27.1 alone serves 154
  and 338 steering requests/s at 16 and 64 clients against 0.15.1's 185 and 389), so as a share of its
  plain engine nnsight's async throughput rose from 46, 19 and 10% to 60, 31 and 16% on steering, and
  from 60, 8 and 0.6% to 81, 43 and 23% on steered generation (0.7.0's 0.6% is the one generation row
  that completed at 64 clients).
- **What limits the async engine.** On 0.8.1 the baseline row (the same trace with the write
  switched off) runs within 4% of the workload: 53.7 against 53.1 steering requests/s and 33.9
  against 32.9 generations/s at 64 clients. The cost against plain vLLM is the traced request itself,
  and the intervention adds little. On 0.7.0 the baseline row of steered generation, which saves the
  same per-step logits without writing, collapses with the workload (3.8 generations/s at 16 clients,
  0.81 at 64). 0.7.0's worker pickles each request's saves with `pickle.dumps`
  (`modeling/vllm/model_runners/GPUModelRunner.py`), which writes the whole storage behind a saved
  view, and the client unpickles them onto its own GPU (`modeling/vllm/async_backend.py`); 0.8.1
  copies each saved tensor that views a larger storage before pickling (`modeling/vllm/collect.py`,
  `dumps_compact`). Measured on Qwen3-8B on one A100 with the same images, 16 single-prompt traces
  submitted together to the async engine, each saving `model.logits[-1:, :]` (a 303,872-byte bf16
  row), reading `untyped_storage().nbytes()` of each returned tensor: on 0.7.0, 13 of the 16 saves
  arrived with a 3,950,336-byte storage, the rows of all 13 requests in their step, 2 with two rows
  and 1 with its own row, and the client held 50.4 MiB on its GPU; on 0.8.1 all 16 arrived with their
  own row and the client held 4.6 MiB. At 64 clients on the 70B, 0.7.0's client process held 10.6 GB
  on GPU 0 beside tensor-parallel rank 0's 70.3 GB when "CUDA out of memory. Tried to allocate 16.00
  MiB. GPU 0 has a total capacity of 79.25 GiB of which 5.69 MiB is free" ended three of the rows.
  How much of 0.7.0's throughput collapse the returned storage accounts for was not measured.
- **HF latency above one client is not compared across versions.** HF requests pass through the
  driver's lock (`isb/perf/load.py`, a `threading.Lock`), which admits waiting clients in no fixed
  order, so at the same throughput HF's p50 differs between runs (steering at 64 clients: 1.5 s on
  0.8.1, 6.9 s on 0.7.0). Since 2026-10-24 the gate is first come, first served, so runs from that
  date on are comparable at the same client count; the numbers above stand as measured.
- **vLLM 0.7.0 stalls in the logit lens sweep.** In the offline run and again in the rerun, the sync
  engine stopped on the 573rd 80-layer lens request at one prompt per call, after the 16 reference
  requests and the 1,024 requests of the one-layer baseline row: vLLM logged "No available shared
  memory broadcast block found in 60 seconds" four times, then "TimeoutError: RPC call to
  sample_tokens timed out.", and the engine died, failing the 16 and 64 per call patterns with it.
  The cell unembeds each layer with `model.logits_processor(model.lm_head, normed)`, which gathers
  the vocabulary shards across the four ranks inside the trace. That form is documented from 0.8.1
  (`docs/models/vllm-parallelism.md`); 0.7.0's `docs/patterns/logit-lens.md` calls
  `model.lm_head(...)`, which vLLM's `ParallelLMHead.forward` refuses ("LMHead's weights should be
  used in the sampler."), and its `docs/models/vllm.md` describes tensor parallelism as transparent
  to intervention code. 0.8.1 runs the same sweep to the end, and 0.7.0 runs the cell correctly at
  16 units (below). Cause not determined. Under tensor parallelism 0.7.0 documents no
  full-vocabulary unembedding inside a trace; 0.8.1 documents one and runs it.

**Which patterns each version runs, and how fast at 16 units.** Suites `llama70b-coverage-offline`
and `llama70b-coverage-serving`: every pattern each workload declares, 16 units, 3 passes for
offline, scored against HF 0.8.1; offline at 1 and 16 per call (activation patching and steered
generation take one unit per call), concurrent at 4 clients, open loop at 4 per second. vLLM's
serving patterns run on the async engine for 0.7.0 and 0.8.1 and on the sync engine for 0.5.15, which
has no async engine. HF and vLLM 0.5.15 serve the concurrent and open-loop patterns one request at a
time; vLLM 0.7.0 and 0.8.1 take them together. Units/s, or p50 ms for open loop; "unsupported" means
the backend refused the pattern.

| Workload, pattern | HF 0.5.15 | HF 0.7.0 | HF 0.8.1 | vLLM 0.5.15 | vLLM 0.7.0 | vLLM 0.8.1 |
|---|---|---|---|---|---|---|
| Logit lens, offline, 1 per call | 4.26 | 4.23 | 4.23 | 5.73 | 5.06 | 5.29 |
| Logit lens, offline, 16 per call | 21.47 | 22.72 | 22.17 | unsupported | 4.42 | 5.20 |
| Logit lens, 4 clients | 4.22 | 4.29 | 4.30 | 6.48 | 7.87 | 7.80 |
| Logit lens, open loop 4 per second, p50 ms | 491 | 489 | 488 | 170 | 227 | 197 |
| Steering, offline, 1 per call | 8.71 | 8.87 | 9.11 | 13.11 | 16.32 | 17.84 |
| Steering, offline, 16 per call | 56.44 | 59.37 | 67.64 | unsupported | 18.88 | 37.13 |
| Steering, 4 clients | 8.64 | 8.76 | 9.08 | 15.71 | 21.92 | 29.89 |
| Steering, open loop 4 per second, p50 ms | 115 | 114 | 111 | 64 | 66 | 59 |
| Ablation, offline, 1 per call | 7.86 | 8.06 | 8.33 | 13.98 | 17.32 | 17.56 |
| Ablation, offline, 16 per call | 40.21 | 41.58 | 50.21 | unsupported | 18.61 | 36.24 |
| Activation patching, offline, 1 per call | 4.08 | 4.12 | 4.18 | 7.36 | 8.78 | 8.77 |
| Steered generation, offline, 1 per call | 1.18 | 1.18 | 1.19 | 2.73 | 2.67 | 3.23 |
| Steered generation, 4 clients | 1.18 | 1.18 | 1.18 | 2.76 | 3.87 | 8.65 |
| Steered generation, open loop 4 per second, p50 ms | 5,822 | 5,851 | 5,957 | 1,514 | 783 | 417 |
| Patterns run, of 14 | 14 | 14 | 14 | 11 | 14 | 14 |

- **nnsight 0.5.15 on vLLM** runs one prompt per call. Its saves come back by variable name, one
  per invoke as in its README, and a loop of invokes filling one list (the 0.7 and 0.8 form) comes
  back empty, so a call over a variable number of prompts is unsupported: every offline pattern at
  16 per call. It has only the sync engine, so it serves the concurrent and open-loop patterns one
  request at a time (steering at 4 clients: 15.7 units/s against 0.8.1's 29.9). Its runner reads a
  mediator from every request, so a plain request through its engine raises in the worker and takes
  the engine down: the plain-engine timing is unavailable. It needs vLLM 0.13.0 or later: on 0.12.0
  its worker raises "'GPUModelRunner' object has no attribute 'finish_nnsight'". On HF it runs every
  pattern, stepping generation with `with tracer.iter[...]`.
- **nnsight 0.7.0 and 0.8.1** run all 14 patterns on both engines at 16 units. Under the speed
  suites' load 0.7.0 fails two of them: steered generation at 64 clients runs out of memory, and the
  80-layer lens stalls on its 573rd request.
- **Across versions at 16 units.** On vLLM at 16 per call 0.8.1 runs steering and ablation at 1.97×
  and 1.95× 0.7.0 (37.1 against 18.9, 36.2 against 18.6 units/s) and the lens at 1.18×; at one
  prompt per call 0.8.1 is 1.00–1.21× 0.7.0, and 0.5.15 0.80–1.13×. Steered generation at 4 clients
  is 2.2× 0.7.0 on 0.8.1 (8.65 against 3.87) and 3.1× 0.5.15's one-at-a-time engine. On HF at 16 per
  call 0.8.1 runs steering at 1.14× and ablation at 1.21× 0.7.0, its plain forward unchanged (69.2
  against 69.0 units/s on the steering jobs); elsewhere on HF the three versions are within 6% of
  each other.
- **Numerical mismatches** (correctness unresolved, design.md §8.1). The two alpha-0.5 steered
  generation rows on vLLM, plain and scaled by each token's norm: one or both in 0.5.15, 0.7.0 and
  0.8.1, offline and under every serving pattern (top-1 0.86–0.95, TV 0.05–0.11), as at 72B. And the
  "alpha 0.1" steering row at 16 per call on HF 0.7.0 and 0.5.15 (top-1 0.875, TV 0.156): offline
  cells are scored against the reference's one-prompt-per-call outputs (`isb/sweep/spec.py`,
  `reference_key`), and HF 0.8.1's own left-padded batch of 16 moves that row by the same amount,
  unscored because it is the reference. The other seven steering rows move by TV ≤ 0.013 in HF's
  batch, and vLLM's batch of 16, which has no padding, moves this row by 0.007.

## nnsight on vLLM in fp32: the min-tokens mask writes -inf into the saved step logits (2026-10-26)

Run `/disk/u/zikai/isb-runs/eval-v1/stage1c-fp32-waveA/20261026T000931Z-5ce97389` (commit d0ed4b9, hakone,
one A100-SXM4-80GB per job): steered generation on Qwen2.5-7B-Instruct, 16 CounterFact prompts, 8 greedy
tokens, on `nnsight-vllm/fp32` (nnsight 0.8.0rc1 at `260c555b` on vLLM 0.19.1, eager) scored against
`nnsight-hf/fp32`. All four rows on vLLM are `INVALID_OUTPUT` ("missing, empty or nonfinite tensor
output"). The saved per-step logits hold -inf at Qwen2.5's two EOS ids, 151643 and 151645, at every step
of every unit: 256 of the 19.46M saved values (16 units × 8 steps × 152,064 vocabulary entries). The
finite values match HF fp32.

The vLLM backends request exactly the generated length (`max_tokens` = `min_tokens` = 8,
`isb/backends/vllm_sync.py`, `isb/backends/vllm_async.py`), so vLLM masks the stop tokens at every step.
In vLLM 0.19.1 the sampler first converts the logits with `logits = logits.to(torch.float32)`
(`vllm/v1/sample/sampler.py:90`), which returns the same tensor when the logits are already fp32 and a
copy when they are bf16. `MinTokensLogitsProcessor.apply` then writes the mask in place with
`logits.index_put_(self.logits_slice, self.neg_inf_tensor)` (`vllm/v1/sample/logits_processor/builtin.py:237`).
In fp32 that is the tensor nnsight saved at `model.logits`, so the saved value changes after the trace
read it. In bf16 the write lands on the fp32 copy: the same rows on `nnsight-vllm/default` (same image,
bf16) hold finite logits.

Classification: a translation gap for nnsight to close. `.save()` on vLLM keeps a reference to the
engine's logits tensor, and the engine mutates that tensor after the read whenever no dtype conversion
has copied it. Until then a user who saves `model.logits` in fp32 while a request sets `min_tokens` has
to `.clone()` it. Not run: nnsight 0.8.1 on vLLM 0.27.1 in fp32.

## nnsight-serve 0.8.2 returns multi-invoke saves differently from the in-process engine (2026-11-16)

Setup on hakone: nnsight 0.8.2 (`b0f3b648`) on vLLM 0.27.1 in one conda environment, no container, with
`VLLM_USE_FLASHINFER_SAMPLER=0` (the host has no CUDA 12.9 `nvcc` for flashinfer's sampler build; every
request here is greedy). The server is `nnsight-serve openai-community/gpt2 --api-key <key> --dtype
bfloat16 --gpu-memory-utilization 0.85 --enable-prefix-caching False` on one A100-SXM4-80GB, bound to
127.0.0.1. The client is a process of the same environment with `CUDA_VISIBLE_DEVICES=""` that builds the
meta model `VLLM("openai-community/gpt2")`. The same four traces (greedy, one token; prompts "The Eiffel
Tower is in the city of" and "Madison Square Garden is located in") ran from that client with `serve=url`
and, as the control, in-process on a dispatched `VLLM(..., mode="sync")`. Each cell is the decoded top-1
token of the saved logits:

| trace form | in-process sync engine | served |
|---|---|---|
| one prompt given to `trace`, `logits = model.logits.save()` | `' Paris'` | `' Paris'` |
| two invokes, `a` and `b` saved inside them | `' Paris'`, `' the'` | `' Paris'`, `' the'` |
| `rows = [None] * 2; rows = rows.save()` above two invokes, `rows[i] = model.logits` inside | `' Paris'`, `' the'` | `ValueError: save() was called outside a trace` |
| one name saved inside a loop of two invokes | a list: `' Paris'`, `' the'` | one value: `' the'` |

nnsight's vLLM documentation ("Continuous batching (multiple invokes)", `docs/models/vllm.md`) documents
both of the last two forms: a name saved in every invoke "comes back as a list, one entry per invoke in
order", and a container saved above the invokes merges its pre-sized slots back. The serving
documentation (`docs/models/vllm-serving.md`) says a served trace's saved values are pushed back "so
reading a `.save()`d variable after the block works exactly as locally".

Mechanism. The server's handler rebuilds the trace and calls `tracer.prepare(...)` itself
(`src/nnsight/modeling/vllm/serve/server.py:178`), which runs the trace body's top level to collect its
invokes. `save()` raises unless the calling thread's trace depth is above zero
(`src/nnsight/tracing/tracer.py:296`), and only `Tracer.__exit__` raises the depth (`inc()`, line 305), so
on the server a save at the top level of a multi-invoke trace raises. The handler then merges the
invokes' saves with `all_saves.update(saves)` (`server.py:241`), which keeps the later invoke's value for
a shared name. The in-process engine assembles the same per-request saves in `VLLM._collect`
(`src/nnsight/modeling/vllm/vllm.py:987`): a name several invokes saved becomes a list, and a container
saved above the invokes merges slot-wise (`merge_shared_saves`, line 1028).

The client needs a GPU the NVIDIA driver library can see, although it loads nothing on one. vLLM 0.27.1
selects its CUDA platform only when `pynvml.nvmlDeviceGetCount() > 0` (`vllm/platforms/__init__.py`), and
nnsight's meta model builds a `VllmConfig()` (`VLLM._init_distributed`), which raises `RuntimeError: Failed
to infer device type` on an unspecified platform. That error was observed on 2026-11-16 in a container
of the same releases without the driver libraries. With the driver present and `CUDA_VISIBLE_DEVICES=""`
the meta model builds and the client sees no CUDA device. nnsight's GPU-less client test
(`tests/vllm/test_serve.py`, `TestGpulessClient`) mocks `torch.cuda` on a host whose driver is present.

nnsight 0.8.2 with anyio 4.16.0: the server starts and `GET /health` returns 500 with `TypeError:
Attribute 'save' is missing its type annotation`. nnsight imports anyio before it adds `.save` to every
object (`src/nnsight/__init__.py`), but anyio 4.16 imports its submodules lazily
(`anyio/_lazyimport.py`), so `anyio.abc._sockets` is first imported after the mount and its
`TypedAttributeSet` check sees `save`. With anyio 4.11.0, which has no lazy import, the server answers.

In the harness, `nnsight-vllm/0-8-2/serve` ran the 16 small workloads on gpt2 against this server as a
host process (`--launcher process`), with the in-process `nnsight-vllm/0-8-2` in the same environment as
the equivalence reference (run `serve-client/process/20261117T055601Z-12242967`, from the change that
adds the config, on `42c2f25`). All 115 served rows are `ERROR`. 107 of them raise the save error at the
slot list that `run`, `patch`, `generate`, `generate_patch`, `train_patch` and `vjp_batch` save above
their invokes (`isb/backends/vllm_sync.py`); the in-process config runs the same traces (106 rows `RAN`,
9 `ERROR` as on main). The two attribution rows, whose traces take their input directly, reach the
engine and stop at vLLM's gradient refusal, as they do in-process. The six jacobian_lens rows fail
earlier, while the server deserializes the request, with `ModuleNotFoundError: No module named 'isb'`:
the trace calls `_jlens_proxy`, which refers to `orthogonal`, a `functools.lru_cache` function
(`isb/methodologies/jacobian_lens.py`). cloudpickle pickles such a function by reference although
`nnsight.register("isb")` registers the package by value, and the server process does not import `isb`.
That failure belongs to the cell.

Classification: a translation gap for nnsight to close. A user moving a multi-invoke trace onto
nnsight-serve has to rewrite how it collects per-invoke values (a distinct name per invoke, or one trace
per prompt), and the documented loop form returns only the last invoke's value without an error.
