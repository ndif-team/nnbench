# Design: nnbench (living document)

> Status: evolving. Captures decisions as they're made in the design conversation.
> Current implementation contract: §12.1 and §12.13. Experiment authoring, effective cell calls,
> artifact versions, and result comparison have explicit ownership and validation boundaries.

> Reading order (2026-11-11): the document records decisions in the order they were made, and many
> section headings carry their date. The sections that describe the current code are §8.1
> (reporting policy), §12.1 (the matrix and the job contract), §12.13 (execution and artifacts),
> §12.14 (cross-system comparison), §12.15 (backend tree: one directory per system, whose
> `configs.yml` catalogs its images and configs), §12.16 (workloads, models, realizations, suites),
> §12.17 (load patterns) and §12.18 (latency breakdown and run audit). Where another section
> differs from these, these hold. The main CLI runs frozen input jobs with explicit references and
> artifact-only scoring; see [the runner contract](../backends/README.md). CLI examples, file paths
> and backend names in the other sections are those of the section's date.

## 1. Purpose & positioning

A **systems performance + coverage benchmark** for interpretability workloads on nnsight,
swept across serving backends, model types/architectures, and parallelism/optimization configs.

It answers, for each (workload × model × backend × config) cell:
1. **Is it applicable, and if not, HOW does it fail?** → the **applicability map** (primary
   user-facing deliverable; see §8.1). Multi-valued, not binary — the point is a *guideline* for
   users ("for this access pattern, vLLM+nnsight is/ isn't usable, and here's the failure mode").
2. **Is it correct?** → numerical equivalence vs an HF-eager reference oracle, within tolerance.
3. **Is it fast?** → latency, throughput, peak memory, overhead vs baselines, transfer volume.

**Philosophy (decided):** the corpus is *not* scoped to the runnable-everywhere intersection. It
**deliberately includes non-portable workloads as frontier markers** — the boundary IS the
result. This systematizes scattered tribal knowledge (session-gap, in-place-write failures, PP
tuple-read returning wrong values) into one generated, verified artifact.

We are layer **(3b)** in the field map (see `references.md`): the *systems* benchmark. The field
has frameworks (nnsight/pyvene) and *faithfulness* benchmarks (causalab/CausalGym/InterpBench),
but no systems-performance-and-coverage benchmark for interp workloads on production engines.

Strategic backdrop: the nnsight OSDI '26 abstracts frame NNsight×vLLM along three axes —
**engine** (request lifecycle vs one forward call), **distribution** (TP/PP/EP sharding),
**optimization** (continuous batching, CUDA graphs, prefix caching). Our **sweep matrix (§6)
instantiates those axes**, so the benchmark is the empirical backbone of the systems story.

## 2. Organizing spine — granularity tiers (map 1:1 onto existing artifacts)

| Tier | = | Seeded from | Role |
|---|---|---|---|
| **Micro** | Levels 0–2 of the primitive model (§3), measured per context | `nnsight/tests/performance/benchmark_interventions.py` | support/denotation map + overhead floor |
| **Method** | one Level-3 program (§3.5) | nnsight-website `tutorials/` | canonical units |
| **Macro** | end-to-end paper repro | nnsight-website `mini-papers/` | "real research runs on this" |

Adding work = adding rows/registry entries, never a harness redesign.

## 3. The primitive model — leveled (rewritten 2026-06-11; revised 2026-06-12 to the language-level model: boundary-crossing data primitives, control quantifiers, source→destination edges, law-checking)

> **Supersedes the flat "L0 primitives" table.** That table mixed levels — implementation variants
> (WRITE-inplace), addresses (LOGITS), control flow (ITERATIVE), compositions (CROSS-PROMPT) and
> whole programs (TRAIN-INTERVENTION) sat as siblings — which made "what primitives do we have /
> what do workloads need / what does each backend support" unanswerable. The replacement is a
> leveled model, PL-style: a small closed core, an address space, idioms, compositions, programs —
> and an orthogonal execution **context**. Where each old row now lives:
>
> | old flat row | new home |
> |---|---|
> | READ one site | data op READ × Level 1 boundary site |
> | CACHE many | Level 2 fused primitive (READ × breadth + live-out) |
> | WRITE-replace / WRITE-inplace | data op WRITE; the replace/in-place split is a Level 1.5 realization |
> | CROSS-PROMPT | Level 2 cross-edge movement (inter-region communication via the host) |
> | ITERATIVE | control op: the loop (mirrors the decode loop) |
> | BACKWARD-attribution | data op grad (a read on the derivative graph) |
> | TRAIN-INTERVENTION | Level 3 program |
> | AUX-MODULE | meta-compute (demoted from Level 0, §3.1; its measured rows live as realization rows) |
> | EDIT | staging (the named residue — neither data nor control flow) |
> | LOGITS / SAMPLING | Level 1 engine-tier sites |
> | SOURCE | Level 1 internal-tier sites |
> | SAVE / transmit | Level 2 cross-edge movement (live-out of a region) |

**This model supplies vocabulary for declaring footprints and indexing measurements.**
The levels explain measurements; explicit cells implement interventions (§12).

Normative definitions live here; the maintained per-context **status inventory** lives in
`interp-methods-catalog.md` (one copy, so the lists can't diverge again).

### 3.1 Level 0 — data primitives and control quantifiers (revised 2026-06-12)

Two orthogonal kinds of operation. **Data primitives** move values across the object/meta
boundary between a model run and the experiment program; **control quantifiers** determine which
runs exist and where in their coordinates the boundary crossings attach. A data-op instance is
located at **(op × site × scope position)** — the site (§3.2) is its SPACE coordinate, the scope
position its TIME/EXTENT coordinate.

**Data primitives — membership criterion (replacing the enumerated framing):** *an operation is
a data primitive iff it crosses the object/meta boundary.* Implementation ground truth: every
data primitive lowers to a Mediator boundary event (nnsight
`src/nnsight/intervention/interleaver.py:349-357` — VALUE / SWAP / SKIP / BARRIER / END /
EXCEPTION); the engine's own event protocol independently confirms the criterion — every user
surface lowers to read(VALUE) / write(SWAP) / skip / sync / end / error.

| op | semantics | nnsight surfaces |
|---|---|---|
| **read**(r, addr) | observe the value at an address of run r (VALUE event) | `.output`, `.input`, `.inputs`, `.source.<op>`, `logits`, `samples`, `tracer.result`; `t.grad` is a read on the derivative graph |
| **write**(r, addr, v) | the **counterfactual run**: r continues as if addr had value v (SWAP event; plus the in-place and skip realizations) | `.output = …`, `.input = …`, `x[:] = …`, `.skip(v)`, `samples = …`, `t.grad = …` |
| **grad**(r, addr; metric) | observe the derivative graph of run r at addr | `with metric.backward(): … x.grad` |

`grad` is kept a primitive (rather than folded into read-on-the-derivative-graph) because
methodologies treat it as one, and because the derivative graph may not exist at all in a
context (gradients are unavailable on vLLM, which runs in inference mode with no autograd) —
exactly the kind of status the inventory must carry.

**What the criterion demotes.** COMPUTE leaves Level 0: the trace body is real Python and the
model's parameters are readable constants, so arbitrary computation — including applying
external `nn.Module`s (probes/SAEs) and the model's own modules as functions — is *meta-level
code*, not a boundary crossing. The measured COMPUTE rows are NOT discarded: they become
realization rows of **meta-compute** in a context (aux compute needs `no_grad` on vLLM because
its activations are inference tensors; module-call unembed is guarded so the unembed must use the
weight matmul). `.save()` also stays out: it does
not act on a value at a site — it moves a value OUT of a region. It is a data **edge** (the
live-out), and lives with the other cross-edge movement in §3.4.

**Control quantifiers — membership criterion:** *a control construct is named iff it quantifies
boundary crossings over runs, steps, addresses, inputs, or run order.* Engine coupling is no
longer the membership test — it is a per-quantifier **property** (some quantifiers are
engine-coupled; some are host-side and free). This admits **sweep** — the host-side loop over
addresses, the control construct most methodologies use most — which the old engine-coupling
criterion wrongly excluded. Plain Python `if`/`for` over real tensors inside a trace remains
ordinary control flow, free since v0.5, and deliberately NOT in the inventory.

| quantifier | over | engine-coupled? | nnsight surface |
|---|---|---|---|
| **run** (region) | one run's existence/extent | yes (request lifecycle; steps=N; mode=fake; `tracer.stop()` truncation) | `model.trace(...)` / `generate` / `scan`; the backward region `with metric.backward():` |
| **step** | the run's unrolled time | yes (the decode loop) | `tracer.iter[0:N]` / `iter[:]` / `.all()` / `tracer.next()` (realizations, §3.3) |
| **sweep** | addresses | **no — host-side, free** | a plain Python loop; breadth (§3.4) is its measure |
| **dataset** | inputs (independent runs) | only in the batched realization | prompt lists; `tracer.invoke(...)` incl. the empty invoke |
| **adaptive** | future runs chosen from past results | no | host `while` / `if` over past results |
| **run DAG** | run ordering with data dependence | yes (multi-request grouping) | `model.session()`; two traces |
| (sync) | fork branches | yes | `tracer.barrier(n)` — a coordination construct whose only observable is its sharing edge (§3.4) |

`generate` and `scan` remain region PARAMETERS, not separate constructs: steps=N
(`max_tokens` / `max_new_tokens`) and mode=fake (`model.scan(...)`). **Staging** (`model.edit()`)
remains the named residue — neither a data primitive nor a quantifier: code defined once,
replayed into every future region; its observable is the replay edge (§3.4).

**Scope position, defined.** A data-op instance's scope position is its path in the engine-side
scope tree — exactly the coordinates the engine knows:

```
session  >  trace  >  invoke  >  step
(multi-      (one        (which      (which decode
 request      request     batch       iteration)
 grouping)    lifecycle)  member)
```

Host-side quantifiers (sweep, dataset-as-sequential-runs, adaptive) do **not** occupy scope
positions; they multiply *instances*, each of which has its own scope position. A footprint
writes scope position as the innermost engine scope the crossing fires in (e.g. `write@step`,
`read@invoke[1]`, `read@trace` default).

**Fork: program or context — resolved.** The dataset quantifier is a *program* element. Whether
it is realized as one batched trace (`invoke`) or N sequential traces is a *realization* (§3.3)
of the dataset quantifier. The *workload regime* (§5) stays context: it describes the input
distribution and concurrency the cell is run under. The dataset-lift law (§3.7) is what connects
the two realizations, and the batched-GPT-2 positions effect is a model-side failure of that law
(§3.6) — not a definitional ambiguity.

Why the engine-coupled quantifiers "feel complex" while the data primitives don't: their
complexity is **inherited from the serving engine**, not invented by nnsight. On HF — one
in-process forward loop — they are all trivial (the micro tier measures 13/13 SUPPORTED). On
vLLM they map onto real scheduler and request-lifecycle machinery, which is exactly where the
measured frontier sits (§3.4).

Orthogonality leak (note it, don't engineer around it): some quantifier parameters alter data
semantics rather than just routing — mode=fake makes read return fake values; steps=N makes a
site's denotation step-indexed.

### 3.2 Level 1 — the address space (sites)

A *site* is a **name** for a coordinate `(module-path × token-position × generation-step
[× batch-member])` of the run's dataflow graph (and its derivative extension). **Membership
criterion:** *a name belongs to the address space iff read/write/grad can target it and its
denotation is checkable per context* (exists? / denotes what? / writable?). Tiers, by depth:

| tier | sites | note |
|---|---|---|
| **engine** | `logits`, `samples` (sampled tokens), `tracer.result`, `generator.output`, `streamer.output` | runtime properties; backend-specific, not family-specific |
| **module boundary** | `.output` / `.input` / `.inputs` (the args+kwargs view) at any tree depth: model root → block → submodule (attn/mlp/norm) → leaf (linear/embedding) | the workhorse |
| **module internal** | `.source.<op>` — intermediate ops inside a forward (incl. nested `.source`) | op names are family-specific; existence is backend-specific |
| **derived (value-level)** | head *h*, neuron *j*, position *p* — **and subspace / direction-valued addresses** (DAS rotations, steering directions): a projection `(site, R)` is a derived NAME, realized as read∘project / project-write; the sweep quantifier ranges over them like any address | derived *names* in the address space, not Level-0 ops |
| **gradient space** | `.grad` of any of the above | exists only under the backward region (grad) |

Derived addresses are **names whose access path is a realization** (§3.3): a head-sliced write
is write × derived address, where the derived address's *realization* is
reshape-slice-reassemble at the boundary site. How a name is reached is its realization — this
dissolves the old site/op blur for derived sites.

A site name's **denotation is context-dependent** — the central Level-1 fact. Per context a site
has three properties: **exists?** (attention weights have no denotation under paged attention),
**denotes what?** (vLLM fused-residual blocks: "block output" exists but denotes
`(hidden, residual)` whose SUM is the residual stream — same name, different meaning, so a plain
read is silently wrong), **writable?**. The inventory (`interp-methods-catalog.md`) is required to carry the per-site
**writable?** property, not just existence/denotation.

### 3.3 Level 1.5 — realizations (idioms) — generalized 2026-06-12

**Definition (generalized):** *a realization is a concrete spelling of ANY language element —
data op, quantifier, edge, or address — such that all spellings have the same language-level
meaning.* Contexts differ in WHICH spelling works; the "documented working recipe per backend"
deliverable = a realization choice per element. Cell params like `mode=` / `unembed=` are
realization selectors, not arbitrary knobs.

**Membership criterion:** two surfaces are realizations of one element iff a language-level
semantics-preserving rewrite connects them (replacement ↔ in-place; bounded ↔ unbounded ↔
`next`; batched invoke ↔ sequential traces; barriered ↔ two-trace transfer; `out[0]` ↔
`out[0]+out[1]` for the same denotation).

| element | realizations |
|---|---|
| write | in-place `x[:] = …` / replacement (new tensor / whole tuple) / skip-with-value `.skip(v)` |
| meta-compute (unembed) | call the module `lm_head(h)` / use its weights `F.linear(h, W)` |
| meta-compute (aux) | bare / under `torch.no_grad()` |
| step quantifier | bounded `iter[0:N]` / unbounded `iter[:]` / `.all()` / `tracer.next()` |
| dataset quantifier | batched invoke (incl. the empty invoke) / sequential traces |
| run↔run transfer edge | barriered / un-barriered cross-invoke (CROSS_INVOKER push/pull) / two traces via the host / session variable |
| residual read (fused-residual families) | plain `out[0]` / fused sum `out[0] + out[1]` |
| read / live-out **value semantics** | alias (reference into the run's storage) / snapshot (clone-at-crossing) — correct value selected by the **engine memory model** (§3.6); under in-place buffer reuse the alias decays silently, so the snapshot realization is required. Runtime-checkable selector (`tensor.is_inference()`), not a backend branch; nnsight applies it automatically (clone-on-save — the vLLM intervention-gap where saved inference tensors must be cloned to survive buffer reuse) |
| read-before-write (user's own downstream write) | alias / clone-first (`before = x.clone().save()`) — distinct from the value-semantics row above: this guards against *your* later write to the same site, not the engine's buffer reuse |
| live-out edge (transport) | in-process / async streaming drain / over-the-wire (serve) |

Note the re-homing: "loop step-selector" and "cross-prompt transfer" were never Level-0 ops —
they are realizations of the **step quantifier** and of the **run↔run transfer edge**
respectively. With realization defined element-generically, the table no longer violates its own
definition.

### 3.4 Level 2 — entries; cross-edge data movement is the frontier class

**Definition.** The finite catalog of tuples **(data-op | edge) × address-tier × scope-position**,
each carrying a **realization coordinate** — what the methods-catalog tags (`read`, `write`,
`xprompt`, `grad`, `attn-weights`, …) were groping at. Examples: boundary read; internal read
(attention-weights = read × internal × attention); head-sliced write (write × derived address);
per-step steering (write × boundary × step); bulk cache (`tracer.cache` = read × breadth +
live-out, a fused Level-2 primitive); gradient attribution read (grad × boundary).

**The membership rule (resolving the 1.5/2 double-classification):** *realizations are
coordinates ON entries, never entries.* An inventory row is an L2 entry; where statuses differ
by spelling, the row splits by its realization coordinate. So bounded-vs-unbounded iteration is
ONE L2 entry (the loop-carried accumulation edge, step → run) with two realization values, of
which one is ERROR on vLLM; barrier-vs-two-trace is ONE entry (the run↔run transfer edge) with
realization values {barriered, two-trace, un-barriered, session-var}. A failure's *kind* (§3.6)
is then read off the coordinate that varies.

**Edge derivation (source → destination).** Every value crossing the boundary has a provenance
`(run, address, step)` and a destination; classifying meta-level dataflow edges by
source → destination scope gives a complete, small set:

| edge class | shape | canonical methodology |
|---|---|---|
| **observation** | read → emit | logit lens, probing data collection |
| **rewiring** | read → compute → write, same run, downstream | path patching; SAE/transcoder splice |
| **transplant** | read in run A → write in run B | activation patching / causal tracing |
| **injection** | meta-constant → write | steering, zero/mean ablation |
| **accumulation** | reads → meta-state → later write or analysis | mean ablation's mean; probe/SAE/DAS training (makes the `trained` tag structural) |
| **derivative** | grad → emit/compute | attribution patching, saliency |

The concrete movement table below is these edges viewed from below — the classic
compiler/parallel-systems notions, and naming them that way is not decoration: it predicts where
things break. **Rewiring and accumulation are the two edge classes with no measuring cell**
(roadmap).

| movement | edge | compiler name |
|---|---|---|
| `.save()` | region → caller (incl. streaming drain and over-the-wire on serve) | live-out |
| iter accumulation (`rows.append` per step) | step → region | loop-carried dependency |
| invoke value sharing (barriered or un-barriered) | fork branch ↔ fork branch | communication at fork/join |
| session variable flow | region → region | live across regions |
| cross-prompt transplant (two traces) | region → region via the host | inter-region communication |
| edit replay (and export/import persistence) | definition → every future region | staging |

**Enumerated membership** (making §3.5's completeness criterion computable): the L2 catalog is
**generated, not curated** — the cross product of the traverse's data ops and edges (§3.8) ×
address tiers (§3.2) × scope positions (§3.1), filtered to combinations any cataloged method's
footprint names. The inventory in `interp-methods-catalog.md` carries this enumeration; coverage
= footprint-needed entries minus probe-or-cell-exercised entries, mechanically computable.

**Measured concentration (micro tier + the construct-gaps diagnosis): cross-edge movement
carries most of the vLLM frontier** — loop-carried saves dropped (unbounded iter), fork/join
sharing broken (barrier), cross-region flow absent (session), staging replay unserializable
(edit) — plus one region mode (scan). Of the micro tier's data-op × site probes, 6/6 pass on
vLLM (bounded iteration, the seventh SUPPORTED probe, is an edge realization, not a site probe).
The non-edge failures are exactly the taxonomy's other kinds (§3.6): grad (op-level — gradients
are unavailable on vLLM's inference mode), attention-weights (site-level — they have no denotation
under paged attention), in-place write and module-call compute (realization-level — in-place
writes raise while whole-tuple replacement works, and the guarded `lm_head` call forces the weight
matmul), fused residual (denotation — the dual `(hidden, residual)` stream whose sum is the true
value). Mechanism for the edge concentration: data ops
execute inside one worker scope; edges must cross nnsight's process/serialization boundaries,
and on a production engine those boundaries are real.

Scaling parameters — **breadth** (#sites — explicitly the sweep quantifier's measure), **tensor
size** (hidden×seq×batch), **depth** (#tokens), **payload** (bytes saved/transferred),
**side-compute** (aux FLOPs) — are *measures on* Level-2 entries, never new entries.

### 3.5 Level 3 — methodologies (programs) and footprints

A methodology is a **meta-program over the language**: boundary crossings + quantifiers + edges,
plus a readout metric and semantic intent. The space is structured as **base programs ×
transformations** — step-lift (steering → generation-time steering), dataset-lift (single-input
→ batched/statistical form), aggregation (ablation → mean ablation), linearization (patching →
attribution patching; a *scientific approximation*, flagged as such, not an equivalence), and
amortization (logit lens → tuned lens; fixed direction → trained probe/SAE). Each registry entry
(§4) names its base program and the transformations applied. Membership criterion for a bench
cell: deterministic (greedy/argmax), oracle-checkable, and its footprint is derivable from its
program text.

**Footprint derivation is syntactic.** A cell's footprint is computed from its program text (or
declared and checked against it — the declaration is the contract, the text is the truth):

1. Every boundary crossing in the text contributes an L2 entry reference
   `(op, address-tier, scope-position, realization)`. E.g. `blk.output = (h + v, out[1])` inside
   `for step in tracer.iter[0:N]` contributes `write × boundary.block × step × replacement`.
2. Every quantifier contributes its name + realization (`step/bounded`, `dataset/batched-invoke`,
   `sweep` with its breadth).
3. Every meta-level dataflow edge contributes its source→destination class (observation /
   rewiring / transplant / injection / accumulation / derivative), plus the live-out for whatever
   is saved.
4. Modes (fake, steps=N) and semantics-relevant CONFIG values are recorded as entry parameters.

**Machine-readable form** — `footprint=[...]` metadata on `@cell` registrations: pure data,
consumed only by reporting/derivation; cells stay flat and explicit (§12/§12.6 untouched).
Footprint vocabulary is the **catalog's tag table** (the single registry; realizations attach
as `/`-suffixes); the site segment may refine to tier-level IDs (`boundary.block.output`,
`internal.attn-weights`) — stable metadata names; cells keep explicit per-family paths:

```python
@cell("gen_steering", family="gpt2", backend="vllm_async",
      footprint=[
        "write/boundary/step/replacement",
        "step/bounded",
        "injection",                 # meta-constant direction → write
        "loop-carried",              # per-step rows.append (a distinct edge from accumulation)
        "live-out",
      ])
```

**Completeness, restated:** the method tier is complete when (a) its programs' footprints
jointly cover every L2 entry any cataloged method needs — the gap between "needed by the
catalog" and "exercised by a cell" IS the roadmap, mechanically — AND (b) every edge type and
every transformation is exercised by at least one cell. (b) is the language-level requirement:
it is what makes the gen-steering cell "the step-lift transformation, verified" rather than just
another method.

### 3.6 Context — orthogonal to all levels — composition (∧), the failure-kind taxonomy, attribution

`family × backend × engine-config × parallelism × workload-regime` is the environment a program
runs in, not a level. **Engine mode (sync/async) is an explicit context coordinate** (barrier and
session statuses differ by it). **The engine memory model is a second explicit context
coordinate**: HF allocates fresh storage per forward (crossed values are de-facto snapshots);
vLLM reuses activation/KV buffers in place (crossed values alias live storage). This one
coordinate selects two realizations and produces a notable failure asymmetry — its **write face**
is the in-place-vs-replacement split (in-place *raises* on vLLM, loud, while whole-tuple
replacement works) and its **read face**
is the alias-vs-snapshot split (an un-cloned read *silently decays* — measured ref-vs-clone
divergence 64.6 / 1013.8, the clone-on-save inference-tensor protection — so the snapshot
realization, §3.3, is required and nnsight applies it automatically). The engine protects writes loudly and reads not at
all, which is why the read face needed an automatic fix. Every level has a *status in a context*;
statuses compose upward — and the composition operator is now defined:

- **Status order (worse = more severe):**
  `SUPPORTED < SUPPORTED_DEGRADED < UNSUPPORTED_BY_CONSTRUCTION < ERROR < HANG < SILENTLY_WRONG`.
- **∧ = max-severity:** the predicted status of a method in a context is the *worst* measured
  status among its footprint's L2 entries in that context
  (`SUPPORTED ∧ SUPPORTED_DEGRADED = SUPPORTED_DEGRADED`).
- **Per-realization:** a footprint names the realization the cell actually uses, so the lookup
  is per-realization — `write/.../replacement` composes against the replacement row (SUPPORTED
  on vLLM), never against "write in general". "Some realization exists" is a *recipe* statement,
  not a composition input.
- **Per-context:** engine mode is a context coordinate, so there is no merging problem — a
  barrier-using method inherits ERROR in `vllm_async` and SILENTLY_WRONG in `vllm_sync`, as two
  cells.
- **UNTESTED inputs:** any footprint entry with no measured row makes the prediction
  `UNDERIVABLE(missing: <entry>)` — never a guess. The UNDERIVABLE set is the probe queue
  generator (§3.7).

Failures classify into seven kinds. The taxonomy is now a **decision procedure** over the L2
coordinates (§3.4's membership rule): vary one coordinate of the failing entry and see what
changes — same entry, one realization red → realization-unsupported; all realizations red →
op/edge-unsupported; name missing → site-absent; name exists but red denotation →
denotation-mismatch.

| failure kind | level (varying coordinate) | measured example |
|---|---|---|
| operation unsupported | L0 × context | grad on vLLM (inference mode, no autograd) |
| site absent | L1 × context | attention weights have no denotation under paged/flash attention |
| denotation mismatch | L1 × context | vLLM fused residual: name exists, means `(hidden, residual)` whose sum is the stream, so a plain read is silently wrong |
| realization unsupported | L1.5 coordinate × context | in-place write raises while whole-tuple replacement works; `lm_head.forward` guarded so unembed uses the weight matmul |
| edge unsupported | L2 edge × context | the vLLM frontier: loop-carried saves dropped under unbounded iteration; fork/join sharing broken by the barrier; cross-region session flow absent; staging replay unserializable |
| mode unsupported | region parameter × context | scan (mode=fake) dies in input prep on vLLM |
| model-side law failure (formerly "regime effect") | context alone — a lifting law fails for the model itself | batched GPT-2 absolute positions: no primitive involved — the dataset-lift law (§3.7) is invalid for absolute-position families |

When a method cell's measured status disagrees with its ∧-prediction, attribute three ways:

- **model-side law failure** — the scientist's lift was invalid for this model
  (absolute positions under dataset-lift). Recorded as a dated finding with
  `attribution: model`; it does NOT impeach the entry statuses or ∧.
- **implementation-side composition failure** — footprint entries interact through shared engine
  state (the upstream saves-clobbering class). Recorded `attribution: implementation`; generates
  a composition cell (the pair becomes a permanent regression row).
- **numerics** — bf16 near-ties; the dtype control decides (the `disambiguate_precision` fp32
  rerun, validated where the activation patch matches HF at fp32 but flips a bf16 near-tie,
  already implements this) → `SUPPORTED_DEGRADED`, `attribution: numerics`.

The model-side-law-failure row is why the attribution taxonomy exists: it is the class
that does NOT decompose through the levels, and the model makes it an explicit, interesting
category — with a definition (a named law failing, attributed to the model) instead of a vibe.

### 3.7 How the tiers (§2) use the model — micro checks entries, methods check laws

- **Micro tier = entry-checking:** measure Levels 0–2 per context — data-op support, site
  existence + denotation + writability, realization viability, **edge viability** (the
  cross-edge movements of §3.4 — empirically the rows that carry the frontier). Small (~a dozen
  rows per backend), and the right surface to version-stamp — the primitive-status map is the
  version-sensitive artifact, not every cell. **The UNDERIVABLE set (§3.6) is the probe queue:**
  the footprint entries blocking ∧-derivations are exactly what the micro tier probes next.
- **Method tier = law-checking.** ∧-derivation is only an *a priori* prediction; it silently
  assumes footprint entries compose independently. The transformations' **laws** are that
  assumption made explicit — method cells test laws; micro probes test entries:

  | law | claim | tested by | measured so far |
  |---|---|---|---|
  | step-lift | a per-forward intervention stays valid per step | base cell vs step-lifted cell, SAME backend | no direct test yet (base-vs-lifted comparison queued); the generation-time steering composition result (per-step replacement write inside bounded iteration holds on vLLM exactly) supports it only indirectly — it measured the lifted cell's cross-backend agreement, which is the composition row's confirmation |
  | dataset-lift | batched ≡ sequential per-prompt | batched-invoke cell vs sequential-traces cell | FAILS model-side for absolute-position families (batched GPT-2 positions) |
  | sweep-exchange | sweeping addresses inside one run ≡ one run per address (non-interacting reads) | multi-layer cell vs per-layer cells | untested as a named law (logit-lens cells implicitly assume it) |
  | composition | independent footprint entries compose (∧ is sound) | any method cell vs its ∧-prediction | one confirmation (the generation-time steering composition holds on vLLM exactly); known counterexamples upstream where entries share implementation state (nnsight batched-multitoken saves clobbering; PP iteration hang) |

  A method cell's verdict protocol: `predicted = ∧(footprint, measured map)`; run; compare.
  Agreement confirms both the entry statuses and the law instance ("statuses compose upward",
  confirmed at method tier by the generation-time steering composition result). Disagreement is a
  finding in itself and triggers the
  three-way attribution (§3.6); scoring against the stored baseline run surfaces it (§12.11).
- When an upstream fix lands, the micro-tier row flips first and every dependent method cell flips
  with it — one cause, reported once.

### 3.8 The complete component list per level (traverse summary, 2026-06-12)

The full 75-row primitive traverse of nnsight's user-facing surface — with `file:line` evidence,
per-row inventory status, and the disposition of every row not yet measured — lives in
`drafts/design-revision-2026-06-12.md` Part 1. The compact normative answer to "what is the
complete component list per level":

| level | complete component list |
|---|---|
| **L0 data primitives** | read · write · grad (closed by the boundary-crossing criterion, §3.1) |
| **L0 control quantifiers** | run (region; params steps=N, mode=fake; truncation `stop()`) · step · sweep · dataset · adaptive · run DAG · (sync/barrier) |
| **residue** | staging (`edit`; replay + export/import persistence) |
| **L1 address tiers** | engine (`logits`, `samples`, `tracer.result`, `generator.output`, `streamer.output`) · boundary (`.output`/`.input`/`.inputs`) · internal (`.source.<op>`, incl. nested) · derived (head/neuron/position + subspace/direction) · gradient (`.grad`) |
| **L1.5 realizations** | per element, the §3.3 table (write ×3 · meta-compute ×2 · step ×3 · dataset ×2 · run↔run transfer ×4 · residual read ×2 · read/live-out value semantics: alias/snapshot · read-before-write clone-first · live-out transport ×3) |
| **L2 entries** | generated: (data ops + edges) × address tiers × scope positions, filtered to footprint-named combinations (§3.4); edges classified observation / rewiring / transplant / injection / accumulation / derivative |
| **L3 methodologies** | the registry (§4), each = base program × transformations (step-lift, dataset-lift, aggregation, linearization, amortization) |
| **meta-level (not in the language)** | COMPUTE (trace body is real Python; measured realization rows: aux compute needs `no_grad` on vLLM, and the guarded `lm_head` forces the weight matmul) · plain `if`/`for` · `save` (= the live-out edge) · harness/address-space machinery (`rename=`, enumeration, device mgmt) |
| **out-of-scope v1** | NDIF plane (remote/session-bundling/non-blocking/`tracer.local`/code shipping — deferred by the v1-scope decision) · deprecated iteration forms · non-greedy sampling (breaks the determinism criterion) · non-LM model classes (the v1-scope decision is causal-LM-only; the §6 model-type axis reserves the slot) |

Maintained per-context statuses for every inventoried component live ONLY in
`interp-methods-catalog.md` (single copy); rows added 2026-06-12 from the traverse are all
**UNTESTED** — no measured status is ever invented.

## 4. Methodology registry — Level-3 programs (seed, not ceiling)

A **living registry with a fixed schema**: seeded from the nnsight tutorials, extended from the
literature; adding a motif = one registry entry, never a harness change.

Seeded (from website tutorials): logit lens · tuned lens · diffusion lens · activation patching /
causal tracing · attribution patching · DAS / interchange interventions · steering / ActAdd ·
ablation · SAE extract/steer · dictionary learning (SAE *training*) · linear probing · function
vectors · LoRA / edit · attention / per-head · DLA · activation harvesting.

Backlog (literature, additive later): path/edge patching · attention knockout · EAP/ACDC ·
patchscopes · future lens · SAE family (gated/JumpReLU/top-k/transcoders/crosscoders) · steering
family (CAA/ITI/RepE) · sparse probing / CCS · integrated gradients.

**Shared vocabulary:** methodology descriptions use the pinned CausaLab protocol vocabulary in
`isb/causalab_vocabulary.json`. `isb/protocol.py` holds the methodology templates;
`isb/methodologies/requirements.py` specializes case requirements from effective parameters.
Subspace addresses remain derived-tier Level-1 citizens (§3.2). See
`causalab-portability-audit.md` for the current protocol/engine alignment and source-check command.

## 5. Context — execution regimes (how methodologies get run; the "dataset" distribution)

- **Interactive probe** — 1 trace, 1 prompt (notebook shape)
- **Batched analysis** — 1 motif × N prompts (patching/probing over a dataset)
- **Generation-time intervention** — steering across a multi-token decode (serving shape)
- **Bulk harvesting** — CACHE-many × large corpus, throughput-bound (SAE data collection);
  implemented as the `offline` load pattern (§12.17)
- **Multi-tenant / concurrent** — many independent traces vs one engine (nnsight-serve / NDIF);
  implemented as the closed-loop `concurrent` and the `open` load patterns (§12.17)

Regimes are context (§3.6), not protocol semantics — a regime can change *verdicts* (the batched
absolute-position model-side law failure, formerly "regime effect"), which is why each regime
is oracle-checked in its own regime.
The regime axis exercises the **engine axis** + concurrency — where vLLM should win and HF should
struggle.

## 6. Context — sweep matrix (system under test = the OSDI three axes as config)

- **Backend (engine axis)**: **v1 = HF Transformers · vLLM-async** (vLLM-sync + NDIF remote deferred)
- **Parallelism (distribution axis)**: single-GPU · TP=2/4/8 · PP · multi-node
- **Engine config (optimization axis)**: enforce_eager vs CUDA graphs · prefix-cache on/off
- **Model type**: causal-LM · diffusion · vision-language  *(first-class axis — "types")*
- **Architecture / scale**: GPT-2 → Llama/Qwen/Gemma/Mistral (7–9B) → 70B → MoE/frontier;
  deliberately include **non-standard module names** to prove the Resolver isn't hardcoded.

## 7. Harness — the spec → resolver → builder → runner → oracle → reporter pipeline

Historical proposal. The current independent-backend execution contract is defined in §12.1
and §12.13; this section preserves the earlier design discussion.

> **SUPERSEDED by §12** (same supersession as §11 — the Resolver/builder stages were dropped; the
> runner → oracle → reporter tail survives in §12.3). Kept for history.

```
Workload spec  (family-INDEPENDENT — the portable, citable "dataset")
    motif + params: logical selectors, scope, prompts/dataset, gen length, aux
        │
        ▼
Resolver  (per type→family — THE ONLY model-aware code)
    logical selector  →  set of (module_ref, tensor_slice|None, access_kind)
        │
        ▼
Builder   (family-INDEPENDENT — compiles spec → nnsight trace closure)
        │
        ▼
Runner    (instantiate SUT on backend; warmup; timed trials; failure-tolerant — record
           "unsupported" structurally, never crash the sweep)
        │
        ▼
Oracle    (compare vs HF-eager reference / golden values, within tolerance)
        │
        ▼
Reporter  (parquet/json → tables, plots, coverage matrix, regression diff)
```

### 7.1 The Resolver decouple (load-bearing decision)

- **Invariant:** family knowledge lives *only* in the Resolver. Motif builders speak *only* the
  logical vocabulary and never see a concrete path — a builder referencing `transformer.h` is a
  bug *by construction*. This makes "don't hardcode to GPT-2/Llama" structurally impossible to
  violate, not a review-time discipline.
- **Two levels:** `type → family`. *Type* fixes which vocabulary exists (causal-LM:
  layers/attn/mlp/residual/heads/unembed; diffusion: down/mid/up blocks + timestep; VLM:
  vision tower / connector / LM). *Family* fixes the concrete binding.
- **Resolution tiers** (a binding is `(module_ref, slice|None, access_kind)`). Vocabulary spans
  all tiers; v1 build/expectation differs per tier (see the Resolver-vocabulary-resolution decision):
  - **(a) block-level** (`residual_{pre,post}`, `attn_out`, `mlp_out`) — `module.output` directly;
    mechanical from tree + config. *Portable, perf workhorse.*
  - **(b) sub-block** (`head[h]`, `neuron[j]`) — config-driven reshape/slice of a module
    output/input (`attn.output[0].view(B,S,n_heads,head_dim)`; `mlp.act.output[...,j]`); needs
    `config.{num_attention_heads, head_dim, num_key_value_heads (GQA), intermediate_size}`. **No
    `.source`.** *Portable, perf workhorse.* nnsight idiom: `docs/patterns/per-head-attention.md`.
  - **(c) intermediate-op** (`attn_weights`, pre-softmax scores) — needs `.source.<op>` (op name
    differs per family, e.g. `attention_interface_0`) **+ `attn_implementation="eager"`**.
    Attention weights do **not** materialize under SDPA/FlashAttention → **cannot exist on vLLM**.
    v1: implemented **HF-only as frontier markers**. nnsight idiom:
    `docs/patterns/attention-patterns.md`.
  - **runtime/engine** (`logits`, `sampled_token`) — backend-specific, not family-specific.
- **Capability declaration → coverage matrix for free.** Each adapter (and backend) declares which
  logical selectors it can realize; unrealizable = structured `unsupported`. That declaration *is*
  the OSDI gap map.
- **Borrow, don't reinvent:** adopt/align **pyvene's component vocabulary** (`block_output`,
  `mlp_output`, `head_attention_value_output`, …) and its `type_to_module_mapping` /
  `type_to_dimension_mapping` approach. Where nnsight later ships a canonical view, the Resolver
  *wraps* it (so we test nnsight's abstraction) and only adds sub-block/source/type tiers on top.

### 7.2 Harness shape — borrow causalab

causalab already solved "declarative spec + config-group sweep + per-task/per-model decouple +
analysis-DAG with artifact deps" — for *faithfulness*. Adopt its proven shape (Hydra config groups
`task/model/analysis/runners`, agent/skill-driven runner) and **swap the metric layer from
faithfulness → systems**. Our config groups ≈ `workload / model / backend / metric`.

## 8. Metrics & deliverables

### 8.1 Applicability map (PRIMARY deliverable)

Current reporting policy (2026-09-15): execution and numerical validation are separate.
Report timings with validation state by default. Unvalidated results and numerical mismatches
remain eligible for performance comparison. Exclude a case only when execution failed or
evidence establishes a workload-contract violation; retain its diagnostic measurements.
Comparisons also require matching workloads and suitable hardware/configuration context.
Reference absence, weak effect guards, and incompatible reference provenance leave correctness
unresolved and do not block report generation. Strict mode checks execution failures, rather
than numerical thresholds. Numerical differences alone, including persistent differences at
matched precision, cannot establish an incorrect intervention. This policy supersedes older
oracle-as-correctness claims elsewhere in this document and historical findings.

Output comparison is low priority until it is refactored as a whole (2026-10-21): the scorer
(`isb/jobs/score.py`), the oracle metrics
(`isb/oracle/`) and `scripts/row_diff.py`. Inference forward passes are not deterministic, so the
same code scores differently between runs, and deterministic forward passes are deferred. Until
the refactor these tools are diagnostics: reviews raise no findings about them and other changes
do not extend them.

Validation is artifact-only where possible and can be rerun independently. Preserve numerical
metrics as diagnostics. Future direct checks should establish intervention location, scope and
consumption; token replay should preserve intervention and cache history. Those stronger checks
are separate work and are not prerequisites for publishing measurements.

For each (workload × backend × config), a multi-valued state — the user guideline:

| State | Meaning | Detected by |
|---|---|---|
| `SUPPORTED` | runs, matches HF reference within tolerance | oracle pass |
| `SUPPORTED_DEGRADED` | in older reports, which the manager still renders: the numerical check passed at control precision | never assigned by the scorer |
| `ERROR` | raises a clear, catchable error (user gets a signal) | exception captured |
| `NUMERICAL_MISMATCH` | runs; correctness unresolved; performance remains eligible | numerical thresholds exceeded |
| `INVALID_OUTPUT` | diagnostic timing only | output shape, emptiness or finiteness violation, or a failed timed check (§12.13) |
| `HANG` | deadlocks | timeout |
| `UNSUPPORTED_BY_CONSTRUCTION` | value can't exist (flash-attn attention patterns) | declared + confirmed |

`SILENTLY_WRONG` remains a historical/direct-probe label; numerical comparison never emits it.
Historical reports keep their original evidence and can be rescored without rerunning models.
`SUPPORTED` means the stated numerical checks passed, rather than a proof of semantic correctness.

### 8.2 Performance

End-to-end latency · throughput (tok/s, traces/s, prompts/s) · peak GPU memory · **overhead vs
no-intervention baseline** (per backend) · **overhead vs raw-PyTorch-hooks baseline** (HF only —
the existing micro-benchmark is the Micro-tier floor) · **transfer volume** (remote, later) ·
time-to-first-save.

### 8.3 Correctness

(1) execution and output-contract status; (2) cross-backend numerical diagnostics;
(3) independent validation evidence when available. Numerical differences and regression
threshold failures require investigation; they do not establish incorrect execution.

## 9. Cross-cutting concerns

- Baselines: no-intervention generation (per backend) + raw-hooks (HF).
- Determinism: seeds, warmup, repeated trials, cold-vs-warm (model-load excluded by default).
- Tiered run profiles: GPT-2/CPU **smoke tier** for CI vs full **A100 tier**; the full cartesian
  product is huge — log any truncation/sampling, never silently cap coverage.
- Resource teardown: tear down GPU workers / vLLM procs between sweep cells; verify no orphans.

## 10. Open forks / decision log

| Decision | Options | Lean | Status |
|---|---|---|---|
| Spec form | data / code / **hybrid** | hybrid: spec=data, builder=code, profile=data (see §11.1) | **DECIDED** |
| v1 scope | — | causal-LM, Method+some Macro; **backends = HF + vLLM-async only**; training & diffusion/VLM & vLLM-sync/NDIF additive later | **DECIDED** |
| Resolver vocab resolution | (a)/(b)/(c) | **vocabulary spans all of (a/b/c)**; v1 *portable+perf* addressing = (a)+(b); (c) implemented **HF-eager-only as frontier markers** (run on vLLM expecting ERROR/UNSUPPORTED, verified) | **DECIDED** |
| Correctness goal | coverage-only vs +equivalence | **+equivalence — LOAD-BEARING**: it's the only `SILENTLY_WRONG` detector (§8.1), not just the OSDI claim | **DECIDED** |
| Adopt pyvene vocab + causalab harness shape | yes / build fresh | adopt: pyvene names→`FamilyProfile`; causalab Hydra config groups (§11.10) | **SUPERSEDED 2026-08-26** (never implemented; both were removed by causalab PR #20) |
| Intervention description | ad hoc params / causalab vocabulary | **CausaLab-aligned `InterventionSpec` metadata**, separate from `ExecutionRegime` and case parameters; it indexes and describes explicit cells. CausaLab owns its scientific metrics, document/artifact identities, workflows, and `Backend` | **IMPLEMENTED; current ownership in §12.13** |
| Repo name | provisional `interp-serve-bench` | finalize later (avoid "InterpBench") | open |

---

## 11. Detailed design — Workload spec + Resolver interface

> **SUPERSEDED by §12 (2026-06-06).** The Resolver / FamilyProfile / Binding / predict /
> BackendCtx abstraction below was built and shown to be the wrong tool for a *benchmark*:
> it bakes in nnsight's "one trace runs everywhere" thesis, which is the very thing the
> benchmark must *measure*, not assume — and it leaked at every backend quirk (no_grad,
> lm_head guard, flat buffer, vocab padding) in a single motif. Kept for history; the live
> design is §12. Original text follows.

This is the load-bearing interface. It resolves the **spec-form decision (hybrid)** and the
**pyvene/causalab-adoption decision** concretely.

### 11.1 Three artifacts — the data/code split (spec form = hybrid)

| Artifact | Form | Who owns family knowledge | Analogy |
|---|---|---|---|
| **Workload spec** | DATA (YAML → validated dataclass) | none (logical only) | pyvene `IntervenableConfig`; causalab task/analysis YAML |
| **Motif builder** | CODE (registered fn) | none (consumes resolved bindings) | pyvene intervention type; causalab analysis |
| **Family / Backend profile** | DATA (declarative map) | **all of it** | pyvene `type_to_module_mapping` |

Invariant restated structurally: only **profiles** name concrete paths. Specs and builders speak
the logical vocabulary; a builder that types `transformer.h` cannot pass review *because it has no
way to obtain that string* — it only ever receives `Binding`s.

### 11.2 Workload spec schema (the "dataset" unit)

```python
# isb/spec/schema.py  — pydantic for validation; serialized as YAML on disk
class Selector(BaseModel):
    target: TargetKind                       # logical target (see 11.3)
    scope:  Scope = "all"                    # "all" | [int,…] | {start,stop,step} | {fraction}
    head:   int | Literal["all"] | list[int] | None = None     # tier (b)
    neuron: int | Literal["all"] | list[int] | None = None     # tier (b)
    position: int | Literal["last","all"] | list[int] = "all"
    access: AccessKind = "read"              # read|write_replace|write_inplace|cache|grad

class Workload(BaseModel):
    id: str
    motif: str                               # registered builder id
    tier: Literal["micro","method","macro"]
    profile: WorkloadProfile                 # interactive|batched|generation|harvesting|concurrent
    selectors: list[Selector]
    aux: list[AuxSpec] = []                  # unembed | sae | probe  (frozen|trainable)
    inputs: Inputs                           # single|list|dataset; pairs(counterfactual); chat
    generation: Generation = Generation()    # new_tokens (0=forward); per_step
    params: dict = {}                        # motif-specific knobs
    expect: dict[str, AppState] = {}         # per-backend expected state; missing ⇒ predicted (11.6)
```

### 11.3 Logical target vocabulary (causal-LM; pyvene-aligned)

| Logical target | Tier | pyvene name | nnsight access (resolved) |
|---|---|---|---|
| `block.output` / `block.input` | a | `block_output/input` | `block.output[0]` (residual stream) |
| `attn.output` | a | `attention_output` | `attn.output[0]` |
| `mlp.output` | a | `mlp_output` | `mlp.output` |
| `attn.head_value[h]` | b | `head_attention_value_output` | reshape `o_proj/c_proj` **input** → slice head |
| `mlp.neuron[j]` | b | `mlp_activation` | slice `mlp.act.output` / `down_proj.input` |
| `attn.weights` | c | — | `attn.source.<op>.output[1]` (**eager only**) |
| `logits` / `sampled_token` | runtime | — | backend hookable property |

### 11.4 FamilyProfile (DATA) — same spec, different binding

```python
GPT2 = FamilyProfile(type="causal_lm", family="gpt2",
  paths={"block":"transformer.h.{i}", "attn":"transformer.h.{i}.attn",
         "attn_oproj":"transformer.h.{i}.attn.c_proj", "mlp":"transformer.h.{i}.mlp",
         "mlp_act":"transformer.h.{i}.mlp.act",
         "final_norm":"transformer.ln_f", "unembed":"lm_head"},
  output_index={"block":0, "attn":0, "mlp":None},          # tuple-output handling
  dims={"n_heads":"n_head","head_dim":None,"n_kv_heads":"n_head","ffn":"n_inner"},
  caps={"block.output","attn.output","attn.head_value","mlp.output","mlp.neuron",
        "attn.weights","logits"})

LLAMA = FamilyProfile(type="causal_lm", family="llama",
  paths={"block":"model.layers.{i}", "attn":"model.layers.{i}.self_attn",
         "attn_oproj":"model.layers.{i}.self_attn.o_proj", "mlp":"model.layers.{i}.mlp",
         "mlp_down":"model.layers.{i}.mlp.down_proj",
         "final_norm":"model.norm", "unembed":"lm_head"},
  output_index={"block":0, "attn":0, "mlp":None},
  dims={"n_heads":"num_attention_heads","head_dim":"head_dim",
        "n_kv_heads":"num_key_value_heads","ffn":"intermediate_size"},   # GQA-aware
  caps={…})

# Non-standard names MUST be a profile-only change (proves no hardcoding):
WEIRD = FamilyProfile(family="myllm",
  paths={"block":"decoder_blocks.{i}", …, "unembed":"output_projection"}, …)
```

### 11.5 Resolver interface (the ONLY model-aware code; shared, profile-parameterized)

```python
@dataclass
class Binding:
    site_id: str                 # stable label, e.g. "L9.attn.head_value[4]"
    module: Envoy                # resolved nnsight envoy
    output_index: int | None     # tuple index (0 for block/attn; None for mlp)
    reshape: tuple | None        # e.g. (B,S,n_heads,head_dim) for per-head
    index: tuple | None          # slice into reshaped tensor (head/neuron/position)
    access: AccessKind

class Resolver:
    def __init__(self, profile: FamilyProfile, model): ...
    def capabilities(self) -> set[str]: return self.profile.caps
    def resolve(self, sel: Selector) -> list[Binding]:
        if sel.target not in self.profile.caps:
            raise Unsupported(sel.target)                 # → predicted UNSUPPORTED state
        layers = self._scope_to_layers(sel.scope)         # all|list|range|fraction → [i,…]
        return [self._bind(sel, i) for i in layers]       # reshape/slice math from profile.dims
```

The slice/reshape math (per-head, per-neuron, GQA) lives **once** in `_bind`, reading head/ffn
dims by name from `profile.dims`. Adding a family = a new profile entry, never new code.

### 11.6 BackendProfile + applicability prediction (the map, computed a priori)

```python
HF         = BackendProfile("hf", caps=ALL | {"grad","write_inplace","source","attn.weights"})
VLLM_ASYNC = BackendProfile("vllm_async",
    caps={"block.output","attn.output","attn.head_value","mlp.output","mlp.neuron",
          "logits","sampled_token","write_replace","write_inplace"})   # no source/grad/weights

def predict(wl: Workload, fam: FamilyProfile, be: BackendProfile) -> AppState:
    need = motif_requires(wl.motif) | {s.target for s in wl.selectors} \
                                    | {s.access for s in wl.selectors}
    have = fam.caps & be.caps
    return SUPPORTED if need <= have else UNSUPPORTED_BY_CONSTRUCTION
```

`predict` gives the *a priori* cell; the runner then **empirically verifies** it (11.8) and flags
any disagreement (esp. predicted-SUPPORTED but oracle says `SILENTLY_WRONG`, or predicted-ERROR but
actually `SILENTLY_WRONG`).

### 11.7 Motif builder interface (family-independent)

```python
@motif("logit_lens", requires={"cache","aux"})
def logit_lens(wl, R: Resolver, model):
    sites = R.resolve(wl.selectors[0])                    # block.output across scope
    norm  = R.resolve_one("final_norm"); W = R.resolve_one("unembed")
    def program(tracer):
        out = {}
        for s in sites:
            h = read(s)                                   # helper: module.output[idx][…,pos]
            out[s.site_id] = save(apply(W, apply(norm, h)).softmax(-1))   # aux: family-independent
        return out
    return program
```

`read(binding)` / `write(binding, val)` are shared helpers translating a `Binding` into nnsight
access (`.output[idx]`, `.view(reshape)`, slice). Builders never see a path.

### 11.8 Verification flow (per workload × model × backend cell)

```
predicted = predict(wl, fam, be)
if predicted == UNSUPPORTED_BY_CONSTRUCTION and not run_negatives:   record predicted; next
try:      result = run(build(wl, Resolver(fam, model)), timeout)
except CleanError as e:   actual = ERROR(type(e))
except Timeout:           actual = HANG
else:
    ref    = oracle.reference(wl, model)          # HF-eager, matched dtype
    actual = SUPPORTED if equiv(result, ref, tol) else SILENTLY_WRONG
    if forced_deopt(be, wl):  actual = SUPPORTED_DEGRADED
record(cell, predicted, expected=wl.expect.get(be.name, predicted), actual, perf)
```

### 11.9 Worked examples (across tiers, with expected applicability)

```yaml
# logit_lens — tier a, read, forward-only → SUPPORTED on both
id: logit_lens.all_layers
motif: logit_lens
tier: method ; profile: interactive
selectors: [{target: block.output, scope: all, position: last, access: read}]
aux: [{kind: unembed}]
inputs: {kind: single, prompts: ["The Eiffel Tower is in"]}
generation: {new_tokens: 0}
---
# per-head patching (IOI) — tier b, write_replace, cross-prompt → SUPPORTED on both
id: head_patch.ioi
motif: head_patching
tier: method ; profile: batched
selectors: [{target: attn.head_value, scope: [9,10,11], head: all, access: write_replace}]
inputs: {kind: list, pairs: true, prompts: [...clean/corrupted...]}
params: {metric: logit_diff}
---
# attention-pattern read — tier c FRONTIER MARKER
id: attn_pattern.read
motif: attention_pattern
tier: method ; profile: interactive
selectors: [{target: attn.weights, scope: all, access: read}]
inputs: {kind: single, prompts: ["The cat sat on the"]}
expect: {hf: SUPPORTED, vllm_async: UNSUPPORTED_BY_CONSTRUCTION}   # flash-attn: no weights tensor
```

### 11.10 Package + config-group layout (causalab-aligned)

```
isb/
  spec/       # Workload/Selector dataclasses + YAML loader            (data schema)
  resolve/    # FamilyProfile, BackendProfile, Resolver, Binding, predict()
  motifs/     # registered builders (logit_lens, head_patching, …)     (family-independent)
  backends/   # SUT instantiation: hf, vllm_async
  runner/     # sweep dispatch, warmup, timed trials, failure-tolerant exec (11.8)
  oracle/     # HF-eager reference + tolerance equivalence
  report/     # applicability map + perf tables + plots
  configs/
    workload/ model/ backend/ family/ runners/    # Hydra config groups; runner = a sweep preset
```

**Spec form → hybrid (resolved):** spec=data, builder=code, profile=data.
**pyvene/causalab adoption → adopt (resolved):** vocabulary aligned to pyvene component names + `type_to_module_mapping`
(`FamilyProfile`); harness uses causalab's Hydra config-group shape (`workload/model/backend`).

---

## 12. Architecture (LIVE) — fixed per-cell methodologies

Supersedes §11. The benchmark serves **benchmark maintainers**, not arbitrary users, so the
model/family set is **curated and finite** — we never face an unknown architecture and therefore
do not need a general addressing abstraction (no `Resolver`, no `FamilyProfile`, no
`StandardizedTransformer`, no `predict`/caps). A cell is honestly specific, by design.

### 12.1 The matrix

The benchmark is a matrix of **cells**, one per `(methodology, family, backend [, variant])`. A
benchmark case is indexed as `InterventionSpec × TaskSpec × ExecutionRegime × family × backend`;
the cell remains the executable program and unit of failure. It is a small, explicit function —
readable top-to-bottom — that writes the real intervention code for that exact combination.

```python
@cell("logit_lens", family="gpt2", backend="hf")
def _(be, model, prompt):
    with be.trace(model, prompt) as t:
        rows = [model.lm_head(model.transformer.ln_f(blk.output[0]))
                for blk in model.transformer.h]
        saved = be.save(be.stack([be.last(r) for r in rows]))
    return be.collect(t, saved)
```

- **Family** is a real row dimension, but handled by *writing the cell*, not by abstraction. The
  Llama cell says `model.model.layers`; the GPT-2 cell says `model.transformer.h`. That is correct
  explicit code, not the hidden-hardcoding the project rule forbids (which is *general* code that
  secretly works for one convention). Cells still read real runtime state.
- **Backend** is the real divergence axis (vLLM ≠ HF). It shows up as separate cells
  (`backend="hf"` vs `backend="vllm_async"`) — explicit, where you can read the `no_grad` /
  weight-matmul / flat-buffer specifics.
- **Variants** (layers touched, overhead, idiomatic-vs-portable unembed) = params or sibling cells.
- **Protocol semantics are metadata.** `isb/protocol.py` adopts the shared CausaLab names for data
  roles, components, reads/writes, mechanisms, position frames, featurizers, and capabilities.
  `TaskSpec` holds a label and author-supplied `params`. The methodology template declares which
  parameters express semantics and which select realization spelling, such as in-place vs
  replacement. Templates stay in a torch-free module so independent host-side job preparation
  can load specs without loading model implementations.
  `isb/causalab_vocabulary.json` pins the current upstream vocabulary and source checksums;
  `scripts/check_causalab_alignment.py` verifies them against an upstream checkout. Component
  requirements distinguish touched components from write targets, using CausaLab's engine
  capability spelling. The vocabulary covers more sites than the implemented benchmark cells.
- **Requirements belong to the concrete case.** Methodology descriptors are templates. Registered
  case-description functions beside the methodology implementations consume already-bound params
  and specialize the template. They declare no alternate parameter defaults. DAS apply (`train=0`)
  records a gradient-free case; training records gradients. Custom methodologies can supply their
  own case-description function; without one, the template remains explicitly template-level.
  Descriptions are metadata and never select a backend or predict an execution verdict.
  Protocol metadata must never construct intervention programs; explicit cells own execution.
- **Execution regimes are orthogonal.** `ExecutionRegime` owns inputs, interactive/batched/
  generation shape, decode length, and aggregation. A protocol case can be exercised under
  multiple regimes.

- **Configuration ownership is explicit.** Authoring specs are editable. Saved coordinates and
  effective-call records are detached snapshots. Every cell invocation receives fresh nested
  parameter values, including dataset defaults, baseline and effect parameters. Signature binding
  and trial configuration copies run before the measured interval. The frozen Docker experiment
  is the authoritative submitted recipe.
- **Metadata coverage is explicit.** Built-in methods require descriptors. Custom methods supply
  an `InterventionSpec` or a nonempty `protocol_absence_reason`. The latter produces an
  `undescribed` coverage record with its reason; described cases record `described` coverage.
  This policy is checked at construction and job preparation. Coverage and backend execution
  verdicts are separate attributes.

Authoring API: `CellConfig(regimes=...)` and `TaskSpec(label, params)`; `(params, label)` task
tuples remain an authoring convenience. The old `Workload` alias, `workloads` property, and task
tuple iterator are retired together. Historical file formats are unsupported; experiments can
be rerun to produce current artifacts.

Docker integration: the host freezes resolved specs and inputs through `isb/jobs/contract.py`.
Its file contract (version 3, `isb/jobs/schema.py`) stores `regimes`, `{label, params}` tasks, the
protocol template, and explicit absence reason. Readers also accept version 2 and retain its saved
template and coverage reason. Restoration uses the frozen descriptor, independent of today's protocol table.
The shared executor accepts a backend, interface, and provenance supplied by the container's
entrypoint; lazy sweep exports keep host spec loading independent of torch/nnsight imports.
- **Reuse emerges bottom-up:** when two cells are structurally identical except module names,
  extract a `lens_core(be, blocks, norm, head, ...)` helper they both call with their *own*
  explicit modules. The helper never tries to be universal; the maintainer wires it per cell.
  Do not pre-build it.

### 12.2 Failure model & the per-family control

HF-of-the-same-family is the **control / oracle**. The interesting signal is the **backend-vs-HF
delta within a family**:

| HF (control) | vLLM | meaning |
|---|---|---|
| ✅ | ✅ | portable |
| ✅ | ✗ | **backend bug in vLLM's <family> path** (e.g. vLLM-Llama impl bug) |
| ✗ (HF-other-family ✅) | — | **family-specific architecture quirk** |
| ✗ across families | — | methodology-level issue |

**Consequence:** the oracle reference is per-`(methodology, family)` — the vLLM-Llama cell is
compared against **HF-Llama**, never against GPT-2. `family` is a *grouping key* in the runner,
not an abstraction in the code.

**Parallelism divergences are findings to classify, default-owned by nnsight (CORE RULE).** A separate
axis from the HF-vs-vLLM correctness above is **parallelism-equivalence**: a run with
`--comparison equivalence` scores a multi-GPU backend config (`nnsight-vllm/0-8-1/tp2`,
`nnsight-vllm/0-8-1/tp4`) against the single-GPU config named by `--reference`
(`nnsight-vllm/0-8-1`). The `parallel` suite holds the cases, the comparison axis and both the
single-GPU and multi-GPU configs (§12.16); until 2026-09-09 the flags were
`bench.py --pp/--tp`. This is the GT2 oracle, emitting `EQUIVALENT` /
`DIVERGENT`, a *different question* from correctness (so it does not reuse `SUPPORTED`/`SILENTLY_WRONG`;
the cell's vs-HF correctness is carried as a separate dimension). The default assumption is that TP/PP
and single-GPU share **the same behavior and the same interface** — identical intervention code runs
identically on 1 and N GPUs. When the benchmark catches a cell that is correct on single-GPU but
`DIVERGENT` under parallelism, that is the benchmark *working*, and the outcome is a **finding to
classify and document, NOT a cell bug to patch**:

- classify it as either **(a)** an interface change users must be made aware of, or **(b)** a translation
  gap nnsight should fix;
- for parallelism-related divergences the **default owner is nnsight (b)** — an interpretability user
  must not have to know or handle the underlying sharding/distribution, so nnsight should make the
  single-GPU interface work transparently under TP/PP. Rewriting the cell to manually work around the
  sharding is the wrong move: it hides the finding and pushes the distribution problem onto users.

Worked example (measured 2026-06-19, Qwen2.5-0.5B under `--tp 2`, env `nnsight-vllm`/`pp-on-dev`): the
steering cell reads its direction as `direction = head.weight[token_id]` — correct single-GPU code
(token `token_id`'s unembed row). Under TP, vLLM **vocab-shards `lm_head`** (`lm_head.weight.shape[0]`
is 151936 at tp=1, **75968** at tp=2) and nnsight exposes the sharded view, so the same index returns a
*shard-local* row on the rank that doesn't own the token — tp=2 steered toward token
`97686 = 75968 + 21718` (the steer token indexed into the second shard). The cell is right; the finding
is an **nnsight TP-transparency gap** (single-row indexing of a vocab-parallel parameter should resolve
to the correct *global* row), to be fixed in nnsight's translation layer — or, failing that, documented
as an interface caveat. This is distinct from a cell using a *known-wrong* read pattern (e.g. the plain
residual on a fused-residual family, §12.7), which IS a suite bug to fix in the cell.

Update (2026-10-21): nnsight 0.8.1 documents the caveat as its interface. "Parameters are not [whole]:
`layer.weight` is this rank's slice", and the logit lens goes through
`model.logits_processor(model.lm_head, norm(h))` (`docs/models/vllm-parallelism.md` at the tag). So
`head.weight` in a cell is off the documented form, the second case above. The cells read the
model's own logits at the documented site (HF `lm_head.output`, vLLM `model.logits`), build the
steering direction before the trace (`isb/methodologies/readout.py`), and keep the weight matmul as
a declared alternative.

### 12.3 What is kept vs dropped from §11

- **Dropped:** `isb/resolve/` (Resolver, FamilyProfile, Binding, read_value, predict), the heavy
  executable `Workload`/`Selector` construction spec, `BackendCtx`.
- **Kept:** the applicability-map output + states (§8.1), the **oracle** (§8.3, now grouped by
  family), the **runner** verify→score→report flow, and the genuinely backend-specific *infra*
  (`be`: open trace, save, collect, last/stack, teardown — HF handle vs vLLM async `output.saves`).
- **Descriptive index:** `InterventionSpec` and `TaskSpec` describe the explicit program using
  CausaLab's vocabulary. Cell functions own site access and trace code.

### 12.4 Layout

Updated 2026-11-11 to the tree after §12.13 to §12.18.

```
isb/
  protocol.py           # CausaLab-aligned, non-executable intervention semantics
  methodologies/
    registry.py         # @cell(methodology, family, backend, realizations=...) -> fn ; lookup
    logit_lens.py ...   # the nnsight cells, one module per methodology
    requirements.py     # case-requirement description hooks
  backends/
    base.py             # the `be` primitive contract: unit lists, FormError
    hf.py vllm_sync.py vllm_async.py   # `be` infra per engine form
  workloads/            # a methodology's rows, data, regimes, effect check; two layer-count sweeps (§12.16)
  models.py suites.py   # registered checkpoints; run recipes (§12.16)
  sweep/spec.py         # CellConfig = InterventionSpec × TaskSpec × ExecutionRegime; instantiate
  sweep/execute.py      # shared cell execution and timing loop
  perf/                 # timing.py, load.py (§12.17), phase_profiler.py (§12.18), microbenchmarks
  jobs/                 # cli, frozen experiments, container launchers, worker, artifact scoring (§12.13)
  oracle/equivalence.py # per-family reference comparison
  constructs/           # construct probes
  manager/              # saved-report browser and HTML export (§12.12)
backends/<system>/      # Dockerfile, compose.yml, configs.yml, backend.py, and cells.py except in the nnsight systems (§12.15)
scripts/bench.py        # list | build | run | score
```

### 12.5 Extension points

| Add a… | What you write |
|---|---|
| methodology | new file of `@cell` functions + one `InterventionSpec` metadata entry |
| (family,backend) cell | one explicit function for that combination |
| backend | a `be` infra impl (trace/collect/teardown) + its cells per methodology |
| model | one `MODELS` row (+ one `FAMILIES` row for a new architecture) (§12.16) |
| semantic variant | a workload row; its params are the template's semantic parameters (§12.16) |
| realization variant | a `realizations=` entry on the system's cell registration (§12.16) |
| case-specific requirements | registered case-description function beside the method implementations |
| backend worker | a `backends/<system>/` directory (Dockerfile, `compose.yml`, `configs.yml`, `backend.py`, `cells.py`; §12.15) implementing the job file contract (§12.13, `backends/README.md`) |

### 12.6 The primitive model as index (2026-06-11)

§3's leveled model is the benchmark's *vocabulary*, not an abstraction layer. Concretely:

- Cells stay flat and explicit; the model never constructs them.
- A cell/task may DECLARE its footprint (the Level-2 entries + realizations it needs) as metadata
  next to the registration — pure data, consumed only by reporting/derivation.
- The **micro tier** (§2, §3.7) is one minimal cell per (Level-0/1/1.5 entry × backend) — most
  extractable from existing cell code — producing the measured primitive-status map that
  (a) explains method-level statuses, (b) carries the version stamp (provenance attaches to
  ~a dozen primitive rows, not to every cell), and (c) flips first when an upstream fix lands —
  one cause, reported once, with every dependent method cell flipping alongside it.
  **Built 2026-06-11**: `isb/constructs/probes.py` (one probe per row, self-contained
  checks, watchdog HANG detection, vLLM probes ordered safest-first), `scripts/constructs.py`;
  the measured statuses are the construct rows of `docs/interp-methods-catalog.md` (portable
  Level-1 sites, and the iteration, barrier, session, and edit/scan construct results).
- Model-side law failures (§3.6; formerly "regime effects") are the non-decomposable residue —
  an explicit attributed category in the findings record rather than entries indistinguishable
  from derivable consequences.
- The maintained Level-0/1 status inventory (measured vs UNTESTED per backend) lives in
  `interp-methods-catalog.md`; the UNTESTED rows there are the coverage queue.

### 12.7 The `nemotron` family — a hybrid Mamba/MoE model, MEASURED on the 4B (2026-06-19)

**Nemotron 3 Nano** is the first corpus member that breaks the §12.1 homogeneous-transformer
assumption: a hybrid **Mamba-2 + sparse-attention** decoder (`architectures=["NemotronHForCausalLM"]`,
`model_type="nemotron_h"`), MoE at the 30B size. Two registered sizes — the dense **4B**
(`...-Nano-4B-BF16`, 42 layers, `hybrid_override_pattern="M-M-M-MM-M-M*-..."`, the cheap GPU-runnable
member that was actually measured) and the **30B-A3B** MoE (`n_routed_experts=128` top-6 + 1 shared,
pattern `"MEMEM*..."`, the headline target; needs `--pp/--tp`, inherits the 4B verdicts as hypothesis).

**Loading — built-in, NOT remote code (the key correction).** The repo ships custom modeling
(`auto_map`) that hard-requires `mamba-ssm`. Do not use it:
- **HF** loads transformers' **built-in** `NemotronH` with `trust_remote_code=False`; with
  `mamba-ssm`/`causal-conv1d` absent it prints "fast path is not available … naive implementation" and
  runs a pure-torch fallback — no extra deps.
- **vLLM** uses its **native** `NemotronH` for compute, but its config validator refuses an `auto_map`
  repo unless `trust_remote_code=True`; that flag only permits *reading* the config — the remote
  modeling is never executed, so vLLM also needs no `mamba-ssm`. Hence the per-backend split:
  `hf_kwargs={}`, `vllm_kwargs={"trust_remote_code": True}`.

**Module tree (HF built-in AND vLLM both):** `model.model.layers[i]` (each `NemotronHBlock` is ONE op
exposed as `.mixer`, with `.block_type ∈ {mamba, attention, mlp, moe}`; additive residual
`hidden = residual + mixer_out`) / `model.model.norm_f` / `model.lm_head` (untied). HF returns the
plain residual tensor; vLLM uses fused-residual RMSNorm (block output is `(hidden, residual)`) so the
true stream is their sum — the same dual-residual denotation as the llama family. (The remote code's
`backbone` name is not used.) The single-op-per-layer ablation reframe is `_target_module_nemotron` →
`block.mixer` (rejecting the within-block `mlp`/`attn` targets); which layers are Mamba/attention/MoE
is read from `hybrid_override_pattern` at runtime, never hardcoded.

**Measured (4B; vLLM scored against the HF built-in control via `--dump-refs`/`--refs`).**
nnsight-on-vLLM traces NemotronH fine — the Mamba state is NOT a wall; the correctness axis is the
fused residual:

| cell (vLLM, documented-correct form) | verdict | metric |
|---|---|---|
| logit_lens, residual=fused | **SUPPORTED** | top1=0.98, tv=0.009 |
| steering replace, residual=fused | **SUPPORTED** | top1=1.00, tv=0.005 |
| ablation mixer (L16/L32), residual=fused | **SUPPORTED** | top1=1.00, tv~0.01 |
| logit_lens, residual=plain (naive port) | SILENTLY_WRONG | top1=0.12 — drops the fused residual (the intentional naive-port marker) |
| logit_lens, idiomatic unembed | ERROR | guarded `lm_head.forward` |
| steering, in-place | ERROR | in-place inference-tensor write |

**Conclusion: NemotronH is just another fused-residual vLLM family — it introduces NO new gaps.** Every
vLLM verdict reduces to the documented set (interp-methods-catalog.md): the fused-residual read, the
guarded `lm_head.forward`, the in-place-write restriction. With the documented-correct read patterns
(`residual="fused"`, weight unembed, replacement write) all the residual-stream interventions are
SUPPORTED; the hybrid Mamba/MoE stack is not special for these. nnsight-on-vLLM traces it fine — the
Mamba state is not a wall.

This run also exposed (and fixed) a real **benchmark-suite bug**, not a model limitation: the steering
read-out hardcoded the plain `_untuple` read and so was silently wrong on *every* fused-residual vLLM
family (it just had no oracle exercising it — the steering spec is GPT-2, and the qwen steering cell
runs under the GT2 vLLM-vs-vLLM oracle where both sides share the bug). `_steer_and_read` now takes a
`residual` arg (the documented pattern, like `_lens_proxy`/`_ablate_and_read`) and the vLLM
llama/nemotron steering cells default `residual="fused"`; steering replace then scores SUPPORTED. The
methodology lesson: a SILENTLY_WRONG from a cell using a known-wrong read pattern is a suite bug to
fix, not a finding to report — check the documented gaps and use the documented-correct form first.

**Not registered (frontier).** `attention_pattern` — only the few `*` layers have an attention matrix;
iterating all blocks is undefined on Mamba/MLP/MoE layers (the §3.4 cross-edge / §12.2 family quirk).
`attribution_patching`'s backward — inference-mode on vLLM, no grad (the general story).

**Driver fix exposed here.** `_fp32_rerun` (precision disambiguation) built its vLLM backend without
the spec's `vllm_kwargs`, so on NemotronH the rerun hit the `trust_remote_code` config-validate error;
it now forwards `spec.vllm_kwargs`.

**Envs (current split, not the stale CLAUDE.md pin):** HF on **nnsight-tf** (transformers 5.12.1,
built-in), vLLM on **nnsight-vllm** (vLLM 0.19.1; the env earlier named `ndif-dev`).

**30B-A3B MoE — MEASURED under tensor parallelism (2026-06-20, findings.md).** The headline MoE size
(`n_routed_experts=128`, top-6 + 1 shared) needs ≥2 GPUs, so it is scored on the §12.2
parallel-equivalence axis (tp=2 vLLM vs single-GPU vLLM, GT2 oracle). Residual reads (logit_lens,
ablation) are **EQUIVALENT**. The manual-unembed steering write was **DIVERGENT** (top1=0.50, tv=0.355)
— *not* a model limit but a **tensor-parallel parameter-gather bug in nnsight**: TP vocab-shards
`lm_head`, so the cell's `head.weight[token_id]` returned a shard-local row on the non-owning rank
(SILENTLY_WRONG, surfaced only by the parallel oracle). Fixed in nnsight (PR #677, gather sharded
params on read); after the fix tv → 0.040 and the residual argmax flip is within-noise (MoE-router
reduction order) → `EQUIVALENT_DEGRADED`. **PP was not validly testable** — nnsight `dev` has no
pipeline parallelism (it lives on `pp-on-dev`); `--pp 2` `EngineDeadError` is an unimplemented-path
artifact, retracted. → `isb/specs/{logit_lens,steering,ablation}.py` (`*_nemotron*`), `isb/methodologies/{logit_lens,steering,ablation}.py`,
`isb/sweep/driver.py` (`_fp32_rerun`).

### 12.8 Model profiles, family-generic cells, tasks (2026-07-21)

Per-family knowledge splits in two: model IDENTITY (repo, load kwargs) already lived in specs;
model IMPLEMENTATION (module-tree paths, the family's vLLM residual denotation) was copy-pasted
into every methodology file (~55 hardcoded paths; adding a family meant editing ~8 files). It now
lives once as DATA: `isb/profiles.py` (`ModelProfile`, one row per architecture; `_resid` moved
there, re-exported from `logit_lens` for its importers). A family-generic cell registers
`family="*"` and receives the profile as `m`; `registry.get_cell` binds the spec's family string
to its profile at lookup. An exact `(methodology, family, backend)` registration still wins: the
override hatch for a family whose intervention code genuinely differs (that case stays an
explicit cell, preserving §12.1's explicitness exactly where it carries information). The profile
is an index of module locations, never a construction layer (§11's Resolver lesson holds:
nothing generates intervention code). Adding a model = a spec (+ one profile row if it is a new
architecture); zero methodology edits. Converted so far: logit_lens (six per-family cells → one
hf + one vllm_async generic pair); ablation keeps its explicit nemotron cells (the
single-mixer target is genuinely nemotron-specific code, i.e. the override case).

**Tasks** (`isb/tasks/`), free functions `task(be, model, m, items, **knobs)` over a verbatim
dataset, were removed on 2026-11-14 with the standalone path. Their one instance, the Jacobian-lens
`lens-eval-*` sets (data in `data/jlens/`, upstream Apache-2.0), are data sources in `isb/data.py`
(`jlens/<set>`), each with its only per-dataset knob, the readout-position rule (`locate`); the
`jacobian_lens` workload reads the multihop set.

### 12.9 Split-run is the canonical method-tier mode (2026-07-23)

Historical motivation and preceding launch commands. The current main runner uses independent
backend jobs and explicit references, as specified in §12.13 and `backends/README.md`.

The integrated one-process sweep (control + candidate co-resident) was a holdover from the
smoke-script era, and co-residency produced real failures: the object-patch import-order crash
(HF traces first, then vLLM's import chain hits a library whose classes can no longer be
defined), the transformers version conflict (the control needs an arch newer than the vLLM env's
pin — qwen3_5 made the integrated sweep impossible), shared-GPU teardown ordering, and CUDA init
in the parent forcing vLLM's worker spawn. Every other tier already isolates per process (micro:
one backend per process; perf-micro: one system per process; serve/VM: refs files across
machines). The method tier now does the same by default: `bench.py` runs one isolated execution
per backend (`isb/sweep/split.py`); the control run writes per-(workload, label) refs, every
other backend's run is scored against them — the serve/VM refs contract, promoted to the standard
path. The fp32 precision
disambiguation is unchanged: a scored run reruns its own backend at the control dtype in-process
(same stack, no co-residency), or uses `--ctl-refs` where a live rerun is impossible.

**2026-08-01 — folded onto execute/score.** The refs handoff above was a second, weaker copy of
the run-file contract §12.10 introduced (outputs without provenance, a live fp32 rerun instead of
a control-dtype run, its own on-disk format). `bench.py` is now a thin orchestrator over that one
contract: each backend runs `scripts/execute.py` in isolation and writes a run file into `--out`
(default: the inbox), and scoring is `score_runs` — the pure-CPU step — over those files, with a
control-dtype vLLM run (`<spec>-vllm-fp32`, skippable via `--no-ctl`) replacing the live fp32
rerun. PP/TP equivalence mode is the same shape: the (1,1) control and the (tp,pp) candidate are
two execute runs whose same-engine provenance selects the equivalence axis at score time. The
GPU-less serve client executes its over-HTTP run and scores with `--score-vs hf` against
reference run files produced earlier on a GPU host (`--ctl-only` stocks the control-dtype runs).
`run_sweep`, the refs files, and the in-process fp32 rerun are deleted; every path — bench sweep,
hand-run execute/score, the manager — now produces and consumes the same run files.

**2026-08-29 — backend environments moved to Docker Compose.** The isolation boundary above is now
one container per run rather than one locally selected interpreter. `bench.py` maps `hf`,
`vllm_async`, `vllm_sync`, and `vllm_serve` directly to same-named services in
`docker/docker-compose.yml`; the service's Dockerfile owns Python and dependency setup. The host
mounts the selected run directory at `/outputs`, passes the existing `execute.py` arguments, then
scores the resulting run files exactly as before. `--backend-python` and host Conda paths are
removed. This changes environment provisioning, not the cell, spec, run-file, or oracle contracts.

**2026-09-08 — container execution validated.** Engine and deployment arguments live in the Compose
entrypoints. `--backends` accepts additional service names directly and repeated `--compose-file`
arguments support standard Compose overrides. The launcher retains only the historical run-name
tags and the bundled vLLM precision-control convention. Installing nnsight from pinned Git commits
(rather than GitHub tarballs) preserves its build metadata and lets run provenance recover the full
commit from pip's `direct_url.json` inside the container.

### 12.10 Runs, data bindings, execute/score, provenance (2026-07-24)

The job worker runs these execution routines; the launcher and the scorer follow §12.13.

A result's identity is (spec × data × run config), each axis independent:

- **RunConfig** (`isb/runs.py`): engine (transformers|vllm, mode, params — the §6 config axes,
  incl. serving features like prefix caching) × deployment (local | ndif, each with its own
  host/commit/env; NDIF is a deployment, not an engine, and transformers or vllm runs inside it)
  × client (interpreter -> env -> nnsight checkout). Backends are thin executors picked by
  (engine, mode, deployment); `vllm_pp` is gone as a concept (topology is engine params).
- **Data** (`isb/data.py`): named, swappable sources (the six upstream lens-evals with their
  readout rules as knobs; the MIB IOI and CounterFact snapshots, `data/mib/` and
  `data/counterfact/`; the generated sets, `isb/tracegen.py`). Specs bind a default by
  DataRef; `--data` rebinds every workload, naming the run `<spec>@<source>`. Every method's
  default feed is a published dataset where one exists for its task family: the jlens
  lens-evals for the jacobian lens, MIB IOI pairs for activation patching / generation
  patching (and their clean side for ablation), CounterFact factual-recall prompts for
  logit lens, steering, generation steering, and the family probes. The single-trace
  frontier markers (attention pattern, attribution patching) keep their fixed inputs
  (`isb/workloads/attention_pattern.py`), and the template banks remain as `--data` alternatives.
- **execute** (`isb/sweep/execute.py`): one experiment, one process, writes ONE self-contained
  run file (`isb/runfile.py`; the job's `result.pt`): cell outputs (per-unit stacks for
  batched-reference duty; per-cell perf and the effect guard) together with the four-layer
  provenance (client incl. nnsight commit+dirty+remote, deployment, engine, host hardware) and the
  run's coordinates. Provenance is DESCRIPTIVE: declared values recorded next to resolved ones,
  drift visible, nothing refuses.
- **score** (`isb/jobs/score.py`): a pure CPU step over a run directory's job artifacts, with the
  reference and the comparison axis named in the run plan (§12.13).
- **Host check** (`isb/jobs/local.py`): before each job the launcher reads every GPU the config
  reserves, waits up to two minutes for a previous job's memory to drain, and fails the job
  without launching it when a reserved GPU still holds another process's memory or a compute
  process, naming them; `execution.json` records the reading (`gpus_before`) and each reserved
  GPU's clocks, enforced power limit, power draw, temperature and active clock event reasons at
  the job's start and end (`gpus_before.clocks`, `gpus_after.clocks`). Under torchrun every rank
  waits at a barrier before each timer starts, so rank 0's timer does not count another rank's lag.

**2026-11-14: standalone path removed.** The standalone executor and scorer (`scripts/execute.py`,
`scripts/score.py`, `isb/sweep/score.py`, `isb/runner/`, `isb/report/`), the release preflight,
the debug companion, the tasks package (`isb/tasks/`) and the client/server experiment (`docker/`,
the `vllm_serve` backend) are deleted. The launcher's per-job host check replaces the preflight.

### 12.11 Verdict baselines are stored runs, not spec fields (2026-07-24)

`CellConfig.expected` and the micro tier's `EXPECTED` map are gone. A hardcoded per-cell verdict
is a measurement: it is only true of the stack it was measured on (nnsight commit, engine
version, transformers pin), and naming that stack "dev" in a comment pins it to a moving branch
head. The batched-HF flip (the 2026-07-24 client-tier finding: SILENTLY_WRONG at nnsight 944c8056,
SUPPORTED at 5166eb12, same cell/model/data) made the failure mode concrete: the field either
goes stale silently or accretes per-branch annotations inside spec code.

The replacement is the run layer, which already holds every axis the old field lacked:

- A **baseline is a stored run** (`execute` output + provenance). "Did anything change?" is
  `score` over (new run, old run): the same machinery as cross-engine correctness, with both
  stacks named in the header and the resolved commits recorded.
- The **map reports measured states only**; whether a state is a known frontier or a regression
  is not a property of the spec. The documented status record stays single-copy in
  interp-methods-catalog.md and findings.md.
- Specs bind four independent concerns: protocol semantics × execution regimes × task
  realizations × oracle/performance knobs. The intervention code remains in explicit cells.

### 12.12 The run manager (2026-07-28; templated package 2026-07-31)

A collection contains saved job bundles and explicitly imported summaries of the construct-probe
and performance run files. The manager renders the selected directory using JSON metadata and
saved comparison reports. Scoring is an explicit artifact-only operation with a reference selected
in the run plan. Browsing performs no scoring and starts no models. Archive and discard preserve their
existing recoverable file-move behavior.

The code is shaped like the site: a fixed template stamped over uniform data (`isb/manager/`):
- `model.py`: collections, run-file import, rollup, perf points, archive/discard.
- `records.py`: JSON-only job bundle loading, frozen identity, saved worker metadata and reports.
- `htmlkit.py`: every tag, class, and format rule (one table builder, one chip builder, one
  latency format); pages pass text, the kit escapes.
- `figure.py`: the operating-point scatter.
- `pages.py`: composition only, plus ROUTES: the single registry the server
  (`scripts/manager.py`), the one-file static export (`--export`), and the tests share, so a
  routed page is exported and crawlable by construction.

The server binds 127.0.0.1 only and rejects archive/discard names that are not inbox members.
Current browsing reads saved JSON reports. Unpickling run files requires the explicit trusted
`--import-run-files` operation.

### 12.13 Current execution and artifact contract

This section defines the acceptance plan for the consistency refactor. The independent Compose
runner and explicit method cells remain the extension boundaries. Earlier shared-Compose and
Resolver descriptions document design history; §12.1 and this section govern current behavior.

**One effective call.** Resolve the cell, merge dataset defaults below task parameters, apply the
regime's generation length, then use Python signature binding and default application. The same
path handles measured cases, timing baselines, batched per-prompt references, and both sides of
the effect guard. A family-bound generic cell exposes its actual three-positional-argument
signature. Named keyword defaults work alongside `**kwargs`; missing required arguments and
unexpected arguments become isolated call errors. Registered templates classify declared task,
baseline, and effect parameters at authoring time. Runtime classification remains checked because
datasets, restored templates, and independently extended cells can differ from the built-in suite.

**Unit form (2026-10-24).** The cell never chooses the engine form (`isb/backends/base.py`). Every
cell takes `units: list[Unit]`, a unit being a prompt, a (clean, corrupted) pair or a labeled
triple, and hands a primitive the whole list of one call; B=1 is a one-element list. The backend
runs the list as its engine documents: HF pads the units into one left-padded batch, the sync vLLM
engine runs one `tracer.invoke` per unit inside one trace, the async engine one request per unit
gathered together. HF's `run`, `patch` and one-token `plain` pass `logits_to_keep=1` when the
wrapped module's forward takes it, so the head projects the last position only, the one they read
(the logits of every position of a 70B batch of 256 do not fit); block outputs keep every position.
`run`
and `generate` take a nonempty list (`Backend.many()`); `patch`, `generate_patch`, `attribute`,
`train_patch` and `vjp_batch` take one list per side of equal length (`Backend.paired()`); every
backend and the test spy raise `FormError` on a bare prompt, an empty list or unequal sides, so a
cell in the wrong form fails in the no-GPU suite rather than as an engine error on one backend.
Closures receive `rows`, the indices of the units the current trace holds (`build(rows)`;
`step(index)` for each decode step), so one cell selects its per-unit targets batched on HF and per
invoke on vLLM; `train_patch`'s step returns the loss summed over its rows, so the gradient is the
same whichever way the backend splits the pairs into traces. On the sync vLLM engine `train_patch`
and `vjp_batch` run one invoke per unit with a backward in each (`retain_graph=True` on all but the
last, nnsight 0.8.1's form for backwards in several invokes of one trace); the engine's inference-mode
refusal is what those rows record. Outputs carry the unit axis at dim -2 (`[B, vocab]`,
`[L, B, vocab]`, `[T, B, vocab]` over decode steps). A generation call holds every unit to
`new_tokens` decode steps (HF `min_new_tokens`, vLLM `min_tokens`), so a unit that would stop at EOS
early produces the same number of rows at every B instead of a row-count error at B=1 and pad-fed
rows inside a batch (2026-10-24). interp-engine's generation requests take no minimum length, so a
unit there that stops at EOS early raises. A generation call takes a per-step closure only when the
case does work at every step (`build_step=None` otherwise): an unbounded `tracer.iter[:]` ends only
when a step asks the model for a forward the run does not make, so a step that touches no module
never ends. `generate_patch` calls `inject(clean)` once, on the first forward of the bases (the
prefill), outside the step loop. `be.plain(model, units,
new_tokens=1)` is the engine's own request over the same list with nothing attached, timed in every
regime, including the batched and load regimes, as the intervention-overhead denominator. An engine
error recorded for a cell is therefore the engine's answer to its documented form;
`scripts/row_diff.py` compares two runs row by row (`docs/writing-workloads.md` §8).

**Timed calls and check calls (2026-11-14).** A timed call is what a user of the system runs: the
request, the intervention and the user's result in the system's own form, with nothing the
benchmark adds (a readout for the scorer, a conversion for the comparison, a guard, setup a user
does once). A cell whose correctness check compares something other than that result declares
`check=False`; the executor passes `check=True` to its untimed check calls, and `check` is never a
case parameter. Check calls produce everything scoring reads: the per-unit reference stacks, both
sides of the effect check, and each case's scored output. A case's check calls run after every
timed call of the regime (the baseline, the plain request and every case), in the regime's form
(per unit in an aggregate regime; one call over the timed units in a batched regime;
for a load pattern the calls of one pass that cover the scored units, in the pass's chunks offline
and as overlapping requests concurrently or open loop). A cell without `check` returns one value for
both kinds of call. Each row records `timed_output`: `"result"` when its cell declares `check`,
`"check"` when the cell returns one value for both. A run with `n_trials=0` (`bench.py run --check`,
a check run) makes the check calls only. A check call that raises `Unsupported` after the case was
timed (the system cannot produce what the check compares) leaves a RAN row with its timing and
`check_unsupported`; any other check-call error is an execution failure on the checked units and
records ERROR beside the timing.
**Results left where the system wrote them (2026-12-02).** A call whose system writes its result
out of band (nnsight's export store under the paper configs' `export_dir`, DMI's ClickHouse table)
ends once the write is complete (`export_flush`, the rows landed) and returns `isb.perf.core.Exported`.
The executor reads it back (`materialize`) outside the timer: a check call's at once, and the kept
timed call's after the measurement, for its timed check. Its `returned_bytes` is the tensor bytes
written, from the store's records or the read-back. After each read the executor calls the
backend's `discard_exports`, which empties the store files or the table; `between_calls` never does,
since under a concurrent or open-loop pattern it runs while other calls' results are still unread.
The no-elision PP configs (`paper/opt/taps/pp*/no-elision`) keep the reply path (`.save()`).

**Vectorized edits (2026-12-04).** `vectorized: true` in a paper opt config's options
(`backends/nnsight-vllm/configs.yml`: `paper/opt/vectorized` on the eager engine, and every
`paper/opt/taps*` and `paper/async/opt/taps*` config except the two `taps/inline` controls) sets
`be.vectorized`, and the opt cells then install their block with `model.edit(vectorized=True)`:
written for one request with inline operators and no attached module, run once per engine step for
every request. This covers `logit_lens`, `activation_harvest`, `gen_capture`, `gen_steering`,
`conditional_gen_monitor` (a request's branch is a `torch.where`) and the last-token operators of
`probe_readout`. The span operators of `probe_readout`, `activation_patching`, `steering`,
`ablation`, `residual_readout` and `jacobian_lens` keep their per-request edit or trace. The option
is recorded in the run's engine params only when set.
The job scorer compares check outputs through `isb/oracle/checks.py`: a methodology registers its own
check with `check_of(methodology)` (`check(expected, actual, case)`, where `case` carries the regime,
the label and both sides' outputs for checks that need other rows), and every other methodology uses
the equivalence oracle's gate. For a cell that declares `check`, the executor relates the last timed
output to the check output of the same units with the methodology's timed check (registered with
`timed_check_of(methodology)`, looked up with `timed_check_for`) and records `timed_check`
(`passed` and the check's metrics) on the row; the scorer makes a row whose timed check failed
`INVALID_OUTPUT`, an output-contract failure that leaves the row out of performance comparison. A
cell that declares `check` in a methodology without a timed check fails its row with a
`LookupError`. Both lookups import the methodology modules first, so a check registered beside its
cells is always found. The timed results, check outputs and timed checks, on every system:

| methodology | timed result | check output | timed check |
|---|---|---|---|
| steering, ablation, activation patching, DAS | greedy next token `[B, 1]` | next-token logits `[B, vocab]` | `tokens_match` |
| generation-time steering and patching | the tokens the decode produced `[T, B, 1]` | per-step logits `[T, B, vocab]` | `generated_tokens_match` |
| logit lens | each layer's top-1 token id `[n_layers, B, 1]`, taken where the logits are computed | lens logits `[n_layers, B, vocab]` in fp32 | `top_tokens_match` |
| Jacobian lens, activation harvest, per-step capture | the read as the system returns it | the read in fp32: cast, or projected in fp32 where the timed call projects in the engine's dtype | `read_matches` |
| attention pattern | probabilities | log-probabilities | `probabilities_match` |

The next token is the engine's own sample (`model.samples` on nnsight's vLLM, the generated id of a
plain request with an installed edit or of the system's own request), or the argmax of the logits
the system's documented call returns where it returns no token (HF's head, the TransformerLens
bridge's default realization). A generation returns the tokens the decode produced: on HF the ids
`generate` returns, read in a second, empty invoke (`tracer.result`), and on nnsight's vLLM the
token sampled at each step. HF decodes greedily without the checkpoint's repetition penalty
(`repetition_penalty=1.0`; Qwen2.5-Instruct's generation config sets 1.05), the rule vLLM's
explicit sampling parameters decode by.
A cell declares `check` only where its check call differs from its timed call. The reads the
TransformerLens bridge returns in fp32, vLLM-Hook's Jacobian lens (projected in fp32
in both calls, as vLLM-Hook's analyzers replay the final norm on fp32 features), interp-engine's
Jacobian lens, activation harvest and
per-step capture, and the activation harvest and per-step capture of the opt realization, vLLM-Hook
and vLLM-Lens return one value for both and record `timed_output: "check"`. vLLM-Lens's Jacobian
lens and per-step capture declare `check` for a guard alone (each request's captured row count, an
early stop) and return the engine's dtype from both calls; the every-layer activation harvest also
returns the engine's dtype from both, since an fp32 copy would double the largest read the suite
makes. Requests that hold every unit to its token count (`min_tokens` on vLLM, `min_new_tokens` on
HF) decode with the stop tokens masked (the tokenizer's EOS and the checkpoint generation config's
`eos_token_id`), while the check logits are read before the sampler, so the token checks measure a
timed token that is not a stop token against the best logit among the non-stop tokens, and a stop
token against the top logit. `tokens_match` passes when each timed token is the check logits'
argmax or its logit is below the top logit by at most 2% of the top logit's magnitude; `generated_tokens_match` applies that per unit
up to the first step whose token is not the argmax (after it the two calls continue different
prefixes); `read_matches` and `probabilities_match` apply the equivalence gate, the latter to the
log of the timed probabilities floored at their dtype's smallest normal. DAS measures the seeded
rotation's held-out accuracy, the guard that training beat it, in check calls only. Residual
readout (already in the engine's dtype), attribution patching (a host-side score per pair and
layer) and Jacobian collection (the fitted maps; its forward-only baseline returns the read in the
model's dtype) return one value for both. The backend primitives take `keep_dtype` for a timed
result; a snapshot passed between two traces stays in the dtype it was saved in, on the GPU on HF
and on the host on vLLM, whose saves arrive by pickle. HF's plain request ends with the next token
or the generated ids on the host. The TransformerLens bridge's default plain request is its forward
with no logits returned (`return_type=None`), so a token row's `overhead_vs_vanilla` there includes
the bridge's host-side logit rebuild.

**What gets saved.** Successful effective-call records contain bound parameters, their semantic and
realization split when available, and a case-level protocol description or explicit template-level
coverage. Failed calls retain attempted parameters and the error stage. Baseline, effect, and
batched-reference records include their own settings and errors. Missing metadata has a visible
reason. Execution findings remain independent from metadata coverage.

Bound parameters include Python defaults, including automatic selectors such as `residual=None`.
Cells report choices they resolve through an observation-only helper, at the existing resolution
site. `resolved_params` holds these reported choices separately; an absent entry means unreported.
The helper leaves execution decisions in the cell. Reported choices must remain consistent across
invocations of the same case. Changing a choice produces an isolated call error.

The JSON result's optional `auxiliary_calls` field carries baseline, effect, and batched-reference
records alongside the task-cell list. The manager retains these records and renders failed or
incomplete effect checks safely. Effect checks use the measured case's full aggregation regime;
missing, empty, nonfinite, or incompatible outputs produce an isolated effect error.

**One coordinate format.** `isb/runs.py` owns the coordinate builder (version 4) and boundary
validation used by method, construct-probe, perf, and manager paths. Snapshot values are detached
from mutable specs and reader inputs. The manager preserves the worker's executed description and
call records; the frozen job supplies submitted identity, including for failed or pending jobs.
Readers accept coordinate versions 3 and 4; other versions are rejected with a rerun instruction.
Builders emit explicit fields.

**Safe comparisons.** Docker comparisons retain the experiment/input identity checks and resolved
source/model/tokenizer checks. Interface differences are an intended comparison axis. Current
construct-probe and perf artifacts can have incomplete procedure identity; these remain browsable
without automatic equivalence claims. Labels and dataset names alone do not establish identity.
Docker job identity still covers the entire submitted recipe, including timing settings.

**Timing and ownership.** The saved recipe, effective-call metadata, and invocation parameters have
separate ownership. Each warmup, measured trial, and reference/effect invocation receives a fresh
deep copy. Copying, metadata specialization, and binding happen outside the measured interval.
`time_cell` accepts one preparation factory, which returns each fresh invocation. Parameter layout
is inspected once when binding the case. The timed unit is the cell call, including its lightweight
choice reporting, plus the established synchronization boundary. Tests pin this
definition; changing it requires an explicit measurement-contract change.

**File versions and failure reporting.** Version 3 writes one canonical task representation and
names each row's regime `regime` (version 2 called it `workload`). Readers accept versions 2 and 3
through `isb/jobs/schema.py`; historical version-1 jobs must be rerun. Saved descriptions take
precedence over current templates. New authored built-ins still require descriptors.
Malformed jobs and restoration failures produce an atomic structured failure result; identity is
included when it can be safely recovered. Independent backend executables remain supported through
the documented file contract. A pinned v1-only worker must reject version 3 clearly; bundled
entrypoints use mounted repository code, while dependency changes require image rebuilds.

Acceptance checks:

| Area | Required evidence |
|---|---|
| Effective calls | Real signature binding, generic-family binding, defaults with `**kwargs`, isolated invalid cases, baseline/effect/reference records |
| Concrete requirements | Branch-behavior tests for no-write and no-gradient cases, plus a custom description hook |
| Unit form | Every primitive raises `FormError` on a bare unit, an empty list or unequal sides in every backend and the test spy; closures take `rows`; a generation output stacks `[T, B, ...]` |
| Ownership and timing | Nested mutation across warmups/trials/reference calls cannot alter snapshots; preparation occurs before the clock |
| Comparison | Parameter, input, decode-length, aggregation, effect, and model-load changes reject comparison; incomplete identity stays unverified |
| File boundaries | Current jobs round-trip with saved coverage; historical and future versions fail clearly; malformed current artifacts fail validation |
| Resolved choices | Automatic selectors retain their bound values and record the cell's resolved choice; inconsistent choices fail locally |
| Independent workers | JSON-only worker contract tests and CPU Docker end-to-end jobs; source/model identity guards remain active |
| Project integration | Full CPU suite on Python 3.11 and 3.12, lint, host import isolation, manager export, and pinned CausaLab vocabulary validation |

GPU method runs validate backend behavior separately. Unsupported or incorrect method results are
preserved as benchmark findings. The nnsight 0.8 GPT-2 sweep follows the framework checks and
requires an uncontended GPU allocation for performance measurements.

### 12.14 Cross-system comparison (2026-09-25)

nnbench compares interpretability systems by holding the workload fixed and varying the system.
nnsight is one system among several. Each system is an independent directory under `backends/` with
its own pinned image (§12.15), scored against one baseline run, normally `nnsight-hf/default`. The nnsight website's
comparison page served as a weak reference for which workloads separate systems; nnbench keeps its
own structure of one baseline and N runs.

**Semantic tasks.** Workload rows carry only intervention semantics: layer, direction, strength,
positions. Each system's cell chooses that system's documented realization; nnsight spellings, such
as in-place versus replacement writes, are realizations the nnsight cells declare (§12.16). The
comparison is the `cross-system` suite.

**Foreign cells.** A non-nnsight system registers cells under its own interface name, for example
`vllm_lens`, from its system directory's `cells.py`. The registry's fallback from `vllm_*` variants to
the `vllm_async` cells applies only to nnsight's own vLLM variants; a foreign interface never
inherits nnsight cells. The shared worker and executor host foreign cells unchanged: the backend
object loads the engine, and the cell returns the same tensor shapes as the nnsight cells.

**Declared unsupported.** A system that cannot express a workload registers a cell that raises
`Unsupported(reason)`, naming the missing capability, for example "hooks fire only at decoder-layer
boundaries; the attention output is not addressable". The worker records `UNSUPPORTED` with that
reason. A missing registration is also recorded as `UNSUPPORTED`, with the reason "no cell for
`<methodology>/<family>/<interface>`", which tells a suite that lacks the cell apart from a system
that lacks the capability. `UNSUPPORTED` cells are excluded from performance comparison.

**Denominators.** Two ratios, both computed from the same experiment's jobs:

- Intervention overhead: each backend's `plain` method issues the system's own request with no
  intervention attached over the regime's units in the regime's call form. The executor times it
  in the same job, regime and timing loop as the cells (the `__vanilla__` auxiliary record, a wire
  name kept for saved runs), and each cell records `overhead_vs_vanilla`.
- Whole-system overhead: `vllm-plain/*` configs run plain vLLM's serving engine (`AsyncLLM`) at each
  engine version in use, compiled with CUDA graphs or eager, and declare every intervention
  unsupported. Concurrent and open-loop clients share the engine as they would share a vLLM server.
  Chunked prefill follows the systems a floor serves: the 0.27.1 floors turn it off, matching
  nnsight 0.8, which starts vLLM with it off, and the other versions keep vLLM's default. The
  model runner follows them the same way: vLLM 0.30.0 and later run the V2 runner by default, and
  the eager 0.30.0 floors select V1 (`v2_model_runner: false`), which vllm-lens 1.3.0 imposes. The scorer
  divides each vLLM-engine row by the plain job's `__vanilla__` latency at
  the same vLLM version and regime (`overhead_vs_plain_vllm`). Plain jobs are identified by the
  engine mode they declare, never by name.

Engine version and eager or CUDA-graph mode are recorded with each result, because an eager
engine's absolute latency depends on host CPU load.

### 12.15 Backend tree (2026-10-10; catalog form 2026-10-24)

**Backends are `<system>/<config>`.** A top-level directory under `backends/` is one system on one
engine (`nnsight-vllm`, `interp-engine-vllm`, `vllm-plain`) and holds exactly one `Dockerfile`
(versions as `ARG`s), one `compose.yml` (the runner service, parameterized by `ISB_IMAGE`,
`ISB_ENGINE_OPTIONS`, `ISB_GPUS` and `ISB_RANKS`), one `configs.yml`, `backend.py` and `cells.py`,
plus the modules they import (`cells_opt.py` for installed edits). `configs.yml` lists the system's
`images` (Dockerfile build arguments keyed by image name; the tag is `isb-<system>-<image>:local`)
and its `configs`, each naming its image, its engine `options`, and the `gpus` and `ranks` it
reserves. The backend name is `<system>/<config>`, configs are named
`<version>[/<mode>][/<flags>][/<tp>]` (`nnsight-vllm/0-8-1/opt/taps/tp4`), and a bare system name
means `<system>/default`. A realization that needs different code is an option the system's
`backend.py` dispatches on (`mode: sync | async | opt | async-opt` for nnsight-vllm, sync being the default,
and `coalesce: false` for its engine without site-level coalescing;
`mode: opt` for vllm-lens and transformer-lens-vllm), never a directory, and every config is listed
explicitly. `bench.py build` builds each distinct (system, image) once; `bench.py run` starts an
ephemeral container from the config's image with its options as `ISB_ENGINE_OPTIONS` and its GPUs
reserved (`--gpu N` plus the next `gpus - 1` indices). Nothing is loaded from outside the system
directory (`isb/jobs/layout.py`). The nnsight systems keep their 0.7+ cells in
`isb/methodologies/` (the `hf` / `vllm_async` registrations shared with the tests).

**DMI-Lib** (`backends/dmi-lib`, added 2026-12-01) runs DMI 1.2.0 with DMI-vLLM-Integration on
vLLM 0.27.1 (V1 model runner, chunked prefill off, the options of `vllm-plain/0-27-1`) and has one
cell, `activation_harvest`. Its capture sites are fixed at engine load: the worker subclasses DMI's
V1 worker, suppresses its self-attach and calls `attach_config` with the `LayerSelection` covering
the layers the case harvests (the stream after layer L is DMI's `resid_pre` at L + 1, after the last
layer its `resid_final`), so `engine_signature` splits sessions by harvested layers. DMI persists
only through ClickHouse, so each engine starts a local ClickHouse server and stops it at teardown.
Its data directory is made under `ISB_DMI_SCRATCH` when set, else under the job's `/output` mount
(the run directory's disk), else under `/dev/shm`, and is removed when the server stops. The timed call ends once every request's rows have landed in
ClickHouse, where DMI leaves them for a user, and returns an `Exported` result; the select and
decode run when the harness reads it back, and `discard_exports` truncates the table after that
(`TRUNCATE TABLE`). A local MergeTree keeps truncated parts on disk for `old_parts_lifetime`, 480 s
by default, and `SYNC` on the truncate does not shorten that (ClickHouse 25.12.11.4), so the first
discard lowers the table's `old_parts_lifetime` and `cleanup_delay_period` to 1 s
(`ALTER TABLE ... MODIFY SETTING`); the truncated parts then leave the disk within a second or two.
Its TP config turns off vLLM's FlashInfer allreduce + RMSNorm fusion
(`compilation_config.pass_config.fuse_allreduce_rms: false`): DMI enables an unsharded hook on TP
rank 0 only, so with the fusion on, the ranks compile different collectives for the hooked layer and
CUDA graph capture deadlocks (70B, TP=4: at capture size 128, the end of the fused compile range).

Job directories mirror the name (`experiments/<id>/<system>/<config>/`). Saved runs were renamed to
the new names by a one-time migration (`scripts/migrate_backend_names.py`, in the history up to
tag `paper-eval-v1`); interface names inside artifacts (`hf`,
`vllm_lens_opt`, ...) and image tags are unchanged.

### 12.16 Workloads, models, realizations and suites (2026-10-10)

**Problem.** A spec (`CellConfig`) fuses four independent things: the workload (methodology, task
rows, data, regimes, baseline and effect), the model (repo, family, load options, control
precision), one system's realization (nnsight's `mode`, `unembed`, `residual`, `bound` in the task
rows) and the run (which specs go together, timing). Every combination therefore needs a
hand-written spec and a compound name (`steering_qwen`, `cmp_steering`), and layer indices are
written per model, so no workload exists apart from a model. The `cmp_*` specs exist only because
the older specs carry nnsight spellings (§12.14). This section separates the four.

| Layer | Says | Never says | Lives in | Named by |
|---|---|---|---|---|
| Workload | what intervention, on what data, in which regimes, how its effect is checked | a model, a system, a realization | `isb/workloads/<methodology>.py` | its methodology (`steering`) |
| Model | which checkpoint, its architecture, size, load options, fitted assets | a workload | `isb/models.py` | the checkpoint (`qwen2.5-7b`) |
| Realization | how one system spells a row (in-place vs replacement write, naive port vs documented form) | a model or data | the system's cell registrations | its parameters (`mode=inplace`) |
| Suite | workloads × models, backends, reference, data size, regimes, realizations, timing | intervention semantics | `isb/suites.py` | its purpose (`cross-system`) |

No name combines two layers. The identity of an instantiated case is generated,
`<workload>/<model>` (plus `@<data>` when the data is rebound), never authored.

**Workloads.** A workload holds a methodology, rows (`label`, `params`, `requires`), regimes with
their default data, a baseline, an effect check and default timing. Row parameters are intervention
semantics only: the methodology's protocol template (§12.1) already classifies every parameter, and
a workload that passes a realization parameter is rejected at import. Labels say what the row does
("add toward ' Rome' at half depth, alpha 0.5"). Layers are written as `Depth(f)`, which resolves to
`round(f · n_layers)` clamped to the last layer, or as indices whose meaning does not depend on
model size (`0`, `1`, `-1`, `"all"`). One workload per methodology; a second one is added only when
it asks a different question, not when it runs on a different model.

**Models.** `isb/models.py` is torch-free and holds two tables. `FAMILIES` is the architecture
index that `isb/profiles.py` holds today (§12.8): module paths, residual denotation per engine, and
the block components (`attn`, `mlp`, or a single `mixer`). `MODELS` is one row per checkpoint:
repo, family, layer count, HF and vLLM load options, and fitted assets (the
Qwen3.5-4B Jacobian lens, with the layer band it covers). The worker checks the layer count against
the loaded model and fails loudly on a mismatch. `isb/profiles.py` keeps only the torch helpers
(`_resid`, `_untuple`) and reads `FAMILIES`.

**Instantiation.** `instantiate(workload, model, data=None, regimes=None, timing=None)` produces
the resolved `CellConfig`. It resolves depths, checks absolute indices against the layer count,
resolves asset references, and drops each row whose requirements (a component or an asset) the
model lacks, recording the row and the reason in `plan.json` so the report shows it as not
applicable rather than silently absent. The effect check names candidate perturbations in order
(ablation: attention sublayer, else the mixer) and uses the first applicable one. `CellConfig`
becomes the internal resolved record; the frozen experiment contract (§12.13) is unchanged.

**Realizations belong to the system.** A cell registration declares its alternative realizations,
for example `@cell("steering", "*", "vllm_async", realizations=[{"mode": "inplace"}])` or the
logit lens's naive port `{"residual": "plain"}` on `vllm_async`. A foreign system declares its own
in its `cells.py`, if it has any. Every row runs once with the cell's documented default (no
realization parameters; the resolved choice is recorded as in §12.13) and, when the run asks for
them, once per declared alternative. The scorer compares every realization of a row with the
reference's default realization of the same row; baseline and effect use the default. The matched
pairs of the corpus (naive port and documented form) are declared alternatives, so frontier markers
stay measured. An alternative is its own result row, labelled `<row> [k=v]`, carrying `row` and
`alternative` (its declared params) fields, an additive field: a result without such rows holds
the default realizations only.

**Suites are run recipes.** A suite names entries of workloads × models, the backends, the
reference, the comparison axis, data overrides (`counterfact:32` for the large models), a regime
subset, `realizations: default | all`, timing and timeout. `bench run --suite <name>` runs one;
`bench run --workload … --model … --backends …` runs an ad-hoc combination through the same
`instantiate`; with `--suite`, other options override the suite's settings and `--workload`/`--model`
keep only those of its cases. Initial suites:

| Suite | Entries | Backends | Realizations |
|---|---|---|---|
| `smoke` | every workload × `gpt2`, `logit_lens` × `smollm2-135m` | `nnsight-hf/default`, `nnsight-vllm/default` | all |
| `parallel` | `logit_lens`, `steering`, `ablation`, `activation_patching`, `gen_steering` × `qwen2.5-14b` | `nnsight-vllm/0-8-2` as the reference; `0-8-2/tp2` and `0-8-2/tp4` scored against it under the `equivalence` comparison (GT2, §12.2); the opt configs, which run other cells, take their own run against `0-8-2/opt` | all |
| `nemotron` | `logit_lens`, `steering`, `ablation` × `nemotron3-nano-4b` (the 30B needs a multi-GPU config) | nnsight HF and vLLM | all |
| `cross-system` | `logit_lens`, `steering`, `gen_steering`, `activation_patching`, `ablation`, `activation_harvest`, `gen_capture` × `qwen2.5-7b` | every system (§12.14) | default |
| `fitted-jlens` | `jacobian_lens` × `qwen3.5-4b` | nnsight HF and vLLM | default |
| `nnsight-versions` | `logit_lens`, `steering`, `ablation`, `gen_steering`, `activation_patching` × `qwen2.5-7b`, `qwen3-32b` | nnsight 0.8.1 and 0.7 on HF sdpa and the vLLM sync engine | default |
| `nnsight-load-offline`, `nnsight-load-concurrent`, `nnsight-load-open` | load patterns only (§12.17) × `qwen2.5-7b`, `qwen3-32b` | nnsight 0.8.1 on HF and vLLM (sync; async for concurrent and open) | default |

`slurm/delta-compare.slurm` calls suites; it does not list cases.

**Initial rows.** Taken from the current specs, with realization parameters moved to the systems:

| Workload | Rows | Declared nnsight alternatives |
|---|---|---|
| `logit_lens` | every layer, last token | HF `unembed=weight`; vLLM `unembed=module` and `residual=plain` (naive port) |
| `jacobian_lens` | identity transport; seeded orthogonal transport; fitted transport (requires the model's lens asset) | HF `unembed=weight`; vLLM `unembed=module` |
| `steering` | depth 1/4 and 1/2 × mean-norm and token-norm scaling at alpha 6; depth 1/2 at alpha 0.1 and 0.5 × both scalings | `mode=inplace` |
| `gen_steering` | depth 1/2, every step: alpha 6 and 0.5 × both scalings | `bound=unbounded` |
| `activation_patching` | depth 1/4 and 3/4 × all positions and last position | `residual=plain` on vLLM |
| `gen_patching` | depth 3/4, every step | `bound=unbounded` |
| `ablation` | layer 1 and depth 1/2 × attention and MLP sublayer (requires the split); depth 1/3 and 2/3 × mixer (requires a mixer) | `residual=plain` on vLLM |
| `attention_pattern`, `attribution_patching`, `das`, `jacobian_collect` | as before, with DAS at depth 1/2 | — |
| `activation_harvest` (added 2026-10-20) | depth 1/2, every valid prompt token of one batch, copied to host memory | none |
| `gen_capture` (added 2026-10-20) | depth 1/2, the newest position at every decode step, copied to host memory | `bound=unbounded` |
| `conditional_gen_monitor` (added 2026-11-30) | at every decode step a condition at an early layer decides, per request, a steer of the newest token at a later layer and a host copy of the steered row: a seeded linear probe at depth 0.35 deciding depth 0.65 with none, half and all of the requests flagged; the probe at depth 1/8 deciding depth 5/8 and 1/4 (layer 10 to 50 and 10 to 20 on 80 layers, across the stage boundary at two and four pipeline stages); the target token's logit-lens logit at depth 1/8 deciding depth 0.175 (layer 10 through the head to layer 14). The threshold is calibrated once per engine on `calibrate_on` so the stated fraction of those prompts fires; a model that resolves the probe and the write to one layer skips the row | `bound=unbounded`; vLLM-Lens refuses a probe and a write on different pipeline stages (a hook's `ctx.saved` lives in one worker process); interp-engine, vLLM-Hook and the TransformerLens bridge declare it unsupported |

Some measured cases move: GPT-2 steering ran at layer 8 (depth 2/3) and now runs at 3 and 6; the
14B rows move from layers 8/16/24 to their depth fractions; the 14B and Nemotron rows that pinned
`residual=plain` now run the documented default, with `plain` as a declared alternative.

**Existing runs are not renamed.** Rows and layers change, so a saved run is a record of the spec
it ran, under that spec's name, and claiming it is an instance of the new workload would be false.
The manager displays saved coordinates without consulting live definitions. `docs/findings.md` keeps
citing the old names with their run directories.

**Layout.** `isb/workloads/<methodology>.py`, `isb/models.py`, `isb/suites.py`; `Depth`, `Row`,
`Workload` and `instantiate` beside `CellConfig` in `isb/sweep/spec.py`; `isb/specs/` is removed.
Out of scope here: the construct probes and `scripts/perf.py`, which keep their own entry points. The SOMNA
evaluation's `somna-eq*` suites run through `bench.py` (`scripts/run_somna_baselines.py` orders
EQ1-EQ3 baselines first and checks bf16 and prefix caching off). A suite entry may keep only some
rows (`labels`, each of which one of its workloads must have) and set the decode length of every
generation regime (`new_tokens`); the SOMNA suites use both to run only the rows their figures and
table plot. Since 2026-12-03 they bind 256 UltraChat first turns (64 decode tokens) and 256
uncropped WikiText paragraphs, and sweep B = 1 (a 16-unit stratified sample), 16, 64 and 256; the
harvest row is four adjacent mid layers (`MidContiguousLayers`), and the `*_layers` workloads
(`logit_lens_layers`, `activation_harvest_layers`, `gen_steering_layers`, `gen_readout_layers`)
carry the K = 1, 4, 16 and every-layer rows of `somna-eq2-k-sweep` (the decode cells take
`layers`: a write gives each listed layer `alpha / K`, a read returns `[new_tokens, K, B, d]`, units along dim -2).
The `gen_steering_layers` rows steer at alpha 1 (alpha 6 over 16 or more layers drives the
norm-scaled bf16 stream nonfinite), and a K above the layers a model has below its final layer is
not applicable instead of repeating the every-layer row. The EQ2 suites run eager engines only:
the coalescing and K sweeps compare `nnsight-vllm/paper` and its eager opt configs with the eager
plain floors.
Rebinding a case's data (`spec_with_data`) also moves a `calibrate_on` threshold set to the new
source, so the monitor's "half flagged" is half of the prompts the suite serves. Its EQ5
measurements (decode
TPOT against tapped layers, salted prefix-cache TTFT and pollution, AST instrumentation, mixed
traffic) need engine options and request mixes no cell expresses, so `scripts/somna_eq5.py` runs
them directly on the paper image, one container per engine.

### 12.17 Load patterns: how requests are issued (2026-10-20; open loop and per-workload patterns 2026-10-21)

**Problem.** Every timed regime so far is one call repeated. `interactive` is MLPerf's SingleStream
(one unit per call, the next call after the previous returns); `batched` is `vllm bench latency` or
MLPerf's MultiStream (one fixed batch, repeated). Neither issues requests the way inference-engine
benchmarks do, and they are the patterns where a serving engine has least to schedule: a 16-prompt,
one-token call is a single prefill on either engine (measured 38 ms plain vLLM, 32 ms plain HF on
Qwen2.5-7B, A100). §5 already listed bulk harvesting and multi-tenant serving as regimes; this
section adds them as the two standard patterns.

**Patterns.** Three regime kinds, keyed by kind plus setting so a run holds several:

| Regime | Standard counterpart | Issue | Recorded |
|---|---|---|---|
| `offline/b<B>`, `offline/all` | MLPerf Offline; `vllm bench throughput` (`LLM.generate(all prompts)`); SGLang `bench_offline_throughput` | `units` units as one sweep, `B` per call (all at once for `all`), calls back to back | units/s over the median pass; pass time (`median_latency_ms`); per-call latency |
| `concurrent/c<C>` | closed-loop serving: `vllm bench serve --max-concurrency`, SGLang `bench_serving`, AIPerf's concurrency sweep | `units` single-unit calls from `C` clients, each issuing its next as soon as its previous returns | units/s; request latency p50 (`median_latency_ms`), p90, p99, mean |
| `open/r<R>` | open-loop serving: MLPerf Server, `vllm bench serve --request-rate` | `units` single-unit calls arriving at `R` per second (seeded Poisson), each issued on arrival whatever the system is doing | achieved units/s; request latency from scheduled arrival, p50 (`median_latency_ms`), p90, p99, mean; offered rate; most requests in flight |

Each timed record carries `latency_kind`, what its `median_latency_ms` is the median of (`call`,
`pass` or `request`, from the regime-kinds table `REGIME_KINDS` in `isb/sweep/spec.py`), and a ratio
divides only records of one kind. Gamma (bursty) arrivals and a request deadline are not
implemented: a pass issues a finite number of requests, so an overloaded system drains after the
last arrival. Such a system's request latency grows with the pass length, so an open-loop record
whose median pass lasts more than 1.1 times the arrival span plus one request's service time (the
fastest request's latency, which the last request takes with nothing queued; a record from before
request latencies were kept is judged on the span alone) is `saturated` (`isb/perf/load.py`
`kept_up`) and gives no overhead ratio; the seeded schedule's own span is the
yardstick, since 128 arrivals at seed 0 span 147/R seconds rather than 127/R. The survey of how these tools
issue requests is `docs/inference-benchmark-survey.md`; the background, what each pattern tests and
which workloads take which pattern is `docs/request-patterns.md`.

**Declared per workload.** Each workload lists the load patterns that match how its methodology is
used (`Workload.load_patterns`), by who controls the arrival process: `offline` for research jobs,
where the researcher's own loop over a held dataset is a closed loop (lenses, ablation, the patching
methods, activation harvesting, Jacobian collection); `concurrent` and `open` only where a
deployment runs the method once per live request (steering, steered generation, per-step capture);
and none for a job that is one sequential computation (DAS: each step needs the previous step's
rotation, and upstream sweeps train one fit after another) or whose per-prompt outputs cannot be
stacked and scored (the attention pattern, which vLLM also cannot read). Those run single stream in
their own `interactive` regime. A suite's load applies only to the workloads that declare it; the
others report it as a skipped row with the reason, so no run times a combination nobody uses. The
evidence for each declaration is in `docs/request-patterns.md`.

**Derived, not authored.** A load pattern names no data of its own. A suite entry (or `bench run
--offline UNITS:B,... --concurrent UNITS:C,... --open UNITS:R,...`) lists `Offline` /
`Concurrent` / `Open` loads, and `instantiate` derives the regimes from the workload's own: offline
from its batched regime, else its single-unit interactive or generation regime, else its first
interactive regime, at every requested B (every cell takes a unit list, so a chunk of B units is
one call: B pairs for activation patching, B prompts decoded together for generation steering),
except a whole-list regime (`aggregate=False`), whose cell reduces its units to one output and so
sweeps at B=1 only (Jacobian collection, one prompt per call with the mean kept on the client);
concurrent and open from that single-unit regime (decode length kept). The derived regime reuses
the template's data source at the load's unit count. Regimes without load settings freeze to the
same experiment record as before, and each load regime records only its own pattern's settings
(`LOAD_FIELDS[kind]`), so adding a pattern changes no existing experiment identity; coordinates
carry a `load` object only on load regimes.

**Timing.** One untimed warm-up (a full pass offline; one request per client concurrently; one
request open loop), then three timed sweeps for every pattern (2026-10-24; before that date the
concurrent and open patterns ran one). A pass is timed between CUDA syncs, a request from issue to
return, or open loop from its scheduled arrival, so an arrival the system is too busy to take counts against it rather than slowing the
arrivals (the closed loop's coordinated omission). The open loop issues each request on a thread of
its own; the arrival times are the same for every pass and backend. Parameter copies are made
before the clock as in §12.13 (`isb/perf/load.py`). The baseline and the plain request (`be.plain`
over each call's units) run under the same pattern, giving `overhead_vs_baseline` and
`overhead_vs_vanilla`.

**Concurrency and the serial server.** A backend that declares `concurrent_requests` opens a
session in which every client submits at once: nnsight's async vLLM backend moves its persistent
event loop to a thread and schedules each call's coroutine there, so a trace is built and submitted
before its first await and two traces never interleave on the model's one interleaver (the same
property nnsight's own server relies on). Plain vLLM runs its `AsyncLLM` the same way. Any other
backend (HF, the sync engine) is driven
through one first-come, first-served gate, which is what a serial server does with concurrent
clients: every request after the first waits for those ahead of it, the wait counts toward request
latency, and the result records `serial: true` (a plain `threading.Lock` lets the client that just
finished barge ahead of a waiting one, so one client ran most of a pass and the other's request
carried the whole wait; measured 2026-10-24, two clients on the sync engine, plain requests p50 at
the service time and p90 at the pass time). The open loop uses the same session or gate. The
executor never interleaves calls a backend has not declared safe.

**Correctness.** After the timed passes, check calls cover the first `score_units` (16) units in the
pattern's form, and their outputs are scored; the other units are timed only, since a sweep's full
outputs can exceed host memory (an all-layer logit lens over 256 prompts is 17 GB). For correctness,
an offline cell is scored against the reference's per-unit outputs (`offline_perprompt`, recorded once
per run after the first offline regime's timed passes, as a batched regime records `batched_perprompt`
after its own). An offline call can cover more units than are scored, so the executor keeps the
leading rows the per-unit outputs fill, since one unit may fill several rows (decode steps, a
harvest's tokens). Concurrent and open-loop calls are single-unit, so they are scored against the
reference's same regime.
Load regimes run no effect guard: the write's non-vacuity is checked in the workload's own regimes.

**Suites.** `nnsight-load-offline` (steering, logit lens, ablation, activation harvesting; 256
units, B = 1, 16, 64, all; activation patching and steered generation, 64 units at B = 1; HF against
the sync engine), `nnsight-load-concurrent` (steering, steered generation, per-step capture; 128
requests, C = 1, 4, 16, 64; HF, the sync engine and the async engine) and `nnsight-load-open` (the
same workloads; 128 requests at 4, 16 and 64 per second; HF and the async engine), all on nnsight
0.8.1 with HF as the reference. The sync engine stays out of the open loop: it serves one request at
a time like HF, so its open-loop latency follows from its single-request time. The async engine's
offline rows run each chunk as B gathered requests on the same engine (2026-10-24; the earlier
second, sync engine is gone).

**Capped offline regimes (2026-12-03).** `Offline(units, batch_sizes, max_calls=N)` holds a regime
to N calls: a batch size that would need more runs the length-stratified sample of `B * N` units
(`stratified`: the unit at the middle of each of `B * N` equal quantile bins of the pool sorted by
character length, in source order) and
records the pool size as `sampled_from`. A sampled regime serves different units from its
siblings, so it keeps its own per-unit reference (`offline_perprompt/b<B>`). A B = 1 offline
regime's check output is that per-unit reference, with no second set of check calls. An uncapped
regime's record and experiment id are unchanged.

**Token times (2026-12-03).** A generating request reports its time to first token and its mean
time per later token to a process-wide collector (`isb/perf/load.py`), which each runner drains
before a pass and keeps for timed passes; `LoadResult.summary()` gains `ttft_*` and `tpot_*` keys
when a request reported. Every serving engine is clocked at one boundary, vLLM's own
`AsyncLLM.generate` stream (`clocked_stream`): nnsight's async engine and interp-engine wrap the
engine's `generate`, and vLLM-Lens wraps the stream its patch reads (`_original_generate`), so
the capture and hook-result collection its patch runs before yielding the final output is in
`request_ms` and outside the token times. Every blocking engine (`vllm.LLM`, under nnsight's sync
mode and vLLM-Lens's offline mode) is built with stats on and its `generate` wrapped once
(`record_blocking_engine`), so a plain call, a cell's call and the call an nnsight trace or
installed edit makes underneath each report vLLM's own `RequestOutput.metrics` once. HF `generate`
uses a timestamp-only streamer whose clock starts when `generate` hands over the prompt. A
one-token request reports nothing. The first token counts from the moment the request is handed
to the engine, so open-loop queueing before that is in `request_ms` only.

**Timed-run lock under torchrun (2026-12-03).** With `ISB_TIMED_LOCK` set, rank 0 of a
multi-rank job takes the host lock and publishes each timed block through a gate file named by
the job's `MASTER_PORT`; the other ranks wait at the gate on the host CPU, so no rank runs timed
work and no collective waits while another job holds the lock. A block ends with a rank barrier
before rank 0 releases the lock. The launcher refuses a lock path that is a directory, and
records in each job's `execution.json` whether the lock was on (`timed_lock`).

### 12.18 Latency breakdown and run audit (2026-10-26 to 2026-10-29)

**Phase profiler** (`isb/perf/phase_profiler.py`, launched by `scripts/profile_phases.py`, one
container per case and config through the system's own `compose.yml`): where one row's wall time
goes, measured inside one engine. The profiler builds the backend as `isb.jobs.entry` does and binds
each row as the harness does, with the harness's warm-up and trial counts. Each row runs three
times in the same engine (uninstrumented, instrumented, uninstrumented), so a record carries the
instrumentation's own cost. A call's time is the sum of client preparation, request transfer,
engine time, output transfer and client post-processing. Engine time is charged instant by instant
to interpretability-system code (`hook`), to lens projection, device-to-host copies and the packing
of saves (`readout`), or to the rest of the engine; GPU activity comes from one `torch.profiler`
session whose clock is fitted to the host clock. Using the compiled `vllm-plain` floor of the same
workload, vLLM version and GPU count profiled into the same directory, `--combine` splits each
profile into four segments: the compiled base engine, the eager or graph-break cost (signed),
hook dispatch and edit, and readout with host transfer. The module docstring holds the contract.

**Run audit** (`scripts/audit_runs.py`): a set of run directories passes when all of these hold.
Every job completed with an image id and a recorded check of its reserved GPUs (the launcher
fails a job whose reserved GPU is in use, so a completed job started on idle GPUs). Every run came from one source commit (or the commits named by `--allow-commits`, each
with one source hash). The backends of an experiment loaded one model identity. No row is in a
hard failure state (`JOB_FAILED`, `NO_REFERENCE`, `INCOMPATIBLE`, `INVALID_OUTPUT`). In a run that
includes a `vllm-plain` config, every timed vLLM row that is not `saturated` has
`overhead_vs_plain_vllm`, the floor of its own engine mode; rows of the `opt/taps` and `static`
configs run a mode no `vllm-plain` config runs and fail this check. Warnings: an
`INVALID_REFERENCE` row, an `UNSUPPORTED` row without a reason, a latency coefficient of variation
above 0.20, and a timed vLLM row that is not `saturated` without `overhead_vs_vanilla`.
