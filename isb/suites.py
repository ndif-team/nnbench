"""Suites: named run recipes. A suite says which workloads run on which models,
on which backends against which reference, and how much data, which regimes, which realizations and
what timing. `bench.py run --suite <name>` runs one; command-line options override its settings.
Suites never carry intervention semantics: those are the workloads' rows.
"""
from __future__ import annotations

import dataclasses
import re
from dataclasses import dataclass

from .sweep.spec import Concurrent, Offline, Open


@dataclass(frozen=True)
class Entry:
    """Workloads × models, with optional data settings for this entry: `size` resizes each regime's
    default source (batched regimes stay at most 16), `data` ("source[:n]") rebinds every regime,
    `regimes` keeps a subset of regime kinds, `loads` adds load patterns (isb.sweep.spec Offline /
    Concurrent / Open) derived from each workload's own regimes, for the workloads
    that declare the pattern. `split_rows` runs each row as a case of its own, so each row gets
    its own job and engine: a system that builds its engine from the locations a case touches
    (nnsight's `taps`) then serves exactly that row's. `labels` keeps only the rows with those
    labels, each of which some workload of the entry must have; `new_tokens` sets the decode length
    of every generation regime."""
    workloads: tuple
    models: tuple
    size: int | None = None
    data: str | None = None
    regimes: tuple | None = None
    loads: tuple = ()
    split_rows: bool = False
    labels: tuple | None = None
    new_tokens: int | None = None


@dataclass(frozen=True)
class Suite:
    name: str
    entries: tuple
    backends: tuple
    reference: str | None
    realizations: str = "default"       # "default" | "all"
    comparison: str = "correctness"
    timeout: int = 1800


_SMALL = ("logit_lens", "jacobian_lens", "steering", "gen_steering", "activation_patching",
          "gen_patching", "ablation", "attention_pattern", "attribution_patching", "das",
          "jacobian_collect", "activation_harvest", "gen_capture", "residual_readout",
          "steering_layers", "activation_harvest_layers", "conditional_gen_monitor",
          "attention_slice", "probe_readout")
_NNSIGHT = ("nnsight-hf/default", "nnsight-vllm/default")
# Plain vLLM at each release a system under comparison runs (vllm-lens and vllm-hook 0.19.1,
# TransformerLens 0.20.2, nnsight 0.8.1 0.27.1, interp-engine 0.28.0), compiled and eager.
_FLOORS = {version: (f"vllm-plain/{version}", f"vllm-plain/{version}/eager")
           for version in ("0-19-1", "0-20-2", "0-27-1", "0-28-0")}



def _dmi_with_floor(tp):
    """DMI-Lib 1.2.0 and the plain vLLM release it runs on, compiled and eager."""
    return (f"dmi-lib/1-2-0{tp}", f"vllm-plain/0-27-1{tp}", f"vllm-plain/0-27-1/eager{tp}")


# The rows the SOMNA figures plot (nnsight-paper docs/evaluation-plan.md, Figs. 6 to 8)
_W1_STEER = "add toward ' Rome' at half depth, every step, scaled by each token's norm"
_W2_HARVEST = "half depth residual stream, all valid tokens"
_W2_GEN_CAPTURE = "half depth residual stream, every decode step"
_W2_HARVEST_ALL = "every layer residual stream, all valid tokens"
_W3_LENS = "every layer, last token"
_W5_MONITOR = "probe at 0.35 depth, steer flagged requests at 0.65 depth, half flagged"
_W5_READOUT = "probe at 0.35 depth, steer flagged requests at 0.65 depth, none flagged"
# Open-loop arrival rates at 0.1, 0.25, 0.5, 0.75 and 1.0 of plain vLLM 0.33.0's saturated
# throughput on Llama-3.1-70B over four GPUs (offline B=256, run 20261201T023413Z-a6ee3071): about
# 600 req/s for an 8-token generation and 1,000 req/s for a prefill-only read.
_GEN_RATES = (60, 150, 300, 450, 600)
_READ_RATES = (100, 250, 500, 750, 1000)

SUITES = {s.name: s for s in (
    # gpt2 + SmolLM2-135M: every workload on one modest GPU, with every realization the nnsight
    # cells declare (the naive ports are the frontier markers). SmolLM2 is the fused-residual family.
    Suite("smoke",
          entries=(Entry(_SMALL, ("gpt2",)), Entry(("logit_lens",), ("smollm2-135m",))),
          backends=_NNSIGHT, reference="nnsight-hf/default", realizations="all"),
    # Qwen2.5-14B for the tensor-parallel equivalence check: each parallel config is scored
    # against single-GPU vLLM of the same release running the SAME cell, so a cell only needs to
    # run and be deterministic. Interactive and generation regimes only. The opt configs run
    # other cells; they take their own run with the single-GPU opt config as the reference
    # (`--backends nnsight-vllm/0-8-2/opt nnsight-vllm/0-8-2/opt/tp2 --reference nnsight-vllm/0-8-2/opt`).
    Suite("parallel",
          entries=(Entry(("logit_lens", "steering", "ablation", "activation_patching", "gen_steering"),
                         ("qwen2.5-14b",), size=32, regimes=("interactive", "generation")),),
          backends=("nnsight-vllm/0-8-2", "nnsight-vllm/0-8-2/tp2", "nnsight-vllm/0-8-2/tp4"),
          reference="nnsight-vllm/0-8-2", realizations="all", comparison="equivalence"),
    # NVIDIA Nemotron 3 Nano, a hybrid Mamba-2 + sparse-attention decoder. The
    # residual stream is additive across all block types, so the residual-stream workloads port
    # unchanged; ablation runs its mixer rows. Measured results for the 4B (2026-06-19) are in
    # findings.md; every vLLM verdict there reduces to the documented gaps
    # (interp-methods-catalog.md). The 30B-A3B MoE needs a multi-GPU config.
    Suite("nemotron",
          entries=(Entry(("logit_lens", "steering", "ablation"), ("nemotron3-nano-4b",), size=32,
                         regimes=("interactive",)),),
          backends=_NNSIGHT, reference="nnsight-hf/default", realizations="all"),
    # Cross-system comparison on Qwen2.5-7B-Instruct (28 layers, the cluster's
    # model cache has it): every system's documented realization of the same rows, against nnsight
    # on HF.
    Suite("cross-system",
          entries=(Entry(("logit_lens", "steering", "ablation"), ("qwen2.5-7b",), size=32,
                         regimes=("interactive",)),
                   Entry(("gen_steering", "activation_patching", "activation_harvest", "gen_capture"),
                         ("qwen2.5-7b",), size=16)),
          backends=("nnsight-hf/default", "nnsight-vllm/default", "vllm-lens/default",
                    "interp-engine-vllm/default", "transformer-lens-vllm/default",
                    "vllm-plain/0-19-1", "vllm-plain/0-20-2", "vllm-plain/0-28-0"),
          reference="nnsight-hf/default", timeout=3600),
    # nnsight releases on HF and on vLLM, same rows, batch sizes and precision on both sides: 0.7.0
    # and 0.8.1 each on HF against vLLM. HF runs sdpa attention in bf16; vLLM runs nnsight's
    # documented default, the sync engine, eager. Timings cover the request only: every engine
    # loads once per job, before warm-up.
    # Standard request patterns on nnsight 0.8.1, HF against vLLM, each on the workloads that
    # declare it. Offline is `vllm bench throughput` / MLPerf Offline: 256 units as one sweep, B per
    # call, B=all handing vLLM every unit at once (HF pads them into one batch, which may not fit: a
    # finding); activation patching and steered generation sweep 64 units at B=1 and B=16.
    Suite("nnsight-load-offline",
          entries=(Entry(("steering", "logit_lens", "ablation", "activation_harvest"),
                         ("qwen2.5-7b", "qwen3-32b"), regimes=("offline",),
                         loads=(Offline(256, (1, 16, 64, None)),)),
                   Entry(("activation_patching", "gen_steering"), ("qwen2.5-7b", "qwen3-32b"),
                         regimes=("offline",), loads=(Offline(64, (1, 16)),)),
                   # one prompt per call is ceil(d_model/dim_batch) backward passes (43 at d=4096,
                   # dim_batch 96):
                   # few units, B=1 only (how jacobian-lens shards a corpus)
                   Entry(("jacobian_collect",), ("qwen2.5-7b", "qwen3-32b"),
                         regimes=("offline",), loads=(Offline(8, (1,)),))),
          backends=("nnsight-hf/0-8-1", "nnsight-vllm/0-8-1"),
          reference="nnsight-hf/0-8-1", timeout=7200),
    # Closed-loop serving (`vllm bench serve --max-concurrency`, AIPerf's concurrency sweep): 128
    # single-unit requests from C clients. HF and the sync engine take one request at a time (a
    # serial server); the async engine takes them together.
    Suite("nnsight-load-concurrent",
          entries=(Entry(("steering", "logit_lens", "gen_steering", "gen_capture"),
                         ("qwen2.5-7b", "qwen3-32b"), regimes=("concurrent",),
                         loads=(Concurrent(128, (1, 4, 16, 64)),)),),
          backends=("nnsight-hf/0-8-1", "nnsight-vllm/0-8-1", "nnsight-vllm/0-8-1/async"),
          reference="nnsight-hf/0-8-1", timeout=7200),
    # Open-loop serving (MLPerf Server, `vllm bench serve --request-rate`): 128 single-unit
    # requests arriving at 4, 16 and 64 per second. On Qwen2.5-7B the rates fall below, between and
    # above HF's and the async engine's measured closed-loop capacity (steering 35 and 110 units/s,
    # steered generation about 5 and 58). The sync engine is left out: it serves one request at a
    # time like HF, so its open-loop latency follows from its single-request time.
    Suite("nnsight-load-open",
          entries=(Entry(("steering", "logit_lens", "gen_steering", "gen_capture"),
                         ("qwen2.5-7b", "qwen3-32b"), regimes=("open",),
                         loads=(Open(128, (4, 16, 64)),)),),
          backends=("nnsight-hf/0-8-1", "nnsight-vllm/0-8-1/async"),
          reference="nnsight-hf/0-8-1", timeout=7200),
    Suite("nnsight-versions",
          entries=(Entry(("logit_lens", "steering", "ablation"), ("qwen2.5-7b", "qwen3-32b"),
                         size=32),
                   Entry(("gen_steering", "activation_patching"), ("qwen2.5-7b", "qwen3-32b"),
                         size=16)),
          backends=("nnsight-hf/0-8-1", "nnsight-vllm/0-8-1",
                    "nnsight-hf/0-7", "nnsight-vllm/0-7"),
          reference="nnsight-hf/0-8-1", timeout=3600),
    # The same three studies on Qwen2.5-72B-Instruct in bf16, which needs two GPUs: HF splits its
    # layers across them (device_map="auto", the */gpu2 configs), vLLM shards each layer (tensor
    # parallel, the */tp2 configs). The weights come from the group's shared cache
    # (ISB_MODEL_CACHE). 0.7 is left out; the all-layer lens skips B=all, whose saves exceed memory.
    Suite("nnsight-large-versions",
          entries=(Entry(("logit_lens", "steering", "ablation"), ("qwen2.5-72b",), size=32),
                   Entry(("gen_steering", "activation_patching"), ("qwen2.5-72b",), size=16)),
          backends=("nnsight-hf/0-8-1/gpu2", "nnsight-vllm/0-8-1/tp2"),
          reference="nnsight-hf/0-8-1/gpu2", timeout=7200),
    Suite("nnsight-large-offline",
          entries=(Entry(("steering", "ablation"), ("qwen2.5-72b",), regimes=("offline",),
                         loads=(Offline(256, (1, 16, 64, None)),)),
                   Entry(("logit_lens",), ("qwen2.5-72b",), regimes=("offline",),
                         loads=(Offline(256, (1, 16, 64)),))),
          backends=("nnsight-hf/0-8-1/gpu2", "nnsight-vllm/0-8-1/tp2"),
          reference="nnsight-hf/0-8-1/gpu2", timeout=7200),
    Suite("nnsight-large-concurrent",
          entries=(Entry(("steering", "activation_patching", "gen_steering"), ("qwen2.5-72b",),
                         regimes=("concurrent",), loads=(Concurrent(128, (1, 4, 16, 64)),)),),
          backends=("nnsight-hf/0-8-1/gpu2", "nnsight-vllm/0-8-1/async/tp2"),
          reference="nnsight-hf/0-8-1/gpu2", timeout=10800),
    # Llama-3.3-70B-Instruct in bf16 on four 80 GB A100s: HF splits its layers across them
    # (device_map="auto", the */gpu4 configs), vLLM shards each layer (tensor parallel, */tp4).
    # Speed: each workload under the load patterns that match how it is used
    # (docs/request-patterns.md), nnsight 0.8.1 and 0.7 on each engine. The sync engine takes the
    # offline pattern; the async engine, which takes concurrent requests, the serving patterns.
    Suite("llama70b-offline",
          entries=(Entry(("logit_lens",), ("llama3.3-70b",), regimes=("offline",),
                         loads=(Offline(256, (1, 16, 64)),)),
                   Entry(("activation_patching",), ("llama3.3-70b",), regimes=("offline",),
                         loads=(Offline(64, (1,)),))),
          backends=("nnsight-hf/0-8-1/gpu4", "nnsight-hf/0-7/gpu4",
                    "nnsight-vllm/0-8-1/tp4", "nnsight-vllm/0-7/tp4"),
          reference="nnsight-hf/0-8-1/gpu4", timeout=10800),
    Suite("llama70b-concurrent",
          entries=(Entry(("steering",), ("llama3.3-70b",), regimes=("concurrent",),
                         loads=(Concurrent(128, (1, 16, 64)),)),
                   Entry(("gen_steering",), ("llama3.3-70b",), regimes=("concurrent",),
                         loads=(Concurrent(64, (1, 16, 64)),))),
          backends=("nnsight-hf/0-8-1/gpu4", "nnsight-hf/0-7/gpu4",
                    "nnsight-vllm/0-8-1/async/tp4", "nnsight-vllm/0-7/async/tp4"),
          reference="nnsight-hf/0-8-1/gpu4", timeout=10800),
    # Open loop on HF and the async engine (docs/request-patterns.md): 128 steering requests arriving
    # at 4, 16 and 64 per second, below, between and above the two engines' closed-loop capacity.
    Suite("llama70b-open",
          entries=(Entry(("steering",), ("llama3.3-70b",), regimes=("open",),
                         loads=(Open(128, (4, 16, 64)),)),),
          backends=("nnsight-hf/0-8-1/gpu4", "nnsight-hf/0-7/gpu4",
                    "nnsight-vllm/0-8-1/async/tp4", "nnsight-vllm/0-7/async/tp4"),
          reference="nnsight-hf/0-8-1/gpu4", timeout=10800),
    # Coverage: every load pattern the five workloads declare, 16 units each, on nnsight 0.8.1 and
    # 0.7.
    Suite("llama70b-coverage-offline",
          entries=(Entry(("logit_lens", "steering", "ablation", "activation_patching", "gen_steering"),
                         ("llama3.3-70b",), regimes=("offline",), loads=(Offline(16, (1, 16)),)),),
          backends=("nnsight-hf/0-8-1/gpu4", "nnsight-hf/0-7/gpu4", "nnsight-vllm/0-8-1/tp4",
                    "nnsight-vllm/0-7/tp4"),
          reference="nnsight-hf/0-8-1/gpu4", timeout=7200),
    Suite("llama70b-coverage-serving",
          entries=(Entry(("logit_lens", "steering", "gen_steering"), ("llama3.3-70b",),
                         regimes=("concurrent", "open"),
                         loads=(Concurrent(16, (4,)), Open(16, (4.0,)))),),
          backends=("nnsight-hf/0-8-1/gpu4", "nnsight-hf/0-7/gpu4",
                    "nnsight-vllm/0-8-1/async/tp4", "nnsight-vllm/0-7/async/tp4"),
          reference="nnsight-hf/0-8-1/gpu4", timeout=7200),
    # The fastest form each engine offers on nnsight 0.8.1, one prompt per call
    # (docs/large-model-handoff.md on four GPUs): HF splitting the layers (gpu4) or sharding them with
    # transformers tensor parallelism (tp4); on vLLM the default cell, installed edits, and edits with
    # CUDA-graph taps; plain vLLM 0.27.1 compiled and eager, the floor for each engine mode.
    Suite("llama70b-fastest",
          entries=(Entry(("logit_lens", "steering", "ablation", "gen_steering"), ("llama3.3-70b",),
                         size=16, regimes=("interactive", "generation")),
                   Entry(("activation_patching",), ("llama3.3-70b",), size=16,
                         regimes=("interactive",))),
          backends=("nnsight-hf/0-8-1/gpu4", "nnsight-hf/0-8-1/tp4",
                    "nnsight-vllm/0-8-1/tp4", "nnsight-vllm/0-8-1/opt/tp4",
                    "nnsight-vllm/0-8-1/opt/taps/tp4", "vllm-plain/0-27-1/tp4",
                    "vllm-plain/0-27-1/eager/tp4"),
          reference="nnsight-hf/0-8-1/gpu4", timeout=3600),
    # Qwen3.5-4B with the upstream fitted Jacobian lens (its `jlens` asset).
    Suite("fitted-jlens",
          entries=(Entry(("jacobian_lens",), ("qwen3.5-4b",)),),
          backends=_NNSIGHT, reference="nnsight-hf/default"),
    # Cost against the number of hooked layers on Qwen2.5-7B, one row per job (each row's engine
    # serves only that row's layers): the steering edit at the first k layers on every system that
    # edits the residual stream, and plain vLLM at each of their releases. interp-engine is left
    # out: its static config bakes taps at every layer whatever the case touches (load_model's
    # `static_points="auto"` default, interp-engine 1.12.0 load.py).
    Suite("layer-count-steering",
          entries=(Entry(("steering_layers",), ("qwen2.5-7b",), split_rows=True),),
          backends=("nnsight-hf/0-8-1", "nnsight-vllm/0-8-1", "nnsight-vllm/0-8-1/opt/taps",
                    "transformer-lens-vllm/opt", "vllm-lens/default",
                    *_FLOORS["0-19-1"], *_FLOORS["0-20-2"], *_FLOORS["0-27-1"]),
          reference="nnsight-hf/0-8-1", timeout=3600),
    # The same layer counts as a read on vLLM-Hook, whose worker captures hidden states only:
    # the residual stream after each of the first k layers at the last token, held in memory
    # (default) or written to disk (disk), against plain vLLM 0.19.1.
    Suite("layer-count-readout",
          entries=(Entry(("residual_readout",), ("qwen2.5-7b",), split_rows=True),),
          backends=("nnsight-hf/0-8-1", "vllm-hook/default", "vllm-hook/disk", *_FLOORS["0-19-1"]),
          reference="nnsight-hf/0-8-1", timeout=3600),
    # Bytes moved from the engine to the client against cost, on every containerized system: the
    # last-token residual stream of the first k layers (B = 1 and 16), the residual stream at every
    # valid token of the first k layers, and the every-layer logit lens. Each harvest call holds up
    # to [n_layers, 1,097 tokens, d_model] on the client, so the harvest keeps its 16 paragraphs.
    Suite("transfer-volume",
          entries=(Entry(("residual_readout", "logit_lens"), ("qwen2.5-7b",), size=32,
                         split_rows=True),
                   Entry(("activation_harvest_layers",), ("qwen2.5-7b",), split_rows=True)),
          backends=("nnsight-hf/0-8-1", "nnsight-vllm/0-8-1", "nnsight-vllm/0-8-1/opt/taps",
                    "vllm-lens/default", "vllm-hook/default", "vllm-hook/disk",
                    "transformer-lens-vllm/opt", "interp-engine-vllm/default",
                    "interp-engine-vllm/static", *(b for floors in _FLOORS.values() for b in floors)),
          reference="nnsight-hf/0-8-1", timeout=3600),
    # SOMNA evaluation (nnsight-paper docs/evaluation-plan.md): each suite runs only the rows its
    # figure or table plots. Every backend list puts the baselines first: the reference, the
    # external systems, then the plain vLLM release each of them runs on (compiled and eager), and
    # nnsight's paper branch last (`*/opt/taps`: SOMNA with declared taps; the trace configs: SOMNA
    # dynamic). Every config runs bf16 with prefix caching off; scripts/run_somna_baselines.py runs
    # these suites in that order and checks both.
    # EQ1 offline batch sweep on the Llama-3.1 dense ladder (Fig. 6 rows 1 and 3): decode steering
    # (W1), harvesting (W2), the logit lens (W3) and the conditional monitor (W5), B from 1 to 256.
    # DMI-Lib (harvesting only) and its vLLM 0.27.1 floor run at 8B and 70B; neither has a tp8 config.
    *(Suite(f"somna-eq1-offline-{size}",
            entries=(Entry(("gen_steering", "activation_harvest", "logit_lens",
                            "conditional_gen_monitor"), (model,), regimes=("offline",),
                           loads=(Offline(256, (1, 16, 64, 256)),),
                           labels=(_W1_STEER, _W2_HARVEST, _W3_LENS, _W5_MONITOR)),),
            backends=(f"nnsight-hf/0-8-1{hf}", f"vllm-lens/1-3-0/opt{tp}",
                      f"interp-engine-vllm/1-14-3/static/sites{tp}",
                      f"vllm-plain/0-30-0{tp}", f"vllm-plain/0-30-0/eager{tp}",
                      f"vllm-plain/0-28-0{tp}", f"vllm-plain/0-28-0/eager{tp}",
                      f"vllm-plain/0-33-0{tp}", f"vllm-plain/0-33-0/eager{tp}",
                      *dmi,
                      f"nnsight-vllm/paper/opt/taps{tp}", f"nnsight-vllm/paper{tp}"),
            reference=f"nnsight-hf/0-8-1{hf}", timeout=14400)
      for size, model, tp, hf, dmi in (
          ("8b", "llama3.1-8b", "", "", _dmi_with_floor("")),
          ("70b", "llama3.1-70b", "/tp4", "/tp4", _dmi_with_floor("/tp4")),
          ("405b", "llama3.1-405b-fp8", "/tp8", "/tp8", ()))),
    # EQ1 online open-loop Poisson serving on Llama-3.1-70B over four GPUs (Fig. 6 row 2), the
    # AsyncLLM configs, at the _GEN_RATES / _READ_RATES loads. Correctness is scored in
    # somna-eq1-offline-70b, so there is no reference. activation_harvest has no single-unit regime
    # to derive the open pattern from, so harvesting runs online as gen_capture, the per-step read.
    Suite("somna-eq1-online-70b",
          entries=(Entry(("gen_steering", "conditional_gen_monitor", "gen_capture"),
                         ("llama3.1-70b",), regimes=("open",),
                         loads=(Open(256, _GEN_RATES, passes=2),),
                         labels=(_W1_STEER, _W5_MONITOR, _W2_GEN_CAPTURE)),
                   Entry(("logit_lens",), ("llama3.1-70b",), regimes=("open",),
                         loads=(Open(256, _READ_RATES, passes=2),), labels=(_W3_LENS,))),
          backends=("vllm-lens/1-3-0/opt/async/tp4", "interp-engine-vllm/1-14-3/static/sites/tp4",
                    "vllm-plain/0-30-0/tp4", "vllm-plain/0-28-0/tp4", "vllm-plain/0-33-0/tp4",
                    "vllm-plain/0-33-0/eager/tp4",
                    "nnsight-vllm/paper/async/opt/taps/tp4", "nnsight-vllm/paper/async/tp4"),
          reference=None, timeout=14400),
    # EQ2 site-level coalescing on Llama-3.1-8B (Fig. 7), nnsight's paper engines with and without
    # it (NNSIGHT_VLLM_COALESCE=0) against plain vLLM 0.33.0: (a) the logit lens and (b) the
    # every-layer harvest in prefill, (c) the monitor's per-step readout with no request flagged and
    # (d) the full monitor in decode. Scored for equivalence against the coalescing trace engine:
    # coalescing must not change what a request reads.
    Suite("somna-eq2-coalesce",
          entries=(Entry(("logit_lens", "conditional_gen_monitor"), ("llama3.1-8b",),
                         regimes=("offline",), loads=(Offline(256, (1, 16, 64, 256)),),
                         labels=(_W3_LENS, _W5_READOUT, _W5_MONITOR)),
                   Entry(("activation_harvest_layers",), ("llama3.1-8b",), regimes=("offline",),
                         loads=(Offline(256, (1, 16, 64, 256)),), labels=(_W2_HARVEST_ALL,))),
          backends=("nnsight-vllm/paper", "vllm-plain/0-33-0", "vllm-plain/0-33-0/eager",
                    "nnsight-vllm/paper/no-coalesce", "nnsight-vllm/paper/opt/taps/no-coalesce",
                    "nnsight-vllm/paper/opt/taps"),
          reference="nnsight-vllm/paper", comparison="equivalence", timeout=7200),
    # EQ2's span-bounded probe check: the 16,384-feature SAE encoder (rows="token") and the EMA and
    # attention-pool probes (rows="span", attached on the engine so one call serves every request)
    # at B=64 and 256, with and without coalescing.
    Suite("somna-eq2-probes",
          entries=(Entry(("probe_readout",), ("llama3.1-8b",), regimes=("offline",),
                         loads=(Offline(256, (64, 256)),),
                         labels=("16,384-feature SAE encoder, last token",
                                 "2-way linear probe averaged over the token span (EMA, decay 0.9)",
                                 "multi-head attention-pool probe over the token span (8 heads)")),),
          backends=("nnsight-vllm/paper", "vllm-plain/0-33-0", "nnsight-vllm/paper/no-coalesce"),
          reference="nnsight-vllm/paper", comparison="equivalence", timeout=7200),
    # EQ3 tensor parallelism on Llama-3.1-70B (inline check): the same rows over four and eight
    # GPUs, scored for equivalence against four.
    Suite("somna-eq3-tp",
          entries=(Entry(("logit_lens", "gen_steering", "conditional_gen_monitor"),
                         ("llama3.1-70b",), size=32,
                         labels=(_W3_LENS, _W1_STEER, _W5_MONITOR)),),
          backends=("nnsight-vllm/paper/opt/taps/tp4", "vllm-plain/0-33-0/tp4",
                    "vllm-plain/0-33-0/tp8", "nnsight-vllm/paper/opt/taps/tp8"),
          reference="nnsight-vllm/paper/opt/taps/tp4", comparison="equivalence", timeout=7200),
    # EQ3 expert parallelism on Qwen3.5-35B-A3B (inline check): the same rows with the routed
    # experts split over two, four and eight GPUs (enable_expert_parallel), scored for equivalence
    # against two. The top-1 routed expert's activation is the row EP moves between ranks. The
    # paper's opt cells are registered for Llama only, so its taps configs record Unsupported on
    # this hybrid family and the trace configs carry the check.
    Suite("somna-eq3-ep",
          entries=(Entry(("logit_lens", "gen_steering", "conditional_gen_monitor"),
                         ("qwen3.5-35b-a3b",), size=32,
                         labels=(_W3_LENS, _W1_STEER, _W5_MONITOR)),
                   Entry(("moe_expert_slice",), ("qwen3.5-35b-a3b",),
                         labels=("top-1 routed expert activation, last token",))),
          backends=("nnsight-vllm/paper/ep2",
                    *(f"vllm-plain/0-33-0/ep{n}" for n in (2, 4, 8)),
                    *(f"nnsight-vllm/paper/ep{n}" for n in (4, 8)),
                    *(f"nnsight-vllm/paper/opt/taps/ep{n}" for n in (2, 4, 8))),
          reference="nnsight-vllm/paper/ep2", comparison="equivalence", timeout=7200),
    # EQ3 pipeline parallelism on Llama-3.1-70B (Fig. 8, PP=2 x TP=4 and PP=4 x TP=2): stage-local
    # decode steering, every-layer harvesting, and the monitor's cross-stage (layer 10 -> 50) and
    # remote-head (10 -> head -> 14) rows over 64 decode steps; vLLM-Lens is the PP-capable baseline.
    Suite("somna-eq3-pp",
          entries=(Entry(("gen_steering",), ("llama3.1-70b",), size=32, labels=(_W1_STEER,)),
                   Entry(("activation_harvest_layers",), ("llama3.1-70b",), size=32,
                         labels=(_W2_HARVEST_ALL,)),
                   Entry(("conditional_gen_monitor",), ("llama3.1-70b",), size=32, new_tokens=64,
                         labels=("probe at 1/8 depth, steer at 5/8 depth, half flagged",
                                 "logit-lens condition at 1/8 depth, steer at 0.175 depth, "
                                 "half flagged"))),
          backends=("vllm-lens/1-3-0/opt/pp2-tp4", "vllm-lens/1-3-0/opt/pp4-tp2",
                    "vllm-plain/0-30-0/pp2-tp4", "vllm-plain/0-30-0/pp4-tp2",
                    "vllm-plain/0-33-0/pp2-tp4", "vllm-plain/0-33-0/eager/pp2-tp4",
                    "vllm-plain/0-33-0/pp4-tp2", "vllm-plain/0-33-0/eager/pp4-tp2",
                    "nnsight-vllm/paper/opt/taps/pp2-tp4", "nnsight-vllm/paper/opt/taps/pp4-tp2"),
          reference=None, timeout=10800),
    # EQ4 kernel slices (Table 3) on one GPU: FlashAttention (Llama-3.1-8B) and FlashAttention MLA
    # (DeepSeek-V2-Lite) attention probabilities. The reference is the paper engine in fp32; HF
    # with eager attention is the eager-kernel comparison and vLLM-Lens 1.3.0 / MIA's (vLLM-Hook
    # 1.0.1) compiled Q/K worker the out-of-kernel recomputation.
    Suite("somna-eq4-kernels",
          entries=(Entry(("attention_slice",), ("llama3.1-8b", "deepseek-v2-lite")),),
          backends=("nnsight-vllm/paper/fp32", "nnsight-hf/eager", "vllm-lens/1-3-0",
                    "vllm-hook/1-0-1/qk", "vllm-plain/0-30-0", "vllm-plain/0-32-0",
                    "vllm-plain/0-33-0", "vllm-plain/0-33-0/eager", "nnsight-vllm/paper"),
          reference="nnsight-vllm/paper/fp32", timeout=7200),
    # EQ4 kernel slices (Table 3) of the hybrid MoE models: Gated DeltaNet (Qwen3.5-35B-A3B) and
    # Mamba-2 (Nemotron 3 Nano 30B-A3B) recurrent states, and Qwen3.5-35B-A3B's fused-MoE expert
    # activation. 34.7B and 31.6B bf16 parameters (69 and 63 GB) leave too little of one GPU's
    # 0.85 share for activations, so bf16 runs over two GPUs and the fp32 reference over four.
    Suite("somna-eq4-kernels-hybrid",
          entries=(Entry(("recurrent_state_slice",), ("qwen3.5-35b-a3b", "nemotron3-nano-30b")),
                   Entry(("moe_expert_slice",), ("qwen3.5-35b-a3b",),
                         labels=("top-1 routed expert activation, last token",))),
          backends=("nnsight-vllm/paper/fp32/tp4", "nnsight-hf/eager/gpu2", "vllm-lens/1-3-0/tp2",
                    "vllm-plain/0-30-0/tp2", "vllm-plain/0-33-0/tp2", "vllm-plain/0-33-0/eager/tp2",
                    "nnsight-vllm/paper/tp2"),
          reference="nnsight-vllm/paper/fp32/tp4", timeout=7200),
)}


def parse_load(kind: str, text: str):
    """`UNITS:S[,S...]` -> an Offline (S = units per call, or `all`), Concurrent (S = clients) or
    Open (S = arrivals per second, a positive decimal)."""
    units, separator, settings = text.partition(":")
    if not units.isdigit() or int(units) < 1 or not separator or not settings:
        raise ValueError(f"--{kind} takes UNITS:S[,S...] with UNITS positive")
    values = []
    for item in settings.split(","):
        if kind == "offline" and item == "all":
            values.append(None)
        elif kind == "open" and re.fullmatch(r"[0-9]+(\.[0-9]+)?", item) and float(item) > 0:
            values.append(float(item))
        elif kind != "open" and item.isdigit() and int(item) >= 1:
            values.append(int(item))
        else:
            raise ValueError(f"--{kind} setting {item!r} must be a positive "
                             + {"offline": "integer or 'all'", "concurrent": "integer",
                                "open": "decimal"}[kind])
    return {"offline": Offline, "concurrent": Concurrent, "open": Open}[kind](int(units), tuple(values))


def parse_data(text):
    """A DataRef from "source[:n]", or None."""
    from .data import DataRef

    if not text:
        return None
    name, separator, count = text.partition(":")
    if separator and (not count.isdigit() or int(count) < 1):
        raise ValueError("dataset count must be positive")
    return DataRef(name, int(count) if separator else None)


def cases(entries, realizations="default", labels=None):
    """Instantiate every (workload, model) of the entries. Returns the resolved specs and the rows
    the models cannot express, as [{"case", "label", "reason"}] ("*" for a whole case). `labels`
    keeps only the rows with those labels; each case's baseline, effect check and plain-request
    calls are not rows and stay. A case that keeps no row, or a label no case has, is an error."""
    from .models import MODELS
    from .sweep.spec import NotApplicable, instantiate
    from .workloads import WORKLOADS

    specs, skipped, seen, used = [], [], set(), set()
    for entry in entries:
        entry_used = set()
        for workload in entry.workloads:
            if workload not in WORKLOADS:
                raise ValueError(f"unknown workload {workload!r}; available: {', '.join(WORKLOADS)}")
            for model in entry.models:
                if model not in MODELS:
                    raise ValueError(f"unknown model {model!r}; available: {', '.join(MODELS)}")
                try:
                    spec, rows = instantiate(WORKLOADS[workload], model, data=parse_data(entry.data),
                                             size=entry.size, regimes=entry.regimes,
                                             realizations=realizations, loads=entry.loads,
                                             new_tokens=entry.new_tokens)
                except NotApplicable as reason:
                    skipped.append({"case": f"{workload}/{model}", "label": "*", "reason": str(reason)})
                    continue
                skipped += [{"case": spec.name, **row} for row in rows]
                if entry.labels is not None:
                    kept = [task for task in spec.tasks if task.label in entry.labels]
                    inexpressible = {row["label"] for row in rows} & set(entry.labels)
                    entry_used.update({task.label for task in kept} | inexpressible)
                    if not kept and inexpressible:
                        continue                # its rows are reported as skipped above
                    if not kept:
                        raise ValueError(f"the suite entry keeps no row of {spec.name}; its rows: "
                                         + "; ".join(task.label for task in spec.tasks))
                    spec = dataclasses.replace(spec, tasks=kept)
                if labels is not None:
                    kept = [task for task in spec.tasks if task.label in labels]
                    if not kept:
                        raise ValueError(f"--labels keeps no row of {spec.name}; its rows: "
                                         + "; ".join(task.label for task in spec.tasks))
                    used.update(task.label for task in kept)
                    spec = dataclasses.replace(spec, tasks=kept)
                for one in ([dataclasses.replace(spec, tasks=[task]) for task in spec.tasks]
                            if entry.split_rows else [spec]):
                    key = (one.name, tuple(task.label for task in one.tasks))
                    if any(seen_name == one.name and set(seen_labels) & set(key[1])
                           for seen_name, seen_labels in seen):
                        raise ValueError(f"case {one.name} is selected twice")
                    seen.add(key)
                    specs.append(one)
        if entry.labels is not None and set(entry.labels) - entry_used:
            raise ValueError(f"suite entry {entry.workloads} names rows none of its cases has: "
                             f"{sorted(set(entry.labels) - entry_used)}")
    if labels is not None and set(labels) - used:
        raise ValueError(f"--labels names rows no case has: {sorted(set(labels) - used)}")
    if not specs:
        raise ValueError("the selection contains no case any model can express")
    return specs, skipped


def suite_cases(name: str):
    """A suite's resolved specs with its own settings (tests and listings)."""
    suite = SUITES[name]
    return cases(suite.entries, suite.realizations)[0]
