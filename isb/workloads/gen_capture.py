"""gen_capture: copy the residual stream off the device at every step of a greedy decode.

Export methodology, forward only: N greedy decode steps per prompt, the half-depth residual stream at
each step's newest position (the prefill's last prompt token, then each generated token) copied to
host memory inside the decode loop, as an online monitor of a generation does. Per-step rows are
stacked [new_tokens, d_model] and checked row per step. The iteration bound is a realization the
nnsight cells declare, as for gen_steering.

Read methodology -> no effect-size guard. Baseline = export=False: the same decode with no per-step
work, returning the tokens it produced, so overhead-vs-baseline is the per-step capture's cost inside
the generation regime.
"""
from ..data import DataRef
from ..sweep.spec import Depth, FirstLayers, Regime, Row, Workload

_HALF = Depth(1 / 2)

gen_capture = Workload(
    name="gen_capture", methodology="gen_capture",
    rows=(Row("half depth residual stream, every decode step", {"layer": _HALF, "export": True}),),
    # 32 CounterFact prompts, each greedily decoded for 8 steps (gen_steering's regime)
    regimes=(Regime("generation", DataRef("counterfact", 32), new_tokens=8),),
    baseline={"layer": _HALF, "export": False},
    # trajectory tracing over datasets, and telemetry on live traffic
    load_patterns=("offline", "concurrent", "open"),
)


# How the per-step read's cost grows with the number of layers read: the residual stream after each
# of the first k layers at every step's newest position of a 64-token decode, `[new_tokens, k,
# d_model]` per prompt, for k of 1, 4, 16 and every layer. Read-only. The baseline (export=False)
# reads no activation.
gen_readout_layers = Workload(
    name="gen_readout_layers", methodology="gen_capture",
    rows=tuple(Row(f"{where} residual stream, every decode step", {"layers": layers, "export": True})
               for where, layers in (
                   ("first layer", FirstLayers(count=1)),
                   ("first 4 layers", FirstLayers(count=4)),
                   ("first 16 layers", FirstLayers(count=16)),
                   ("every layer", FirstLayers(1.0)))),
    regimes=(Regime("generation", DataRef("counterfact", 32), new_tokens=64),),
    baseline={"layers": FirstLayers(count=1), "export": False},
    load_patterns=("offline",),
)
