"""gen_steering: the steering write applied at every step of a greedy decode.

N greedy decode steps per prompt, per-step logits stacked [new_tokens, vocab] and checked row per
step. The iteration-bound spelling (`iter[0:N]`, the vLLM working idiom, vs the documented `iter[:]`,
which drops every per-step save on vLLM) is a realization the nnsight cells declare.

Baseline = alpha=0 (no write, same decode loop) -> overhead isolates the steering write's cost inside
the generation regime; effect-size = TV(alpha=0, alpha=6) per step on the control.
"""
from ..data import DataRef
from ..sweep.spec import Depth, Effect, FirstLayers, Regime, Row, Workload

_ROME = {"target": " Rome"}
_HALF = Depth(1 / 2)

gen_steering = Workload(
    name="gen_steering", methodology="gen_steering",
    rows=tuple(
        Row(f"add toward ' Rome' at half depth, every step{scale}" + (f", alpha {alpha}" if alpha != 6.0 else ""),
            {**_ROME, "alpha": alpha, "layer": _HALF, **knob})
        for alpha in (6.0, 0.5)
        for scale, knob in (("", {}), (", scaled by each token's norm", {"scale_by": "token_norm"}))),
    # 32 CounterFact prompts, each greedily decoded with the per-step steer
    regimes=(Regime("generation", DataRef("counterfact", 32), new_tokens=8),),
    baseline={**_ROME, "alpha": 0.0, "layer": _HALF},
    # evaluated over datasets, and a guardrail on live traffic
    load_patterns=("offline", "concurrent", "open"),
    effect=Effect(baseline={**_ROME, "alpha": 0.0, "layer": _HALF},
                  perturbed=(Row("alpha 6", {**_ROME, "alpha": 6.0, "layer": _HALF}),)),
)


# How the per-step write's cost grows with the number of layers written: the steer at each of the
# first k layers at every step of a 64-token decode, for k of 1, 4, 16 and every layer below the
# final (readout) layer. Each layer adds `alpha / k` times each token's own norm there, the live
# norm-relative write every system under comparison has. The rows steer at alpha 1: alpha 6 over
# many layers drives the norm-scaled bf16 stream nonfinite. Baseline and effect check sit at the
# first layer, which every row steers; the effect check keeps alpha 6 at that one layer.
_FIRST = FirstLayers(count=1)
_LIVE = {**_ROME, "scale_by": "token_norm"}
gen_steering_layers = Workload(
    name="gen_steering_layers", methodology="gen_steering",
    rows=tuple(
        Row(f"add toward ' Rome' at {where}, every step, scaled by each token's norm",
            {**_LIVE, "alpha": 1.0, "layers": layers})
        for where, layers in (
            ("the first layer", FirstLayers(count=1, below_final=True)),
            ("each of the first 4 layers", FirstLayers(count=4, below_final=True)),
            ("each of the first 16 layers", FirstLayers(count=16, below_final=True)),
            ("every layer below the final layer", FirstLayers(1.0, below_final=True)))),
    regimes=(Regime("generation", DataRef("counterfact", 32), new_tokens=64),),
    baseline={**_LIVE, "alpha": 0.0, "layers": _FIRST},
    load_patterns=("offline",),
    effect=Effect(baseline={**_LIVE, "alpha": 0.0, "layers": _FIRST},
                  perturbed=(Row("alpha 6 at the first layer",
                                 {**_LIVE, "alpha": 6.0, "layers": _FIRST}),)),
)
