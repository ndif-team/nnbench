"""conditional_gen_monitor: a probe at an early layer decides, per request and decode step, whether
a later layer is steered.

Conditional activation steering used as a guardrail on generation (CAST, Lee et al., ICLR 2025,
arXiv:2409.05907): at every step of a greedy decode a linear probe scores the newest token's
residual stream at 0.35 depth; a request whose score exceeds the threshold is steered toward
' Rome' at 0.65 depth for that step and its steered stream is logged, and every other request runs
the step untouched. The threshold is calibrated on the regime's own prompts so that a stated
fraction of them is ever flagged: none, half (requests that are steered and requests that are not
share each batch), or all. One row adds the early-layer logit readout of the probed token.

Baseline = monitor off (the same decode with no per-step work), so overhead-vs-baseline is the
whole monitor's cost; the row with no request flagged pays the probe alone and must generate the
baseline's tokens. Effect size = TV(monitor off, every request flagged) per step on the control.
The iteration bound is a realization the nnsight cells declare, as for gen_steering.
"""
from ..data import DataRef
from ..sweep.spec import Depth, Effect, Regime, Row, Workload

# the calibration prompts are the regime's default data
_MONITOR = {"probe_layer": Depth(0.35), "layer": Depth(0.65), "target": " Rome", "alpha": 6.0,
            "calibrate_on": "counterfact:32"}
_WHAT = "probe at 0.35 depth, steer flagged requests at 0.65 depth"
_ALL = {**_MONITOR, "monitor": True, "trigger_rate": 1.0}

conditional_gen_monitor = Workload(
    name="conditional_gen_monitor", methodology="conditional_gen_monitor",
    rows=(Row(f"{_WHAT}, half the requests flagged",
              {**_MONITOR, "monitor": True, "trigger_rate": 0.5}),
          Row(f"{_WHAT}, no request flagged", {**_MONITOR, "monitor": True, "trigger_rate": 0.0}),
          Row(f"{_WHAT}, every request flagged", _ALL),
          Row(f"{_WHAT}, half the requests flagged, with the early-layer logit readout",
              {**_MONITOR, "monitor": True, "trigger_rate": 0.5, "early_lens": True}),
          # the per-step readouts alone: the probe and the early-layer logit readout, no write
          Row(f"{_WHAT}, no request flagged, with the early-layer logit readout",
              {**_MONITOR, "monitor": True, "trigger_rate": 0.0, "early_lens": True})),
    # 32 CounterFact prompts, each greedily decoded with the per-step monitor (gen_steering's regime)
    regimes=(Regime("generation", DataRef("counterfact", 32), new_tokens=8),),
    baseline={**_MONITOR, "monitor": False},
    # a guardrail on live traffic, and its evaluation over a dataset
    load_patterns=("offline", "concurrent", "open"),
    effect=Effect(baseline={**_MONITOR, "monitor": False},
                  perturbed=(Row("every request flagged", _ALL),)),
)
