"""conditional_gen_monitor: a condition at an early layer decides, per request and decode step,
whether a later layer is steered.

Conditional activation steering used as a guardrail on generation (CAST, Lee et al., ICLR 2025,
arXiv:2409.05907): at every step of a greedy decode a linear probe scores the newest token's
residual stream at an early layer; a request whose score exceeds the threshold is steered toward
' Rome' at a later layer for that step and its steered row is logged, and every other request runs
the step untouched. The threshold is calibrated on the regime's prompts so that a stated fraction
of them is ever flagged: none, half (flagged and unflagged requests share each batch), or all.

The layer pairs place the probe and the write at the depths that cross a pipeline-parallel stage
boundary on an 80-layer model (layer 10 to layer 50 at two stages, layer 10 to layer 20 at four),
and the head-conditioned row decides from the logit-lens logit of the target token at layer 10 (the
final norm and the unembedding, which live on the last stage) before writing at layer 14, on the
first stage.

Baseline = monitor off (the same decode with no per-step work). Effect size = TV(monitor off,
every request flagged) per step on the control.
"""
from ..data import DataRef
from ..sweep.spec import Depth, Effect, Regime, Row, Workload

_ROME = {"target": " Rome", "alpha": 6.0, "calibrate_on": "counterfact:32"}
_CAST = {**_ROME, "probe_layer": Depth(0.35), "layer": Depth(0.65), "monitor": True}
_ALL = {**_CAST, "trigger_rate": 1.0}

conditional_gen_monitor = Workload(
    name="conditional_gen_monitor", methodology="conditional_gen_monitor",
    rows=(Row("probe at 0.35 depth, steer flagged requests at 0.65 depth, half flagged",
              {**_CAST, "trigger_rate": 0.5}),
          Row("probe at 0.35 depth, steer flagged requests at 0.65 depth, none flagged",
              {**_CAST, "trigger_rate": 0.0}),
          Row("probe at 0.35 depth, steer flagged requests at 0.65 depth, all flagged", _ALL),
          Row("probe at 1/8 depth, steer at 5/8 depth, half flagged",
              {**_ROME, "probe_layer": Depth(0.125), "layer": Depth(0.625), "monitor": True,
               "trigger_rate": 0.5}),
          Row("probe at 1/8 depth, steer at 1/4 depth, half flagged",
              {**_ROME, "probe_layer": Depth(0.125), "layer": Depth(0.25), "monitor": True,
               "trigger_rate": 0.5}),
          Row("logit-lens condition at 1/8 depth, steer at 0.175 depth, half flagged",
              {**_ROME, "probe_layer": Depth(0.125), "layer": Depth(0.175), "monitor": True,
               "trigger_rate": 0.5, "condition": "lens"})),
    # 32 CounterFact prompts, each greedily decoded with the per-step monitor
    regimes=(Regime("generation", DataRef("counterfact", 32), new_tokens=8),),
    baseline={**_CAST, "monitor": False},
    load_patterns=("offline", "concurrent", "open"),
    effect=Effect(baseline={**_CAST, "monitor": False},
                  perturbed=(Row("all flagged", _ALL),)),
)
