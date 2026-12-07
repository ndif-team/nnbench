"""probe_readout: an operator applied to the half-depth residual stream where it is read, the
readout a probe, an SAE monitor or a sequence classifier makes on a served request.

Two operators act on each request's last token alone (a 2-way linear probe; a 16,384-feature SAE
encoder, linear then ReLU) and two on the request's whole token span (an exponential moving average
with decay 0.9, and multi-head attention + max pooling over the span; Kramar et al. 2026, McKenzie
et al. 2025, Cunningham et al. 2026). The weights are seeded stand-ins for fitted ones
(isb/methodologies/probe_readout.py). Read methodology -> no effect-size guard. Baseline = no
operator: the last token's stream itself, so overhead-vs-baseline is the operator's cost.
residual_readout stays the plain export of that stream over a growing number of layers; this
workload holds the layer and varies the operator.
"""
from ..data import DataRef
from ..sweep.spec import Depth, Regime, Row, Workload

_HALF = Depth(1 / 2)

probe_readout = Workload(
    name="probe_readout", methodology="probe_readout",
    rows=(Row("2-way linear probe, last token", {"layer": _HALF, "operator": "linear", "width": 2}),
          Row("16,384-feature SAE encoder, last token",
              {"layer": _HALF, "operator": "sae", "width": 16384}),
          Row("2-way linear probe averaged over the token span (EMA, decay 0.9)",
              {"layer": _HALF, "operator": "ema", "width": 2, "decay": 0.9}),
          Row("multi-head attention-pool probe over the token span (8 heads)",
              {"layer": _HALF, "operator": "attention_pool", "width": 2, "heads": 8,
               "values": 64})),
    # CounterFact factual-recall prompts (data/counterfact/README.md), as for residual_readout
    regimes=(Regime("interactive", DataRef("counterfact", 100)),
             Regime("batched", DataRef("counterfact", 16))),
    baseline={"layer": _HALF, "operator": "none"},
    # a probe or monitor on a served request, and its evaluation over a dataset
    load_patterns=("offline", "concurrent", "open"),
)
