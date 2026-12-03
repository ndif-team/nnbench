"""logit lens: decode every layer's residual stream through the final norm and unembed.

Read methodology -> no effect-size guard. The no-intervention baseline is a single-layer lens
(`layers=[-1]`), one read instead of the full stack, so overhead-vs-baseline reflects the per-layer
lens cost. The unembed spelling and the naive plain-residual port are realizations the nnsight cells
declare (isb/methodologies/logit_lens.py), not rows.
"""
from ..data import DataRef
from ..sweep.spec import FirstLayers, Regime, Row, Workload

# Data is a named, swappable source (isb/data.py; override with --data). The default: CounterFact
# factual-recall prompts (data/counterfact/README.md); interactive scores over 100 units, batched
# pads a size-16 subset (batched is a regime check, not a volume axis).
logit_lens = Workload(
    name="logit_lens", methodology="logit_lens",
    rows=(Row("every layer, last token", {"layers": "all"}),),
    regimes=(Regime("interactive", DataRef("counterfact", 100)),
             Regime("batched", DataRef("counterfact", 16))),
    baseline={"layers": [-1]},
    # research job (notebook calls, then corpus sweeps) and deployment: a last-position read on a
    # served request is the runtime monitor or probe, so this is the read workload under load
    load_patterns=("offline", "concurrent", "open"),
)


# How the lens's cost grows with the number of layers decoded: the first k layers' residual streams
# at the last token, `[k, B, vocab]`, for k of 1, 4, 16 and every layer. The baseline decodes the
# first layer alone, which every row reads, so an engine sized to a case's locations serves exactly
# each row's layers.
logit_lens_layers = Workload(
    name="logit_lens_layers", methodology="logit_lens",
    rows=tuple(Row(f"{where}, last token", {"layers": layers})
               for where, layers in (
                   ("first layer", FirstLayers(count=1)),
                   ("first 4 layers", FirstLayers(count=4)),
                   ("first 16 layers", FirstLayers(count=16)),
                   ("every layer", FirstLayers(1.0)))),
    regimes=(Regime("interactive", DataRef("counterfact", 100)),
             Regime("batched", DataRef("counterfact", 16))),
    baseline={"layers": FirstLayers(count=1)},
    load_patterns=("offline",),
)
