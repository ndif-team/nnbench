"""activation harvest: copy the residual stream at every prompt token off the device.

Export methodology, forward only: one batched prefill whose half-depth residual stream is copied to
host memory at every prompt token, the collection step behind SAE training and probing at corpus
scale. The output is [tokens, d_model], each prompt's tokens in prompt order with padding dropped,
so HF's padded batch, vLLM's continuous batch and the per-prompt reference share one layout.
Read methodology -> no effect-size guard. Baseline = export=False: the same forward returning only
each prompt's greedy next token, so overhead-vs-baseline is the cost of reading the activations and
moving them off the device.
"""
from ..data import DataRef
from ..sweep.spec import Depth, FirstLayers, MidContiguousLayers, Regime, Row, Workload

_HALF = Depth(1 / 2)

# 16 WikiText paragraphs (data/wikitext/README.md), one padded batch
activation_harvest = Workload(
    name="activation_harvest", methodology="activation_harvest",
    rows=(Row("half depth residual stream, all valid tokens", {"layer": _HALF, "export": True}),
          # the adjacent layers an SAE or probe suite is trained on, `[4, tokens, d_model]`
          Row("4 contiguous mid layers, all valid tokens",
              {"layers": MidContiguousLayers(4), "export": True})),
    regimes=(Regime("batched", DataRef("wikitext", 16)),),
    baseline={"layer": _HALF, "export": False},
    # corpus-scale collection for SAE training and probing, and a harvest of live traffic
    load_patterns=("offline", "open"),
)


# How the exported volume and its cost grow with the number of layers read: the residual stream at
# every valid token of each of the first k layers, `[k, tokens, d_model]`, over the same 16 WikiText
# paragraphs one per call and as one batch. The baseline (export=False) reads no activation.
activation_harvest_layers = Workload(
    name="activation_harvest_layers", methodology="activation_harvest",
    rows=tuple(Row(f"{where} residual stream, all valid tokens", {"layers": layers, "export": True})
               for where, layers in (
                   ("first layer", FirstLayers(count=1)),
                   ("first 4 layers", FirstLayers(count=4)),
                   ("first 16 layers", FirstLayers(count=16)),
                   ("first quarter of the layers", FirstLayers(1 / 4)),
                   ("first half of the layers", FirstLayers(1 / 2)),
                   ("every layer", FirstLayers(1.0)))),
    regimes=(Regime("interactive", DataRef("wikitext", 16)), Regime("batched", DataRef("wikitext", 16))),
    baseline={"export": False},
    load_patterns=("offline",),     # a corpus-scale harvest of every layer
)
