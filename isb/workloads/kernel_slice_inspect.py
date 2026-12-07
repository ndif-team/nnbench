"""Kernel slice reads: a small slice of a value computed inside an inference kernel, one workload
per kernel kind. Read methodologies -> no effect-size guard.

attention_slice: one head's last-query attention probabilities over the last 16 keys at half
depth, a fixed `[B, 16]` whatever the prompt length, so units batch and sweep (attention_pattern's
whole rows cannot). 16 WikiText paragraphs (data/wikitext/README.md), the longest prompts in the
repository at 300 characters each. Baseline = export off: the same forward returning the greedy
next token.

recurrent_state_slice: the state of the first recurrent layer at or after half depth, for head 0,
at a chunk boundary of the prompt, at an interior-chunk token, and after a decode step. One prompt
per call: a recurrent state depends on every token before it, padding included. Runs on the
checkpoints that have recurrent layers.

moe_expert_slice: the first routed-expert block at or after half depth, at the last token: the
router's logits for experts 0 to 7, those experts' own outputs, and the top-1 routed expert's
activation. Runs on the checkpoints that have routed experts.
"""
from ..data import DataRef
from ..sweep.spec import Depth, Regime, Row, Workload

_HALF = Depth(1 / 2)

attention_slice = Workload(
    name="attention_slice", methodology="attention_slice",
    rows=(Row("head 0, last query over the last 16 keys, half depth",
              {"layer": _HALF, "head": 0, "window": 16, "export": True}, requires=("attn",)),),
    regimes=(Regime("interactive", DataRef("wikitext", 16)),
             Regime("batched", DataRef("wikitext", 16))),
    baseline={"layer": _HALF, "head": 0, "window": 16, "export": False},
    # attention statistics over a corpus
    load_patterns=("offline",),
)

_STATE = {"layer": _HALF, "head": 0}
recurrent_state_slice = Workload(
    name="recurrent_state_slice", methodology="recurrent_state_slice",
    rows=tuple(Row(f"recurrent state of head 0 {where}", {**_STATE, "position": position},
                   requires=("recurrent",))
               for where, position in (("at the prompt's first chunk boundary", "chunk_boundary"),
                                       ("at an interior-chunk token", "interior"),
                                       ("after a decode step", "decode"))),
    regimes=(Regime("interactive", DataRef("wikitext", 16)),),
    baseline={**_STATE, "position": "chunk_boundary"},
)

_EXPERTS = {"layer": _HALF, "experts": list(range(8))}
moe_expert_slice = Workload(
    name="moe_expert_slice", methodology="moe_expert_slice",
    rows=(Row("router logits of experts 0 to 7, last token", {**_EXPERTS, "site": "router_logits"},
              requires=("moe",)),
          Row("outputs of experts 0 to 7, last token", {**_EXPERTS, "site": "expert_output"},
              requires=("moe",)),
          Row("top-1 routed expert activation, last token",
              {"layer": _HALF, "site": "expert_activation", "slot": 0}, requires=("moe",))),
    regimes=(Regime("interactive", DataRef("wikitext", 16)),
             Regime("batched", DataRef("wikitext", 16))),
    baseline={**_EXPERTS, "site": "router_logits"},
)
