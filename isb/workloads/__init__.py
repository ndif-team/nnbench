"""Workloads (design.md §12.16): one per methodology, plus one per further question a methodology
answers (`steering_layers`, `activation_harvest_layers` and the other `*_layers`: cost against
the number of layers),
naming no model and no system. A module may hold several related methodologies' workloads
(kernel_slice_inspect: the attention, recurrent-state and routed-expert slices).

`instantiate(workload, model)` (isb/sweep/spec.py) resolves one on a model from isb/models.py; a
resolved case is named `<workload>/<model>` (plus `@<data>` when the data is rebound).
"""
from .ablation import ablation
from .activation_harvest import activation_harvest, activation_harvest_layers
from .activation_patching import activation_patching
from .attention_pattern import attention_pattern
from .attribution_patching import attribution_patching
from .conditional_gen_monitor import conditional_gen_monitor
from .das import das
from .gen_capture import gen_capture, gen_readout_layers
from .gen_patching import gen_patching
from .gen_steering import gen_steering, gen_steering_layers
from .jacobian_collect import jacobian_collect
from .jacobian_lens import jacobian_lens
from .kernel_slice_inspect import attention_slice, moe_expert_slice, recurrent_state_slice
from .logit_lens import logit_lens, logit_lens_layers
from .probe_readout import probe_readout
from .residual_readout import residual_readout
from .steering import steering, steering_layers

WORKLOADS = {w.name: w for w in (
    logit_lens, jacobian_lens, steering, gen_steering, activation_patching, gen_patching, ablation,
    attention_pattern, attribution_patching, das, jacobian_collect, activation_harvest, gen_capture,
    residual_readout, steering_layers, activation_harvest_layers, conditional_gen_monitor,
    attention_slice, recurrent_state_slice, moe_expert_slice, probe_readout,
    logit_lens_layers, gen_steering_layers, gen_readout_layers,
)}


def case(name: str):
    """The resolved CellConfig a case name `<workload>/<model>` denotes with its default data, or
    None for any other name (a rebound `@<data>` case, or a saved run's historical spec name)."""
    from ..models import MODELS
    from ..sweep.spec import NotApplicable, instantiate

    workload, _, model = name.partition("/")
    if workload not in WORKLOADS or model not in MODELS:
        return None
    try:
        return instantiate(WORKLOADS[workload], model)[0]
    except NotApplicable:
        return None


__all__ = ["WORKLOADS", "case"]
