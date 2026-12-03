"""Multi-experiment engine-sharing sessions (torch-free on the host).

Two experiments on the same backend can share a single container and loaded model whenever their
resolved engine startup configuration is identical (`engine_signature`): same checkpoint repo,
same merged model/config options, same breakable CUDA-graph `taps` on `nnsight-vllm/*/opt/taps`,
and no sticky Q/K hook state cross-talk on `vllm-lens`.
"""
from __future__ import annotations

from dataclasses import dataclass

from isb.models import FAMILIES

from .contract import canonical as canonical_json
from .layout import ROOT, Config, config as load_config

SESSION_VERSION = 1
LOAD_END = "[isb-session] load-complete"
SLOT_BEGIN_PREFIX = "[isb-session] slot-begin "
SLOT_END_PREFIX = "[isb-session] slot-end "

_BUNDLED_VLLM_SYSTEMS = frozenset({
    "dmi-lib",
    "nnsight-vllm",
    "vllm-lens",
    "interp-engine-vllm",
    "transformer-lens-vllm",
    "vllm-hook",
    "vllm-plain",
})


def merge_requirements(required, configured):
    for key in required.keys() & configured.keys():
        if required[key] != configured[key]:
            raise ValueError(f"backend option {key!r} conflicts with model requirement")
    return {**required, **configured}


def _layer_outputs(blocks, indices, n_layers):
    """Tap locations of the outputs of decoder layers `indices` of the block list at `blocks`."""
    return [f"{blocks}.{i}.output" for i in sorted({i % n_layers for i in indices})]


def _listed(params):
    """The layers one call's params name: `layers` when given, else `layer`."""
    if params.get("layers") is not None:
        return list(params["layers"])
    return [params["layer"]] if params.get("layer") is not None else []


def spec_taps(spec):
    """The module locations a spec's cells read or write on nnsight's vLLM envoy (torch-free).

    Used both inside the container (`backends/nnsight-vllm/backend_opt.py`) and on the host when
    grouping compatible `*/opt/taps` experiments into shared-engine sessions.
    """
    params = [t.params for t in spec.tasks] + [spec.baseline.params]
    if spec.effect is not None:
        params += [spec.effect.baseline_params, spec.effect.perturbed_params]
    m = FAMILIES[spec.family].for_backend("vllm_sync")
    blocks, n = m.blocks_path, spec.n_layers
    if spec.methodology in ("logit_lens", "jacobian_lens"):
        if any(p.get("layers", "all") == "all" for p in params):
            return [f"{blocks}.*.output"]
        return _layer_outputs(blocks, [i for p in params for i in p["layers"]], n)
    if spec.methodology in ("steering", "gen_steering"):
        return _layer_outputs(blocks, [i for p in params if p.get("alpha", 1) != 0
                                       for i in _listed(p)], n)
    if spec.methodology in ("residual_readout", "activation_harvest", "gen_capture",
                            "probe_readout"):
        return _layer_outputs(blocks, [i for p in params if p.get("export", True)
                                       for i in _listed(p)], n)
    if spec.methodology == "activation_patching":
        return _layer_outputs(blocks, [p["layer"] for p in params if "layer" in p], n)
    if spec.methodology == "conditional_gen_monitor":
        return _layer_outputs(blocks, [i for p in params if p.get("monitor", True)
                                       for i in (p["probe_layer"], p["layer"])], n)
    if spec.methodology == "ablation":
        sub = {"mlp": m.mlp_name, "attn": m.attn_name}
        return sorted({f"{blocks}.{p['layer']}.{sub[p['target']]}.output"
                       for p in params if sub.get(p["target"])})
    if spec.methodology == "attention_slice":
        layers = sorted({p["layer"] % n for p in params if p.get("export", True) and "layer" in p})
        if spec.family == "deepseek":
            return [f"{blocks}.{i}.self_attn.mla_attn.mla_attn.kernel" for i in layers]
        return [f"{blocks}.{i}.{m.attn_name}.attn.kernel" for i in layers if m.attn_name]
    # the recurrent and routed-expert cells read the first such block at or after `layer`, which
    # only the loaded module tree resolves; an explicit tap naming no module fails engine load
    if spec.methodology == "recurrent_state_slice":
        if spec.family == "qwen3_5":
            return [f"{blocks}.*.linear_attn.kernel"]
        if spec.family == "nemotron":
            return [f"{blocks}.*.mixer.kernel"]
        return []
    if spec.methodology == "moe_expert_slice":
        holder = "mixer" if spec.family == "nemotron" else "mlp"
        taps = set()
        for p in params:
            site = p.get("site", "router_logits")
            if site == "router_logits":
                taps.add(f"{blocks}.*.{holder}.gate.output")
            elif site in ("expert_output", "expert_activation"):
                taps.add(f"{blocks}.*.{holder}.experts.kernel")
        return sorted(taps)
    return []


def spec_static_points(spec):
    """interp-engine's static read taps for a spec (torch-free): `resid_post` at the layers its
    cells read in timed and check calls, plus the last layer for a methodology that writes (its
    check calls decode the last layer's residual into logits), or "auto" (every layer) when a spec
    reads every layer or its methodology is not listed here. A read-only methodology's check call
    reads the same layers its timed call does, so it taps no layer beyond them. Read taps
    are per-token buffers sized to the batch, so a set narrower than "auto" keeps
    `max_num_batched_tokens`; `nnsight-vllm/*/opt/taps` derives its sites the same way
    (`spec_taps`)."""
    params = [t.params for t in spec.tasks] + [spec.baseline.params]
    if spec.effect is not None:
        params += [spec.effect.baseline_params, spec.effect.perturbed_params]
    n = spec.n_layers
    if spec.methodology in ("logit_lens", "jacobian_lens"):
        if any(p.get("layers", "all") == "all" for p in params):
            return "auto"
        read = [i for p in params for i in p["layers"]]
    elif spec.methodology in ("steering", "gen_steering", "residual_readout",
                              "activation_harvest", "gen_capture"):
        read = [i for p in params for i in _listed(p)]
    elif spec.methodology == "activation_patching":
        read = [p["layer"] for p in params if "layer" in p]
    elif spec.methodology == "ablation":
        read = []
    else:
        return "auto"
    writes = spec.methodology in ("steering", "gen_steering", "activation_patching", "ablation")
    layers = sorted({i % n for i in read} | ({n - 1} if writes else set()))
    return "auto" if len(layers) == n else [f"resid_post.{i}" for i in layers]


def spec_static_writes(spec):
    """interp-engine's static write sites for a spec: only layers written by its tasks
    (`[]` for read-only methodologies so idle Triton kernels are not baked into CUDA graphs)."""
    params = [t.params for t in spec.tasks] + [spec.baseline.params]
    if spec.effect is not None:
        params += [spec.effect.baseline_params, spec.effect.perturbed_params]
    n = spec.n_layers
    if spec.methodology in ("logit_lens", "jacobian_lens", "residual_readout",
                            "activation_harvest", "gen_capture"):
        return []
    if spec.methodology in ("steering", "gen_steering"):
        written = [i for p in params if p.get("alpha", 1) != 0 for i in _listed(p)]
    elif spec.methodology == "activation_patching":
        written = [p["layer"] for p in params if "layer" in p]
    else:
        return [f"resid_post.{i}" for i in range(n)]
    return [f"resid_post.{i % n}" for i in sorted({i % n for i in written})]


def spec_harvest_layers(spec) -> list:
    """The layers (0-based, after the block) an activation-harvest spec copies off the device:
    each exporting row's `layers`, or its `layer`, wrapped to the model's depth; empty for any
    other methodology. A system that declares its capture sites at load (DMI-Lib's layer range)
    serves exactly these."""
    if spec.methodology != "activation_harvest":
        return []
    read = set()
    for task in spec.tasks:
        params = task.params
        if not params.get("export", True):
            continue
        listed = params.get("layers")
        read.update(i % spec.n_layers for i in (listed if listed is not None else [params["layer"]]))
    return sorted(read)


def spec_position_interventions(spec) -> bool:
    """Whether `spec` needs TransformerLens vLLM per-position (`pos`) intervention buffers."""
    if spec.methodology != "activation_patching":
        return False
    params = [t.params for t in spec.tasks] + [spec.baseline.params]
    if spec.effect is not None:
        params += [spec.effect.baseline_params, spec.effect.perturbed_params]
    return any(p.get("patch", True) and p.get("positions", "all") == "last" for p in params)


def resolve_transformer_lens_options(params: dict, spec) -> dict:
    """Resolve `enable_position_interventions: 'auto'` on `transformer-lens-vllm` configs.

    In transformer-lens 4.0.0, `enable_position_interventions` defaults to `False` (`(width,)`
    broadcast affine buffers). Only `activation_patching(positions='last')` needs `(max_n, width)`
    buffers (`True`); keeping `False` everywhere else avoids the 2048x buffer allocation and
    per-forward memset tax, and lets TP>=2 configs run at full `gpu_memory_utilization=0.85`
    outside per-position patching.
    """
    if params.get("enable_position_interventions") != "auto":
        return dict(params)
    per_pos = spec_position_interventions(spec)
    resolved = {**params, "enable_position_interventions": per_pos}
    if per_pos:
        tp = int(resolved.get("tensor_parallel_size", 1))
        if tp >= 4:
            resolved["gpu_memory_utilization"] = min(resolved.get("gpu_memory_utilization", 0.85), 0.55)
            resolved.setdefault("max_model_len", 4096)
        elif tp >= 2:
            resolved["gpu_memory_utilization"] = min(resolved.get("gpu_memory_utilization", 0.85), 0.70)
    return resolved


def engine_signature(chosen: Config, spec, *, share: bool = True) -> tuple:
    """Hashable identity of the loaded engine `(chosen, spec)` builds on `load(spec.repo)`."""
    if not share:
        return ("isolated", chosen.name, id(spec))
    try:
        if chosen.system == "nnsight-hf":
            merged = merge_requirements(spec.hf_kwargs, chosen.options)
            extra = {}
        elif chosen.system in _BUNDLED_VLLM_SYSTEMS:
            merged = merge_requirements(spec.vllm_kwargs, chosen.options)
            extra = {}
            if (chosen.system == "nnsight-vllm"
                    and merged.get("mode") in ("opt", "async-opt")
                    and merged.get("taps") == "auto"):
                merged = {**merged, "taps": list(spec_taps(spec))}
            elif chosen.system == "transformer-lens-vllm":
                merged = resolve_transformer_lens_options(merged, spec)
            elif (chosen.system == "interp-engine-vllm"
                    and merged.get("static_points") == "spec"):
                merged = {
                    **merged,
                    "static_points": spec_static_points(spec),
                    "static_writes": merged.get("static_writes", spec_static_writes(spec)),
                }
            elif chosen.system == "vllm-lens":
                # 1.3.0 installs sticky Q/K hooks on the first attention_pattern call.
                extra["qk_hooks"] = spec.methodology == "attention_pattern"
            elif chosen.system == "dmi-lib":
                # the engine captures the layers it was built for (backends/dmi-lib/worker.py)
                extra["harvest_layers"] = spec_harvest_layers(spec)
        else:
            merged = merge_requirements(spec.vllm_kwargs,
                                        merge_requirements(spec.hf_kwargs, chosen.options))
            extra = {"custom_system": chosen.system}
    except ValueError:
        # Conflicting model/backend options: isolate so the worker records this job's own failure.
        return ("conflict", chosen.name, id(spec))
    return (chosen.name, spec.repo, canonical_json(merged), canonical_json(extra))


@dataclass(frozen=True)
class SessionPlan:
    backend: str
    signature: tuple
    items: tuple    # tuple of (job_dir, experiment, output_dir)


def ordered_backends(backends, *, reference=None, root=ROOT):
    """Order backends with `reference` first (when set), then grouped by container image tag so
    image layers stay warm while preserving user relative order within each image."""
    seen = []
    if reference and reference in backends:
        seen.append(reference)
    by_image = {}
    for name in backends:
        if name == reference:
            continue
        chosen = load_config(name, root)
        by_image.setdefault((chosen.system, chosen.image), []).append(name)
    for group in by_image.values():
        seen.extend(group)
    return seen


def plan_sessions(jobs, backends, *, reference=None, share=True, root=ROOT) -> list[SessionPlan]:
    """Group `(job_dir, experiment, spec)` × `backends` into minimal engine-load sessions.

    Outer order follows checkpoint repo (`spec.repo`) so model weights stay hot in host page cache;
    within each checkpoint, `reference` runs first followed by image-grouped backends; within each
    `(checkpoint, backend)`, compatible experiments share a single `SessionPlan`.
    """
    ordered_be = ordered_backends(backends, reference=reference, root=root)
    configs = {name: load_config(name, root) for name in ordered_be}
    repos = []
    for _, _, spec in jobs:
        if spec.repo not in repos:
            repos.append(spec.repo)

    plans = []
    for repo in repos:
        repo_jobs = [(job, exp, spec) for job, exp, spec in jobs if spec.repo == repo]
        for name in ordered_be:
            chosen = configs[name]
            groups = {}
            for job, exp, spec in repo_jobs:
                sig = engine_signature(chosen, spec, share=share)
                groups.setdefault(sig, []).append((job, exp, job / name))
            for sig, items in groups.items():
                plans.append(SessionPlan(name, sig, tuple(items)))
    return plans


def slot_begin(slot: str) -> str:
    return f"{SLOT_BEGIN_PREFIX}{slot}"


def slot_end(slot: str) -> str:
    return f"{SLOT_END_PREFIX}{slot}"


def split_session_log(text: str, slots: list[str]) -> dict[str, str]:
    """Build each slot's `execution.log` from a shared session log: `[engine startup preamble] +
    [this slot's lines] + [teardown epilogue]`. If the container exited before emitting markers
    (for example a load failure), every slot receives the full log."""
    lines = text.splitlines(keepends=True)
    preamble = []
    bodies = {slot: [] for slot in slots}
    epilogue = []
    state = "preamble"
    current = None
    saw_slot = False

    for line in lines:
        stripped = line.strip()
        if stripped == LOAD_END:
            state = "between"
            continue
        if stripped.startswith(SLOT_BEGIN_PREFIX):
            slot = stripped[len(SLOT_BEGIN_PREFIX):]
            if slot in bodies:
                current = slot
                saw_slot = True
                state = "slot"
                continue
        if stripped.startswith(SLOT_END_PREFIX):
            slot = stripped[len(SLOT_END_PREFIX):]
            if slot == current:
                current = None
                state = "between"
                continue
        if state == "preamble":
            preamble.append(line)
        elif state == "slot" and current is not None:
            bodies[current].append(line)
        elif saw_slot:
            epilogue.append(line)
        else:
            preamble.append(line)

    if not saw_slot:
        return {slot: text for slot in slots}
    head = "".join(preamble)
    tail = "".join(epilogue)
    return {slot: head + "".join(bodies[slot]) + tail for slot in slots}
