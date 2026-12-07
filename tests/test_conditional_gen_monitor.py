"""Conditional generation monitor (isb/methodologies/conditional_gen_monitor.py): what the probe
reads, what the conditional write leaves in the stream, and that a unit that did not fire is left
exactly as it was. No GPU; fake decode loops serve what each engine serves per step, on a family
whose module names differ from every bundled one."""
import importlib
import math
import weakref

import pytest
import torch

import isb.methodologies  # noqa: F401  (registers the cells)
import isb.methodologies.conditional_gen_monitor as monitor_mod
from isb.backends.base import Backend, FormError
from isb.methodologies.conditional_gen_monitor import (_monitor_step, calibrated_threshold,
                                                       split_threshold)
from isb.methodologies.probe_readout import seeded_rows
from isb.methodologies.registry import CELLS, get_cell
from isb.methodologies.requirements import describe_case
from isb.profiles import ModelProfile
from isb.protocol import PROTOCOLS
from isb.sweep.spec import instantiate
from isb.workloads import WORKLOADS

PROFILE = ModelProfile("probe", "trunk.decoder_blocks", "trunk.final_norm",
                       head_path="output_projection",
                       residual_denotation={"hf": "plain", "vllm": "fused"})
D, VOCAB = 6, 9
PROBE = seeded_rows(D, 1)[0]
DIRECTION = torch.eye(D)[2]


class _Block:
    def __init__(self, output=None):
        self.output = output


def _hf_last(t):
    return t[:, -1, :]


def _vllm_last(t):
    return t[-1:, :]


def test_vllm_write_steers_only_the_newest_row_of_the_summed_stream():
    # a fused-residual layer: (hidden, residual) with different elements; the stream is their sum
    early_hidden, early_residual = torch.zeros(3, D), torch.zeros(3, D)
    early_residual[-1] = 2.0 * PROBE                       # the probe reads the SUM: score 2
    hidden = torch.arange(3 * D, dtype=torch.float).reshape(3, D)
    residual = 0.5 * hidden + 1.0
    blocks = [_Block((early_hidden, early_residual)), _Block((hidden, residual))]
    fired, log, _ = _monitor_step(blocks, _vllm_last, probe_layer=0, layer=1, probe=PROBE, tau=1.0,
                                  direction=DIRECTION, alpha=0.5, residual="fused")
    new_hidden, kept_residual = blocks[1].output
    stream_before = hidden + residual
    expected_last = stream_before[-1] + 0.5 * stream_before[-1].norm() * DIRECTION
    assert fired.tolist() == [True]
    assert kept_residual is residual                       # the second element is not rewritten
    assert torch.equal((new_hidden + kept_residual)[:-1], stream_before[:-1])   # earlier rows kept
    assert torch.allclose((new_hidden + kept_residual)[-1], expected_last)
    assert torch.allclose(log, expected_last[None])        # the logged row is the steered stream


def test_a_plain_read_of_a_fused_layer_would_miss_the_score():
    # the same layer read as `plain` sees hidden alone (zeros): the denotation decides the branch
    early = (torch.zeros(2, D), 3.0 * PROBE.repeat(2, 1))
    late = (torch.ones(2, D), torch.ones(2, D))
    blocks = [_Block(early), _Block(late)]
    fired, log, _ = _monitor_step(blocks, _vllm_last, probe_layer=0, layer=1, probe=PROBE, tau=1.0,
                                  direction=DIRECTION, alpha=1.0, residual="plain")
    assert fired.tolist() == [False] and log is None and blocks[1].output is late


def test_hf_batch_steers_fired_units_and_leaves_the_others_bit_identical():
    scores = torch.tensor([5.0, -5.0, 5.0])
    early = torch.zeros(3, 4, D)
    early[:, -1] = scores[:, None] * PROBE
    hidden = torch.randn(3, 4, D, generator=torch.Generator().manual_seed(1))
    before = hidden.clone()
    blocks = [_Block(early), _Block((hidden, "attention weights"))]
    fired, log, _ = _monitor_step(blocks, _hf_last, probe_layer=0, layer=1, probe=PROBE, tau=0.0,
                                  direction=DIRECTION, alpha=2.0)
    new_hidden, tail = blocks[1].output
    assert fired.tolist() == [True, False, True] and tail == "attention weights"
    assert torch.equal(hidden, before)                               # replacement, not in place
    assert torch.equal(new_hidden[1], before[1])                     # the unit that did not fire
    assert torch.equal(new_hidden[:, :-1], before[:, :-1])           # no earlier position moves
    for unit in (0, 2):                                              # each by its OWN row's norm
        expected = before[unit, -1] + 2.0 * before[unit, -1].norm() * DIRECTION
        assert torch.allclose(new_hidden[unit, -1], expected)
    assert log.shape == (2, D)                                       # only the fired units' rows


def test_no_unit_firing_leaves_the_steered_block_untouched():
    early = torch.zeros(2, 3, D)
    late = torch.ones(2, 3, D)
    blocks = [_Block(early), _Block(late)]
    fired, log, _ = _monitor_step(blocks, _hf_last, probe_layer=0, layer=1, probe=PROBE,
                                  tau=math.inf, direction=DIRECTION, alpha=2.0)
    assert not fired.any() and log is None and blocks[1].output is late


def test_early_lens_reads_through_the_processor_when_the_engine_has_one():
    early = torch.zeros(1, D)
    blocks = [_Block(early), _Block(torch.ones(1, D))]
    calls = []

    def norm(x):
        return x + 1.0

    def head(x):
        raise AssertionError("with a logits processor the head is not called directly")

    def processor(head_module, x):
        calls.append(head_module)
        return torch.eye(VOCAB)[4:5] + 0 * x.sum()

    _, _, top = _monitor_step(blocks, _vllm_last, probe_layer=0, layer=1, probe=PROBE,
                              tau=math.inf, direction=DIRECTION, alpha=1.0,
                              lens=(norm, head, processor))
    assert calls == [head] and top.tolist() == [4]


def test_threshold_splits_the_peaks_at_the_stated_rate_with_the_widest_margin():
    peaks = torch.tensor([0.1, 0.9, 0.4, 0.7, 0.2, 0.8])
    tau = split_threshold(peaks, 0.5)
    assert int((peaks > tau).sum()) == 3 and tau == pytest.approx(0.55)
    assert int((peaks > split_threshold(peaks, 1 / 3)).sum()) == 2
    with pytest.raises(ValueError, match="no prompt on one side"):
        split_threshold(peaks, 0.01)


def test_calibration_runs_once_per_loaded_model_and_never_for_rates_zero_and_one():
    class _Engine:
        pass

    be, model, calls = _Engine(), _Engine(), []

    def measure():
        calls.append(1)
        return torch.tensor([1.0, 2.0, 3.0, 4.0])

    assert calibrated_threshold(be, model, "k", 0.0, measure) == math.inf
    assert calibrated_threshold(be, model, "k", 1.0, measure) == -math.inf
    assert not calls
    assert calibrated_threshold(be, model, "k", 0.5, measure) == 2.5
    assert calibrated_threshold(be, model, "k", 0.5, measure) == 2.5 and len(calls) == 1
    assert calibrated_threshold(be, _Engine(), "k", 0.5, measure) == 2.5 and len(calls) == 2
    with pytest.raises(ValueError, match="outside"):
        calibrated_threshold(be, model, "k", 1.5, measure)


# ---- the cells over a fake decode ------------------------------------------------------------

class _Head:
    in_features = D

    def __init__(self):
        self.weight = torch.eye(VOCAB, D)            # row i is the unit direction e_i
        self.output = None


class _Model:
    """A model whose blocks sit under `trunk.decoder_blocks` and whose head is
    `output_projection`."""

    def __init__(self):
        self.trunk = type("Trunk", (), {})()
        self.trunk.decoder_blocks = [_Block() for _ in range(3)]
        self.trunk.final_norm = None
        self.output_projection = _Head()
        self.samples = torch.tensor([[7]])

    def tokenizer(self, text, add_special_tokens=False):
        return {"input_ids": [2]}


class _Decode(Backend):
    """Fake `be.generate`. A prompt's text is its probe score: at every step the probed block's
    newest row is `score * probe`. HF serves the units as one `[B, 1, d]` batch per step, vLLM one
    `[1, d]` request at a time, as (hidden, residual) pairs whose sum is the stream."""

    def __init__(self, name):
        self.name, self.written, self.units = name, [], []

    def last(self, t):
        return t[:, -1, :] if self.name == "hf" else t[-1:, :]

    def _serve(self, model, scores):
        early = torch.tensor(scores)[:, None] * PROBE                     # [B, d]
        late = torch.ones(len(scores), D)
        blocks = model.trunk.decoder_blocks
        if self.name == "hf":
            blocks[0].output, blocks[1].output = early[:, None], late[:, None].clone()
            model.output_projection.output = torch.zeros(len(scores), 1, VOCAB)
        else:
            blocks[0].output = (0.25 * early, 0.75 * early)
            blocks[1].output = (0.25 * late, 0.75 * late)
            model.logits = torch.zeros(1, VOCAB)
        return blocks[1].output

    def generate(self, model, prompts, build_step, *, new_tokens, bounded=True, keep_dtype=False,
                 tokens=False):
        prompts = self.many(prompts, "generate")
        self.units.append(prompts)
        groups = [prompts] if self.name == "hf" else [[p] for p in prompts]
        per_group = []
        for group in groups:
            rows = []
            for step in range(new_tokens):
                served = self._serve(model, [float(p) for p in group])
                row = None if build_step is None else build_step(step)
                self.written.append(model.trunk.decoder_blocks[1].output is not served)
                rows.append(torch.full((len(group), 1), 7) if tokens else row)
            per_group.append(torch.stack(rows))
        return torch.cat(per_group, dim=1)


@pytest.fixture
def checkpoint(monkeypatch):
    """The vLLM cell's steering direction, which it reads from the checkpoint."""
    def direction(repo, token_id):
        return torch.eye(D)[token_id]

    def repo_of(model):
        return "repo://probe"

    def token_of(tokenizer, target):
        return 2

    monkeypatch.setattr(monitor_mod, "checkpoint_direction", direction)
    monkeypatch.setattr(monitor_mod, "checkpoint_of", repo_of)
    monkeypatch.setattr(monitor_mod, "resolve_token", token_of)


def _cell(backend):
    return CELLS[("conditional_gen_monitor", "*", backend)]


@pytest.mark.parametrize("backend", ["hf", "vllm_async"])
@pytest.mark.parametrize("rate,writes", [(0.0, False), (1.0, True)])
def test_rates_zero_and_one_never_and_always_write(backend, rate, writes, checkpoint):
    be, model = _Decode(backend), _Model()
    out = _cell(backend)(be, model, PROFILE, ["3.0", "-3.0"], probe_layer=0, layer=1,
                         new_tokens=3, trigger_rate=rate)
    assert out.shape == (3, 2, 1)                       # timed: the tokens the decode produced
    assert be.units == [["3.0", "-3.0"]]                # the whole unit list, one call
    assert all(be.written) is writes and any(be.written) is writes


@pytest.mark.parametrize("backend", ["hf", "vllm_async"])
def test_half_rate_flags_exactly_the_calibration_units_over_the_threshold(backend, checkpoint,
                                                                         monkeypatch):
    def calibration_prompts(ref):
        assert (ref.name, ref.n) == ("probe-set", 4)
        return ["4.0", "-1.0", "2.0", "-2.0"], {}

    monkeypatch.setattr(monitor_mod, "load_data", calibration_prompts)
    be, model = _Decode(backend), _Model()
    fn = _cell(backend)
    kw = dict(probe_layer=0, layer=1, new_tokens=2, trigger_rate=0.5, calibrate_on="probe-set:4",
              alpha=1.0)
    fn(be, model, PROFILE, ["4.0"], **kw)               # first call calibrates: tau = 0.5
    assert be.units == [["4.0", "-1.0", "2.0", "-2.0"], ["4.0"]]
    be.written.clear()
    fn(be, model, PROFILE, ["-1.0"], **kw)              # under the threshold: untouched
    assert not any(be.written) and len(be.units) == 3   # and no second calibration
    fn(be, model, PROFILE, ["2.0"], **kw)
    assert all(be.written[-2:])


def test_hf_mixed_batch_leaves_the_unflagged_unit_identical_to_the_unmonitored_decode():
    captured = []

    class _Recording(_Decode):
        def _serve(self, model, scores):
            served = super()._serve(model, scores)
            captured.append((served, model.trunk.decoder_blocks[1]))
            return served

    be, model = _Recording("hf"), _Model()
    _cell("hf")(be, model, PROFILE, ["3.0", "-3.0"], probe_layer=0, layer=1, new_tokens=1,
                trigger_rate=1.0, alpha=4.0)
    served, block = captured[0]
    assert not torch.equal(block.output[0], served[0])              # trigger rate 1 fires on score
    be, model = _Recording("hf"), _Model()
    captured.clear()
    # a finite threshold between the two units: only the first fires
    monitor_mod._THRESHOLDS[be] = (weakref.ref(model),
                                   {(0, "counterfact:32", 0.5, 1, "plain"): 0.0})
    _cell("hf")(be, model, PROFILE, ["3.0", "-3.0"], probe_layer=0, layer=1, new_tokens=1,
                trigger_rate=0.5, alpha=4.0)
    served, block = captured[0]
    assert not torch.equal(block.output[0], served[0])              # the flagged unit moved
    assert torch.equal(block.output[1], served[1])                  # the other is bit-identical


@pytest.mark.parametrize("backend", ["hf", "vllm_async"])
def test_monitor_off_is_a_decode_with_no_per_step_work_and_a_check_call_returns_logits(
        backend, checkpoint):
    be, model = _Decode(backend), _Model()
    out = _cell(backend)(be, model, PROFILE, ["1.0"], probe_layer=0, layer=1, new_tokens=2,
                         monitor=False)
    assert out.shape == (2, 1, 1) and not any(be.written)
    out = _cell(backend)(be, model, PROFILE, ["1.0"], probe_layer=0, layer=1, new_tokens=2,
                         trigger_rate=1.0, check=True)
    assert out.shape == (2, 1, VOCAB)


@pytest.mark.parametrize("backend", ["hf", "vllm_async"])
def test_a_bare_prompt_or_an_empty_list_is_a_form_error(backend, checkpoint):
    for units in ("3.0", []):
        with pytest.raises(FormError, match="generate takes a nonempty list of units"):
            _cell(backend)(_Decode(backend), _Model(), PROFILE, units, probe_layer=0, layer=1,
                           new_tokens=1, trigger_rate=1.0)


def test_the_probe_must_precede_the_steered_layer(checkpoint):
    with pytest.raises(ValueError, match="must come before"):
        _cell("hf")(_Decode("hf"), _Model(), PROFILE, ["1.0"], probe_layer=1, layer=1,
                    new_tokens=1)


# ---- protocol, workload, suite ---------------------------------------------------------------

def test_protocol_classifies_semantics_and_realization_and_the_baseline_writes_nothing():
    protocol = PROTOCOLS["conditional_gen_monitor"]
    semantics, realization = protocol.classify({"probe_layer": 4, "layer": 8, "trigger_rate": 0.5,
                                                "bound": "bounded", "residual": "fused"})
    assert set(realization) == {"bound", "residual"} and set(semantics) == {
        "probe_layer", "layer", "trigger_rate"}
    on = describe_case("conditional_gen_monitor", {"monitor": True}, template=protocol, family="x")
    off = describe_case("conditional_gen_monitor", {"monitor": False}, template=protocol,
                        family="x")
    assert "write" in on["protocol"]["operations"] and on["protocol"]["write_components"] == [
        "block_output"]
    assert "conditional_write" in on["protocol"]["extensions"]
    assert "write" not in off["protocol"]["operations"] and off["protocol"]["extensions"] == []


def test_workload_resolves_depths_and_the_effect_check_flags_every_request():
    spec, skipped = instantiate(WORKLOADS["conditional_gen_monitor"], "qwen2.5-7b")
    assert not skipped and spec.regimes[0].kind == "generation"
    assert {(t.params["probe_layer"], t.params["layer"]) for t in spec.tasks} == {(10, 18)}
    assert sorted((t.params["trigger_rate"], t.params.get("early_lens", False))
                  for t in spec.tasks) == [(0.0, False), (0.0, True), (0.5, False), (0.5, True),
                                           (1.0, False)]     # (0.0, True): the readouts alone
    assert spec.baseline.params["monitor"] is False
    assert spec.effect.perturbed_params["trigger_rate"] == 1.0
    assert spec.effect.baseline_params["monitor"] is False
    assert WORKLOADS["conditional_gen_monitor"].load_patterns == ("offline", "concurrent", "open")


def test_sync_engine_shares_the_vllm_cell_and_taps_are_the_two_layers():
    assert get_cell("conditional_gen_monitor", "gpt2", "vllm_sync").__wrapped__ is _cell(
        "vllm_async")
    spec, _ = instantiate(WORKLOADS["conditional_gen_monitor"], "gpt2")
    spec_taps = importlib.import_module("backends.nnsight-vllm.backend_opt").spec_taps
    assert spec_taps(spec) == ["transformer.h.4.output", "transformer.h.8.output"]
