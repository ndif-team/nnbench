"""Conditional generation monitor (isb/methodologies/conditional_gen_monitor.py, the workload, and
the engine sites it declares). No GPU: torch and fake block outputs."""
import math

import pytest
import torch

import isb.methodologies  # noqa: F401  (registers the cells)
from isb.data import DataRef, load_data
from isb.jobs.session import spec_static_points, spec_taps
from isb.methodologies.conditional_gen_monitor import (_monitor_step, calibrated_threshold,
                                                       probe_vector, split_threshold)
from isb.models import MODELS
from isb.sweep.spec import instantiate
from isb.workloads import WORKLOADS

D = 4


class _Block:
    def __init__(self, out):
        self.output = out


def _hf_last(t):
    return t[:, -1, :]


def _vllm_last(t):
    return t[-1:, :]


def _step(blocks, last, *, tau, condition="probe", lens=None, residual="plain", alpha=2.0):
    probe = torch.tensor([1.0, 0.0, 0.0, 0.0])
    direction = torch.tensor([0.0, 0.0, 0.0, 1.0])
    _monitor_step(blocks, last, probe_layer=0, layer=1, condition=condition, probe=probe,
                  lens=lens, token_id=2, tau=tau, direction=direction, alpha=alpha, copies={},
                  residual=residual)


@pytest.mark.parametrize("n,rate", [(32, 0.5), (7, 0.3), (10, 0.9)])
def test_split_threshold_leaves_the_rate_above_it(n, rate):
    peaks = torch.randn(n, generator=torch.Generator().manual_seed(n))
    tau = split_threshold(peaks, rate)
    assert int((peaks > tau).sum()) == round(rate * n)


def test_rates_zero_and_one_fire_never_and_always_without_measuring():
    def measure(prompts):
        raise AssertionError("rates 0 and 1 need no calibration")
    assert calibrated_threshold(None, None, ("k", "counterfact:4"), 0.0, measure) == math.inf
    assert calibrated_threshold(None, None, ("k", "counterfact:4"), 1.0, measure) == -math.inf


def test_only_the_units_that_fired_change_and_only_their_newest_row():
    probed = torch.zeros(3, 2, D)
    probed[0, -1, 0] = 5.0                       # unit 0 scores 5 on the probe, the others 0
    hidden = torch.arange(3 * 2 * D, dtype=torch.float32).reshape(3, 2, D)
    blocks = [_Block((probed, "attn")), _Block((hidden.clone(), "attn"))]
    _step(blocks, _hf_last, tau=1.0)
    written = blocks[1].output[0]
    assert torch.equal(written[1:], hidden[1:])                  # unflagged units: bit-identical
    assert torch.equal(written[0, :-1], hidden[0, :-1])          # earlier positions untouched
    norm = hidden[0, -1].norm()
    assert torch.allclose(written[0, -1], hidden[0, -1] + 2.0 * norm * torch.tensor([0, 0, 0, 1.0]))
    assert blocks[1].output[1] == "attn"                         # the rest of the tuple kept


def test_no_write_when_no_unit_fires():
    out = (torch.ones(2, 3, D), "attn")
    blocks = [_Block((torch.zeros(2, 3, D), None)), _Block(out)]
    _step(blocks, _hf_last, tau=0.5)
    assert blocks[1].output is out                               # the block's output object itself


def test_fused_residual_stream_decides_and_scales_but_the_write_goes_to_hidden():
    hidden, residual = torch.ones(3, D), torch.full((3, D), 2.0)
    early = (torch.zeros(3, D), torch.zeros(3, D))
    early[1][-1, 0] = 3.0                         # the score reads hidden + residual
    blocks = [_Block(early), _Block((hidden.clone(), residual))]
    _step(blocks, _vllm_last, tau=1.0, residual="fused")
    new_hidden, kept = blocks[1].output
    assert kept is residual
    stream_norm = (hidden[-1] + residual[-1]).norm()
    assert torch.allclose(new_hidden[-1], hidden[-1] + 2.0 * stream_norm * torch.tensor([0, 0, 0, 1.0]))
    assert torch.equal(new_hidden[:-1], hidden[:-1])


def test_lens_condition_reads_the_target_tokens_logit():
    class Head:
        def __call__(self, x):
            return x @ torch.eye(D)                  # logit of token i is coordinate i
    early = torch.zeros(2, 1, D)
    early[1, -1, 2] = 4.0                        # unit 1's token-2 logit is 4
    blocks = [_Block(early), _Block(torch.zeros(2, 1, D))]
    _step(blocks, _hf_last, tau=1.0, condition="lens", lens=(lambda x: x, Head(), None))
    out = blocks[1].output
    assert out[0].abs().sum() == 0 and out[1].abs().sum() == 0   # unit 1's row had norm 0
    early[0, -1, 1] = 9.0                         # a large logit on another token does not fire
    blocks = [_Block(early), _Block(torch.ones(2, 1, D))]
    _step(blocks, _hf_last, tau=5.0, condition="lens", lens=(lambda x: x, Head(), None))
    assert torch.equal(blocks[1].output, torch.ones(2, 1, D))


def test_probe_is_one_unit_vector_on_every_call():
    assert probe_vector(16) is probe_vector(16)              # one tensor, so `moved` keeps one copy
    assert torch.equal(probe_vector(16), probe_vector.__wrapped__(16))
    assert torch.isclose(probe_vector(16).norm(), torch.tensor(1.0))


def test_rows_place_probe_and_write_across_pipeline_stages_on_the_70b():
    spec = instantiate(WORKLOADS["conditional_gen_monitor"], "llama3.1-70b")[0]
    pairs = {(t.params["probe_layer"], t.params["layer"], t.params.get("condition", "probe"))
             for t in spec.tasks}
    assert {(10, 50, "probe"), (10, 20, "probe"), (10, 14, "lens"), (28, 52, "probe")} <= pairs


def test_a_model_too_shallow_for_a_row_skips_it():
    spec = instantiate(WORKLOADS["conditional_gen_monitor"], "gpt2")[0]
    assert all(t.params["probe_layer"] < t.params["layer"] for t in spec.tasks)
    assert not any(t.params.get("condition") == "lens" for t in spec.tasks)   # 2 -> 2 on 12 layers


def test_taps_cover_the_probe_and_the_written_layer():
    spec = instantiate(WORKLOADS["conditional_gen_monitor"], "llama3.1-8b")[0]
    taps = spec_taps(spec)
    for t in spec.tasks:
        for layer in (t.params["probe_layer"], t.params["layer"]):
            assert f"model.layers.{layer}.output" in taps


def test_interp_engine_static_sites_follow_the_layers_a_case_reads():
    spec = instantiate(WORKLOADS["gen_steering"], "llama3.1-70b")[0]
    assert spec_static_points(spec) == ["resid_post.40", "resid_post.79"]   # steered + readout
    lens = instantiate(WORKLOADS["logit_lens"], "llama3.1-70b")[0]
    assert spec_static_points(lens) == "auto"                               # every layer read
    assert MODELS["llama3.1-405b-fp8"].n_layers == 126
    # a read-only case taps the layers it reads and no readout layer beyond them
    capture = instantiate(WORKLOADS["gen_capture"], "llama3.1-70b")[0]
    read = {t.params["layer"] % 80 for t in capture.tasks if "layer" in t.params}
    assert read and 79 not in read
    assert spec_static_points(capture) == [f"resid_post.{i}" for i in sorted(read)]


def test_interp_engine_warms_up_on_a_point_its_static_engine_serves(monkeypatch):
    import importlib

    backend = importlib.import_module("backends.interp-engine-vllm.backend")
    for options, point in (({"static_points": ["resid_post.40", "resid_post.79"]}, "resid_post.40"),
                           ({"static_points": "auto"}, "resid_post.31"), ({}, "resid_post.31")):
        be = backend.InterpEngineBackend.__new__(backend.InterpEngineBackend)
        be.engine_options = options
        assert be.warmup_point(32) == point


class _Tok:
    def __call__(self, text, add_special_tokens=True):
        return {"input_ids": [len(text) % D]}


class _Model:
    def __init__(self):
        self.tokenizer = _Tok()
        self.body = type("Body", (), {})()
        self.body.stages = [_Block(None) for _ in range(3)]
        self.body.out_norm = lambda x: x                                  # noqa: E731
        self.readout = type("Readout", (), {"weight": torch.eye(D)})()


class _FakeHF:
    """A greedy decode whose probed row at each step is the prompt's own score along e_0; the
    timed result is the newest row of the written block after the step, so a write shows."""
    name = "hf"

    def last(self, t):
        return t[:, -1, :]

    def __init__(self):
        self.batches = []

    def generate(self, model, prompts, step, *, new_tokens, bounded=True, keep_dtype=False,
                 tokens=False):
        self.batches.append(list(prompts))
        score = torch.tensor([float(len(p)) for p in prompts])
        rows = []
        for k in range(new_tokens):
            early = torch.zeros(len(prompts), 1, D)
            early[:, 0, 0] = score
            model.body.stages[0].output = early
            model.body.stages[2].output = torch.ones(len(prompts), 1, D)
            out = step(k) if step is not None else None
            rows.append(model.body.stages[2].output[:, -1, :].clone() if tokens else out)
        return torch.stack(rows)


def test_hf_cell_calibrates_then_steers_the_flagged_half():
    from isb.methodologies.registry import CELLS
    from isb.profiles import ModelProfile

    profile = ModelProfile("probe", "body.stages", "body.out_norm", head_path="readout",
                           residual_denotation={"hf": "plain", "vllm": "fused"})
    cell = CELLS[("conditional_gen_monitor", "*", "hf")]
    be, model = _FakeHF(), _Model()
    units, _ = load_data(DataRef("counterfact", 8))          # the calibration prompts themselves
    kw = dict(probe_layer=0, layer=2, new_tokens=2, alpha=1.0, calibrate_on="counterfact:8")
    off = cell(be, model, profile, units, monitor=False, **kw)
    assert torch.equal(off, torch.ones(2, len(units), D))    # the baseline writes nothing
    out = cell(be, model, profile, units, trigger_rate=0.5, **kw)
    steered = (out != 1).any(-1)                             # [steps, B]
    assert int(steered[0].sum()) == len(units) // 2          # half the batch fires at every step
    assert torch.equal(steered[0], steered[1])


def test_hf_calibration_runs_in_chunks_and_keeps_the_prompt_order():
    from isb.methodologies import conditional_gen_monitor as monitor
    from isb.methodologies.registry import CELLS
    from isb.profiles import ModelProfile

    profile = ModelProfile("probe", "body.stages", "body.out_norm", head_path="readout",
                           residual_denotation={"hf": "plain", "vllm": "fused"})
    cell = CELLS[("conditional_gen_monitor", "*", "hf")]
    be, model = _FakeHF(), _Model()
    n = 2 * monitor.HF_CALIBRATION_BATCH + 8                     # two full chunks and a short one
    prompts, _ = load_data(DataRef("counterfact", n))
    cell(be, model, profile, prompts[:1], probe_layer=0, layer=2, new_tokens=2, alpha=1.0,
         trigger_rate=0.5, calibrate_on=f"counterfact:{n}")
    calibration = be.batches[:-1]                                # the last call is the cell's own
    assert [len(batch) for batch in calibration] == [16, 16, 8]
    assert [p for batch in calibration for p in batch] == list(prompts)
    # the threshold is the split of every prompt's peak: the fake's row is the prompt's length
    # along e_0, which the probe scores
    key = (0, "probe", " Rome", 0.5, 2, "plain", f"counterfact:{n}")
    lengths = torch.tensor([float(len(p)) for p in prompts])
    expected = monitor.split_threshold(lengths * probe_vector(D)[0], 0.5)
    assert monitor.per_model(monitor._THRESHOLDS, be, model)[key] == expected


class _Readout:
    weight = torch.eye(D)

    def __call__(self, x):
        return x @ self.weight.T


def test_hf_lens_calibration_runs_in_chunks_and_the_engine_takes_every_prompt_at_once():
    from isb.methodologies import conditional_gen_monitor as monitor
    from isb.methodologies.registry import CELLS
    from isb.profiles import ModelProfile

    profile = ModelProfile("probe", "body.stages", "body.out_norm", head_path="readout",
                           residual_denotation={"hf": "plain", "vllm": "fused"})
    n = 2 * monitor.HF_CALIBRATION_BATCH + 8
    prompts, _ = load_data(DataRef("counterfact", n))
    kw = dict(probe_layer=0, layer=2, new_tokens=2, alpha=1.0, trigger_rate=0.5,
              calibrate_on=f"counterfact:{n}")

    be, model = _FakeHF(), _Model()
    model.readout = _Readout()                                   # the lens calls the head
    CELLS[("conditional_gen_monitor", "*", "hf")](be, model, profile, prompts[:1],
                                                  condition="lens", **kw)
    assert [len(batch) for batch in be.batches[:-1]] == [16, 16, 8]
    assert [p for batch in be.batches[:-1] for p in batch] == list(prompts)

    # the engine batches its own requests: one calibration decode holds every prompt
    be, model = _FakeHF(), _Model()
    monitor._monitor_cell(be, model, profile, prompts[:1], target=" Rome", monitor=True,
                          condition="probe", bound="bounded", residual="plain", check=False,
                          direction=torch.eye(D)[1], engine=True, copies={}, head=None,
                          site="engine", **kw)
    assert [len(batch) for batch in be.batches] == [n, 1]
    assert be.batches[0] == list(prompts)
