"""Load patterns (design.md §12.17): offline and closed-loop concurrent regimes. No GPU — fake
backends and cells.

Pins: the regimes derive from a workload's own regimes (and are reported when a workload cannot
take one); they round-trip through the job contract without changing other regimes' identity;
offline issues chunks back to back and concurrent keeps `concurrency` requests in flight, or one
at a time, first come first served, on a backend that cannot take concurrent requests; the executor records
the pattern's timing and the first `score_units` outputs, and scoring compares an offline cell
with the reference's per-unit outputs."""
import sys
import threading
import time
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import isb.sweep.execute as execute_mod  # noqa: E402
from isb.jobs.schema import drop_saturated_floors, upgrade_calls, upgrade_rows  # noqa: E402
from isb.perf.load import arrival_offsets, kept_up, run_concurrent, run_offline, run_open  # noqa: E402
from isb.runs import EngineConfig, RunConfig  # noqa: E402
from isb.suites import Entry, cases, parse_load  # noqa: E402
from isb.sweep.execute import execute_run  # noqa: E402
from isb.sweep.spec import (BaselineSpec, CellConfig, Concurrent, ExecutionRegime,  # noqa: E402
                            Offline, Open, instantiate, is_load_regime, reference_key)
from isb.workloads import WORKLOADS  # noqa: E402


# ---- derivation ---------------------------------------------------------------------------------

def test_loads_derive_from_the_workloads_own_regimes():
    spec, skipped = instantiate(WORKLOADS["steering"], "gpt2", size=4,
                                loads=(Offline(24, (8, None)), Concurrent(12, (1, 4))))
    names = [r.name for r in spec.regimes]
    assert names == ["interactive", "batched", "offline/b8", "offline/all",
                     "concurrent/c1", "concurrent/c4"]
    offline = spec.regimes[2]
    assert len(offline.units) == 24 and offline.batch_size == 8 and not offline.aggregate
    assert offline.data_name == "counterfact" and offline.passes == 3
    concurrent = spec.regimes[5]
    assert len(concurrent.units) == 12 and concurrent.concurrency == 4 and concurrent.passes == 3
    assert not skipped


def test_a_load_the_workload_does_not_declare_derives_nothing():
    spec, skipped = instantiate(WORKLOADS["ablation"], "gpt2", size=4,
                                loads=(Offline(16, (4,)), Concurrent(8, (2,)), Open(8, (4,))))
    assert [r.name for r in spec.regimes] == ["interactive", "batched", "offline/b4"]
    assert [row["label"] for row in skipped if row["label"].endswith(" load]")] == \
        ["[concurrent load]", "[open load]"]
    assert all("does not match how this workload is used (its load patterns: offline)" in row["reason"]
               for row in skipped if row["label"].endswith(" load]"))


def test_generation_cells_sweep_offline_at_every_batch_size_and_serve_from_their_regime():
    spec, skipped = instantiate(WORKLOADS["gen_steering"], "gpt2", size=4,
                                loads=(Offline(16, (1, 8)), Concurrent(8, (2,)), Open(8, (2.5,))))
    assert [r.name for r in spec.regimes] == ["generation", "offline/b1", "offline/b8",
                                              "concurrent/c2", "open/r2.5"]
    assert all(r.new_tokens == spec.regimes[0].new_tokens > 0 for r in spec.regimes)
    assert len(spec.regimes[1].units) == len(spec.regimes[2].units) == 16
    assert spec.regimes[2].batch_size == 8 and len(spec.regimes[4].units) == 8
    assert skipped == []


def test_a_whole_list_cell_that_declares_offline_sweeps_one_unit_per_call():
    # Jacobian collection's one regime reduces every prompt it is handed to one mean, so a chunk of
    # B prompts has no per-unit outputs: offline runs one prompt per call and reports the B it drops
    spec, skipped = instantiate(WORKLOADS["jacobian_collect"], "gpt2", size=4,
                                loads=(Offline(8, (1, 4, None)),))
    assert [r.name for r in spec.regimes] == ["interactive", "offline/b1"]
    assert len(spec.regimes[1].units) == 8 and not spec.regimes[0].aggregate
    assert [row["label"] for row in skipped] == ["[offline load]"]
    assert "offline runs at B=1 only" in skipped[0]["reason"]
    # DAS has the same whole-list regime but declares nothing: a fit's steps depend on each other
    spec, skipped = instantiate(WORKLOADS["das"], "gpt2", loads=(Offline(8, (1,)),))
    assert [r.name for r in spec.regimes] == ["interactive"]
    assert "its load patterns: none" in skipped[-1]["reason"]


def test_regimes_filter_keeps_only_the_load_patterns():
    spec, _ = instantiate(WORKLOADS["logit_lens"], "gpt2", size=4, regimes=("offline",),
                          loads=(Offline(16, (4,)), Concurrent(8)))
    assert [r.name for r in spec.regimes] == ["offline/b4"]


def test_a_workload_left_with_no_regime_is_skipped_with_the_load_reason():
    specs, skipped = cases([Entry(("steering", "das"), ("gpt2",), size=4,
                                         regimes=("offline",), loads=(Offline(16, (4,)),))])
    assert [s.name for s in specs] == ["steering/gpt2"]
    [whole] = [row for row in skipped if row["label"] == "*"]
    assert whole["case"] == "das/gpt2" and "its load patterns: none" in whole["reason"]


def test_an_entry_keeps_only_its_labelled_rows_and_sets_the_decode_length():
    steer = "add toward ' Rome' at half depth, every step, scaled by each token's norm"
    specs, _ = cases([Entry(("gen_steering",), ("gpt2",), labels=(steer,), new_tokens=5),
                      Entry(("logit_lens",), ("gpt2",), labels=("every layer, last token",))])
    assert [(s.name, [t.label for t in s.tasks]) for s in specs] == [
        ("gen_steering/gpt2", [steer]), ("logit_lens/gpt2", ["every layer, last token"])]
    assert [r.new_tokens for r in specs[0].regimes] == [5]
    with pytest.raises(ValueError, match="names rows none of its cases has"):
        cases([Entry(("gen_steering", "logit_lens"), ("gpt2",),
                     labels=(steer, "every layer, last token", "a row nobody has"))])
    with pytest.raises(ValueError, match="keeps no row of logit_lens/gpt2"):
        cases([Entry(("gen_steering", "logit_lens"), ("gpt2",), labels=(steer,))])
    with pytest.raises(ValueError, match="no decoding regime"):
        cases([Entry(("logit_lens",), ("gpt2",), new_tokens=5)])


def test_regime_names_and_validation():
    assert ExecutionRegime("offline", ["a"], batch_size=None).name == "offline/all"
    assert ExecutionRegime("concurrent", ["a"], concurrency=16).name == "concurrent/c16"
    assert ExecutionRegime("batched", ["a"]).name == "batched"
    assert ExecutionRegime("open", ["a"], rate=2.5).name == "open/r2.5"
    assert ExecutionRegime("open", ["a"], rate=16.0).name == "open/r16"
    assert is_load_regime("offline/b16") and is_load_regime("concurrent/c2")
    assert is_load_regime("open/r2.5") and is_load_regime("open/r16")
    assert not is_load_regime("offline_perprompt") and not is_load_regime("offline/b0")
    assert not is_load_regime("open/r") and not is_load_regime("open/r1e-07")
    for rate in (0.0, -1.0, 1e-7):
        with pytest.raises(ValueError):
            ExecutionRegime("open", ["a"], rate=rate)
    with pytest.raises(ValueError):
        ExecutionRegime("concurrent", ["a"])
    with pytest.raises(ValueError):
        ExecutionRegime("offline", ["a"], batch_size=0)
    assert reference_key("offline/b4", "r") == ("offline_perprompt", "r")
    assert reference_key("offline/b4", "r", "equivalence") == ("offline/b4", "r")
    assert reference_key("concurrent/c4", "r") == ("concurrent/c4", "r")
    assert reference_key("open/r4", "r") == ("open/r4", "r")


def test_parse_load():
    assert parse_load("offline", "256:16,64,all") == Offline(256, (16, 64, None))
    assert parse_load("concurrent", "128:1,4") == Concurrent(128, (1, 4))
    for bad in ("256", "0:4", "256:x", "256:"):
        with pytest.raises(ValueError):
            parse_load("offline", bad)
    with pytest.raises(ValueError):
        parse_load("concurrent", "8:all")
    assert parse_load("open", "128:4,2.5") == Open(128, (4.0, 2.5))
    for bad in ("128:0", "128:all", "128:x", "128:1e3"):
        with pytest.raises(ValueError):
            parse_load("open", bad)


def test_load_regimes_round_trip_the_job_contract(tmp_path):
    from isb.jobs.contract import expected_cells, prepare, read_experiment, restore_spec, unpack

    plain, _ = instantiate(WORKLOADS["steering"], "gpt2", size=4)
    loaded, _ = instantiate(WORKLOADS["steering"], "gpt2", size=4,
                            loads=(Offline(8, (4, None)), Concurrent(6, (3,)), Open(5, (2.5,))))
    experiment = prepare(loaded, tmp_path / "loaded")
    record = unpack(read_experiment(tmp_path / "loaded")["spec"])
    by_kind = {r["kind"]: r for r in record["regimes"]}
    assert "batch_size" not in by_kind["interactive"] and "passes" not in by_kind["batched"]
    # Each load pattern records only its own settings, so offline and concurrent records are the
    # ones they were before the open loop existed.
    assert "rate" not in by_kind["offline"] and "rate" not in by_kind["concurrent"]
    assert by_kind["open"]["rate"] == 2.5 and "concurrency" not in by_kind["open"]
    restored, _ = restore_spec(tmp_path / "loaded")
    assert [r.name for r in restored.regimes] == [r.name for r in loaded.regimes]
    assert restored.regimes[3].batch_size is None and restored.regimes[4].concurrency == 3
    assert restored.regimes[5].rate == 2.5
    cells = expected_cells(experiment)
    assert ("offline/b4", plain.tasks[0].label) in cells
    assert ("concurrent/c3", plain.tasks[0].label) in cells
    assert ("open/r2.5", plain.tasks[0].label) in cells
    # A spec without load patterns freezes to the record it always did.
    prepare(plain, tmp_path / "plain")
    plain_record = unpack(read_experiment(tmp_path / "plain")["spec"])
    assert all(set(r) == {"kind", "units", "new_tokens", "aggregate", "data_knobs", "data_name"}
               for r in plain_record["regimes"])


# ---- timing loops -------------------------------------------------------------------------------

class _InFlight:
    """Counts calls in progress; each call sleeps briefly so overlapping clients would show."""
    def __init__(self):
        self.lock, self.now, self.peak, self.calls = threading.Lock(), 0, 0, []

    def call(self, unit):
        def invoke():
            with self.lock:
                self.now += 1
                self.peak = max(self.peak, self.now)
                self.calls.append(unit)
            time.sleep(0.01)
            with self.lock:
                self.now -= 1
            return torch.tensor([[float(unit)]])
        return invoke


def test_offline_issues_chunks_back_to_back_and_keeps_the_first_units():
    seen = []

    def prepare(chunk):
        return lambda: seen.append(list(chunk)) or torch.tensor([[float(u)] for u in chunk])
    chunks = [[0, 1, 2], [3, 4, 5], [6, 7]]
    result, outputs = run_offline(prepare, chunks, passes=2, keep=4)
    assert seen == chunks * 3                       # one warm-up pass, then two timed passes
    assert result.units == 8 and result.calls == 3 and len(result.pass_ms) == 2
    assert len(result.request_ms) == 6 and sorted(outputs) == [0, 1]
    assert result.throughput > 0 and result.summary()["passes"] == 2


def test_concurrent_keeps_c_requests_in_flight():
    probe = _InFlight()
    result, outputs = run_concurrent(probe.call, list(range(12)), concurrency=4, passes=1,
                                     keep=5, serial=False)
    assert probe.peak == 4 and result.concurrency == 4 and not result.serial
    assert len(result.request_ms) == 12 and len(probe.calls) == 4 + 12   # warm-up, then the pass
    assert sorted(outputs) == [0, 1, 2, 3, 4]


def test_serial_backend_takes_one_request_at_a_time_and_queues_the_rest():
    probe = _InFlight()
    result, _ = run_concurrent(probe.call, list(range(8)), concurrency=4, passes=1, keep=1,
                               serial=True)
    assert probe.peak == 1 and result.serial
    # Queueing for the gate counts toward latency: the slowest request waited for the others.
    assert result.percentile(99) > 2 * result.percentile(0)


def test_serial_backend_queues_clients_first_come_first_served():
    """A serial server serves its queue in arrival order, so two closed-loop clients alternate and
    every request after the first waits one service time. A plain lock lets the client that just
    finished barge ahead of the one waiting, so one client runs most of the pass and the other's
    single request carries the whole wait."""
    order = []

    def prepare(unit):
        def invoke():
            order.append(threading.current_thread().name)
            time.sleep(0.005)
            return torch.zeros(1, 1)
        return invoke
    run_concurrent(prepare, list(range(8)), concurrency=2, passes=1, keep=0, serial=True)
    timed = order[2:]                                   # after the two-request warm-up
    assert len(timed) == 8 and all(a != b for a, b in zip(timed, timed[1:]))


def test_concurrent_pass_time_excludes_call_preparation():
    def prepare(unit):
        time.sleep(0.02)
        return lambda: None
    result, _ = run_concurrent(prepare, list(range(8)), concurrency=1, passes=1, keep=0,
                               serial=True)
    assert result.pass_ms[0] < 8 * 20 / 2      # eight preparations would add 160 ms


def test_a_client_error_stops_the_sweep_and_is_raised():
    def prepare(unit):
        def invoke():
            if unit == 3:
                raise RuntimeError("unit 3 failed")
            return torch.zeros(1, 1)
        return invoke
    with pytest.raises(RuntimeError, match="unit 3 failed"):
        run_concurrent(prepare, list(range(6)), concurrency=2, passes=1, keep=1, serial=False)


def test_open_loop_arrivals_are_a_seeded_poisson_process():
    offsets = arrival_offsets(4000, 50.0)
    assert offsets == arrival_offsets(4000, 50.0) and offsets[0] == 0.0
    gaps = [b - a for a, b in zip(offsets, offsets[1:])]
    assert all(g > 0 for g in gaps) and abs(sum(gaps) / len(gaps) - 1 / 50.0) < 0.1 / 50.0


def test_open_loop_issues_on_arrival_without_waiting_for_returns():
    probe = _InFlight()                                 # each call takes 10 ms
    result, outputs = run_open(probe.call, list(range(12)), rate=2000.0, passes=1, keep=3,
                               serial=False)
    assert probe.peak > 1 and result.max_in_flight > 1 and result.concurrency == 0
    assert len(result.request_ms) == 12 and len(probe.calls) == 1 + 12   # warm-up, then the pass
    assert sorted(outputs) == [0, 1, 2]
    assert result.summary()["offered_rate"] == 2000.0


def test_open_loop_on_a_serial_backend_queues_and_latency_counts_from_arrival():
    probe = _InFlight()
    # Arrivals at 1000/s against a 10 ms serial service: every request waits for those before it.
    result, _ = run_open(probe.call, list(range(8)), rate=1000.0, passes=1, keep=0, serial=True)
    assert probe.peak == 1 and result.max_in_flight > 1
    assert result.percentile(99) > 50.0 > result.percentile(0)


def test_open_loop_below_capacity_keeps_latency_near_the_service_time():
    probe = _InFlight()
    result, _ = run_open(probe.call, list(range(6)), rate=20.0, passes=1, keep=0, serial=True)
    # 10 ms calls, arrivals ~50 ms apart: no queue forms, so latency is the call plus thread start.
    # Issuing only after returns, or timing from the pass start, would give 200 ms or more.
    assert result.percentile(99) < 100.0


def test_an_open_loop_record_is_saturated_when_its_pass_outlasts_the_arrivals():
    # 128 arrivals at 64/s, seed 0, span 147/64 s, not 127/64: the schedule's span is the yardstick
    span_ms = arrival_offsets(128, 64.0)[-1] * 1000.0
    assert span_ms > 2200.0
    summary = {"units": 128, "offered_rate": 64.0}
    assert kept_up({**summary, "median_pass_ms": span_ms + 60.0})        # drained one request later
    assert not kept_up({**summary, "median_pass_ms": 1.5 * span_ms})     # queued behind the arrivals
    # a request slower than a tenth of the span: the pass ends one request after the last arrival
    assert kept_up({**summary, "request_ms": [300.0, 340.0], "median_pass_ms": span_ms + 330.0})
    # requests that all took ~2 s against a 0.2 s one: the queue, not the service, set the drain
    assert not kept_up({**summary, "request_ms": [200.0, 2100.0], "median_pass_ms": span_ms + 1850.0})
    assert kept_up({"units": 1, "offered_rate": 4.0, "request_ms": [9.0], "median_pass_ms": 9.5})
    # a report row written before the field existed gains it and loses the ratios it took part in
    row = {"backend": "b", "workload": "open/r64", "label": "x", "state": "RAN",
           "median_latency_ms": 1190.7, "overhead_vs_plain_vllm": 92.0, "overhead_vs_vanilla": 3.0,
           "load": {**summary, "median_pass_ms": 1.49 * span_ms}}
    upgraded, = upgrade_rows([row], 1, 2)
    assert upgraded["regime"] == "open/r64" and upgraded["latency_kind"] == "request"
    assert upgraded["saturated"] and "overhead_vs_plain_vllm" not in upgraded
    assert "overhead_vs_vanilla" not in upgraded
    # a row that kept up loses its ratio over a floor of its regime that did not
    floors = upgrade_calls([
        {"key": ["__baseline__", "open/r64"], "record": {"median_latency_ms": 1800.0,
                                                         "load": row["load"]}},
        {"key": ["__vanilla__", "open/r64"], "record": {"median_latency_ms": 40.0,
                                                        "load": {**summary, "median_pass_ms": span_ms}}}], 2)
    kept = {"regime": "open/r64", "overhead_vs_baseline": 0.64, "overhead_vs_vanilla": 1.5}
    drop_saturated_floors([kept], floors)
    assert "overhead_vs_baseline" not in kept and kept["overhead_vs_vanilla"] == 1.5


def test_an_open_loop_error_is_raised():
    def prepare(unit):
        def invoke():
            if unit == 2:
                raise RuntimeError("unit 2 failed")
            return torch.zeros(1, 1)
        return invoke
    with pytest.raises(RuntimeError, match="unit 2 failed"):
        run_open(prepare, list(range(5)), rate=500.0, passes=1, keep=1, serial=False)


# ---- executor and scoring -----------------------------------------------------------------------

def _onehot(i, vocab=8):
    t = torch.zeros(1, vocab)
    t[0, i] = 12.0
    return t


class _Backend:
    def discard_exports(self, model):
        pass

    def between_calls(self, model):
        pass

    name = "hf"

    def __init__(self, concurrent=False):
        self.plain_units, self.sessions, self.calls = [], 0, []
        self.in_flight = _InFlight()
        if concurrent:
            self.concurrent_requests = True

    def load(self, repo):
        return object()

    def teardown(self, model):
        pass

    def last(self, t):
        return t

    def plain(self, model, units, *, new_tokens=1):
        self.plain_units.append(list(units))

    def concurrent_session(self):
        import contextlib

        backend = self

        @contextlib.contextmanager
        def session():
            backend.sessions += 1
            yield
        return session()


def _cells(wrong_on=None, rows=1):
    def fake(methodology, family, backend):
        def fn(impl, model, units, **params):
            impl.calls.append(list(units))
            impl.in_flight.call(0)()
            names = [u[0] if isinstance(u, tuple) else u for u in units]   # a pair's clean prompt
            outs = [_onehot(7) if n == wrong_on else _onehot(int(n[1])) for n in names]
            return torch.cat([o for o in outs for _ in range(rows)], dim=0)
        return fn
    return fake


def _spec():
    units = [f"p{i}" for i in range(6)]
    return CellConfig(
        name="load", methodology="m", family="f", repo="r",
        protocol_absence_reason="Synthetic load-pattern fixture",
        regimes=[ExecutionRegime("offline", units, batch_size=4, score_units=3, passes=2),
                 ExecutionRegime("concurrent", units, concurrency=3, score_units=4)],
        tasks=[({}, "t")], baseline=BaselineSpec(params={}), effect=None, warmup=0, n_trials=1)


def _execute(tmp, name, engine_kind, backend, wrong_on=None, spec=None, rows=1):
    saved = execute_mod.get_cell, execute_mod.make_backend, execute_mod.resolve_provenance
    execute_mod.get_cell = _cells(wrong_on, rows)
    execute_mod.make_backend = lambda run, spec: backend
    execute_mod.resolve_provenance = lambda run: {
        "client": {"nnsight": {"commit": f"c-{name}"}}, "deployment": {"kind": "local"},
        "engine": {"kind": run.engine.kind, "mode": run.engine.mode, "params": {}},
        "host": {"hostname": "testbox", "gpus": []}}
    try:
        execute_run(spec or _spec(), RunConfig(engine=EngineConfig(engine_kind)), str(tmp), name)
    finally:
        execute_mod.get_cell, execute_mod.make_backend, execute_mod.resolve_provenance = saved


def test_executor_records_load_patterns(tmp_path):
    from isb.runfile import load_run

    backend = _Backend()
    _execute(tmp_path, "ref", "transformers", backend)
    out, prov = load_run(str(tmp_path), "ref")
    meta = out[("__meta__",)]
    offline, concurrent = meta[("offline/b4", "t")], meta[("concurrent/c3", "t")]
    assert offline["error"] is None and offline["load"]["calls_per_pass"] == 2
    assert offline["load"]["passes"] == 2 and offline["throughput"] > 0
    assert concurrent["load"]["concurrency"] == 3 and concurrent["load"]["serial"]
    assert backend.in_flight.peak == 1                  # no concurrent_requests -> serialized
    # The first score_units outputs are kept; offline also records its per-unit reference.
    assert out[("offline/b4", "t")].shape == (3, 8)
    assert out[("concurrent/c3", "t")].shape == (4, 8)
    assert out[("offline_perprompt", "t")].shape == (3, 8)
    # The plain system runs under the same pattern.
    assert meta[("__vanilla__", "offline/b4")]["error"] is None
    assert backend.plain_units[:2] == [["p0", "p1", "p2", "p3"], ["p4", "p5"]]
    assert meta[("__baseline__", "concurrent/c3")]["load"]["units"] == 6
    assert offline["overhead_vs_vanilla"] is not None
    loads = [r["load"] for r in prov["coordinates"]["regimes"]]
    assert loads[0]["batch_size"] == 4 and loads[1]["concurrency"] == 3


def test_load_pattern_check_calls_take_the_timed_form(tmp_path, monkeypatch):
    """A load pattern's scored outputs come from untimed check calls in the pattern's form: offline
    the timed pass's chunk that holds the scored units, concurrently those units' own requests.
    The kept timed outputs, stacked, meet the check outputs of the same units."""
    from isb.oracle import checks as checks_mod

    checks, met = [], []

    def meets(timed, checked):
        met.append(torch.equal(timed, checked))
        return met[-1], {}

    monkeypatch.setattr(checks_mod, "TIMED", {"m": meets})

    def fake(methodology, family, backend):
        def fn(impl, model, units, *, check=False):
            if check:
                checks.append(list(units))
            return torch.cat([_onehot(int(u[1])) for u in units], dim=0)
        return fn

    monkeypatch.setattr(execute_mod, "get_cell", fake)
    monkeypatch.setattr(execute_mod, "make_backend", lambda run, spec: _Backend(concurrent=True))
    monkeypatch.setattr(execute_mod, "resolve_provenance", lambda run: {
        "client": {}, "deployment": {"kind": "local"},
        "engine": {"kind": run.engine.kind, "mode": run.engine.mode, "params": {}},
        "host": {"hostname": "testbox", "gpus": []}})
    execute_run(_spec(), RunConfig(engine=EngineConfig("vllm")), str(tmp_path), "run")
    assert ["p0", "p1", "p2", "p3"] in checks          # offline/b4, three scored units
    assert ["p3"] in checks                             # concurrent/c3, four scored units
    assert met == [True, True]


def test_a_concurrent_backend_opens_its_session_and_overlaps_requests(tmp_path):
    backend = _Backend(concurrent=True)
    _execute(tmp_path, "cand", "vllm", backend)
    assert backend.sessions == 4       # baseline, plain system, one case timed, then checked
    assert backend.in_flight.peak > 1


def _serving_spec():
    pairs = [(f"p{i}", f"q{i}") for i in range(4)]
    return CellConfig(
        name="serving", methodology="m", family="f", repo="r",
        protocol_absence_reason="Synthetic load-pattern fixture",
        regimes=[ExecutionRegime("offline", pairs, batch_size=1, score_units=2),
                 ExecutionRegime("open", [f"p{i}" for i in range(6)], rate=1000.0, score_units=3)],
        tasks=[({}, "t")], baseline=BaselineSpec(params={}), effect=None, warmup=0, n_trials=1)


def test_executor_runs_single_unit_offline_and_the_open_loop(tmp_path):
    from isb.runfile import load_run

    backend = _Backend(concurrent=True)
    _execute(tmp_path, "cand", "vllm", backend, spec=_serving_spec())
    out, _ = load_run(str(tmp_path), "cand")
    meta = out[("__meta__",)]
    # Offline at B=1 hands the cell a one-pair unit list, never the pair spread as two prompts.
    assert [("p0", "q0")] in backend.calls and ["p0", "q0"] not in backend.calls
    assert meta[("offline/b1", "t")]["load"]["calls_per_pass"] == 4
    assert out[("offline/b1", "t")].shape == (2, 8)     # two scored units, one row each
    opened = meta[("open/r1000", "t")]
    assert opened["error"] is None and opened["load"]["offered_rate"] == 1000.0
    assert out[("open/r1000", "t")].shape == (3, 8)
    assert backend.sessions == 4       # the open loop runs in a concurrent session, checks too


def test_offline_keeps_the_rows_its_scored_units_fill(tmp_path):
    """A unit may fill several rows (decode steps, tokens): offline/b4 with three scored units of
    two rows each keeps six rows, the per-unit reference's, not three."""
    from isb.runfile import load_run

    _execute(tmp_path, "ref", "transformers", _Backend(), rows=2)
    out, _ = load_run(str(tmp_path), "ref")
    assert out[("offline_perprompt", "t")].shape == (6, 8)
    assert torch.equal(out[("offline/b4", "t")], out[("offline_perprompt", "t")])


def test_coordinates_rebuilt_from_a_frozen_record_keep_load_regimes_apart(tmp_path):
    """The manager rebuilds submitted coordinates from the experiment record, whose load regimes
    carry their settings as flat fields; two offline regimes must stay distinct regimes."""
    from isb.jobs.contract import prepare, read_experiment, wire_spec
    from isb.runs import run_coordinates

    spec, _ = instantiate(WORKLOADS["steering"], "gpt2", size=4, regimes=("offline",),
                          loads=(Offline(8, (4, None)),))
    experiment = prepare(spec, tmp_path / "exp")
    record = wire_spec(read_experiment(tmp_path / "exp"))
    coordinates = run_coordinates(
        spec=record["name"], methodology=record["methodology"], family=record["family"],
        repo=record["repo"], interface="hf",
        regimes=[{**w, "data": w.get("data_name")} for w in record["regimes"]],
        cases=record["tasks"], inputs_sha256=experiment["inputs_sha256"])
    assert [r["load"]["batch_size"] for r in coordinates["regimes"]] == [4, None]


# ---- a capped offline load runs a length-stratified sample -------------------------------------

def test_stratified_takes_every_stride_th_unit_by_length_in_source_order():
    from isb.sweep.spec import stratified

    units = [f"{'x' * length}" for length in (9, 1, 5, 3, 7, 2, 8, 4)]
    # by length: indices 1, 5, 3, 7, 2, 4, 6, 0; stride 2 from offset 1 -> 5, 7, 4, 0
    assert stratified(units, 4) == [units[0], units[4], units[5], units[7]]
    assert stratified(units, 8) == units and stratified(units, 4) == stratified(list(units), 4)
    ties = ["aa", "bb", "cc", "dd"]
    assert stratified(ties, 2) == ["bb", "dd"]            # equal lengths keep their source order
    pairs = [("a" * n, "b") for n in (4, 1, 3, 2)]
    assert stratified(pairs, 2) == [pairs[0], pairs[3]]   # a pair is as long as its first prompt
    with pytest.raises(ValueError):
        stratified(units, 9)


def test_a_capped_offline_load_samples_only_the_batch_sizes_that_need_more_calls():
    from isb.data import load_data, DataRef
    from isb.sweep.spec import stratified

    spec, _ = instantiate(WORKLOADS["logit_lens"], "gpt2", regimes=("offline",),
                          loads=(Offline(256, (1, 16, 64, 256), max_calls=16),),
                          data=DataRef("ultrachat", 256))
    regimes = {r.name: r for r in spec.regimes}
    pool, _ = load_data(DataRef("ultrachat", 256))
    assert [len(regimes[f"offline/b{b}"].units) for b in (1, 16, 64, 256)] == [16, 256, 256, 256]
    assert regimes["offline/b1"].sampled_from == 256
    assert all(regimes[f"offline/b{b}"].sampled_from is None for b in (16, 64, 256))
    sample = regimes["offline/b1"].units
    assert sample == stratified(pool, 16) and regimes["offline/b16"].units == pool
    # the sample spans the source's lengths: one unit from each sixteenth of the length order
    ordered = sorted(pool, key=len)
    assert [ordered.index(u) // 16 for u in sorted(sample, key=len)] == list(range(16))
    # without the cap nothing changes
    plain, _ = instantiate(WORKLOADS["logit_lens"], "gpt2", regimes=("offline",),
                           loads=(Offline(256, (1, 16)),))
    assert all(len(r.units) == 256 and r.sampled_from is None for r in plain.regimes)
    with pytest.raises(ValueError, match="max_calls"):
        Offline(16, (1,), max_calls=0)


def test_a_sampled_regime_round_trips_the_job_contract_and_names_its_own_reference(tmp_path):
    from isb.jobs.contract import prepare, restore_spec
    from isb.runs import read_coordinates, spec_coordinates
    from isb.sweep.spec import is_per_prompt_reference, per_prompt_reference

    spec, _ = instantiate(WORKLOADS["logit_lens"], "gpt2", regimes=("offline",),
                          loads=(Offline(64, (1, 16), max_calls=4),))
    experiment = prepare(spec, tmp_path / "experiment")
    frozen = experiment["spec"]["regimes"]
    assert frozen[0]["sampled_from"] == 64 and frozen[0]["units"] == 4
    assert "sampled_from" not in frozen[1]                # an unsampled regime's record is unchanged
    restored, _ = restore_spec(tmp_path / "experiment")
    assert [r.units for r in restored.regimes] == [r.units for r in spec.regimes]
    assert [r.sampled_from for r in restored.regimes] == [64, None]
    loads = [r["load"] for r in read_coordinates(spec_coordinates(spec, "hf"))["regimes"]]
    assert loads[0]["sampled_from"] == 64 and "sampled_from" not in loads[1]
    assert per_prompt_reference("offline/b1", sampled=True) == "offline_perprompt/b1"
    assert per_prompt_reference("offline/b16") == "offline_perprompt"
    assert reference_key("offline/b1", "r", sampled=True) == ("offline_perprompt/b1", "r")
    assert reference_key("offline/b1", "r", "equivalence", sampled=True) == ("offline/b1", "r")
    assert is_per_prompt_reference("offline_perprompt/b1") and not is_per_prompt_reference("offline/b1")


def test_a_sampled_offline_regime_is_scored_against_its_own_units(tmp_path):
    """B=1 runs a sample and B=4 every unit, so each keeps the per-unit stack of the units it ran."""
    from isb.runfile import load_run
    from isb.sweep.spec import stratified

    units = [f"p{i}" + "x" * (7 * i % 5) for i in range(8)]
    sample = stratified(units, 2)
    spec = CellConfig(
        name="load", methodology="m", family="f", repo="r",
        protocol_absence_reason="Synthetic load-pattern fixture",
        regimes=[ExecutionRegime("offline", sample, batch_size=1, score_units=4, sampled_from=8),
                 ExecutionRegime("offline", units, batch_size=4, score_units=4)],
        tasks=[({}, "t")], baseline=BaselineSpec(params={}), effect=None, warmup=0, n_trials=1)
    _execute(tmp_path, "ref", "transformers", _Backend(), spec=spec)
    out, prov = load_run(str(tmp_path), "ref")
    meta = out[("__meta__",)]
    assert meta[("offline/b1", "t")]["load"]["units"] == 2
    assert meta[("offline/b1", "t")]["load"]["sampled_from"] == 8
    assert "sampled_from" not in meta[("offline/b4", "t")]["load"]
    assert out[("offline_perprompt/b1", "t")].shape == (2, 8)
    assert out[("offline_perprompt", "t")].shape == (4, 8)
    assert torch.equal(out[("offline/b1", "t")], out[("offline_perprompt/b1", "t")])
    assert torch.equal(out[("offline/b4", "t")], out[("offline_perprompt", "t")])
    assert not torch.equal(out[("offline_perprompt/b1", "t")], out[("offline_perprompt", "t")][:2])
    with pytest.raises(ValueError, match="sampled_from"):
        ExecutionRegime("offline", units, batch_size=1, sampled_from=8)


def test_token_times_are_summarized_only_when_a_request_reports_them():
    from types import SimpleNamespace

    from isb.backends.hf import StepClock, greedy
    from isb.perf.load import record_engine_stats, record_token_times

    def prepare(chunk):
        return lambda: torch.zeros(len(chunk), 1)
    result, _ = run_offline(prepare, [[0, 1], [2]], passes=2, keep=1)
    assert result.ttft_ms == [] and not any("ttft" in k or "tpot" in k for k in result.summary())

    calls = []

    def reporting(chunk):
        def invoke():
            calls.append(len(chunk))
            for unit in chunk:
                record_token_times(10.0 * (unit + 1), 2.0 * (unit + 1))
            return torch.zeros(len(chunk), 1)
        return invoke
    record_token_times(999.0, 999.0)                # left by an earlier call: dropped
    result, _ = run_offline(reporting, [[0, 1], [2]], passes=2, keep=1)
    assert len(calls) == 6                          # the warm-up pass's reports are dropped too
    assert sorted(result.ttft_ms) == [10.0, 10.0, 20.0, 20.0, 30.0, 30.0]
    summary = result.summary()
    assert summary["ttft_p50_ms"] == 20.0 and summary["ttft_mean_ms"] == 20.0
    assert summary["tpot_p50_ms"] == 4.0 and summary["tpot_p99_ms"] <= 6.0
    assert {f"{k}_{s}_ms" for k in ("ttft", "tpot") for s in ("p50", "p90", "p99", "mean")} \
        <= set(summary)

    for run in (lambda: run_concurrent(lambda u: reporting([u]), [0, 1, 2], concurrency=2,
                                       passes=1, keep=1, serial=False),
                lambda: run_open(lambda u: reporting([u]), [0, 1, 2], rate=500.0, passes=1,
                                 keep=1, serial=False)):
        result, _ = run()
        assert sorted(result.ttft_ms) == [10.0, 20.0, 30.0] and len(result.tpot_ms) == 3

    # the engine's own stats: a request without metrics or with one token reports nothing
    stats = SimpleNamespace(first_token_latency=0.05, first_token_ts=1.0, last_token_ts=1.3,
                            num_generation_tokens=4)
    one = SimpleNamespace(first_token_latency=0.05, first_token_ts=1.0, last_token_ts=1.0,
                          num_generation_tokens=1)

    def engine(chunk):
        def invoke():
            record_engine_stats([SimpleNamespace(metrics=m) for m in (stats, None, one)])
            return torch.zeros(len(chunk), 1)
        return invoke
    result, _ = run_offline(engine, [[0]], passes=1, keep=1)
    assert result.ttft_ms == pytest.approx([50.0]) and result.tpot_ms == pytest.approx([100.0])

    # the transformers streamer: the prompt, then one call per step, one report per unit
    def decode(chunk):
        def invoke():
            clock = greedy(3, len(chunk))["streamer"]
            for _ in range(4):
                clock.put(None)
                time.sleep(0.002)
            clock.end()
            return torch.zeros(len(chunk), 1)
        return invoke
    assert "streamer" not in greedy(1, 2) and "streamer" not in greedy(3)
    assert isinstance(greedy(3, 2)["streamer"], StepClock)
    result, _ = run_offline(decode, [[0, 1]], passes=1, keep=1)
    assert len(result.ttft_ms) == len(result.tpot_ms) == 2
    assert result.ttft_ms[0] >= 2.0 and 1.5 <= result.tpot_ms[0] <= 50.0


def test_the_timed_lock_covers_a_regimes_timed_calls_and_not_its_check_calls(tmp_path, monkeypatch):
    import contextlib

    held = []

    @contextlib.contextmanager
    def lock():
        held.append(True)
        try:
            yield
        finally:
            held.pop()

    class _HeldAtCall(list):
        def append(self, units):
            super().append(bool(held))

    monkeypatch.setattr(execute_mod, "timed_lock", lock)
    backend = _Backend()
    backend.calls = _HeldAtCall()
    spec = _spec()
    spec.regimes = spec.regimes[:1]
    _execute(tmp_path, "ref", "transformers", backend, spec=spec)
    assert not held and backend.calls[0] is True and backend.calls[-1] is False
    timed = backend.calls.index(False)              # every timed call first, under the lock
    assert timed > 0 and not any(backend.calls[timed:])


def test_each_engine_reports_a_request_once_at_its_own_token_stream(monkeypatch):
    """A serving engine's stream and a blocking engine's `generate` each report a generating
    request once; a one-token request reports nothing; work around the stream is outside."""
    import asyncio
    import importlib
    import sys
    from types import ModuleType, SimpleNamespace

    from isb.backends.hf import StepClock
    from isb.perf import load

    def output(count):
        return SimpleNamespace(outputs=[SimpleNamespace(token_ids=list(range(count)))])

    class Engine:
        async def generate(self, prompt, sampling_params, request_id):
            await asyncio.sleep(0.02)                       # prefill
            for count in range(1, sampling_params.max_tokens + 1):
                yield output(count)
                await asyncio.sleep(0.002)

    async def request(generate, max_tokens, *, positional):
        params = SimpleNamespace(max_tokens=max_tokens)
        stream = generate("p", params, "r") if positional else generate(
            prompt="p", sampling_params=params, request_id="r")
        last = [o async for o in stream][-1]
        await asyncio.sleep(0.05)                           # collection after the final output
        return len(last.outputs[0].token_ids)

    engine = Engine()
    engine.generate = load.clocked_stream(engine.generate)
    load._TOKEN_TIMES.drain()
    assert asyncio.run(request(engine.generate, 4, positional=True)) == 4
    assert asyncio.run(request(engine.generate, 3, positional=False)) == 3
    assert asyncio.run(request(engine.generate, 1, positional=True)) == 1     # prefill only
    ttft, tpot = load._TOKEN_TIMES.drain()
    assert len(ttft) == len(tpot) == 2 and all(t >= 20.0 for t in ttft)
    assert all(1.0 <= t < 25.0 for t in tpot)               # the 50 ms after the stream is outside

    # vLLM-Lens: the clock goes on the stream its patch reads, installed once per process
    plugin = ModuleType("vllm_lens._activations_plugin")
    plugin._original_generate = Engine.generate             # the unpatched AsyncLLM.generate
    package = ModuleType("vllm_lens")
    package._activations_plugin = plugin
    monkeypatch.setitem(sys.modules, "vllm_lens", package)
    monkeypatch.setitem(sys.modules, "vllm_lens._activations_plugin", plugin)
    backend = importlib.import_module("backends.vllm-lens.backend")
    monkeypatch.setattr(backend, "_inner_stream", None)
    backend.clock_inner_stream()
    installed = plugin._original_generate
    backend.clock_inner_stream()
    assert plugin._original_generate is installed and installed is not Engine.generate
    assert asyncio.run(request(lambda *a, **k: installed(Engine(), *a, **k), 4,
                               positional=True)) == 4
    assert [len(times) for times in load._TOKEN_TIMES.drain()] == [1, 1]

    # a blocking engine: vLLM's own stats, once per call however the call is reached
    stats = SimpleNamespace(first_token_latency=0.05, first_token_ts=1.0, last_token_ts=1.3,
                            num_generation_tokens=4)
    llm = SimpleNamespace(generate=lambda prompts: [SimpleNamespace(metrics=stats)
                                                    for _ in prompts])
    load.record_blocking_engine(llm)
    assert len(llm.generate(["a", "b"])) == 2
    ttft, tpot = load._TOKEN_TIMES.drain()
    assert ttft == pytest.approx([50.0, 50.0]) and tpot == pytest.approx([100.0, 100.0])

    # transformers: the clock starts when `generate` hands over the prompt
    clock = StepClock(1)
    time.sleep(0.03)                                        # tokenization, compiling the trace
    for _ in range(3):
        clock.put(None)
    clock.end()
    (ttft,), _ = load._TOKEN_TIMES.drain()
    assert ttft < 20.0


def test_stratified_reaches_the_longest_units_when_the_count_does_not_divide():
    from isb.sweep.spec import stratified

    units = ["x" * length for length in range(1, 11)]
    assert stratified(units, 4) == [units[1], units[3], units[6], units[8]]     # bin middles
    assert stratified(units, 3) == [units[1], units[5], units[8]]


def test_an_offline_batch_of_one_reuses_the_per_unit_reference_calls(tmp_path, monkeypatch):
    """The per-unit reference stack holds the check calls of a B=1 offline regime, so the regime
    makes none of its own."""
    from isb.runfile import load_run

    original, calls = execute_mod._checked, []

    def checked(regime, *args, **kwargs):
        calls.append(regime.batch_size)
        return original(regime, *args, **kwargs)
    monkeypatch.setattr(execute_mod, "_checked", checked)

    units = [f"p{i}" for i in range(4)]
    spec = CellConfig(
        name="load", methodology="m", family="f", repo="r",
        protocol_absence_reason="Synthetic load-pattern fixture",
        regimes=[ExecutionRegime("offline", units, batch_size=1, score_units=4),
                 ExecutionRegime("offline", units, batch_size=4, score_units=4)],
        tasks=[({}, "t")], baseline=BaselineSpec(params={}), effect=None, warmup=0, n_trials=1)
    _execute(tmp_path, "ref", "transformers", _Backend(), spec=spec)
    out, _ = load_run(str(tmp_path), "ref")
    assert calls == [4]                                     # only the B=4 regime checks itself
    assert torch.equal(out[("offline/b1", "t")], out[("offline_perprompt", "t")])
