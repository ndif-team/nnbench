"""Load-pattern timing (design.md §12.17): how standard inference benchmarks issue requests.

`run_offline` is MLPerf Offline / `vllm bench throughput`: the units go out as one sweep, one call
per chunk, chunks back to back. `run_concurrent` is the closed-loop serving pattern (`vllm bench
serve --max-concurrency`, AIPerf's concurrency sweep): `concurrency` clients each issue one unit
per call and the next as soon as theirs returns, until the units run out. A backend that cannot
take concurrent requests is driven through one first-come, first-served gate, the way a serial
server queues them; the time a request waits for its turn counts toward its latency, as a client
would see it. `run_open` is the
open-loop pattern (MLPerf Server, `vllm bench serve --request-rate`): each unit arrives at a fixed
time of a seeded Poisson process and is issued then on its own thread, whatever the system is doing,
so above capacity the requests queue and their latency grows.

All run one untimed warm-up (a full pass offline; one request per client concurrently; one request
open loop), then `passes` timed sweeps. A pass is timed between CUDA syncs; a request from issue to
return, or open loop from its scheduled arrival, so a late issue counts against the system. Call
preparation (the fresh parameter copy) happens outside both. The outputs of the first `keep` units
of the last pass are returned for the executor's timed check.

A backend that sees a generating request's tokens arrive reports its time to first token and time
per output token (`TokenClock`, or `record_engine_stats` for the times vLLM measured itself); a
timed pass collects what its requests reported into `LoadResult.ttft_ms` / `tpot_ms`. Both count
from the request's issue to the engine, so under an open loop they leave out the wait between a
request's scheduled arrival and its issue, which `request_ms` includes. A prefill-only request
(one token) reports nothing, and its record carries no token-time fields.
"""
from __future__ import annotations

import random
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any, Callable

from .timing import force_gc, peak_mem_mb, reset_peak_mem, sync_cuda, sync_ranks


class _TokenTimes:
    """Per-request time to first token and time per output token, in ms, reported by the backend
    code that sees a generating request's tokens arrive and collected by the pass that issued it.
    One process-wide collector: an engine delivers tokens on its own loop or worker thread, which
    carries neither the client thread's locals nor its context."""

    def __init__(self):
        self._lock = threading.Lock()
        self._ttft: list = []
        self._tpot: list = []

    def record(self, ttft_ms: float, tpot_ms: float | None) -> None:
        with self._lock:
            self._ttft.append(ttft_ms)
            if tpot_ms is not None:
                self._tpot.append(tpot_ms)

    def drain(self) -> tuple:
        with self._lock:
            ttft, tpot, self._ttft, self._tpot = self._ttft, self._tpot, [], []
        return ttft, tpot


_TOKEN_TIMES = _TokenTimes()


def record_token_times(ttft_ms: float, tpot_ms: float | None = None) -> None:
    """Report one generating request's time to first token and, when it produced more than one
    token, its mean time per later token. Costs one lock and two appends; a call no load pass is
    collecting (a check call, a warm-up) is dropped when the next pass starts."""
    _TOKEN_TIMES.record(ttft_ms, tpot_ms)


class TokenClock:
    """Times one generating request from where its tokens arrive. Made when the request is issued;
    `seen(count)` is called with the tokens produced so far each time some arrive, and `finish()`
    reports the request: first token minus issue, and the span from the first token to the last
    over the tokens after the first. A request that produced no token reports nothing."""
    __slots__ = ("start", "first", "last", "count")

    def __init__(self):
        self.start = perf_counter()
        self.first = self.last = None
        self.count = 0

    def seen(self, count: int) -> None:
        if count <= self.count:
            return
        now = perf_counter()
        if self.first is None:
            self.first = now
        self.last, self.count = now, count

    def finish(self) -> None:
        if self.first is None:
            return
        later = self.count - 1
        record_token_times((self.first - self.start) * 1000.0,
                           (self.last - self.first) * 1000.0 / later if later > 0 else None)


def clocked_stream(generate):
    """`generate`, an `AsyncLLM.generate` (bound, or the plain function taking the engine first),
    reporting the token times of each generating request from the outputs its stream yields, whose
    `token_ids` are cumulative."""
    import inspect

    signature = inspect.signature(generate)

    async def clocked(*args, **kwargs):
        params = signature.bind(*args, **kwargs).arguments["sampling_params"]
        clock = TokenClock() if (params.max_tokens or 0) > 1 else None
        stream = generate(*args, **kwargs)
        try:
            async for output in stream:
                if clock is not None:
                    clock.seen(len(output.outputs[0].token_ids))
                yield output
        finally:
            await stream.aclose()
        if clock is not None:
            clock.finish()

    return clocked


def record_blocking_engine(llm) -> None:
    """Report the token times of every blocking `vllm.LLM.generate` call on `llm`."""
    generate = llm.generate

    def generate_and_record(*args, **kwargs):
        outputs = generate(*args, **kwargs)
        record_engine_stats(outputs)
        return outputs

    llm.generate = generate_and_record


def record_engine_stats(outputs) -> None:
    """Report the token times vLLM measured itself for finished requests: `RequestOutput.metrics`
    (vllm/v1/metrics/stats.py `RequestStateStats`: the first token's latency from arrival, and the
    engine-core times of the first and last token), which a blocking `LLM.generate` call returns
    only from an engine built with stats logging on. An output without metrics reports nothing, and
    neither does a prefill-only request (one token). For blocking engines only: a request whose
    stream the caller clocks itself (`TokenClock`) would be reported twice."""
    for output in outputs:
        stats = output.metrics
        if stats is None or stats.num_generation_tokens < 2:
            continue
        record_token_times(stats.first_token_latency * 1000.0,
                           (stats.last_token_ts - stats.first_token_ts) * 1000.0
                           / (stats.num_generation_tokens - 1))


def _percentile(values: list, q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, max(0, round(q / 100 * (len(ordered) - 1))))]


class _FifoGate:
    """A serial server's queue: callers are served first come, first served, so a request's wait is
    the service of those ahead of it. `threading.Lock` lets the thread that just released take the
    lock again ahead of a thread already waiting, which hands one client most of a pass. A release
    wakes only the caller holding the next ticket."""

    def __init__(self):
        self._lock = threading.Lock()
        self._next = 0
        self._serving = 0
        self._waiters: dict[int, threading.Event] = {}

    def __enter__(self):
        with self._lock:
            ticket = self._next
            self._next += 1
            if ticket == self._serving:
                return
            turn = self._waiters[ticket] = threading.Event()
        turn.wait()

    def __exit__(self, *exc):
        with self._lock:
            self._serving += 1
            turn = self._waiters.pop(self._serving, None)
            if turn is not None:
                turn.set()


@dataclass
class LoadResult:
    units: int                       # units per pass
    calls: int                       # calls per pass
    concurrency: int                 # clients (1 offline, 0 open loop)
    serial: bool                     # requests were queued through one first-come, first-served gate
    pass_ms: list = field(default_factory=list)
    request_ms: list = field(default_factory=list)
    peak_mem_mb: float = 0.0
    offered_rate: float | None = None   # open loop: arrivals per second
    max_in_flight: int | None = None    # open loop: most requests issued and not yet returned
    # per generating request of the timed passes, where the backend reports them
    # (`record_token_times`): time to first token, and mean time per token after the first
    ttft_ms: list = field(default_factory=list)
    tpot_ms: list = field(default_factory=list)
    # optional token counts per pass (populated by execute.py when a tokenizer is available)
    input_tokens: int | None = None
    output_tokens: int | None = None
    # open loop: True when pass 1 exceeded 1.5x the arrival span and remaining passes were skipped
    saturated: bool = False
    # closed-loop steady-state window (excluding initial ramp-up and final straggler drain)
    steady_throughput: float | None = None
    steady_request_ms: list = field(default_factory=list)

    def collect_token_times(self) -> None:
        """Take the token times reported since the last drain into this result."""
        ttft, tpot = _TOKEN_TIMES.drain()
        self.ttft_ms.extend(ttft)
        self.tpot_ms.extend(tpot)

    @property
    def median_pass_ms(self) -> float:
        return statistics.median(self.pass_ms)

    @property
    def throughput(self) -> float:
        """Units per second over the median pass."""
        return self.units / (self.median_pass_ms / 1000.0)

    def percentile(self, q: float) -> float:
        return _percentile(self.request_ms, q)

    def _token_summary(self) -> dict:
        """The token-time and token-throughput fields, present only when recorded."""
        out = {}
        for name, values in (("ttft", self.ttft_ms), ("tpot", self.tpot_ms)):
            if values:
                out.update({f"{name}_p50_ms": _percentile(values, 50),
                            f"{name}_p90_ms": _percentile(values, 90),
                            f"{name}_p99_ms": _percentile(values, 99),
                            f"{name}_mean_ms": statistics.fmean(values),
                            f"{name}_ms": list(values)})
        pass_s = self.median_pass_ms / 1000.0
        if pass_s > 0:
            if self.input_tokens is not None:
                out["input_tokens"] = self.input_tokens
                out["input_tok_s"] = self.input_tokens / pass_s
            if self.output_tokens is not None:
                out["output_tokens"] = self.output_tokens
                out["output_tok_s"] = self.output_tokens / pass_s
            if self.input_tokens is not None and self.output_tokens is not None:
                out["total_tok_s"] = (self.input_tokens + self.output_tokens) / pass_s
        return out

    def summary(self) -> dict:
        return {**self._summary(), **self._token_summary()}

    def _summary(self) -> dict:
        out = {"units": self.units, "calls_per_pass": self.calls, "concurrency": self.concurrency,
               "serial": self.serial, "passes": len(self.pass_ms),
               "pass_ms": list(self.pass_ms), "median_pass_ms": self.median_pass_ms,
               "request_p50_ms": self.percentile(50), "request_p90_ms": self.percentile(90),
               "request_p99_ms": self.percentile(99),
               "request_mean_ms": statistics.fmean(self.request_ms),
               "request_ms": list(self.request_ms)}
        if self.offered_rate is not None:
            out.update({"offered_rate": self.offered_rate, "max_in_flight": self.max_in_flight})
            if self.saturated:
                out["saturated"] = True
        if self.steady_throughput is not None and self.steady_request_ms:
            out.update({
                "steady_throughput": self.steady_throughput,
                "steady_request_p50_ms": _percentile(self.steady_request_ms, 50),
                "steady_request_p99_ms": _percentile(self.steady_request_ms, 99),
            })
        return out


def run_offline(prepare: Callable[[list], Callable[[], Any]], chunks: list, *, passes: int,
                keep: int):
    """Issue `chunks` (lists of units) back to back, one call each. Returns (LoadResult, outputs),
    `outputs` mapping chunk index -> output for the chunks that cover the first `keep` units."""
    if passes < 1 or not chunks:
        raise ValueError("offline needs passes>=1 and at least one chunk")
    result = LoadResult(units=sum(len(c) for c in chunks), calls=len(chunks), concurrency=1,
                        serial=True)
    covering, seen = set(), 0
    for index, chunk in enumerate(chunks):
        if seen < keep:
            covering.add(index)
        seen += len(chunk)
    outputs = {}
    for timed in [False] + [True] * passes:
        if timed:
            force_gc()
            reset_peak_mem()
        # Warm up at most 2 chunks (enough to prime CUDA graphs and edits) instead of a full pass.
        active = chunks if timed else chunks[:2]
        calls = [prepare(chunk) for chunk in active]
        sync_ranks()
        sync_cuda()
        _TOKEN_TIMES.drain()                 # what untimed calls reported is not this pass's
        start = perf_counter()
        for index, call in enumerate(calls):
            t0 = perf_counter()
            out = call()
            if timed:
                result.request_ms.append((perf_counter() - t0) * 1000.0)
                if index in covering:
                    outputs[index] = out
        sync_cuda()
        if timed:
            result.pass_ms.append((perf_counter() - start) * 1000.0)
            result.collect_token_times()
    result.peak_mem_mb = peak_mem_mb()
    return result, outputs


def run_concurrent(prepare: Callable[[Any], Callable[[], Any]], units: list, *, concurrency: int,
                   passes: int, keep: int, serial: bool):
    """Closed loop: `concurrency` client threads share the unit list, each issuing its next unit
    as soon as its previous one returns. Returns (LoadResult, outputs), `outputs` mapping unit
    index -> output for the first `keep` units of the last pass. The first error a client meets
    is raised once every client has stopped.

    Client threads come from one persistent pool warmed across all `min(concurrency, len(units))`
    workers before the timed sweeps so in-process CUDA/cuDNN per-thread handles are initialized
    outside the timer rather than adding ~500 ms of cold-thread init to every timed pass."""
    if passes < 1 or concurrency < 1 or not units:
        raise ValueError("concurrent needs passes>=1, concurrency>=1 and at least one unit")
    result = LoadResult(units=len(units), calls=len(units), concurrency=concurrency, serial=serial)
    gate = _FifoGate() if serial else None
    outputs = {}
    n_workers = min(concurrency, len(units))

    with ThreadPoolExecutor(max_workers=n_workers, thread_name_prefix="isb-client") as pool:
        def sweep(indices, timed, warm_all=False):
            calls = {index: prepare(units[index]) for index in indices}   # outside the pass timer
            pending = iter(indices)
            take = threading.Lock()
            errors, latencies, completions, produced = [], [], [], {}
            workers = min(concurrency, len(indices))
            barrier = threading.Barrier(workers) if warm_all and workers > 1 else None

            def client():
                if barrier is not None:
                    barrier.wait()              # force the pool to materialize all worker threads
                while not errors:
                    with take:
                        index = next(pending, None)
                    if index is None:
                        return
                    try:
                        t0 = perf_counter()
                        if gate is None:
                            out = calls[index]()
                        else:
                            with gate:
                                out = calls[index]()
                        t1 = perf_counter()
                        lat = (t1 - t0) * 1000.0
                        latencies.append(lat)
                        completions.append((t1, lat))
                        if index < keep:
                            produced[index] = out
                    except BaseException as error:      # stop the sweep; re-raised below
                        errors.append(error)
                        return

            sync_ranks()
            sync_cuda()
            _TOKEN_TIMES.drain()             # what untimed calls reported is not this pass's
            start = perf_counter()
            futures = [pool.submit(client) for _ in range(workers)]
            for fut in futures:
                fut.result()
            sync_cuda()
            elapsed = (perf_counter() - start) * 1000.0
            if errors:
                raise errors[0]
            if timed:
                result.pass_ms.append(elapsed)
                result.request_ms.extend(latencies)
                result.collect_token_times()
                # Steady-state window: exclude the initial `ramp` completions and final `ramp`
                # drain completions when the pass has enough units (>= 3 * concurrency).
                ramp = min(concurrency, len(indices))
                if len(completions) >= 3 * ramp and ramp >= 1:
                    ordered = sorted(completions, key=lambda pair: pair[0])
                    window = ordered[ramp:-ramp]
                    span_s = window[-1][0] - ordered[ramp - 1][0]
                    if span_s > 0:
                        steady_rates.append(len(window) / span_s)
                        result.steady_request_ms.extend(lat for _, lat in window)
            return produced

        steady_rates = []
        sweep(list(range(n_workers)), timed=False, warm_all=True)
        force_gc()
        reset_peak_mem()
        for _ in range(passes):
            outputs = sweep(list(range(len(units))), timed=True)
        if steady_rates:
            result.steady_throughput = statistics.median(steady_rates)
        result.peak_mem_mb = peak_mem_mb()
    return result, outputs


def arrival_offsets(count: int, rate: float, seed: int = 0) -> list:
    """Seconds from the start of a pass at which each of `count` requests arrives: a Poisson
    process at `rate` per second (exponential gaps), the first at 0, the same for every pass."""
    rng = random.Random(seed)
    offsets, t = [], 0.0
    for _ in range(count):
        offsets.append(t)
        t += rng.expovariate(rate)
    return offsets


def kept_up(summary: dict) -> bool:
    """Whether an open-loop run kept up with its arrivals (`summary` is `LoadResult.summary()`): its
    median pass lasted at most 1.1 times the arrival span plus one request's service time, the
    fastest request's latency, which the last request takes even with nothing queued. The
    schedule's own span is the yardstick, since a seeded schedule's realized rate differs from the
    offered one (128 arrivals at seed 0 span 147/rate seconds). A system that falls behind queues
    the requests, so their latency grows with the pass length and measures it."""
    span_ms = arrival_offsets(summary["units"], summary["offered_rate"])[-1] * 1000.0
    # a wire version 2 record holds no request latencies; it is judged on the span alone
    service_ms = min(summary["request_ms"]) if "request_ms" in summary else 0.0
    return summary["median_pass_ms"] <= 1.1 * (span_ms + service_ms)


def goodput(summary: dict, *, ttft_slo_ms: float = 2000.0, tpot_slo_ms: float = 100.0) -> dict | None:
    """SLO-constrained goodput for a generating load summary with per-request `ttft_ms` and
    `tpot_ms`: returns `{"slo_attainment", "goodput_units_s"}`, or None when token times were not
    recorded."""
    ttft = summary.get("ttft_ms")
    tpot = summary.get("tpot_ms")
    if not ttft or not tpot or len(ttft) != len(tpot):
        return None
    met = sum(1 for a, b in zip(ttft, tpot) if a <= ttft_slo_ms and b <= tpot_slo_ms)
    attainment = met / len(ttft)
    pass_s = summary["median_pass_ms"] / 1000.0
    units_s = summary["units"] / pass_s if pass_s > 0 else 0.0
    return {"slo_attainment": attainment, "goodput_units_s": units_s * attainment}


def run_open(prepare: Callable[[Any], Callable[[], Any]], units: list, *, rate: float, passes: int,
             keep: int, serial: bool):
    """Open loop: unit i arrives at `arrival_offsets(...)[i]` and is submitted immediately without
    waiting for earlier requests to return. Returns (LoadResult, outputs), `outputs` mapping unit
    index -> output for the first `keep` units of the last pass. The first error a request meets
    stops further arrivals and is raised once the issued requests have returned.

    A serial backend (`serial=True`) executes arrived requests in FIFO order on one persistent
    CUDA-warmed server worker thread (modeling a single-worker server queue without ~500 ms of cold
    per-OS-thread cuDNN handle initialization on every request); a concurrent backend (`serial=False`)
    dispatches arrivals onto a persistent worker pool."""
    if passes < 1 or rate <= 0 or not units:
        raise ValueError("open loop needs passes>=1, rate>0 and at least one unit")
    result = LoadResult(units=len(units), calls=len(units), concurrency=0, serial=serial,
                        offered_rate=rate, max_in_flight=0)
    offsets = arrival_offsets(len(units), rate)
    pool_size = 1 if serial else len(units)

    with ThreadPoolExecutor(max_workers=pool_size, thread_name_prefix="isb-arrival") as pool:
        def sweep():
            calls = [prepare(unit) for unit in units]           # outside the pass timer
            count = threading.Lock()
            errors, latencies, produced, state = [], [], {}, {"in_flight": 0, "peak": 0}

            def request(index, due):
                try:
                    if errors:
                        return
                    out = calls[index]()
                    latencies.append((perf_counter() - due) * 1000.0)
                    if index < keep:
                        produced[index] = out
                except BaseException as error:      # stop further arrivals; re-raised below
                    errors.append(error)
                finally:
                    with count:
                        state["in_flight"] -= 1

            futures = []
            sync_ranks()
            sync_cuda()
            _TOKEN_TIMES.drain()             # what untimed calls reported is not this pass's
            start = perf_counter()
            for index, offset in enumerate(offsets):
                if errors:
                    break
                due = start + offset
                delay = due - perf_counter()
                if delay > 0:
                    time.sleep(delay)
                with count:
                    state["in_flight"] += 1
                    state["peak"] = max(state["peak"], state["in_flight"])
                futures.append(pool.submit(request, index, due))
            for fut in futures:
                fut.result()
            sync_cuda()
            elapsed = (perf_counter() - start) * 1000.0
            if errors:
                raise errors[0]
            return elapsed, latencies, produced, state["peak"]

        # Warm up with concurrent requests (up to 8 on async backends, 1 on serial) so thread-pool
        # handles and multi-request CUDA graph buckets are primed before pass 1.
        warm_n = 1 if serial else min(8, len(units))
        warm_futs = [pool.submit(prepare(units[i])) for i in range(warm_n)]
        for fut in warm_futs:
            fut.result()
        force_gc()
        reset_peak_mem()
        span_ms = offsets[-1] * 1000.0
        outputs = {}
        for pass_idx in range(passes):
            elapsed, latencies, outputs, peak = sweep()
            result.pass_ms.append(elapsed)
            result.request_ms.extend(latencies)
            result.collect_token_times()
            result.max_in_flight = max(result.max_in_flight, peak)
            # Early-stop on saturation: if pass 1 falls >1.5x behind the arrival span, skip
            # redundant queue-draining passes.
            service_ms = min(latencies) if latencies else 0.0
            if pass_idx == 0 and passes > 1 and elapsed > 1.5 * (span_ms + service_ms):
                result.saturated = True
                break
        result.peak_mem_mb = peak_mem_mb()
    return result, outputs
