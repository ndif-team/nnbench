"""Warm timing of one call: `warmup` untimed calls, then `n_trials` timed calls, each timed between
CUDA syncs after a rank barrier under torchrun, the call's preparation outside the timer. Reports
the median, standard deviation and every trial's time, and the peak GPU memory over the timed
trials. `time_cell` returns the timing and the last timed call's output.
"""
from __future__ import annotations

import gc
import statistics
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any, Callable


def sync_cuda() -> None:
    """Block until queued GPU work is done (no-op without CUDA)."""
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:
        pass


def sync_ranks() -> None:
    """Block until every rank of a multi-process job (torchrun) reaches this point, so a timer that
    starts next does not count another rank's lag; a no-op in a single process."""
    import torch.distributed as dist

    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        dist.barrier()


def force_gc() -> None:
    for _ in range(3):
        gc.collect()


def reset_peak_mem() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            # Reset peak allocated bytes without flushing PyTorch's caching allocator: calling
            # empty_cache() here would force in-process backends (HF, 1-GPU TL) to re-run cudaMalloc
            # inside the first timed trial while out-of-process vLLM workers keep warm pools.
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass


def peak_mem_mb() -> float:
    try:
        import torch

        if torch.cuda.is_available():
            return torch.cuda.max_memory_allocated() / (1024 ** 2)
    except Exception:
        pass
    return 0.0


@dataclass
class TimingResult:
    median_ms: float
    std_ms: float
    min_ms: float
    n_trials: int
    warmup: int
    peak_mem_mb: float
    times_ms: list = field(default_factory=list)
    worker_peak_mem_mb: list | None = None    # per engine-worker rank, over the timed trials


def time_cell(prepare_call: Callable[[], Callable[[], Any]], *, warmup: int = 3, n_trials: int = 3,
              worker_memory=None):
    """Prepare each invocation, warm up, then measure the remaining cell calls.

    The factory runs outside the measured interval and returns a fresh zero-argument call.
    Each invocation opens its own trace (vLLM's async generator is single-shot).
    `worker_memory` (isb/perf/worker_memory.py) resets the engine workers' peak after the warm-up
    and reads it after the trials, both outside the timed calls.
    Returns ``(TimingResult, last_timed_output)``.
    """
    if n_trials < 1:
        raise ValueError("n_trials must be >= 1")
    if warmup < 0:
        raise ValueError("warmup must be >= 0")
    for _ in range(warmup):
        call = prepare_call()
        call()
        force_gc()
    reset_peak_mem()                       # measure peak over the TIMED trials, after warmup settles
    if worker_memory is not None:
        worker_memory.reset()
    times, out = [], None
    for _ in range(n_trials):
        call = prepare_call()
        sync_ranks()
        sync_cuda()
        t0 = perf_counter()
        out = call()
        sync_cuda()
        times.append((perf_counter() - t0) * 1000.0)
        force_gc()
    worker_peaks = worker_memory.peak_mb() if worker_memory is not None else None
    return (
        TimingResult(
            median_ms=statistics.median(times),
            std_ms=statistics.pstdev(times) if len(times) > 1 else 0.0,
            min_ms=min(times),
            n_trials=n_trials,
            warmup=warmup,
            peak_mem_mb=peak_mem_mb(),
            times_ms=times,
            worker_peak_mem_mb=worker_peaks,
        ),
        out,
    )
