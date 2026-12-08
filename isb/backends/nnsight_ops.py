"""Small attached nn.Module operators for single-request SOMNA + Coalescer execution.

Kept in an importable package (`isb.backends.nnsight_ops`) so `model.attach(...)`
serializes them cleanly to every vLLM worker rank (TP and PP) via standard pickle.
Every operator is pure token-wise (`rows="token"`): `Coalescer` joins callers' rows
as zero-copy views when contiguous (or `torch.cat` on sparse subsets like fired
monitor requests), executes one batched GPU op, and splits results (GPU or CPU)
back to each request coroutine.
"""
import torch


class SteerOp(torch.nn.Module):
    """Per-token norm-scaled steering delta `(alpha * ||h0 + h1||) * unit`.

    Returns `delta` (or `(delta, (h0 + h1 + delta).cpu())` when `return_log=True`,
    batching the monitor's host log into a single D2H copy across all fired requests).
    Never mutates `h0` in place, because `Coalescer.join()` copies non-contiguous
    subsets via `torch.cat`.
    """

    def __init__(self, unit: torch.Tensor, alpha: float, *, return_log: bool = False):
        super().__init__()
        self.register_buffer("unit", unit.detach().clone())
        self.alpha = float(alpha)
        self.return_log = bool(return_log)

    def forward(self, h0: torch.Tensor, h1: torch.Tensor):
        stream = h0 + h1
        u = self.unit if self.unit.dtype == h0.dtype else self.unit.to(dtype=h0.dtype)
        delta = (self.alpha * stream.norm(dim=-1, keepdim=True)) * u
        if self.return_log:
            return delta, (stream + delta).cpu()
        return delta


class SteerSwapOp(torch.nn.Module):
    """Same as `SteerOp`, returning the updated `new_h0 = h0 + delta` for `Event.SWAP`."""

    def __init__(self, unit: torch.Tensor, alpha: float):
        super().__init__()
        self.register_buffer("unit", unit.detach().clone())
        self.alpha = float(alpha)

    def forward(self, h0: torch.Tensor, h1: torch.Tensor) -> torch.Tensor:
        stream = h0 + h1
        u = self.unit if self.unit.dtype == h0.dtype else self.unit.to(dtype=h0.dtype)
        return h0 + (self.alpha * stream.norm(dim=-1, keepdim=True)) * u


class ProbeGate(torch.nn.Module):
    """Linear probe threshold gate returning a CPU bool vector `[B]` in 1 GPU op + 1 D2H copy."""

    def __init__(self, probe: torch.Tensor, tau: float):
        super().__init__()
        self.register_buffer("probe", probe.detach().float().clone())
        self.tau = float(tau)

    def forward(self, h0: torch.Tensor, h1: torch.Tensor) -> torch.Tensor:
        return (((h0 + h1).float() @ self.probe) > self.tau).cpu()


class ProbeScore(torch.nn.Module):
    """Linear probe score returning a CPU float32 vector `[B]` (for threshold calibration)."""

    def __init__(self, probe: torch.Tensor):
        super().__init__()
        self.register_buffer("probe", probe.detach().float().clone())

    def forward(self, h0: torch.Tensor, h1: torch.Tensor) -> torch.Tensor:
        return ((h0 + h1).float() @ self.probe).cpu()


class TokenGate(torch.nn.Module):
    """Target-token logit threshold gate returning a CPU bool vector `[B]` in 1 D2H copy."""

    def __init__(self, token_id: int, tau: float):
        super().__init__()
        self.token_id = int(token_id)
        self.tau = float(tau)

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return (logits[:, self.token_id].float() > self.tau).cpu()


class ArgmaxCpu(torch.nn.Module):
    """Batched vocab argmax + host copy `[N, 1]` in one coalesced GPU op + D2H transfer."""

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return logits.argmax(-1, keepdim=True).cpu()


class SumLast(torch.nn.Module):
    """Batched fused-residual sum `h0 + h1` (one kernel across callers)."""

    def forward(self, h0: torch.Tensor, h1: torch.Tensor) -> torch.Tensor:
        return h0 + h1


class SumLastCpu(torch.nn.Module):
    """Batched fused-residual sum `(h0 + h1).cpu()` (one GPU kernel + one D2H copy)."""

    def forward(self, h0: torch.Tensor, h1: torch.Tensor) -> torch.Tensor:
        return (h0 + h1).cpu()
