"""The GPU time of each SOMNA workload's bare tensor operation, with no engine and no model: the
line a figure draws as "vLLM + bare op", and the bound EQ1 checks an operation's own cost against.

Every operation runs on random tensors of the model's shape (hidden size, vocabulary, layer count
from the checkpoint's config, or `--d-model/--vocab/--layers`), in the engine's dtype, timed with
the device synchronized before and after: warm-up calls, then the median of `--trials` calls.

  w1         the decode steer: at each of 64 steps add `alpha * ||h|| * d` to the newest row of
             each of B requests, `[B, d]`.
  w5         the monitor, 64 steps: a probe's score of each newest row, the steer on the rows
             whose score fires, and the fired rows copied to the host, with none, half and all of
             the B requests firing.
  w3         the lens readout of K layers at the last token of B requests: final norm, the
             unembedding and the top-1 id over `[K * B, d]` rows, K of 1, 4, 16 and every layer,
             in chunks of 16 layers.
  operators  EQ2's five operators at B=256 on one layer: the linear probe, the 16,384-feature SAE
             encoder and the lens readout on each request's last row, and the EMA and
             attention-pool probes over each request's token span (the UltraChat prompts' token
             counts; isb/methodologies/probe_readout.py's modules).
  w2_io      the harvest of K layers over the corpus's tokens (the uncropped WikiText paragraphs'
             token counts): each layer's `[tokens, d]` copied to a pinned host buffer and written
             with O_DIRECT from `--io-threads` threads; a filesystem that refuses O_DIRECT is
             written buffered with an fsync and the record says so.

  python scripts/measure_bare_ops.py --repo meta-llama/Llama-3.1-8B --out bare_ops.json
  torchrun --nproc_per_node=4 scripts/measure_bare_ops.py --repo ... --out bare_ops.json

Under torchrun each rank holds one GPU, as a tensor-parallel engine's ranks do: the hidden-state
operations run replicated on every rank, and the unembedding is split by vocabulary across the
ranks, each computing its slice, joined with a real NCCL `all_gather` (the full logits, vLLM's
form) and, for the top-1 id alone, two `all_reduce` calls. Rank 0 times the collective calls and
writes the file. Token counts come from the checkpoint's tokenizer over data/ultrachat and
data/wikitext_raw, or from `--span-tokens` and `--corpus-tokens`.
"""
from __future__ import annotations

import argparse
import json
import mmap
import os
import statistics
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

BATCH_SIZES = (1, 16, 64, 256)
STEPS = 64
LENS_CHUNK = 16                         # layers unembedded per call
ALIGN = 4096                            # O_DIRECT block alignment


def layer_counts(n_layers):
    """K of 1, 4, 16 and every layer, without the counts a shallower model lacks."""
    return sorted({k for k in (1, 4, 16) if k < n_layers} | {n_layers})


def timed_ms(fn, before, after, *, trials, warmup=2):
    """Median wall time of `fn()` in ms over `trials` calls after `warmup`. `before()` runs
    ahead of the clock (the ranks aligned, the device synchronized) and `after()` inside it,
    before the clock stops (the device synchronized only, so no collective of the harness is
    counted in an operation's time)."""
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(trials):
        before()
        start = time.perf_counter()
        fn()
        after()
        times.append((time.perf_counter() - start) * 1e3)
    return statistics.median(times)


class Rig:
    """The device, dtype and process group one rank measures on. `world` is the number of ranks
    (1 without torchrun); a collective call runs on every rank, so each rank calls every timed
    function in the same order."""

    def __init__(self, dtype="bfloat16", seed=0):
        self.rank = int(os.environ.get("RANK", "0"))
        self.world = int(os.environ.get("WORLD_SIZE", "1"))
        self.cuda = torch.cuda.is_available()
        local = int(os.environ.get("LOCAL_RANK", "0"))
        self.device = torch.device(f"cuda:{local}" if self.cuda else "cpu")
        self.dtype = getattr(torch, dtype) if self.cuda else torch.float32
        self.generator = torch.Generator().manual_seed(seed)     # the same tensors on every rank
        if self.world > 1:
            import torch.distributed as dist

            if self.cuda:
                # NCCL builds its communicator on the process's current device: without this
                # every rank would open GPU 0
                torch.cuda.set_device(local)
            dist.init_process_group("nccl" if self.cuda else "gloo")

    def randn(self, *shape):
        return torch.randn(*shape, generator=self.generator).to(self.device, self.dtype)

    def before(self):
        """Ahead of a timed call: every rank at this point, and this rank's device idle."""
        if self.world > 1:
            import torch.distributed as dist

            dist.barrier()
        self.sync_device()

    def sync_device(self):
        """This rank's queued GPU work done: what ends a timed call, and what brackets a call
        only rank 0 makes (a barrier there would wait on ranks that never reach it)."""
        if self.cuda:
            torch.cuda.synchronize(self.device)

    def close(self):
        if self.world > 1:
            import torch.distributed as dist

            dist.destroy_process_group()


# ---- the operations ----------------------------------------------------------------------------

def steer_steps(rows, direction, alpha=6.0, steps=STEPS):
    """W1: the norm-scaled steer on each request's newest row, once per decode step."""
    for _ in range(steps):
        rows.add_((alpha * rows.norm(dim=-1, keepdim=True)) * direction)


def monitor_steps(early, late, probe, direction, tau, alpha=6.0, steps=STEPS):
    """W5: per step, score each newest row at the probed layer; steer the fired rows at the
    written layer and copy them to the host (the monitor's log). No row fired: the score only.
    `tau` is one threshold, or one per step (`step_thresholds`)."""
    for step in range(steps):
        fired = early.float() @ probe > (tau[step] if isinstance(tau, list) else tau)
        if not bool(fired.any()):
            continue
        steered = late + (alpha * late.norm(dim=-1, keepdim=True)) * direction
        late.copy_(torch.where(fired[:, None], steered, late))
        steered[fired].cpu()


def step_thresholds(scores, rate, steps=STEPS):
    """The monitor's threshold for `rate` of the requests firing, given their probe scores in
    ascending order: the value the `round(rate * B)` highest scores exceed, at every step. One
    request cannot half fire, so at B=1 a rate strictly between 0 and 1 fires the request on
    that share of the steps instead (every other step for a half), one threshold per step."""
    b = len(scores)
    if b == 1 and 0.0 < rate < 1.0:
        firing = [int((s + 1) * rate) > int(s * rate) for s in range(steps)]
        return [float("-inf") if fires else float("inf") for fires in firing]
    fire = round(rate * b)
    if fire == 0:
        return float("inf")
    if fire == b:
        return float("-inf")
    return float((scores[b - fire - 1] + scores[b - fire]) / 2)


class Unembed:
    """The final norm and the unembedding, the vocabulary split across the ranks as a
    tensor-parallel engine's lm_head is: each rank holds `vocab / world` rows."""

    def __init__(self, rig, d, vocab):
        import torch.distributed as dist

        self.rig, self.dist = rig, dist
        self.norm_weight = torch.ones(d, device=rig.device, dtype=rig.dtype)
        self.shard = -(-vocab // rig.world)
        self.offset = rig.rank * self.shard
        self.weight = rig.randn(self.shard, d) if rig.world == 1 else torch.randn(
            self.shard, d, generator=torch.Generator().manual_seed(1 + rig.rank)).to(
                rig.device, rig.dtype)

    def _local(self, rows):
        normed = rows * torch.rsqrt(rows.float().pow(2).mean(-1, keepdim=True) + 1e-5).to(rows.dtype)
        return (normed * self.norm_weight) @ self.weight.T           # [rows, vocab / world]

    def top1(self, rows):
        """Top-1 ids `[rows, 1]` from the full logits (an `all_gather` over the ranks)."""
        logits = self._local(rows)
        if self.rig.world > 1:
            parts = [torch.empty_like(logits) for _ in range(self.rig.world)]
            self.dist.all_gather(parts, logits)
            logits = torch.cat(parts, dim=-1)
        return logits.argmax(-1, keepdim=True)

    def top1_reduced(self, rows):
        """Top-1 ids `[rows]` without moving the logits: each rank's best value and id, the value
        reduced by MAX and then the id of the rank that holds it. The logits stay in the engine's
        dtype, as `top1` reduces them: an fp32 copy of the slice would be this path's own cost."""
        value, index = self._local(rows).max(-1)
        best = value.clone()
        self.dist.all_reduce(best, op=self.dist.ReduceOp.MAX)
        owner = torch.where(value == best, index + self.offset, torch.full_like(index, -1))
        self.dist.all_reduce(owner, op=self.dist.ReduceOp.MAX)
        return owner

    def lens(self, rows, reduced=False):
        """The readout of `[n, d]` rows, `LENS_CHUNK` layers of a batch per call."""
        step = rows.shape[0] if self.chunk_rows is None else self.chunk_rows
        fn = self.top1_reduced if reduced else self.top1
        return torch.cat([fn(part) for part in rows.split(step)])

    chunk_rows = None


def open_harvest(path):
    """The harvest file's descriptor and whether it is open with O_DIRECT; tmpfs and some
    overlays refuse it, and the file is then opened buffered."""
    try:
        return os.open(path, os.O_WRONLY | os.O_CREAT | os.O_DIRECT, 0o600), True
    except OSError:
        return os.open(path, os.O_WRONLY | os.O_CREAT, 0o600), False


def write_all(fd, data, offset):
    """`os.pwrite` until every byte of `data` is at `offset`: one call may write fewer."""
    while len(data):
        written = os.pwrite(fd, data, offset)
        data, offset = data[written:], offset + written


def harvest_io(layer_rows, pinned, fd, layers, pool, threads, direct):
    """W2: `layers` times, copy one layer's `[tokens, d]` to the pinned buffer and write it to the
    open file `fd` from `threads` threads of `pool` at aligned offsets. A file open without
    O_DIRECT is flushed to the device before the call returns. The file and the pool are opened
    by the caller, outside the timed call."""
    flat = pinned.view(-1)
    used = layer_rows.numel()
    data = memoryview(flat.view(torch.int16).numpy()).cast("B") if pinned.element_size() == 2 \
        else memoryview(flat.numpy()).cast("B")
    size = len(data)                                        # a multiple of ALIGN
    span = -(-size // threads // ALIGN) * ALIGN
    for layer in range(layers):
        flat[:used].view_as(layer_rows).copy_(layer_rows)
        base = layer * size
        list(pool.map(lambda start: write_all(fd, data[start:start + span], base + start),
                      range(0, size, span)))
    if not direct:
        os.fsync(fd)


def pinned_buffer(tokens, d, dtype, pin):
    """A host buffer for `[tokens, d]` whose byte size is a multiple of ALIGN, page-locked when
    `pin` (a CUDA host)."""
    item = torch.empty((), dtype=dtype).element_size()
    elements = -(-tokens * d * item // ALIGN) * ALIGN // item
    if pin:
        return torch.empty(elements, dtype=dtype).pin_memory()
    # an anonymous mapping is page-aligned, which O_DIRECT requires of the written buffer
    return torch.frombuffer(mmap.mmap(-1, elements * item), dtype=dtype)


# ---- the measurement ---------------------------------------------------------------------------

def measure(rig, *, d, vocab, n_layers, span_tokens, corpus_tokens, trials=10,
            batch_sizes=BATCH_SIZES, operator_batch=256, io_threads=8, io_dir=None,
            parts=("w1", "w5", "w3", "operators", "w2_io")):
    """Every selected part's times in ms, as one JSON-able record. Rank 0's return value is the
    result; the other ranks run the same calls for the collectives."""
    from isb.methodologies.probe_readout import probe_module

    direction = F.normalize(rig.randn(d).float(), dim=0).to(rig.dtype)
    probe = F.normalize(rig.randn(d).float(), dim=0)
    unembed = Unembed(rig, d, vocab)
    ks = layer_counts(n_layers)
    out = {"meta": {"d_model": d, "vocab": vocab, "layers": n_layers, "dtype": str(rig.dtype),
                    "device": str(rig.device), "ranks": rig.world, "trials": trials,
                    "steps": STEPS, "layer_counts": ks}}

    def ms(fn):
        return timed_ms(fn, rig.before, rig.sync_device, trials=trials)

    with torch.no_grad():
        if "w1" in parts:
            out["w1_ms_per_64_steps"] = {}
            for b in batch_sizes:
                rows = rig.randn(b, d)
                out["w1_ms_per_64_steps"][str(b)] = ms(lambda: steer_steps(rows, direction, 1e-3))
        if "w5" in parts:
            out["w5_ms_per_64_steps"] = {}
            for b in batch_sizes:
                early, late = rig.randn(b, d), rig.randn(b, d)
                scores = (early.float() @ probe).sort().values
                per_rate = {}
                for name, rate in (("none", 0.0), ("half", 0.5), ("all", 1.0)):
                    tau = step_thresholds(scores, rate)
                    per_rate[name] = ms(lambda: monitor_steps(early, late, probe, direction, tau,
                                                              1e-3))
                out["w5_ms_per_64_steps"][str(b)] = per_rate
        if "w3" in parts:
            out["w3_lens_ms"] = {}
            for k in ks:
                per_batch = {}
                for b in batch_sizes:
                    rows = rig.randn(k * b, d)
                    unembed.chunk_rows = LENS_CHUNK * b
                    per_batch[str(b)] = {"all_gather_ms": ms(lambda: unembed.lens(rows))}
                    if rig.world > 1:
                        per_batch[str(b)]["all_reduce_top1_ms"] = ms(
                            lambda: unembed.lens(rows, reduced=True))
                out["w3_lens_ms"][str(k)] = per_batch
        if "operators" in parts:
            b = operator_batch
            sizes = [span_tokens[i % len(span_tokens)] for i in range(b)]
            last, spans = rig.randn(b, d), rig.randn(sum(sizes), d)
            unembed.chunk_rows = None
            ops = {"lm_head": lambda: unembed.lens(last)}
            for name, operator, width in (("linear", "linear", 2), ("sae_16k", "sae", 16384)):
                module = probe_module(d, operator, width)[0].to(rig.device)
                ops[name] = lambda module=module: module(last)
            for name, operator in (("span_ema", "ema"), ("span_attention_pool", "attention_pool")):
                module = probe_module(d, operator, 2)[0].to(rig.device)
                ops[name] = lambda module=module: module(spans, sizes)
            out["operators_ms"] = {"batch": b, "span_tokens": sum(sizes),
                                   **{name: ms(fn) for name, fn in ops.items()}}
        if "w2_io" in parts and rig.rank == 0:
            layer_rows = rig.randn(corpus_tokens, d)
            pinned = pinned_buffer(corpus_tokens, d, rig.dtype, rig.cuda)
            out["w2_io_ms"] = {"tokens": corpus_tokens, "threads": io_threads}
            with tempfile.TemporaryDirectory(dir=io_dir) as scratch, \
                    ThreadPoolExecutor(io_threads) as pool:
                fd, direct = open_harvest(os.path.join(scratch, "harvest.bin"))
                if not direct:
                    print(f"[bare-ops] WARNING: {scratch} refuses O_DIRECT; the harvest is written "
                          f"through the page cache with an fsync, which is NOT the export store's "
                          f"path. Pass --io-dir on the NVMe array.", file=sys.stderr, flush=True)
                try:
                    for k in ks:
                        # only rank 0 writes, so the call is bracketed by its own device alone
                        per_k = timed_ms(
                            lambda: harvest_io(layer_rows, pinned, fd, k, pool, io_threads, direct),
                            rig.sync_device, rig.sync_device, trials=max(1, trials // 3), warmup=1)
                        out["w2_io_ms"][str(k)] = {
                            "ms": per_k, "o_direct": direct,
                            "bytes": k * layer_rows.numel() * layer_rows.element_size()}
                finally:
                    os.close(fd)
    return out


def token_counts(repo, source, n=256):
    """The token count of each of the first `n` prompts of a pinned data source under `repo`'s
    tokenizer."""
    from transformers import AutoTokenizer

    from isb.data import DataRef, load_data

    tokenizer = AutoTokenizer.from_pretrained(repo)
    return [len(ids) for ids in tokenizer(list(load_data(DataRef(source, n))[0]))["input_ids"]]


def default_io_dir():
    """Where the harvest file goes unless `--io-dir` says: /scratch/tmp on a host with /scratch
    (the NVMe array, which takes O_DIRECT), else None, the system temp dir."""
    return Path("/scratch/tmp") if Path("/scratch").is_dir() else None


def model_shape(config, d=None, vocab=None, n_layers=None):
    """Hidden size, vocabulary and layer count of a checkpoint's config, each replaced by the
    argument given for it. A multimodal checkpoint keeps the language model's under `text_config`."""
    if hasattr(config, "text_config"):
        config = config.text_config
    return {"d": d or config.hidden_size, "vocab": vocab or config.vocab_size,
            "n_layers": n_layers or config.num_hidden_layers}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--repo", help="checkpoint whose config and tokenizer give the shapes")
    ap.add_argument("--d-model", type=int)
    ap.add_argument("--vocab", type=int)
    ap.add_argument("--layers", type=int)
    ap.add_argument("--span-tokens", type=int, help="tokens per request span, in place of UltraChat's")
    ap.add_argument("--corpus-tokens", type=int, help="harvested tokens, in place of WikiText's")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--io-threads", type=int, default=8)
    ap.add_argument("--io-dir", type=Path, default=default_io_dir(),
                    help="directory the harvest file is written in (default: /scratch/tmp where "
                         "/scratch exists, the NVMe array, else the temp dir)")
    ap.add_argument("--parts", default="w1,w5,w3,operators,w2_io")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    shape = {"d": args.d_model, "vocab": args.vocab, "n_layers": args.layers}
    if None in shape.values():
        if not args.repo:
            ap.error("give --repo, or all of --d-model, --vocab and --layers")
        from transformers import AutoConfig

        shape = model_shape(AutoConfig.from_pretrained(args.repo), args.d_model, args.vocab,
                            args.layers)
    parts = tuple(args.parts.split(","))
    spans, corpus = [args.span_tokens or 0], args.corpus_tokens
    if not args.repo:           # the token counts come from the checkpoint's tokenizer
        if "operators" in parts and not args.span_tokens:
            ap.error("the operators part needs --repo or --span-tokens")
        if "w2_io" in parts and not corpus:
            ap.error("the w2_io part needs --repo or --corpus-tokens")
    if "operators" in parts and not args.span_tokens:
        spans = token_counts(args.repo, "ultrachat")
    if "w2_io" in parts and not corpus:
        corpus = sum(token_counts(args.repo, "wikitext_raw"))
    if args.io_dir is not None:
        args.io_dir.mkdir(parents=True, exist_ok=True)
    rig = Rig(args.dtype)
    try:
        record = measure(rig, **shape, span_tokens=spans, corpus_tokens=corpus,
                         trials=args.trials, io_threads=args.io_threads, io_dir=args.io_dir,
                         parts=parts)
        if rig.rank == 0:
            record["meta"]["repo"] = args.repo
            args.out.write_text(json.dumps(record, indent=1))
            print(f"[bare-ops] {args.out}")
    finally:
        rig.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
