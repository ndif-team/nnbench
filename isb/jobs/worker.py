"""Shared nnsight experiment worker; backend directories supply their own constructors."""
from __future__ import annotations

import contextlib
import json
import os
import random
import tempfile
import time
import traceback
from pathlib import Path

from ..perf.timing import sync_ranks
from .contract import check_experiment, expected_cells, file_digest, restore_spec, write_json
from .schema import WIRE_VERSION
from .session import LOAD_END, SESSION_VERSION, merge_requirements, slot_begin, slot_end  # noqa: F401


_timed_blocks = 0       # timed blocks this process has entered under a multi-rank job


def _gate() -> Path:
    """The file through which rank 0 of a torchrun job tells its other ranks that it holds the
    host's timed-run lock: one per job on the node, named by the job's MASTER_PORT."""
    return Path(tempfile.gettempdir()) / f"isb-timed-gate-{os.environ['MASTER_PORT']}"


_ABORT = "abort"        # what rank 0 publishes in place of a block number when it cannot take the lock


def _open_gate(step: int | str) -> None:
    """Rank 0: publish that timed block `step` may run, or `_ABORT` when it failed before it could,
    written whole and moved into place so a reader never sees part of it. The launching process's
    id marks the file as this job's, so a file an earlier job left under the same port admits no
    one."""
    gate = _gate()
    fd, scratch = tempfile.mkstemp(dir=gate.parent, prefix=gate.name + ".")
    with os.fdopen(fd, "w") as handle:
        handle.write(f"{os.getppid()} {step}")
    os.replace(scratch, gate)


def _await_gate(step: int) -> None:
    """A rank other than 0: wait on the host CPU, with no collective and no GPU work, until rank
    0 has published timed block `step`. Raises when rank 0 published that it failed instead."""
    gate, mine = _gate(), str(os.getppid())
    while True:
        try:
            owner, _, opened = gate.read_text().partition(" ")
        except FileNotFoundError:
            owner, opened = "", "0"
        if owner == mine:
            if opened == _ABORT:
                raise RuntimeError(f"rank 0 failed before timed block {step} could start")
            if int(opened) >= step:
                return
        time.sleep(0.05)


@contextlib.contextmanager
def timed_lock():
    """Hold the host's timed-run lock for the block: an exclusive `flock` on the file
    ISB_TIMED_LOCK names, which every job of the host mounts, so the timed calls of two jobs never
    overlap. Released when the block ends, however it ends. No lock is taken when the variable is
    unset or empty.

    Under torchrun (WORLD_SIZE above 1) rank 0 takes the lock and the other ranks wait for it at a
    gate file (`_gate`) rather than at their first collective, so no rank runs timed work, and no
    NCCL call waits on rank 0, while another job holds the lock. A block that ends without an
    error ends with a rank barrier, so rank 0 releases the lock only after every rank finished.
    When rank 0 fails before it opens the gate it publishes the failure there, so the other ranks
    raise and none waits forever."""
    global _timed_blocks
    path = os.environ.get("ISB_TIMED_LOCK")
    if not path:
        yield
        return
    import fcntl

    rank, ranks = int(os.environ.get("RANK", "0")), int(os.environ.get("WORLD_SIZE", "1"))
    if ranks > 1:
        _timed_blocks += 1
    if rank > 0:
        _await_gate(_timed_blocks)
        yield
        sync_ranks()
        return
    waiting = ranks > 1                 # the other ranks are still at the gate
    try:
        with open(path, "r") as handle:     # a mount that made a directory of a missing file fails here
            fcntl.flock(handle, fcntl.LOCK_EX)
            try:
                if ranks > 1:
                    _open_gate(_timed_blocks)
                    waiting = False
                yield
                if ranks > 1:
                    sync_ranks()
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)
    except BaseException:
        if waiting:
            with contextlib.suppress(OSError):      # the failure being raised is the one to report
                _open_gate(_ABORT)
        raise


def main(create_backend, job=Path("/job"), output=Path("/output")):
    """create_backend(spec) returns (backend instance, descriptive RunConfig)."""
    if int(os.environ.get("RANK", "0")) > 0:
        # A torchrun rank other than 0 (HF tensor parallelism): it runs the same job or session in
        # lockstep so the collectives line up, while its duplicate outputs are discarded.
        with tempfile.TemporaryDirectory(prefix=f"isb-rank{os.environ['RANK']}-") as scratch:
            return _dispatch(create_backend, Path(job), Path(scratch))
    return _dispatch(create_backend, Path(job), Path(output))


def _dispatch(create_backend, job: Path, output: Path):
    if (job / "session.json").is_file():
        return _session(create_backend, job, output)
    return _main(create_backend, job, output)


def _base_identity() -> dict:
    identity = {"version": WIRE_VERSION}
    if os.environ.get("ISB_BACKEND"):
        identity["backend"] = os.environ["ISB_BACKEND"]
    return identity


def _restore_job(job: Path):
    """Establish checksum-verified identity before spec restoration."""
    identity = _base_identity()
    try:
        experiment = json.loads((job / "experiment.json").read_text())
        check_experiment(experiment)
        identity["experiment_id"] = experiment["id"]
        input_hash = experiment.get("inputs_sha256")
        if (isinstance(input_hash, str) and len(input_hash) == 64
                and all(c in "0123456789abcdef" for c in input_hash)):
            identity["inputs_sha256"] = input_hash
        if "backend" not in identity:
            raise ValueError("ISB_BACKEND must identify the worker")
        spec, experiment = restore_spec(job)
        return identity, spec, experiment
    except Exception as error:
        error._isb_identity = identity
        raise


def _write_failure(output: Path, identity: dict, error: BaseException) -> None:
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "result.json", {**identity, "status": "failed", "error": repr(error)})


def _publish_one(spec, experiment, identity, backend, run, base_provenance, output: Path, *,
                 model=None) -> None:
    import torch
    from isb.sweep.execute import execute_run

    output.mkdir(parents=True, exist_ok=True)
    published = False
    try:
        random.seed(experiment["seed"])
        torch.manual_seed(experiment["seed"])
        provenance = {**base_provenance, "job": identity, "experiment": experiment}
        with tempfile.TemporaryDirectory(prefix=".partial-", dir=output) as staging:
            partial = Path(staging)
            execute_run(spec, run, str(partial), "result", backend=backend,
                        interface=backend.name, provenance=provenance, model=model)
            artifact = torch.load(partial / "result.pt", map_location="cpu", weights_only=True)
            outputs, provenance = artifact["outputs"], artifact["provenance"]
            metadata = outputs.get(("__meta__",), {})
            cells = []
            requested = expected_cells(experiment)
            # Alternative realizations the system declared are cells of their own.
            alternatives = {key for key, info in metadata.items()
                            if isinstance(info, dict) and (key[0], info.get("row")) in requested}
            for key in sorted(requested) + sorted(alternatives):
                info = dict(metadata.get(key, {}))
                error = info.get("error")
                if info.get("unsupported"):
                    state = "UNSUPPORTED"
                else:
                    if not error and outputs.get(key) is None and not info.get("check_unsupported"):
                        error = "cell returned no output"
                    state = "ERROR" if error else "RAN"
                info["error"] = error
                metadata[key] = info
                cells.append({"regime": key[0], "label": key[1], "state": state, **info})
            auxiliary_calls = [{"key": list(key), "record": info}
                               for key, info in metadata.items()
                               if key not in requested and key not in alternatives]
            # A plain-vLLM job exists for its `__vanilla__` records, the floor every other system's
            # rows are divided by: one that raised (a dead engine) fails the job. A plain job is one
            # whose provenance declares engine mode "plain", as the scorer reads it.
            if provenance.get("engine", {}).get("mode") == "plain":
                failed = [f"{key[1]}: {info['error']}" for key, info in metadata.items()
                          if key[0] == "__vanilla__" and info.get("error")]
                if failed:
                    raise RuntimeError("the plain request failed, so this job holds no floor "
                                       "(" + "; ".join(failed) + ")")
            outputs[("__meta__",)] = metadata
            torch.save(artifact, partial / "result.pt")
            os.replace(partial / "result.pt", output / "result.pt")
            published = True
        write_json(output / "result.json", {
            **identity, "status": "completed", "cells": cells, "provenance": provenance,
            "auxiliary_calls": auxiliary_calls,
            "outputs_sha256": file_digest(output / "result.pt"),
        })
    except Exception as error:
        if published:
            (output / "result.pt").unlink(missing_ok=True)
        _write_failure(output, identity, error)
        raise


def _main(create_backend, job: Path, output: Path):
    output.mkdir(parents=True, exist_ok=True)
    try:
        identity, spec, experiment = _restore_job(job)
        import torch  # noqa: F401
        import isb.methodologies  # noqa: F401  # register explicit intervention functions
        from isb.runs import resolve_provenance

        random.seed(experiment["seed"])
        torch.manual_seed(experiment["seed"])
        backend, run = create_backend(spec)
        base_provenance = resolve_provenance(run)
        _publish_one(spec, experiment, identity, backend, run, base_provenance, output)
    except Exception as error:
        traceback.print_exc()
        if not (output / "result.json").is_file():
            _write_failure(output, getattr(error, "_isb_identity", _base_identity()), error)
        raise


def _session(create_backend, job: Path, output: Path):
    """Run several compatible experiments against one loaded model instance."""
    output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((job / "session.json").read_text())
    if not isinstance(manifest, dict) or manifest.get("version") != SESSION_VERSION:
        raise ValueError(f"unsupported session manifest version {manifest.get('version')!r}")
    entries = manifest.get("slots")
    if not isinstance(entries, list) or not entries:
        raise ValueError("session manifest must contain a nonempty slots list")

    restored = []
    first_error = None
    for entry in entries:
        slot = str(entry["slot"])
        slot_out = output / slot
        try:
            identity, spec, experiment = _restore_job(job / slot)
            if entry.get("experiment_id") and identity["experiment_id"] != entry["experiment_id"]:
                raise ValueError("session slot experiment_id does not match manifest")
            restored.append((slot, identity, spec, experiment, slot_out))
        except Exception as error:
            traceback.print_exc()
            _write_failure(slot_out, getattr(error, "_isb_identity", _base_identity()), error)
            first_error = first_error or error

    if not restored:
        raise first_error

    try:
        import torch  # noqa: F401
        import isb.methodologies  # noqa: F401
        from isb.perf.worker_memory import allow_callable_rpc, requested as worker_memory_requested
        from isb.runs import resolve_provenance

        if worker_memory_requested():
            allow_callable_rpc()
        _, _, first_spec, first_exp, _ = restored[0]
        random.seed(first_exp["seed"])
        torch.manual_seed(first_exp["seed"])
        backend, run = create_backend(first_spec)
        base_provenance = resolve_provenance(run)
        active_repo = first_spec.repo
        model = backend.load(active_repo)
        print(LOAD_END, flush=True)
    except Exception as error:
        traceback.print_exc()
        for _, identity, _, _, slot_out in restored:
            _write_failure(slot_out, identity, error)
        raise

    try:
        for index, (slot, identity, spec, experiment, slot_out) in enumerate(restored):
            if index > 0:
                candidate_be, candidate_run = create_backend(spec)
                if (spec.repo, candidate_run) != (active_repo, run):
                    # Safety fallback if a custom backend's create_backend varied RunConfig.
                    backend.teardown(model)
                    model = None
                    backend, run = candidate_be, candidate_run
                    base_provenance = resolve_provenance(run)
                    active_repo = spec.repo
                    model = backend.load(active_repo)
            print(slot_begin(slot), flush=True)
            try:
                _publish_one(spec, experiment, identity, backend, run, base_provenance, slot_out,
                             model=model)
            except Exception as error:
                traceback.print_exc()
                first_error = first_error or error
            finally:
                print(slot_end(slot), flush=True)
    finally:
        if model is not None:
            backend.teardown(model)

    if first_error is not None:
        raise first_error


def options():
    value = json.loads(os.environ.get("ISB_ENGINE_OPTIONS") or "{}")   # unset or empty: none
    if not isinstance(value, dict):
        raise ValueError("ISB_ENGINE_OPTIONS must be a JSON object")
    return value
