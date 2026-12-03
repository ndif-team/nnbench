"""scripts/measure_bare_ops.py on CPU with a small model shape: the record's layout, the monitor's
firing branches and the harvest file's bytes."""
import importlib.util
import json
from pathlib import Path

import torch

_SPEC = importlib.util.spec_from_file_location(
    "measure_bare_ops", Path(__file__).resolve().parents[1] / "scripts" / "measure_bare_ops.py")
bare = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(bare)


def test_layer_counts_stop_at_the_model_depth():
    assert bare.layer_counts(32) == [1, 4, 16, 32]
    assert bare.layer_counts(12) == [1, 4, 12]
    assert bare.layer_counts(16) == [1, 4, 16]


def test_record_covers_every_part_for_every_batch_and_layer_count(tmp_path):
    record = bare.measure(bare.Rig(), d=48, vocab=101, n_layers=6, span_tokens=[3, 7, 5],
                          corpus_tokens=50, trials=1, batch_sizes=(1, 4), operator_batch=5,
                          io_threads=3, io_dir=tmp_path)
    json.dumps(record)
    assert record["meta"]["layer_counts"] == [1, 4, 6] and record["meta"]["ranks"] == 1
    assert set(record["w1_ms_per_64_steps"]) == {"1", "4"}
    assert set(record["w5_ms_per_64_steps"]["4"]) == {"none", "half", "all"}
    assert set(record["w3_lens_ms"]) == {"1", "4", "6"}
    assert set(record["w3_lens_ms"]["6"]["4"]) == {"all_gather_ms"}        # one rank: no reduce
    assert {"lm_head", "linear", "sae_16k", "span_ema", "span_attention_pool"} <= set(
        record["operators_ms"])
    assert record["operators_ms"]["span_tokens"] == 3 + 7 + 5 + 3 + 7
    assert record["w2_io_ms"]["6"]["bytes"] == 6 * 50 * 48 * 4             # float32 on CPU
    times = [record["w1_ms_per_64_steps"]["4"], record["w3_lens_ms"]["4"]["1"]["all_gather_ms"],
             record["w2_io_ms"]["1"]["ms"], record["operators_ms"]["span_ema"]]
    assert all(t > 0 for t in times)


def test_monitor_steers_only_the_rows_that_fire():
    early = torch.tensor([[1.0, 0.0], [-1.0, 0.0]])
    late = torch.ones(2, 2)
    bare.monitor_steps(early, late, torch.tensor([1.0, 0.0]), torch.tensor([0.0, 1.0]), tau=0.0,
                       alpha=1.0, steps=1)
    assert late[1].tolist() == [1.0, 1.0]
    assert late[0, 0] == 1.0 and late[0, 1] > 2.0


def test_harvest_writes_each_layer_at_its_offset(tmp_path):
    rows = torch.arange(30 * 16, dtype=torch.float32).view(30, 16)
    pinned = bare.pinned_buffer(30, 16, torch.float32, pin=False)
    assert pinned.numel() * 4 % bare.ALIGN == 0
    path = tmp_path / "harvest.bin"
    fd, direct = bare.open_harvest(str(path))
    with bare.ThreadPoolExecutor(3) as pool:
        bare.harvest_io(rows, pinned, fd, 2, pool, 3, direct)
    bare.os.close(fd)
    size = pinned.numel() * 4
    data = path.read_bytes()
    assert len(data) == 2 * size
    for layer in range(2):
        got = torch.frombuffer(bytearray(data[layer * size:layer * size + rows.numel() * 4]),
                               dtype=torch.float32)
        assert torch.equal(got.view(30, 16), rows)


def test_the_clock_stops_on_the_device_sync_and_never_counts_the_rank_barrier():
    events = []
    bare.timed_ms(lambda: events.append("op"), lambda: events.append("before"),
                  lambda: events.append("after"), trials=2, warmup=1)
    assert events == ["op", "before", "op", "after", "before", "op", "after"]

    rig = bare.Rig()
    rig.world = 2                                       # as under torchrun, without a process group
    barriers = []
    import torch.distributed as dist
    real = dist.barrier
    dist.barrier = lambda: barriers.append(1)
    try:
        rig.before()
        assert barriers == [1]
        rig.sync_device()                               # what ends a timed call: no collective
        assert barriers == [1]
    finally:
        dist.barrier = real


def test_one_request_half_firing_fires_on_half_of_the_steps():
    one = torch.tensor([0.3])
    half = bare.step_thresholds(one, 0.5)
    assert len(half) == bare.STEPS and sum(t == float("-inf") for t in half) == bare.STEPS // 2
    assert bare.step_thresholds(one, 0.0) == float("inf")
    assert bare.step_thresholds(one, 1.0) == float("-inf")
    four = torch.tensor([0.0, 1.0, 2.0, 3.0])
    assert bare.step_thresholds(four, 0.5) == 1.5       # the two highest scores exceed it

    early, late = torch.tensor([[1.0, 0.0]]), torch.ones(1, 2)
    before = late.clone()
    bare.monitor_steps(early, late, torch.tensor([1.0, 0.0]), torch.tensor([0.0, 1.0]),
                       tau=[float("inf"), float("-inf")], alpha=1.0, steps=2)
    assert late[0, 1] > before[0, 1] and late[0, 0] == before[0, 0]     # the second step steered


def test_a_short_write_is_continued_until_every_byte_is_written(tmp_path, monkeypatch):
    path = tmp_path / "short.bin"
    fd = bare.os.open(str(path), bare.os.O_WRONLY | bare.os.O_CREAT, 0o600)
    real, calls = bare.os.pwrite, []

    def short(fd, data, offset):
        calls.append(len(data))
        return real(fd, data[:3], offset)

    monkeypatch.setattr(bare.os, "pwrite", short)
    bare.write_all(fd, memoryview(b"0123456789"), 5)
    monkeypatch.undo()
    bare.os.close(fd)
    assert calls == [10, 7, 4, 1] and path.read_bytes()[5:] == b"0123456789"


def test_the_shape_of_a_multimodal_checkpoint_comes_from_its_text_config():
    from types import SimpleNamespace as NS

    text = NS(hidden_size=64, vocab_size=1000, num_hidden_layers=6)
    assert bare.model_shape(NS(text_config=text)) == {"d": 64, "vocab": 1000, "n_layers": 6}
    assert bare.model_shape(text, d=32, n_layers=2) == {"d": 32, "vocab": 1000, "n_layers": 2}


def test_shapes_without_a_checkpoint_need_the_token_counts(tmp_path, capsys):
    import pytest

    with pytest.raises(SystemExit):
        bare.main(["--d-model", "16", "--vocab", "50", "--layers", "2", "--parts", "operators",
                   "--out", str(tmp_path / "o.json")])
    assert "--span-tokens" in capsys.readouterr().err
    assert bare.main(["--d-model", "16", "--vocab", "50", "--layers", "2", "--parts", "w1,w2_io",
                      "--corpus-tokens", "20", "--trials", "1", "--io-dir", str(tmp_path),
                      "--out", str(tmp_path / "o.json")]) == 0
    record = json.loads((tmp_path / "o.json").read_text())
    assert record["w2_io_ms"]["2"]["bytes"] == 2 * 20 * 16 * 4
