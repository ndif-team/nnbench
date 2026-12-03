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
    bare.harvest_io(rows, pinned, str(path), layers=2, threads=3)
    size = pinned.numel() * 4
    data = path.read_bytes()
    assert len(data) == 2 * size
    for layer in range(2):
        got = torch.frombuffer(bytearray(data[layer * size:layer * size + rows.numel() * 4]),
                               dtype=torch.float32)
        assert torch.equal(got.view(30, 16), rows)
