"""Data registry + spec rebinding tests (isb/data.py, spec_with_data); no GPU.

Pins the data/spec split: sources resolve by name with their per-dataset knobs, specs bind data
by reference, rebinding swaps the feed without touching the procedure, and unit-kind mismatches
are loud. The knob-injection path (dataset knob -> cell params, task param wins) is pinned at the
execute layer's merge point.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from isb.data import SOURCES, DataRef, load_data, unit_kind  # noqa: E402
from isb.sweep.execute import _task_params  # noqa: E402
from isb.sweep.spec import ExecutionRegime, spec_with_data  # noqa: E402


def test_sources_resolve_with_counts_and_knobs():
    units, knobs = load_data(DataRef("jlens/multihop"))
    assert len(units) == 93 and isinstance(units[0], str)
    assert knobs == {"position": "last"}
    units, knobs = load_data(DataRef("jlens/poetry"))
    assert len(units) == 98
    assert knobs == {"position": "last_newline"}          # the per-dataset readout rule rides along
    units, _ = load_data(DataRef("jlens/poetry", n=5))
    assert len(units) == 5                                # file sources slice on demand
    pairs, _ = load_data(DataRef("ioi_pairs", 7))
    assert len(pairs) == 7 and isinstance(pairs[0], tuple)


def test_mib_ioi_views_share_the_snapshot():
    pairs, knobs = load_data(DataRef("mib/ioi"))
    assert len(pairs) == 1000 and knobs == {}
    clean, corrupted = pairs[0]
    assert isinstance(pairs[0], tuple) and clean != corrupted
    # the pair is a minimal name-swap: same whitespace-token count, same tail
    assert len(clean.split()) == len(corrupted.split())
    prompts, _ = load_data(DataRef("mib/ioi_prompts", 10))
    assert prompts == [p[0] for p in pairs[:10]]          # prompt view = clean side of the pairs
    assert unit_kind("mib/ioi") == "pair" and unit_kind("mib/ioi_prompts") == "prompt"


def test_counterfact_source():
    prompts, knobs = load_data(DataRef("counterfact"))
    assert len(prompts) == 1000 and knobs == {}
    assert all(isinstance(p, str) and p == p.rstrip() for p in prompts)  # pre-answer form, no tail space
    assert unit_kind("counterfact") == "prompt"
    assert len(load_data(DataRef("counterfact", 16))[0]) == 16


def test_unknown_source_and_missing_size_are_loud():
    try:
        load_data(DataRef("no-such-set"))
        raise AssertionError("unknown source must raise with the available list")
    except KeyError as e:
        assert "available" in str(e)
    try:
        load_data(DataRef("factual"))                     # generated sources require a size
        raise AssertionError("generated source without n must raise")
    except ValueError:
        pass
    try:
        load_data(DataRef("jlens/order-ops", 56))         # the file holds 55
        raise AssertionError("asking a file source for more units than it holds must raise")
    except ValueError as e:
        assert "lens-eval-order-ops.json holds 55" in str(e)


def test_workload_binds_a_dataref_and_carries_its_knobs():
    w = ExecutionRegime("interactive", DataRef("jlens/poetry", n=4))
    assert len(w.units) == 4 and w.data_name == "jlens/poetry"
    assert w.data_knobs == {"position": "last_newline"}
    # literal lists keep working untouched (the bespoke single-trace specs)
    w2 = ExecutionRegime("interactive", ["p1", "p2"])
    assert w2.units == ["p1", "p2"] and w2.data_knobs == {} and w2.data_name is None


def test_driver_injects_knobs_under_task_params():
    w = ExecutionRegime("interactive", DataRef("jlens/poetry", n=2))
    assert _task_params(w, {"unembed": "weight"}) == {"position": "last_newline", "unembed": "weight"}
    # an explicit task param always wins over the dataset default
    assert _task_params(w, {"position": "last"})["position"] == "last"


def test_spec_with_data_swaps_feed_not_procedure():
    from isb.workloads import case
    spec = case("jacobian_lens/gpt2")
    rebound = spec_with_data(spec, DataRef("jlens/poetry"))
    assert rebound.name == "jacobian_lens/gpt2@jlens-poetry"      # refs/banners never collide
    assert len(rebound.regimes[0].units) == 98
    assert rebound.regimes[0].data_knobs == {"position": "last_newline"}
    assert rebound.tasks == spec.tasks                            # procedure untouched
    assert len(spec.regimes[0].units) == 93                     # original untouched
    # unit-kind mismatch is loud: pair data cannot feed a prompt procedure
    try:
        spec_with_data(spec, DataRef("ioi_pairs", 8))
        raise AssertionError("pair data bound to a prompt procedure must raise")
    except ValueError:
        pass


def test_every_registered_source_declares_a_unit_kind():
    for name in SOURCES:
        assert unit_kind(name) in ("prompt", "pair", "pair_labeled"), name


def test_labeled_pair_source_and_kind_check():
    units, _ = load_data(DataRef("mib/ioi_labeled", 5))
    assert all(len(u) == 3 for u in units)
    clean, corrupted, answers = units[0]
    assert isinstance(answers, tuple) and len(answers) == 2
    assert all(a.startswith(" ") for a in answers)        # leading-space token form
    pairs, _ = load_data(DataRef("mib/ioi", 5))
    assert [(u[0], u[1]) for u in units] == pairs          # same snapshot, answers appended
    from isb.workloads import case
    spec = case("attribution_patching/gpt2")
    try:                                                   # labeled procedure rejects plain pairs
        spec_with_data(spec, DataRef("mib/ioi", 5))
        raise AssertionError("pair data bound to a labeled-pair procedure must raise")
    except ValueError:
        pass
    rebound = spec_with_data(spec, DataRef("mib/ioi_labeled", 5))
    assert len(rebound.regimes[0].units) == 5


def _run_all():
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn()
        print(f"  PASS {fn.__name__}")
    print(f"\n{len(fns)} tests passed.")


if __name__ == "__main__":
    _run_all()


def test_wikitext_source_and_jacobian_valid_slice():
    prompts, knobs = load_data(DataRef("wikitext"))
    assert len(prompts) == 256 and knobs == {}            # the offline sweep's 256 units
    assert all(len(p) >= 150 for p in prompts)            # long enough to clear the sink skip
    from isb.methodologies.jacobian_collect import valid_slice
    assert valid_slice(50, 16) == slice(16, 49)           # sink prefix out, final position out
    try:
        valid_slice(17, 16)
        raise AssertionError("too-short prompt must raise")
    except ValueError:
        pass


def test_long_wikitext_units_wrap_the_snapshot_to_their_length():
    paragraphs, _ = load_data(DataRef("wikitext"))
    for name, tokens in (("wikitext/16k", 16_000), ("wikitext/32k", 32_000)):
        units, _ = load_data(DataRef(name, 3))
        size = int(tokens * 4.35)
        assert len(set(units)) == 3 and all(size - 300 < len(u) <= size for u in units)
        assert all(u.startswith(paragraphs[i]) for i, u in enumerate(units))
    # past the snapshot's end a unit starts over at its first paragraph
    last, _ = load_data(DataRef("wikitext/32k", 256))
    assert ("\n\n" + paragraphs[0] + "\n\n") in last[-1]


def test_jacobian_cotangent_probes_one_output_dimension_per_copy():
    import torch
    from isb.methodologies.jacobian_collect import _one_hot_cotangent
    t = torch.zeros(2, 5, 4)                                   # two copies of a 5-token prompt, d=4
    cot = _one_hot_cotangent(t, [0, 1], start=2, skip_first=1)
    assert cot.shape == t.shape and cot.sum() == 6             # 3 valid positions x 2 copies
    assert cot[0, 1:4, 2].all() and cot[1, 1:4, 3].all()
    flat = _one_hot_cotangent(torch.zeros(5, 4), [1], start=2, skip_first=1)   # one vLLM invoke
    assert flat.shape == (5, 4) and flat[1:4, 3].all() and flat.sum() == 3




def test_ultrachat_and_wikitext_raw_snapshots():
    """The two pinned SOMNA feeds: 256 prompts each, in row order, the text kept whole."""
    import json

    root = Path(__file__).resolve().parents[1] / "data"
    chat, _ = load_data(DataRef("ultrachat"))
    items = json.load(open(root / "ultrachat" / "ultrachat.json"))["items"]
    assert len(chat) == 256 and chat == [it["prompt"] for it in items]
    assert [it["row_idx"] for it in items] == sorted(it["row_idx"] for it in items)
    assert all(set(it) == {"row_idx", "prompt_id", "prompt"} and it["prompt"].strip() for it in items)
    assert len({it["prompt_id"] for it in items}) == 256
    assert load_data(DataRef("ultrachat", 16))[0] == chat[:16]

    wiki, _ = load_data(DataRef("wikitext_raw"))
    items = json.load(open(root / "wikitext_raw" / "wikitext_raw.json"))["items"]
    assert len(wiki) == 256 and wiki == [it["prompt"] for it in items]
    assert all(set(it) == {"row_idx", "prompt"} for it in items)
    assert all(len(p) >= 400 and not p.startswith("=") and p == p.strip() for p in wiki)
    assert max(map(len, wiki)) > 2000                     # uncropped: the long paragraphs stay long
    assert unit_kind("ultrachat") == unit_kind("wikitext_raw") == "prompt"
    # the sources registered before these keep their units
    assert len(load_data(DataRef("wikitext"))[0]) == 256
    assert max(map(len, load_data(DataRef("wikitext"))[0])) <= 300
