"""Dataset registry (design.md §12.10): data is a replaceable feed, not part of a spec.

A spec describes a PROCEDURE (method, model requirements, task variants, expectations); the data
it runs over is a named, swappable source resolved here. One J-lens procedure runs any of the six
upstream eval distributions; the binding is an invocation choice (`--data`), with each spec
declaring a default so the standard sweep is unchanged.

A source yields UNITS: prompt strings, (clean, corrupted) pairs, or labeled pairs
(clean, corrupted, (correct_answer, incorrect_answer)) — the driver already treats
units polymorphically. A source also carries KNOBS: per-dataset cell-param defaults (e.g. the
upstream readout-position rule), injected under any explicit task params. Unit kind is declared,
so binding pair-data to a prompt-procedure fails loudly instead of feeding tuples into a trace.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

_DATA_DIR = Path(__file__).resolve().parents[1] / "data"
_JLENS_DIR = _DATA_DIR / "jlens"

# the upstream per-dataset readout rules (data/jlens/README-upstream.md); single copy
POSITION_RULES = {
    "lens-eval-association": "last",
    "lens-eval-multihop": "last",
    "lens-eval-multilingual": "last",
    "lens-eval-order-ops": "last",
    "lens-eval-poetry": "last_newline",
    "lens-eval-typo": "last",
}


def locate(tokenizer, prompt: str, rule: str) -> int:
    """Readout token index into the prompt for a position rule. Indices are computed on
    `tokenizer.encode(prompt)` WITH special tokens, matching the sequence the model actually
    runs (e.g. a llama BOS shifts absolute indices; `last` is unaffected, `last_newline` is)."""
    if rule == "last":
        return -1
    if rule == "last_newline":
        ids = tokenizer.encode(prompt)
        nl = [i for i, tid in enumerate(ids) if "\n" in tokenizer.decode([tid])]
        if not nl:
            raise ValueError("last_newline readout on a prompt with no newline token")
        return nl[-1]
    raise ValueError(f"unknown position rule {rule!r}")


@dataclass(frozen=True)
class DataRef:
    """A named binding to a data source: `name` picks the source, `n` optionally sizes it
    (generated sources require it; file sources default to all items)."""
    name: str
    n: int | None = None


@dataclass(frozen=True)
class Source:
    unit: str                    # "prompt" | "pair" | "pair_labeled"
    load: object                 # callable(n | None) -> list of units
    knobs: dict = field(default_factory=dict)   # per-dataset cell-param defaults


def _first(units, n, path):
    """The first `n` units of a file source (all of them when `n` is not set). Asking for more
    than the file holds raises, so a run never silently measures fewer units than it states."""
    if n and n > len(units):
        raise ValueError(f"{path} holds {len(units)} units; {n} were requested")
    return units[:n] if n else units


def _jlens_loader(slug: str):
    def load(n=None):
        items = json.load(open(_JLENS_DIR / f"{slug}.json"))["items"]
        return _first([it["prompt"] for it in items], n, f"data/jlens/{slug}.json")
    return load


def _mib_ioi(field_):
    """MIB IOI snapshot (data/mib/README.md): 'pair' -> (clean, corrupted) tuples for
    activation patching, 'prompt' -> clean prompts for ablation, 'pair_labeled' -> the pair
    plus the stored (correct, incorrect) answer strings for answer-based metrics (attribution
    patching's logit difference, DAS's counterfactual-label loss). Same file, three views."""
    def load(n=None):
        items = json.load(open(_DATA_DIR / "mib" / "ioi.json"))["items"]
        if field_ == "pair":
            units = [(it["clean"], it["corrupted"]) for it in items]
        elif field_ == "pair_labeled":
            units = [(it["clean"], it["corrupted"], tuple(it["answers"])) for it in items]
        else:
            units = [it["clean"] for it in items]
        return _first(units, n, "data/mib/ioi.json")
    return load


def _counterfact():
    """CounterFact snapshot (data/counterfact/README.md): factual-recall prompts; the
    per-item true/counterfactual targets stay in the file for answer-based metrics."""
    def load(n=None):
        items = json.load(open(_DATA_DIR / "counterfact" / "counterfact.json"))["items"]
        return _first([it["prompt"] for it in items], n, "data/counterfact/counterfact.json")
    return load


def _wikitext():
    def load(n=None):
        items = json.load(open(_DATA_DIR / "wikitext" / "wikitext.json"))["items"]
        return _first([it["prompt"] for it in items], n, "data/wikitext/wikitext.json")
    return load


def _prompts(directory: str):
    """A prompt snapshot `data/<directory>/<directory>.json`, its items' `prompt` fields in file
    order (data/ultrachat/README.md, data/wikitext_raw/README.md)."""
    def load(n=None):
        path = f"data/{directory}/{directory}.json"
        items = json.load(open(_DATA_DIR / directory / f"{directory}.json"))["items"]
        return _first([it["prompt"] for it in items], n, path)
    return load


# characters per Llama-3 token on the wikitext snapshot (all 256 paragraphs: 75,917 characters,
# 17,441 tokens), which sizes the long-context units below
_WIKITEXT_CHARS_PER_TOKEN = 4.35


def _wikitext_long(tokens: int):
    """Long-context prompts of about `tokens` Llama-3 tokens: unit i joins the snapshot's
    paragraphs from paragraph i on, wrapping to the first after the last (so a unit longer than
    the snapshot repeats paragraphs), cut at a word boundary."""
    def load(n=None):
        items = [it["prompt"] for it in json.load(open(_DATA_DIR / "wikitext" / "wikitext.json"))["items"]]
        size = int(tokens * _WIKITEXT_CHARS_PER_TOKEN)
        units = []
        for start in range(len(items)):
            text, i = "", start
            while len(text) < size:
                text += ("\n\n" if text else "") + items[i % len(items)]
                i += 1
            units.append(text[:size].rsplit(" ", 1)[0])
        return _first(units, n, "data/wikitext/wikitext.json")
    return load


def _generated(fn):
    def load(n=None):
        if n is None:
            raise ValueError("generated sources need an explicit size (DataRef(name, n=...))")
        return fn(n)
    return load


def _sources() -> dict:
    from .tracegen import factual, few_shot_icl, ioi_pairs

    out = {
        "factual": Source("prompt", _generated(factual)),
        "ioi_pairs": Source("pair", _generated(ioi_pairs)),
        "few_shot_icl": Source("prompt", _generated(few_shot_icl)),
    }
    for slug, rule in POSITION_RULES.items():
        short = slug.removeprefix("lens-eval-")
        out[f"jlens/{short}"] = Source("prompt", _jlens_loader(slug), knobs={"position": rule})
    out["mib/ioi"] = Source("pair", _mib_ioi("pair"))
    out["mib/ioi_labeled"] = Source("pair_labeled", _mib_ioi("pair_labeled"))
    out["mib/ioi_prompts"] = Source("prompt", _mib_ioi("prompt"))
    out["counterfact"] = Source("prompt", _counterfact())
    out["wikitext"] = Source("prompt", _wikitext())
    out["wikitext/16k"] = Source("prompt", _wikitext_long(16_000))
    out["wikitext/32k"] = Source("prompt", _wikitext_long(32_000))
    out["ultrachat"] = Source("prompt", _prompts("ultrachat"))
    out["wikitext_raw"] = Source("prompt", _prompts("wikitext_raw"))
    return out


SOURCES = _sources()


def load_data(ref: DataRef) -> tuple[list, dict]:
    """Resolve a DataRef -> (units, knobs). Unknown names are loud, with the available list."""
    if ref.name not in SOURCES:
        raise KeyError(f"unknown data source {ref.name!r}; available: {sorted(SOURCES)}")
    src = SOURCES[ref.name]
    return src.load(ref.n), dict(src.knobs)


def unit_kind(name: str) -> str:
    return SOURCES[name].unit
