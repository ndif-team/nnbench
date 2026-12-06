"""One-time fetch: snapshot uncropped wikitext paragraphs into data/wikitext_raw/wikitext_raw.json.

Snapshot recipe, deterministic: the first 256 body paragraphs of Salesforce/wikitext,
`wikitext-103-raw-v1` config, `test` split, in row order: a row is kept when its stripped text has
at least 400 characters and is not a heading (does not start with `=`). The text is kept whole, so
the paragraphs keep their natural length spread (data/wikitext holds the same split cropped to 300
characters). Each item keeps the row's index in the split.

    python scripts/fetch_wikitext_raw.py
"""
import json
import urllib.request
from pathlib import Path

DATASET = "Salesforce/wikitext"
CONFIG = "wikitext-103-raw-v1"
SPLIT = "test"
N = 256
MIN_CHARS = 400
OUT = Path(__file__).resolve().parents[1] / "data" / "wikitext_raw" / "wikitext_raw.json"


def main():
    items, offset = [], 0
    while len(items) < N:
        url = (f"https://datasets-server.huggingface.co/rows?dataset={DATASET}"
               f"&config={CONFIG}&split={SPLIT}&offset={offset}&length=100")
        with urllib.request.urlopen(url, timeout=30) as r:
            batch = json.load(r)["rows"]
        if not batch:
            raise RuntimeError(f"split exhausted at {len(items)} items")
        offset += len(batch)
        for row in batch:
            if "text" in row["truncated_cells"]:           # the server cut the cell: not the paragraph
                raise RuntimeError(f"row {row['row_idx']}: the server returned a truncated paragraph")
            text = row["row"]["text"].strip()
            if len(text) < MIN_CHARS or text.startswith("="):    # fragments / headings
                continue
            items.append({"row_idx": row["row_idx"], "prompt": text})
            if len(items) == N:
                break
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"items": items}, indent=1, ensure_ascii=False) + "\n")
    print(f"{len(items)} prompts written to {OUT}")


if __name__ == "__main__":
    main()
