"""One-time fetch: snapshot UltraChat prompts into data/ultrachat/ultrachat.json.

Snapshot recipe, deterministic: the first 256 non-empty `prompt` fields (each conversation's
opening user turn) of HuggingFaceH4/ultrachat_200k, `default` config, `test_sft` split, in row
order, with no length filter and no cropping. Each item keeps the row's index in the split and its
`prompt_id`.

    python scripts/fetch_ultrachat.py
"""
import json
import urllib.request
from pathlib import Path

DATASET = "HuggingFaceH4/ultrachat_200k"
CONFIG = "default"
SPLIT = "test_sft"
N = 256
OUT = Path(__file__).resolve().parents[1] / "data" / "ultrachat" / "ultrachat.json"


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
            if "prompt" in row["truncated_cells"]:         # the server cut the cell: not the prompt
                raise RuntimeError(f"row {row['row_idx']}: the server returned a truncated prompt")
            prompt = row["row"]["prompt"]
            if not prompt.strip():
                continue
            items.append({"row_idx": row["row_idx"], "prompt_id": row["row"]["prompt_id"],
                          "prompt": prompt})
            if len(items) == N:
                break
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"items": items}, indent=1, ensure_ascii=False) + "\n")
    print(f"{len(items)} prompts written to {OUT}")


if __name__ == "__main__":
    main()
