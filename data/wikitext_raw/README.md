# wikitext_raw (snapshot)

Source: https://huggingface.co/datasets/Salesforce/wikitext (`wikitext-103-raw-v1`
config, `test` split, CC BY-SA 3.0), fetched by `scripts/fetch_wikitext_raw.py`
(2026-12-03): the first 256 body paragraphs in row order, a row being kept when its
stripped text has at least 400 characters and is not a heading. The text is kept whole.
Each item keeps `row_idx` (the row's index in the split) and `prompt`.

`data/wikitext` holds paragraphs of the same split cropped to 300 characters (with a
200-character floor, so its rows differ); this snapshot keeps the paragraphs' own
lengths.

Length under the Llama-3.1 tokenizer (measured 2026-12 for the SOMNA evaluation): 46,553
tokens in all; minimum 87, median 163, mean 181.8, 90th percentile 269, maximum 490. In
characters: 400 to 2,340.

Consumed via `isb/data.py` as the `wikitext_raw` prompt source: the corpus feed of the
SOMNA suites' harvesting workloads (`isb/suites.py`).
