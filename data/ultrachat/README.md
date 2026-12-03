# ultrachat (snapshot)

Source: https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k (`default` config,
`test_sft` split, MIT license), fetched by `scripts/fetch_ultrachat.py` (2026-12-03): the
first 256 non-empty `prompt` fields, each conversation's opening user turn, in row order.
No length filter and no cropping. Each item keeps `row_idx` (the row's index in the
split), `prompt_id` and `prompt`.

Length under the Llama-3.1 tokenizer (measured 2026-12 for the SOMNA evaluation): 43,123
tokens in all; minimum 10, median 90, mean 168.4, 90th percentile 459, maximum 1,293. In
characters: 33 to 6,666.

Consumed via `isb/data.py` as the `ultrachat` prompt source: the chat-traffic feed of
the SOMNA suites' prompt workloads (`isb/suites.py`).
