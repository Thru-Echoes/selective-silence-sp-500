# GPT relevance filter of the frozen REAP input

EXPLORATORY until the protocol amendment is approved. Driver:
`scripts/run_call_pilot.py relevance --stage <pilot|full>`.

Each pool passage (`../input_pool`) is labelled with the frozen relevance
definition of codebook version 0 (`../pl_labels/codebook_v0.json`): climate,
energy, both, neither, or cannot tell. Climate, energy and both count as
relevant; neither and cannot tell are left out of the REAP input.

- `pilot/`: a fixed sample (100 presidential, 100 turn-level call, 50 flat
  S&P 500 call and 50 Fool call passages, in salted-hash order) labelled by
  `gpt-6.1-terra` and `gpt-6.1-sol`. `gate.json` records whether the two
  agree on relevant against not relevant for at least 90% of the sample and
  whether the full run is projected to stay under 15 million tokens; the
  full run starts only if both hold.
- `full/`: every passage labelled by `gpt-6.1-terra`, after a pre-cap of at
  most 10 passages per document or call event (salted-hash order), since the
  frozen input keeps at most 5 relevant passages per parent. The pilot
  samples from the same capped pool.

`labels.csv.gz` holds passage ids and labels only; `result.json` counts,
tokens and time. Raw replies are not kept in the repository.

## Build v3 (`full_v3`)

Labels of the v3 pool (`../../input_pool_v3`). A passage whose id and text
hash match the v1 pool keeps its v1 label (`result.json`:
`carried_over_from_earlier_run`); every other passage, new or with changed
text, is labelled by the same model with the same prompt and settings
(`labelled_in_this_run`). The pilot gate of `pilot/` applies unchanged.
