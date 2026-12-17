# Frozen REAP input (calls and presidential speech, 100 companies)

EXPLORATORY until the protocol amendment is approved. Driver:
`scripts/run_call_pilot.py frozen-input`. Plan:
`docs/2026-11-19-overnight-run-plan.md`.

- `frozen_input.csv.gz`: every relevant pool passage (relevance climate,
  energy or both by `gpt-6.1-terra`, `../relevance/full`), at most 5 per
  document or call event in salted-hash order, with its source, dataset,
  stratum, company, date or year, term, words, keywords, relevance and text
  hash. Text stays outside the repository.
- `rows_<version>.csv`: the passages of each REAP snapshot, in the order of
  the snapshot's rows: `smoke-1000` and `smoke-2000` for sizing runs, and
  the full sample of 5,000 passages. Presidential passages take up to a
  third of a sample; calls fill the rest, spread evenly across companies.
- Each snapshot exists once per encoder (`calls_presidential_e5`,
  `calls_presidential_openai`) with identical rows, in the REAP cache; REAP
  loads it with `reap.datasets.load_calls_presidential`. Embedding and
  snapshot hashes are in `bundle.json` and `summary.json`.

## Build v3 (`frozen_input_v3`)

The same rules as v1 (relevance from `../relevance/full_v3`, at most 5
passages per parent, the same sample rule), applied to the v3 pool
(`../input_pool_v3`, rule `cp-clean-v3`). Samples are drawn with v1's
salts, so v1 and v3 snapshots share every passage whose id, text and
relevance cleaning left unchanged. Snapshot versions: `smoke-1000-v3`,
`smoke-2000-v3` and the full sample `2026-11-20-v3`. The build stops before
embedding if any frozen passage still holds a note that v3 removes.
