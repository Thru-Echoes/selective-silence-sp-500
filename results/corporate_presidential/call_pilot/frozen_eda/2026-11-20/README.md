# Exploratory analysis of the frozen REAP input (2026-11-20)

EXPLORATORY. Driver: `scripts/run_call_pilot.py frozen-eda --version 2026-11-20`,
on the REAP sample `../frozen_input/rows_2026-11-20.csv` and its embeddings
under both encoders.

- `eda.json`: for each encoder, where each source's and dataset's 10 nearest
  neighbours come from against chance (passages of the same document or call
  event excluded), the share of call passages' neighbours from the same
  company, call section and term, presidential passages' neighbours from the
  same term, neighbours sharing a keyword family; the overlap of the two
  encoders' neighbour sets; and keyword-family shares by source and term.
- `umap_by_source.png`, `umap_by_dataset.png`, `umap_by_term.png`: one
  two-dimensional UMAP per encoder (one seed, for looking only), coloured
  three ways.
