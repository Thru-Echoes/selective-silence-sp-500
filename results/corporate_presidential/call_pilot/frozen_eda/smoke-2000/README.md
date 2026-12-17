# Exploratory analysis of the frozen REAP input (smoke-2000)

EXPLORATORY. Driver: `scripts/run_call_pilot.py frozen-eda --version smoke-2000`,
on the REAP sample `../frozen_input/rows_smoke-2000.csv` and its embeddings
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
