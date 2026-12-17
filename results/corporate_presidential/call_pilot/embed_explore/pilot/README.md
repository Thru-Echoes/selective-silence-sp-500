# Call pilot: nearest neighbours across datasets and encoders

EXPLORATORY. Driver: `scripts/run_call_pilot.py embed-explore --run <run>`.

Do a passage's nearest neighbours in embedding space come from the same
dataset, source, company or term as the passage? Passages are drawn from
every dataset on hand: explore-side presidential spoken documents
(`white_house`), the three call datasets of the 10 pilot companies
(`sp500_call_turns`, `sp500_transcripts`, `fool_transcripts`), and the
explore-side corporate report passages of the existing pool (`reports`).
Each is embedded with e5-large-v2 (`query: ` prefix), OpenAI's
`text-embedding-3-large` and `text-embedding-3-small`.

- `neighbors.json`: for each encoder, where the neighbours of each dataset's
  and each source's passages come from, observed against expected; the share
  of a call passage's neighbours from the same company (and from the same
  company in another dataset); same term; same call section in the
  turn-level dataset; the overlap of neighbour sets between encoders; and a
  check of the minimal turn splitter used for the two call datasets that have
  no parser yet.
- `sample.csv`: ids, labels and hashes of the sample passages; their text is
  kept outside the repository (hash in `bundle.json`).
- `umap_by_dataset.png`: a two-dimensional UMAP of each encoder's
  embeddings coloured by dataset, one seed, for looking only.
