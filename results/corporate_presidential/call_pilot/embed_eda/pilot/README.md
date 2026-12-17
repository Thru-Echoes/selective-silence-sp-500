# Call pilot: exploratory analysis of the cross-dataset embeddings

EXPLORATORY. Driver: `scripts/run_call_pilot.py embed-eda --run <run>`, on the
cached embeddings of `../embed_explore/<run>`.

- `eda.json`: keyword-family shares by dataset and by source and term; for
  each encoder, nearest-neighbour make-up before and after subtracting each
  source's mean vector (does the separation of sources behave like a
  constant offset?); and k-means clusters of the pooled embeddings (K from
  4 to 12 by silhouette, one seed) with each cluster's datasets, top
  companies, terms and most over-represented words.
- `umap_raw_and_centered.png`: a two-dimensional UMAP of each encoder's
  embeddings before and after centering by source, coloured by dataset, one
  seed, for looking only.
