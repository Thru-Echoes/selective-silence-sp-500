# The chapter benchmark on the third case's reference map

The benchmark of REAP and existing methods on the third case's reference map, reported in Supplement 2.C
of the chapter (Figure 2.C1). It was added on 25 November 2026, after the benchmark of the other two cases, with the
same protocol. The third case is not in REAP's pre-registered run matrix.

The reference is the core presidential map `env_pres_unit_core_centred`: 2,174 environmental units
of presidential speech and written text, centred e5-large-v2 vectors, searched UMAP settings 18
dimensions, 30 neighbours, minimum distance 0. It is run through REAP's own benchmark driver
(`scripts/run_paper_benchmark.py` in REAP), unchanged, by registering it at run time as one more
dataset (`scripts/run_chapter2_case3_benchmark.py`). Seed sets A, B and C are REAP's.

## What is here

| Path | What it holds |
|---|---|
| `harness_check.json` | REAP re-run on Korean seed set A and the default-head check on its committed map, compared with the committed files |
| `tables/two_draws.json` | Agreement between the two ten-seed draws the map was searched on |
| `seed_agreement/` | REAP only, seed sets A, B, C (item A) |
| `full/` | The five alternatives, single seeds and REAP, seed sets A, B, C (item B), and the default-head check |
| `tables/` | Tables built from the trees by `scripts/get_chapter2_case3_tables.py` |

Every tree has a `record.json` (inputs and outputs with SHA-256, both code commits, seeds,
settings, library versions). The consensus distance matrices are ignored by git for size.

## How the numbers are read (fixed before any was computed)

- The number that sits beside the AI-art and Korean values is REAP's mean between-set ARI over the
  three pairs of seed sets, with K chosen for each set by the code's rule (highest silhouette for
  K from 5 to 30, k-means seed 42). It is given with the three pair values and the K each set
  chose.
- Fixed K of 12 is a second reading, for the chapter's own 12 clusters. It never replaces the
  first and is never averaged with it.
- The two ten-seed draws are reported apart from the sets of 30 and are not compared with them.
- Every method reads the reference's searched settings, as for the other two corpora. The
  alternatives were not tuned separately.
- No significance test is run on the three pair values of a method.

The chapter's 12 clusters were cut with the k-means seed at position 39 of the research seed
manifest; the benchmark driver uses k-means seed 42. Under seed 42 the rule chooses 11 clusters on
the first ten-seed draw and 12 on the second (`tables/two_draws.json`).
