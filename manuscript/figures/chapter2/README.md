# Chapter 2 figures

Figures for dissertation Chapter 2 (REAP), drawn by `scripts/run_chapter2_figures.py`
from committed results. Rebuild all of them with:

```
python scripts/run_chapter2_figures.py
```

Each figure is here as PNG (at least 300 dpi when printed 6.5 in wide), PDF (TrueType
fonts embedded, no Type 3 fonts) and SVG (text kept as text). `MANIFEST.json` records
the code commit that drew them, the SHA-256 of every input file, each figure's width,
and the smallest text size when printed at the 6.5 in text width.

The style follows the Chapter 1 figures: Arial bold, dark green ink, one green accent
(REAP, kept passages), amber for the second highlight, text drawn at 9 pt or larger, no
title inside the image. Groups of four (speakers, presidential terms) use the Okabe-Ito
colours, which stay apart for colour-blind readers.

Before drawing, the script checks its inputs against the numbers the Chapter 2 draft
prints and stops on any mismatch: the Table 2.4 means, the 2,174 reference units and
their 12 cluster sizes (Table 2.7), and the 11,218 placed company passages by source and by
cluster (Table 2.7).

## Figures in the chapter

| Figure in the chapter | File here (PNG, PDF, SVG) |
|---|---|
| 2.1 The REAP procedure | `fig2-1-reap-pipeline` |
| 2.2 Share of passages about the environment by year | `fig2-5-environmental-share-by-year` |
| 2.3 The presidential reference map | `fig2-3b-presidential-map-by-speaker` |
| 2.4 Presidential reference units and projected company passages | `fig2-3-presidential-map-company-passages` |
| 2.5 Share of each source's projected passages in five clusters, by term | `fig2-6-cluster-shares-by-term` |
| 2.C1 Agreement between maps built from independent sets of seeds | `fig2-2-between-set-agreement-three-cases` |

The other files are drawings the chapter does not use: the two-case version of the agreement figure, the first map
before and after centring (`fig2-a1-...`), and two candidate figures of the environmental share split by cluster.
The tables below keep the names the drawing scripts use.

## The drawing scripts and their inputs

| Figure | Files | Reads | Status |
|---|---|---|---|
| 2.1 The REAP pipeline | `fig2-1-reap-pipeline` | nothing (schematic; Mermaid version in `manuscript/figures/src/chapter2_reap_pipeline.md`) | no data |
| 2.2 Between-set agreement by method and case | `fig2-2-between-set-agreement` | `results/ai_art/between_set_reliability.csv`, `results/korean_forest/between_set_reliability.csv` (column `ari`) | see note below |
| 2.3 Company passages placed on the presidential map | `fig2-3-presidential-map-company-passages` | `results/corporate_presidential/case3_rebuild/`: `head/env_pres_unit_core_centred/map_positions.npz`, `speech_map/env_pres_unit_core_centred/clusters_by_rule.csv` (`rule_now`, the 12-cluster k-means cut) and `clusters.csv`, `cut_exploration/placed.csv.gz`, `head/env_pres_unit_core_centred/placed_by_rule.csv.gz` | Figure 2.4 of the chapter |
| 2.3b The presidential map by kind of document and term | `fig2-3b-presidential-map-by-speaker` | the map files of Figure 2.3 | Figure 2.3 of the chapter |
| 2.A1 The first build's speech map before and after centring | `fig2-a1-speech-map-before-after-centring` | `results/corporate_presidential/case3_rebuild/ARCHIVE/2026-11-23_earlier-3200-passage-maps/speech_map/{speech,speech_centred}/` (`layout.csv`, `clusters.csv`) | not in the chapter |

**Inputs of the agreement figure.** The two `between_set_reliability.csv` files were
imported from the REAP benchmark runs before the versioned record format existed, so they
have no `bundle.json`. The figure redraws only values the chapter's benchmark table prints.

**Figures 2.3 and 2.3b.** The flat layout is for viewing only; clusters were found
on the 18-dimension map. Company passages are placed by the vote of nearest reference
passages with the background comparison; company control passages are left out.
Cluster numbers sit on the cluster's unit nearest its median; the four clusters of
fewer than 70 units (7, 9, 10, 11) have their number set beside them with a leader
line, so it does not hide them. Points are drawn in a fixed shuffled order (seed 0) so
no group always sits on top.

**Figure 2.A1.** 3,200 passages, 800 of each kind of speech, from the first build.
Both panels are redrawn from the saved layouts. Centring removes each kind of speech's
average vector from its passages before the map is built.

## Figures by source, term and year (US presidents and S&P 500 companies)

Drawn by `scripts/run_chapter2_figures_by_source.py`, in the same style, from the tables in
`results/chapter2_case3_by_source/` and the committed yearly estimates. Rebuild them with:

```
python scripts/run_chapter2_figures_by_source.py
```

Each figure has a CSV file of the same stem with the values it draws.
`MANIFEST_by_source.json` records the code commit and the SHA-256 of every input and values
file. Their numbers 2.5 and 2.6 are the drawing scripts' own; in the chapter they are Figures 2.2 and 2.5.

| Figure | Files | Reads |
|---|---|---|
| 2.5 Share of passages about the environment by year, four sources | `fig2-5-environmental-share-by-year` | `results/corporate_presidential/env_coding/floor/estimates/by_part_year.csv` (measure `environmental`), `results/chapter2_case3_by_source/coverage.json` |
| 2.6 Cluster shares by presidential term, calls and reports | `fig2-6-cluster-shares-by-term` | `results/chapter2_case3_by_source/cluster_shares_by_term.csv`, `cluster_shares_by_source.csv` |
| Candidate, not placed in the chapter: the environmental share of all passages by year, split by cluster | `fig2-candidate-environmental-share-by-cluster-and-year` | `results/chapter2_case3_by_source/environmental_share_by_cluster_and_year.csv`, and the inputs of Figure 2.5 |
| Candidate, not placed in the chapter: the same split by presidential term | `fig2-candidate-environmental-share-by-cluster-and-term` | `results/chapter2_case3_by_source/environmental_share_by_cluster_and_term.csv`, `cluster_shares_by_source.csv` |

**Figure 2.5.** One panel per source, each on its own vertical scale. The band is the 95%
interval of the committed estimate (resampling documents). A year's point sits at the year, and
the dashed lines mark the inaugurations of 20 January 2017, 2021 and 2025. An open marker is a
part year: in 2026 earnings calls run to 11 May, presidential speech to 14 October and
presidential written documents to 11 October (`coverage.json`). Reports are placed by the year
they cover, 2015 to 2025; 1,860 of the 2,236 report files with a file date were made in the
following year (`results/chapter2_case3_by_source/report_dates_summary.json`).

**Figure 2.6.** Each point is a cluster's share of the source's projected passages in the term,
and each vertical line its 95% interval from 2,000 resamples of whole companies. The five
clusters drawn are those that hold at least 5% of the projected passages of earnings calls or of
sustainability reports; the points of a term are set side by side so that the intervals can be
told apart. The terms hold 164, 352, 599 and 250 projected call passages and 1,017, 2,294, 3,778
and 2,764 projected report passages.

**Candidate figures.** Each bar is the share of all passages of the source in the year (or
term) that is environmental, as in Figure 2.5, split into the passages projected into each of
the five clusters, the seven other clusters together, and the environmental passages that were
not projected (under 25 words, only naming an item, or not passed by the screening step). They
show the amount of environmental language and its subjects in one picture. In the figure by
year the bar of a part year is drawn paler, and the yearly parts rest on 24 to 257 projected
call passages a year (`results/chapter2_case3_by_source/projected_passages_by_year.csv` gives
the passages, documents and companies behind each year), so that figure describes and the
intervals are in the tables by term. In
the figure by term the line over each bar is the 95% interval of the whole environmental share
(resampling documents); the two panels have their own vertical scales, and Trump's second term
is the part observed so far.
