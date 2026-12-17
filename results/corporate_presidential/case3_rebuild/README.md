# The presidential reference map and the company passages placed on it

This folder holds the reference map of the chapter's case study and everything built on it. The map is
`env_pres_unit_core_centred`: 2,174 environmental units of US presidential speech and written documents, encoded with
e5-large-v2, centred, and mapped with REAP (UMAP with 18 dimensions, 30 neighbours, and a minimum distance of 0). The
chapter uses its 12-cluster k-means cut. 11,218 company passages, 9,853 from sustainability reports and 1,365 from
earnings calls, are placed on it.

No passage text is stored here. Passages appear by identifier. The text lives in a local data folder (`$REAP_DATA`)
that is not shared, and the scripts that need it stop when it is not set.

| Folder | Contents |
|---|---|
| `speech_map/env_pres_unit_core_centred/` | The map: the sample of reference units, the parameter search (`search_*.jsonl`, `cut_search.json`), the clusters under each cut (`clusters_by_rule.csv`), and pictures. `env_pres_unit_core/` holds the same map before centring |
| `placement/env_pres_unit_core_centred/` | The company passages and control passages placed on the map |
| `head/env_pres_unit_core_centred/` | REAP's projection head checked against the nearest-neighbour vote on held-out passages, and the placements under each |
| `placement_checks/` | Calibration, control, and shift checks of the placement at 12 clusters |
| `cut_exploration/`, `reading/`, `echo/`, `review/` | The cluster cuts compared, the reading of the clusters under each cut, and the pictures of the map by cut and placement rule |
| `labels/`, `audit/` | The model-assisted labels of passages, their design, and their agreement with a human audit |
| `label_review/`, `subject_fit/` | Two human checks: an expert's reading of the 12 clusters, and the fit of passages to their cluster's subject |
| `counts/`, `table/` | Counts of calls by quarter, sector, and term, and the dates and summary of the passage table |
| `extension/` | The company set and the checks of the earnings calls |
| `benchmark/` | The benchmark of REAP and existing methods on this map (Supplement 2.C of the chapter) |
| `worked_example/` | The record behind the worked example |
| `ARCHIVE/2026-11-23_earlier-3200-passage-maps/` | The earlier speech maps, kept only because the figure script draws one appendix picture from them |

Every step folder carries `bundle.json` record files with the code commit, settings, seeds, and the SHA-256 of its
inputs and outputs. `WORKFLOW.md` gives the commands of each step in order. `NOTES_2026-11.md` and
`SIDE_FINDINGS.md` are working notes from the time the map was chosen.
