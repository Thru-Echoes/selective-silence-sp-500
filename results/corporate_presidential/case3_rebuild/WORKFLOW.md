# Case 3: the workflow, step by step

The steps in order, each with its command, where it runs, and what it writes. The results are described in
`README.md`. Design notes cited below are not part of this repository. Paths below are relative to this folder unless they
start with `scripts/` or `docs/`.

Commands run from the top of the repository in the `reap` environment, with
`REAP_DATA` set to the local data folder and `REAP_ENV_FILE` pointing at the
file that holds the OpenAI key (read in code, never printed).

**Where a step runs.** "Laptop" means local compute and no paid service.
"OpenAI" means the step sends passages to the OpenAI API and costs money.
Only the label steps do. No step uses any other service.

## The steps

| # | Step | Command | Runs on | Writes |
|---|---|---|---|---|
| 1 | Choose the companies: eligible, in use, sealed | `scripts/run_case3_extension.py company-set` | Laptop | `extension/company_set.csv` and its summaries |
| 2 | Parse and check the calls of the added companies | `scripts/run_case3_extension.py parse` | Laptop | `extension/parse_summary.json`, `extension/call_checks.csv.gz` |
| 3 | Build the passage table from presidential documents, calls and reports | `scripts/run_case3_rebuild.py table --extended --all-reports` | Laptop | `table/summary.json`; the passages themselves stay in the local data folder |
| 4 | Audit the label rule on a sample drawn from every source and route, labelled by two models | `audit-sample`, `label --select audit` (twice), `agreement` of `scripts/run_case3_rebuild.py` | OpenAI | `audit/agreement.json` |
| 5 | Set how many passages of each route to label | `scripts/run_case3_rebuild.py design` | Laptop | `labels/design.json` |
| 6 | Label the selected passages: on subject or not, climate or energy, how much of the passage, kind of statement | `scripts/run_case3_rebuild.py label --select design --workers 24` | OpenAI | `labels/production_labels.csv.gz`, one `labels/run_design_*.json` per run |
| 7 | Count: estimates over all text by source, term, year and sector | `scripts/run_case3_rebuild.py counts`, then `metrics` | Laptop | `counts/counts.json`, `counts/topic_metrics.json` and the flat tables beside it |
| 8 | Draw the passages that form the map, turn them into vectors, remove each kind of speech's average | `map-sample --name extended --labels production --per-cell 750`, `map-embed --name extended`, `map-centre --name extended_centred --source extended` | Laptop | `speech_map/extended/`, `speech_map/extended_centred/centring.json` |
| 9 | Search the map's settings: a timed pilot, then the search with a second set of seeds and a single-run baseline | `map-search --name extended_centred --round pilot --draw 1 --limit 3 --grid narrow`, then `map-auto --name extended_centred --grid narrow` | Laptop | `speech_map/extended_centred/search_*.jsonl`, `selection.json` |
| 10 | Cut the map into clusters, describe them, draw them | `map-figure`, `cluster-rules`, `cluster-profile`, and `cluster-finer --name extended_centred` for finer cuts | Laptop | `speech_map/extended_centred/` (`clusters_by_rule.csv`, `cluster_profile.json`, `map.png`, `finer_clusters.*`) |
| 11 | Place every other eligible passage on the map, with the background comparison and its controls | `scripts/run_case3_placement.py pool`, `place`, `tables`, each with `--name extended_centred --tag extended_centred` | Laptop | `placement/extended_centred/` |
| 12 | Test REAP's projection head on the map beside the neighbour rule, and place the same passages under each head setting | `scripts/run_case3_head.py check --name extended_centred --method <method>` for each method, then without `--method`; the same for `project`; then `figure` and `bundle` | Laptop | `head/extended_centred/` (its `README.md` lists the files) |
| 13 | Place the pool under each pairing of a cut (two-level 11, two-level 23, islands) and a rule (neighbour rule, head `reap_1024_256_d0.1`); one picture and one review sheet per pairing | `scripts/run_case3_review.py place`, `figure`, `sheets`, each with `--name extended_centred` | Laptop | `review/extended_centred/` (its `README.md` lists the files); the sheets themselves stay in the local data folder |
| 14 | Rebuild the status page | `scripts/build_case3_status.py` | Laptop | `docs/status/case3_rebuild_status.html` |

Steps 6 to 11 are chained in `scripts/run_case3_extended_chain.sh` (calls
of the added companies and the new map) and
`scripts/run_case3_reports_chain.sh` (reports of all companies in use).
Each chain stops when a step fails or a passage stays unlabelled.

## Rules the workflow follows

- **Plan before compute.** Each larger step has a dated plan under `docs/`
  written before it ran: the rebuild, the projection and company extension,
  the map on 430 companies, the background comparison, the projection
  head.
- **Pilot before long runs.** A timed pilot comes first, and its stop rule
  is in the plan.
- **No default settings.** Each map gets its own parameter search and a
  tuned single-run baseline.
- **Sealed text is never read.** 108 companies and a set of presidential
  documents are kept unread for a later test. The readers of the table
  refuse them. `audit-sample`, `run_case3_preliminary.py samples` and a
  changed `company-set` must not be run again.
- **Text stays local.** Call and report text is never committed; committed
  text quotes it at most eight words at a time.
- **Every result records how it was made:** the code commit, the seeds and
  the inputs, in the JSON file beside it.
- **Side results are kept** in `SIDE_FINDINGS.md` as they turn up.
- **The status page holds only what is current.** A new result replaces
  the one it supersedes.

## Seeds

Random draws take their seed by position from
`seeds/analysis_seed_manifest_v2.json` at the top of the repository.

| Position | Used for |
|---|---|
| 0 to 9, 10 to 19 | The two sets of ten seeds of each parameter search |
| 33 | The held-back weeks of the presidential documents |
| 34 | The audit sample |
| 35 | The order of label batches |
| 36 | The sample of passages that forms a map |
| 37 | The order of the hand-coding sheet |
| 38 | The shares of the label design |
| 39 | The cluster cuts and the flat layout for pictures |
| 40 | The samples of the first projection |
| 41 | The sealed companies |
| 42 | The reading check of the first projection |
| 43 | The background passages |
| 44 | The controls and their split into two halves |
| 45 | The folds of the projection head's held-out check |
| 46 | The training of the projection head |
| 47 | The passages drawn for the review sheets by pairing |

## Runs so far

Times are local, from the run logs kept in the local data folder.

| When | What ran | Where | Record |
|---|---|---|---|
| 21 November | Company set, parsing of the added companies' calls, table of 430 companies | Laptop | `extension/`, `table/summary.json` |
| 21 November, to 23:06 | Labels for the calls of the added companies; the run stopped once when the OpenAI credit ran out and resumed after credit was added | OpenAI | `labels/run_design_*.json`, `extension/README.md` |
| 21 November, 23:06 to 23:12 | Counts; map sample, vectors and centring; pilot of the search | Laptop | `counts/`, `speech_map/extended_centred/search_pilot.jsonl` |
| 21 November, 23:12 to 22 November, 00:04 | Parameter search of the new map, beside the placement on the first build's map | Laptop | `speech_map/extended_centred/selection.json`, `placement/speech_centred_430/` |
| 22 November, 00:04 to 00:07 | Clusters, pictures and placement on the new map | Laptop | `speech_map/extended_centred/`, `placement/extended_centred/` |
| 22 November | Record of topic counts by source and period; finer cuts of the new map | Laptop | `counts/topic_metrics.json`, `speech_map/extended_centred/finer_clusters.json` |
| 22 November, 00:07 to 00:25 | Table rebuilt with the reports of all companies in use | Laptop | `table/summary.json` |
| 22 November, 00:25 to 00:32 | Labels for the new report passages | OpenAI | `labels/run_design_gpt-6.1-terra_low_20261122T083201.json` |
| 22 November, from 00:32 | Counts and record of topic counts again; placement on the new map again with the report passages | Laptop | `counts/`, `placement/extended_centred/` |
| 22 November, 00:38 to 01:16 | Projection head: pilot, then a first held-out check, which ended incomplete (the package's head stopped on a fold that left a training batch of one passage) | Laptop | `docs/2026-11-22-case3-projection-head-plan.md` |
| 22 November, 01:18 to 02:03 | Projection head: the held-out check again in full (six methods, five folds) | Laptop | `head/extended_centred/heldout.json` |
| 22 November, 01:47 to 02:10 | Projection head: four settings trained on the whole map; every pool passage placed under each head and the neighbour rule at two cuts; pictures | Laptop | `head/extended_centred/` (`projection.json`, `placed_by_rule.csv.gz`, `clusters__*.csv`, `map__*.png`) |
| 22 November, 02:27 to 02:36 | Projection head: the four heads trained a second time on the whole map, which gave the same positions with no difference, and kept; the bundle for later analysis written | Laptop | `head/extended_centred/` (`models/`, `map_positions.npz`, `heldout_positions.npz`, `pool_positions__*.npz`, `environment.json`, `README.md`) |
| 22 November | Islands under the head; six pictures and six review sheets, one per pairing of the two-level, 23-cluster and islands cuts with the neighbour rule and one head (about two minutes) | Laptop | `review/extended_centred/` |

Decisions, corrections and contributions are also logged in the project's
TRACE record under the key `reap-research`.
