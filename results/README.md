# results

The results of the study and of the benchmark. No passage text is stored here. Passages appear by identifier.

| Folder | Contents |
|---|---|
| `chapter2_case3_by_source/` | The tables the chapter reports: shares by source, presidential term, and sector group, the environmental share split by cluster, and the refit comparison by source (`NUMBERS.md` prints each table as the chapter quotes it) |
| `chapter2_case3_vocabulary_check/` | The counts of published climate and ESG terms in calls and reports, by term |
| `chapter2_comparison/` | The agreement between maps built from independent seed sets for the three cases, where words sit on the map, and the placements on maps refit with other seed sets |
| `corporate_presidential/case3_rebuild/` | The presidential reference map with its parameter search (`speech_map/env_pres_unit_core_centred/search_*.jsonl`, `cut_search.json`), the company passages placed on it, the human checks, and the benchmark on this map (see its `README.md`) |
| `corporate_presidential/env_coding/` | The environmental coding of the weighted probability sample of passages, by passage identifier, and the estimates by source, part, term, and year (`floor/` is the sample the chapter reports) |
| `corporate_presidential/source_updates/` | The collection of later presidential documents and of the companies' sustainability reports, with a data catalog (`DATA_CATALOG.md`) |
| `corporate_presidential/call_pilot/`, `env_discourse/`, `env_lexicon/`, `env_reader/` | Earlier steps on the earnings calls and on environmental language whose outputs later steps read |
| `ai_art/`, `korean_forest/`, `twenty_newsgroups_reference/` | The benchmark of REAP and existing methods on the other reference corpora (for the Korean forest policy case, the benchmark values only) |
| `projection_head/` | The tests of REAP's projection head |
| `metrics_catalog/` | The definitions of the metrics the benchmark reports |

Every result folder carries `bundle.json` record files that state the code commit, seeds, settings, library
versions, and the SHA-256 of each input and output. A few files imported from the REAP benchmark before that format
existed have none, and the README of the folder that uses them says so. The consensus distance matrices
(`consensus_distance_matrix.npy`) are not stored, because they are large and are rebuilt from the seed manifest.

The READMEs inside the folders were written as each step was run. Some carry the status labels and dates of that
time and cite planning notes that are not part of this repository. `../TRACEABILITY.md` lists the files behind each
number the chapter reports.
