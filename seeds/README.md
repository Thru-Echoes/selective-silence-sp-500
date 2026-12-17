# Analysis seeds

`analysis_seed_manifest.json` (set `rr-analysis-v1`) holds 30 random seeds for
seeded steps in this repository's analyses that are not REAP seed-set runs:
k-means restarts, sample orderings, permutation and rotation nulls, plot
layouts. They were drawn once from operating-system entropy
(`secrets.SystemRandom`, range 0 to 2^31 - 1), with repeats and any seed in
REAP's `manuscript/seeds/seed_manifest.json` sets A to D rejected. The values
in the file are the record; they are never redrawn.

Use: a script reads the file and takes seeds by position, and its record file
names the positions it used. A new kind of use takes the next unused
positions; a new set gets a new id and a new file, never an edit to this one.

REAP's own seed-set runs keep using REAP's seed manifest (sets A to D).

Positions in use:

| Positions | Used by |
|---|---|
| 0 to 20 (13 by the speaker check) | `scripts/run_source_combinations.py` (see its docstring) |

`analysis_seed_manifest_v2.json` (set `rr-analysis-v2`) holds 100 more seeds,
drawn the same way and disjoint from REAP's sets and from `rr-analysis-v1`.

| Positions (v2) | Used by |
|---|---|
| 0 to 22 | `scripts/run_param_search.py` (see its docstring) |
| 77 to 98 | `scripts/get_chapter2_case3_by_source.py` (`POSITIONS`): resampling of whole companies for the cluster tables by source, term, part of a call and sector group, among the companies present in two consecutive terms, and without the screening step; of documents for the environmental share under the term rules for reports and by sector group; and of presidential documents for the reference shares |
| 99 | `scripts/get_chapter2_case3_vocabulary_check.py` (`SEED_POSITION`): resampling of whole documents for the share of passages that contain a term of each outside list, and for the share of those that the codebook coded environmental |
