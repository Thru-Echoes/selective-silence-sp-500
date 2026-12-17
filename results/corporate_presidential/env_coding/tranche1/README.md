# Environmental language, tranche 1

Every passage of this first tranche, with its code, is part of the floor sample (`../floor/`), which the chapter
reports.

What share of presidential and corporate language is environmental, by
presidential term and by year. The design is in
`docs/2026-11-22-environmental-language-tranche-design.md`.

## Contents

- `sample_ids.csv`, `documents.csv`, `frame_selected_documents.csv`: the
  drawn passages and documents, each with its inclusion probability.
- `codes.csv`: one code per drawn passage (48,679), from GPT-6.1-terra under
  codebook `env-concepts-v3.1` (`scripts/env_codebook.py`). Passage text and
  evidence quotes stay in the local data store and are not committed.
- `feedback.jsonl`: concepts the readers reported as missing from the
  codebook, or as candidates for removal.
- `runs/`: one record per coding run (model, tokens, cost, retries).
- `checks/`: second readings of a check sample. GPT-6.2-sol read 2,000
  passages; Claude read 496 of them. `agreement.json` gives agreement by
  part and term. `review_list.csv` lists the passages where readers differ
  on the environmental flag, energy or stance.
- `estimates/`: weighted shares by part and term, section and term, and part
  and year, with and without passages that only name an environmental item
  (`reference_only`). Weights are inverse inclusion probabilities. Intervals
  are 2.5 and 97.5 percentiles of 1,000 bootstrap draws over documents
  within each cell. `record.json` names the code commit.

## Reproduce

Seeds come from the `rr-analysis-v2` seed set; `runs/draw.json` and
`checks/check_sample.json` record the positions used.

```
python scripts/run_env_coding.py --tranche tranche1 draw --seed-manifest <seed manifest>
python scripts/run_env_coding.py --tranche tranche1 code --mode batch
python scripts/run_env_coding.py --tranche tranche1 collect
python scripts/run_env_checks.py sample --seed-manifest <seed manifest>
python scripts/run_env_checks.py sol
python scripts/run_env_checks.py export     # Claude reads the exported half inline
python scripts/run_env_checks.py ingest --codes <Claude codes file>
python scripts/run_env_checks.py compare
python scripts/run_env_checks.py estimate --reps 1000
```
