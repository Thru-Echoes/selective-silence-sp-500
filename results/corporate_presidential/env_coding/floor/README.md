# Environmental language, floor tranche

The sample behind the chapter's environmental shares by source, term, and year. The chapter's Methods describe how
its codes were checked.

What share of presidential and corporate language is environmental, by
presidential term and by year. The design is in
`docs/2026-11-22-environmental-language-tranche-design.md`. The floor tranche
contains every passage of tranche 1 (`../tranche1/`) and adds more companies,
presidential documents and report passages.

## Contents

- `sample_ids.csv`, `documents.csv`, `frame_selected_documents.csv`: the
  drawn passages and documents, each with its inclusion probability.
- `codes.csv`: one code per drawn passage (83,402), from GPT-6.1-terra under
  codebook `env-concepts-v3.1` (`scripts/env_codebook.py`). 48,679 codes are
  carried from tranche 1 (`runs/carry.json`, with the hash of the source
  codes); 34,723 were coded for this tranche. Passage text and evidence
  quotes stay in the local data store and are not committed.
- `feedback.jsonl`: concepts the readers reported as missing from the
  codebook, or as candidates for removal (tranche 1 entries are marked
  `carried_from`).
- `runs/`: the draw, the carry, and one record per coding run (model,
  tokens, cost, retries).
- Reader checks: none of their own. The check sample and agreement tables
  are in `../tranche1/checks/`; the floor tranche uses the same frame,
  codebook and reader.
- `estimates/`: weighted shares by part and term, section and term, and part
  and year, with and without passages that only name an environmental item
  (`reference_only`). Weights are inverse inclusion probabilities. Intervals
  are 2.5 and 97.5 percentiles of 1,000 bootstrap draws over documents
  within each cell. `record.json` names the code commit.

## Reproduce

Seeds come from the `rr-analysis-v2` seed set; `runs/draw.json` records the
positions used.

```
python scripts/run_env_coding.py --tranche floor draw --seed-manifest <seed manifest>
python scripts/run_env_coding.py --tranche floor carry --source tranche1
python scripts/run_env_coding.py --tranche floor code --mode batch
python scripts/run_env_coding.py --tranche floor collect
python scripts/run_env_checks.py --tranche floor estimate --reps 1000
```
