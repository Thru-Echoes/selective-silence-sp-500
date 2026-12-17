# Environmental units: human check of the model's unit coding

The model (gpt-6.1-terra, low effort, codebook env-unit-v1) cut each passage of the case-3 sample
into its environmental unit (`codes.csv`). A human coded 60 of them blind, 10 per source
(`blind_check_ids.csv`). The comparison is built by `scripts/get_env_unit_blind_check.py`. Results
are in `blind_check_human.json`; the human codes, without text, are in `blind_check_human_codes.csv`.

| Measure | Agreement | Kappa |
|---|---|---|
| Environmental sentences, per sentence (472 sentences) | 0.977 | 0.952 |
| Centrality (central, partial, passing, none) | 0.867 | 0.811 |
| Core-map membership (central or partial) | 0.9 | 0.786 |
| Kept in the unit maps (any environmental content, not boilerplate) | 0.95 | 0.795 |
| Register | 0.967 | 0.651 |
| Position | 0.817 | 0.722 |

**Reading:**
- **Sentences agree closely.** The person and the model mark almost the same environmental
  sentences: 194 against 193, the same set in 0.883 of passages, mean overlap 0.948.
- **Centrality agrees well, and every central and none call matches.** The disagreements are at
  the border of partial and passing.
- **The model is slightly more generous with the core map.** Of the 17 passages the model codes
  partial, the person codes 5 as passing. So the model puts 40 passages in the core where the
  person puts 36.
- **Register:** the kappa is lower because boilerplate is rare (the model marks 2 passages, the
  person 4); raw agreement is 0.967.
