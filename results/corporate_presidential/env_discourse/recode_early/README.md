# Early look at the v1.2 re-code (first 420 passages)

**EXPLORATORY, not citable.** The first 420 lines of the v1.2 re-code, a simple random sample of
the 2,313 passages, because the re-code runs in a fixed random order. They were read from a
frozen copy (hash in `summary.json`) while the coding continued. Small cells; counts are shown
beside shares and no tests are run. Built by `scripts/get_env_discourse_recode_early.py`.

- `by_venue_term.csv`, `by_source.csv`, `by_venue_sector.csv`, `by_venue_sector_group_term.csv`,
  `by_venue_year.csv`: shares of the re-coded outcomes, with counts. Strata drawn for their map
  placement are left out.
- `source_mix_by_term.csv`: call sources and reports by term. Read the term differences against
  this mix.
- `first_pass_vs_recode_by_phase.csv` and `summary.json`: the first pass against the re-code on
  the same passages, by first-pass coding phase.

None of this is shown to the coding session, which stays blind until it finishes.
