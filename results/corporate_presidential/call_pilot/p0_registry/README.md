# Call pilot, step P0: isolation from call metadata

EXPLORATORY. Nothing here is citable. Plan:
`docs/2026-11-19-pilot-plan-calls-and-report-measures.md` (sections 2 and 6).

Built from call metadata only (company, date, reporting period, SEC filer id,
quality flags); no call text was read. Driver: `scripts/run_call_pilot.py p0`.

- `registry.csv.gz`: one row per sample call per dataset, with its source file
  and row, company unit, the reason a row is left out (if any), its candidate
  duplicate group, and its side under each reserve option.
- `company_units.csv`: tickers merged into company units for the split (tickers
  whose calls in the turn-level dataset share an SEC filer id on the same date,
  or that the collection lists with the same report PDF, such as a predecessor
  and its successor); the evidence per pair is in `summary.json` (`merge_pairs`).
  A merged unit is a split unit, not a claim that the companies are one firm.
- `sides_company_option.csv`, `sides_event_option.csv`: the reserve split under
  each option (salted SHA-256 of the unit id, fraction 0.5), with forced
  assignments for documents read in earlier work.
- `reports.csv`: preferred reports of the collection with their units and sides;
  `read_allowed_company_option` is false for reserve-side companies and for any
  file on the reserve side of the earlier reserve (`reserve_veto`).
- Rows held back as `identity_unverified` in the registry are calls of other
  datasets dated before a ticker's first own turn-level call, where the
  turn-level dataset shows another company using the ticker before then.
- `prior_exposure.json`: documents read in earlier work and how they are forced.
- `eligibility.csv`: per company unit, call events per term and dataset,
  provider overlap, reports, sides, and eligibility for the pilot sample.
- `summary.json`: counts and the results of every check.

A candidate duplicate group (calls of one company unit within 3 days in
different datasets) is not proof that the calls are the same; texts are
compared on the explore side in step P1. Rows the turn-level dataset marks
as another company's call are grouped too, so that their copies in the
other datasets are excluded with them (`other_company_call`); a group that
mixes a company's own call with another company's is set aside
(`mixed_company_group`).
