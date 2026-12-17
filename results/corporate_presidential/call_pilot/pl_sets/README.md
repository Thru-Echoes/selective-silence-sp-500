# Call pilot, step PL (version 0): passage sets

EXPLORATORY. Plan: `docs/2026-11-19-pilot-plan-calls-and-report-measures.md`,
step PL. Driver: `scripts/run_call_pilot.py pl-sets`.

- `sets.csv`: every passage of the generation set (240) and the labelling set
  (200), with its neutral id, source, stratum (presidential term, or call role
  and section), parent document or call event, and whether it is one of the
  60 author-reference passages. No passage text: the text is kept outside the
  repository (`reap_data:call_pilot/pl_v0/passages.jsonl`, hash in
  `bundle.json`).
- `call_checks.csv`: the P1 code checks on every turn-level call of the 10
  pilot companies (turn coverage, turns, Q&A found, repeated paragraphs,
  company name in the opening). Only calls that pass give passages.
- `summary.json`: counts.

Call passages come from the turn-level dataset only, for version 0.
Presidential passages come from explore-side spoken documents of the existing
passage pool, leaving out every passage an earlier model or person read. No
parent document or call event is in both sets, and no 8-word run is shared
between any two chosen passages.
