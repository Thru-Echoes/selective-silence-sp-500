# Report collection records

Append-only records of the sustainability report collection
(`scripts/collect_reports.py`). The PDFs and their text are stored once by
content hash under `$REAP_REPORTS_DATA` (see `../DATA_CATALOG.md`); these files
say where each came from and what it is. Every step skips work already
recorded, so a run can resume without fetching or reading anything twice.

| File | Contents |
|---|---|
| `frame.csv` | The companies: the S&P 500 sustainability report index, past index members from the call data, and the 2025 report set |
| `sample_<name>.csv` | A seeded, sector-stratified sample of the frame for one run |
| `candidates.jsonl` | Every candidate link with the company, claimed year, kind (report or page) and how it was found |
| `gpt_discovery/<company>.json` | Each GPT web-search answer with token use and time |
| `claude_inline/` | Links found by Claude's inline web searches, as imported |
| `harvests.jsonl` | Pages read for report links |
| `fetches.jsonl` | Every fetch: outcome, route (live site or Wayback Machine), SHA-256 |
| `verifications.jsonl` | Fixed checks and the GPT reading of each report, rule `verify-v2`; the latest row per report and company counts |
| `model_calls.jsonl` | Every model call with tokens and seconds |
| `summary_<name>.json`, `coverage_<name>.csv` | Coverage per company and reporting year, yields by method, time and token cost |
| `gpt_retry/<company>.json` | Each targeted retry search for a company's missing years |
| `probes.jsonl` | Year-shifted guesses of known links and whether each exists |
| `reports_index_<name>.csv` | Every accepted report, with the preferred one per company-year marked |
| `manual_downloads_<name>.csv` | Company-years whose only lead is on ResponsibilityReports.com, for download by hand |
| `manual_imports.jsonl` | Every PDF downloaded by hand and what the import did with it: imported into the report records, held out (kept under its own document type, outside the report corpus) or skipped, with the publication month the person stated in the file name |
| `manual_import_overrides.csv` | Per-file instructions for that import: a file re-pointed to another list row or year, CDP climate questionnaire responses held out, fragments of reports skipped, each with its reason |
| `review/` | Review of the finished collection (`scripts/review_report_collection.py`): coverage by presidential term, dates, rejections, links found but not downloaded (`unfetched_leads_<name>.csv`), report names per company, earnings calls compared with reports |
| `term_review/` | Report names used since 2012 from an independent GPT pass, checked against the searches and the links collected (`scripts/review_report_terms.py`) |
| `run_<name>_timing.log`, `run_<name>_claude_timing.log` | Wall-clock time of each step |
| `overnight_<name>_console.log`, `overnight_<name>_resume_console.log` | Console output of the guarded runs |
| `superseded/` | Verifications made under the first rule, before the fixes below |

Two faults in the first verification pass are fixed and recorded in the
history: PDF text was read in parallel threads with a library that is not
thread-safe, which ended the step silently after part of the work; and the
reader rejected reports whose first pages do not print the company's name.
The first pass is kept under `superseded/`; its model calls remain in
`model_calls.jsonl` because they were spent.

State of the S&P 500 collection, its gaps and the next steps:
`docs/2026-11-19-corporate-reports-handoff.md` (repository root).
