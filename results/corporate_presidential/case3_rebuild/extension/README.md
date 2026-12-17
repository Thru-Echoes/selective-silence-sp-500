# Case 3: the extended company set

The company set and the earnings calls behind the chapter's case study.

## The company set (`company_set.csv`, `company_set_summary.json`)

The first build read calls of 100 companies. The extension takes in every
company with a known sector and calls in at least three of the four
presidential terms, on either side of the earlier split into a readable and
a held-back side. No report is required.

| Status | Companies | Of which energy-exposed |
|---|---|---|
| In use: the first 100 | 100 | 50 |
| In use: added from the readable side | 187 | 37 |
| In use: opened from the held-back side | 143 | 40 |
| Sealed, never read | 108 | 30 |
| Not eligible | 84 | 11 |

538 companies are eligible; 430 are in use. The 108 sealed companies are a
fifth of the eligible ones, drawn by hash (seed position 41) from the
held-back side only, at the same rate among energy-exposed and other
companies of that side. They are kept for a later test on companies nothing
was tuned on. Of the 84 companies that are not eligible, 60 have calls in
fewer than three terms and 24 have no known sector.

Opening the held-back side cannot be undone: the calls of the 143 opened
companies have been read. The draw refuses to run again if it would change a
status.

## The read guard

Call text is read only through `case3_rebuild.extension.get_allowed_rows`,
which takes the committed company set and refuses any status but an in-use
one. Every row read is written to the call pilot's access log
(`../../call_pilot/access_log.jsonl`, step `case3-extension-parse`). The
table step stops if it meets a call of a company that is not in use. The
call pilot's own guard is unchanged.

## The calls of the 330 added companies (`parse_summary.json`, `call_checks.csv.gz`)

Parsed and checked by the rule of the call pilot's parse step; on three
companies of the first build the result is identical to the turns the call
pilot chose (`parser_check.json`).

| Step | Call events |
|---|---|
| In the registry | 19,031 |
| Passed the checks; one version chosen per call | 18,277 |
| No version passed the checks | 754 |
| Chosen, but before 20 January 2013 (outside the window) | 3,687 |

40 companies open their calls under an earlier or a shorter name (Facebook
before Meta, for example). Those names are listed, with their reasons, in
`scripts/run_case3_extension.py`; without them their calls fail the name
check. A few companies still lose many calls because their calls open
without the company's name.

Known problem: the company unit `SE` holds calls of two companies under one
ticker (Spectra Energy, then Sea Ltd). It is left as it is for now.

## The rebuilt table (`../table/summary.json`)

2,095,772 passages, against 653,563 in the first build
(`../table/summary_first_build.json`). 24,499 calls were read; 19,429 fall
in the window, of 430 companies. Role checks failed on 245 of them, whose
passages are set aside (13,685). Presidential passages are unchanged.
Reports are those of every company in use that has report files: 2,258
files of 377 companies, in place of 696 files of the first 100 companies
(see "Reports of the added companies" below).

| Group | Passages |
|---|---|
| Calls: prepared remarks | 296,976 |
| Calls: answers | 741,543 |
| Calls: analyst questions | 529,216 |
| Reports | 394,508 |

Counts cover all 430 companies. The map formed on them and the placement of
every passage are described in the README one level up.

## Labelling (`label_plan.json`)

The rates of the labelling design, derived from the audit of the first
build, select 261,544 passages of the extended table; 163,858 are still to
label, all of them call passages.

A pilot of 2,000 new passages ran without a failed request in 108.6 seconds:
512,140 input and 92,053 output tokens, or 256.1 and 46.0 a passage, the
same as in the first build. At those rates the rest would take about 42
million input tokens, 7.5 million output tokens and 2.5 hours; that is an
estimate, not a measurement.

Among the pilot passages the subject comes up less often than in the first
build (keyword matches in scope: 544 of 670, against 26,124 of 29,860; wider
energy terms: 209 of 711, against 10,931 of 25,771), as expected for a set
with fewer energy-exposed companies.

The full run is done (`../labels/run_design_*.json`): with the pilot,
165,858 passages were labelled in four runs, using 43,109,049 input and
7,646,827 output tokens. One run was cut short when the service refused
requests; the 85,280 passages of the refused requests were labelled in the
next run, and no selected passage is left unlabelled
(`../counts/counts.json`, `selected_not_yet_labelled`). The rule is as it
stands; if a later check of the labels leads to a change of the rule, labels
are redone.

## Reports of the added companies

Added on 22 November 2026, with the steps in
`scripts/run_case3_reports_chain.sh`. The table was rebuilt with the
reports of every company in use; the read guard leaves out reports of
sealed and ineligible companies and the files an earlier file-level
hold-out set aside. Report passages went from 122,998 to 394,508. The
labelling design selected 14,547 further passages; they were labelled in
one run with no failed request, using 4,157,011 input and 694,055 output
tokens (`../labels/run_design_gpt-6.1-terra_low_20261122T083201.json`). No
selected passage is left unlabelled (`../counts/counts.json`,
`selected_not_yet_labelled`). Counts, the record of topic counts and the
placement on the map of 430 companies were then run again.

The parse and the table were run from a working tree one commit ahead of
the commit their record files name: the commit that adds this folder.

## Commands

```
python scripts/run_case3_extension.py company-set
python scripts/run_case3_extension.py parse --check-first 3
python scripts/run_case3_extension.py parse
python scripts/run_case3_rebuild.py table --extended
python scripts/run_case3_rebuild.py label --select design --limit 2000
python scripts/run_case3_rebuild.py table --extended --all-reports
```
