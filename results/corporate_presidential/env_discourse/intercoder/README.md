# Passage codes: second-coder check (check 1)

The second coder's codes for the 208-passage sample are back. Oliver reports that a human coded
them independently. The filled workbook holds passage text, so it stays local. Its SHA-256 is in
`human_vs_claude_outcomes.json`.

**Files:**
- `sample_ids.csv`: the 208 passages, 13 per term-by-venue cell.
- `human_codes.csv`: the human codes, with no text.
- `agreement_human_vs_v12.json`: agreement and kappa per field against Claude's final codes
  (`inline/codes_v12.csv`, the first pass with eight fields re-coded under v1.2).
- `agreement_human_vs_first_pass.json`: the same against Claude's first-pass codes.
- `human_vs_claude_outcomes.json`: agreement on the 0/1 outcomes the findings use, each coder's
  share, and the env_role cross-table.
- `human_vs_claude_by_venue_term.csv`: each coder's shares by venue and term.

## Agreement per field (kappa)

| Field | Against the final v1.2 codes | Against the first pass |
|---|---|---|
| env_role | 0.739 | 0.442 |
| specificity | 0.852 | 0.586 |
| verifiability | 0.959 | 0.959 |
| agency | 0.707 | 0.612 |
| climate_vocabulary | 0.704 | 0.704 |
| label | 0.887 | 0.887 |
| policy_reference | 0.918 | 0.697 |
| tone | 0.763 | 0.763 |
| claim_cues | 0.851 | 0.555 |
| recast_as_efficiency | 0.703 | 0.346 |

**Reading:**
- **Every field reaches the provisional reporting level.** Against the final codes every kappa is
  at or above 0.7, the level set provisionally for reporting a field as a finding.
- **The human backs the re-code.** On the eight re-coded fields the human agrees far more with the
  v1.2 re-code than with the first pass (env_role 0.739 against 0.442). The re-code repaired the
  drift; it did not just change it. The fields that were not re-coded (verifiability, climate
  vocabulary, label, tone) agree equally with both, as they should.

## Agreement on the outcomes used in the findings

From `human_vs_claude_outcomes.json`:

| Outcome | Kappa | Human share | Claude share |
|---|---|---|---|
| label | 0.891 | 0.293 | 0.25 |
| climate_or_carbon | 0.797 | 0.197 | 0.183 |
| explicit_climate | 0.724 | 0.043 | 0.048 |
| central | 0.739 | 0.308 | 0.399 |
| passing_or_boilerplate | 0.723 | 0.514 | 0.404 |
| policy_reference | 0.918 | 0.288 | 0.293 |
| any_anchor | 0.957 | 0.135 | 0.125 |
| promotional | 0.786 | 0.375 | 0.298 |
| claim_cue | 0.87 | 0.111 | 0.096 |
| recast_as_efficiency | 0.703 | 0.072 | 0.048 |

## One systematic difference: centrality on calls

- **Where it is:** the human codes fewer call passages as central and more as passing.
- **How big:** across the four terms, the human's central share is 0.154 to 0.231 against
  Claude's 0.231 to 0.385 (`human_vs_claude_by_venue_term.csv`). On reports the two agree
  almost exactly.
- **Where the disagreements fall:** 20 of the 208 passages are central for Claude and passing for
  the human (`human_vs_claude_outcomes.json`).
- **Consequence:** this is a difference of level more than of direction. Claude's centrality
  shares on calls are likely too high, and the human reading is stricter about when the
  environment is the main subject of a call passage.
- **Term patterns:** the cells hold 39 call passages each, so the comparison is descriptive. For
  the label and climate words the two coders show the same direction from Biden to Trump II.
  For centrality the human shows a smaller change than Claude, consistent with the regression
  finding that centrality falls clearly only in prepared remarks.
