# Environmental vocabulary list: pilot

This pilot tests whether the steps for building the
environmental vocabulary list work, before a full run is planned. No number here
goes into the chapter.

Plan: `docs/2026-11-22-environmental-language-measures-plan.md`.
Script: `scripts/run_env_lexicon_pilot.py`. Tests: `tests/test_env_lexicon_pilot.py`.

## Why

The case-3 counts of "climate statements" use a label rule that codes only talk
naming climate change. Pollution rules, coal ash, water, efficiency programmes and
attacks on environmental rules fall outside it, and the word lists that chose
which passages were labelled (`cp-keywords-v1`, `c3-wide-v1`) were built around
climate and energy. The goal is one vocabulary list, grouped into concept
families, that finds environmental talk of every kind and framing (positive,
negative, neutral) across 2013 to 2026, for presidents and companies, and a
measure of how much more text it finds than the current lists.

## Steps run

1. **Sample** (`sample`). 120 passages from the case-3 passage table: six sources
   (presidential spoken and written; call prepared remarks, answers and analyst
   questions; reports) by four terms, five passages each: two labelled climate,
   two labelled other environment, one labelled energy only, all with the
   statement central or a distinct part. In each cell one passage of each label
   kind comes from passages no current list found, where one exists (49 of 120).
   Order by salted SHA-256 with seed position 55 of `rr-analysis-v2`
   (`seeds/analysis_seed_manifest_v2.json` on the case-3 branch; positions up
   to 47 are used there and 48 to 54 are left for it). Labels: case-3
   production labels, rule `c3-relevance-v2.1`. Ids: `sample_ids.csv`.
2. **Claude, from knowledge** (inline, no data): `lists/claude_knowledge_inline.json`,
   19 families, 494 terms. Written and committed before the sample was read.
   Earlier the same day, about 20 Obama-era call passages had been read in a check
   of how old wording was labelled, so this pass is not fully naive.
3. **Claude, backwards from the sample** (inline): `lists/claude_backwards_inline.json`,
   19 families, 363 terms. Written and committed before any GPT list was read.
   One malformed era field was fixed in a later commit, also before any GPT list
   was read (commit message records the earlier hash).
4. **GPT-6.2-sol, from knowledge** (high reasoning effort, one request):
   `lists/gpt_knowledge_*.json`, 34 families, 493 terms; run record in `runs/`.
5. **GPT-6.2-sol, backwards from the sample** (high effort, one request, the same
   120 passages, shown without labels): `lists/gpt_backwards_*.json`, 23 families,
   286 terms; run record in `runs/`. GPT and Claude never saw each other's lists.
6. **Corpus check** (`check`): every list counted over all 2,095,772 passages.
7. **Noisy-term screen** (`screen`): how often each term's matches among already
   labelled passages are on subject; coverage recounted without broad terms.

Tokens: the two GPT requests used about 34,700 prompt and 51,300 output tokens
in total (records in `runs/`), about 5 minutes each.

## Files

Committed here (no passage text):

| File | What |
|---|---|
| `sample_ids.csv` | the 120 sampled passage ids, source, term, year, label kind, route |
| `lists/*.json` | the four lists (families, terms, where and when used, false senses, notes) |
| `runs/*.json` | GPT run records: model reported, effort, tokens, time, prompt hash, code commit |
| `check/families.csv` | passages each family matches, and how many of those no current list found |
| `check/coverage_by_group_term_year.csv` | coverage of all four lists together against the current lists, by source, term and year |
| `check/coverage_by_group_term.csv` | the same by source and term |
| `check/lists_against_each_other.csv` | passages each list finds that the others do not |
| `check/no_route_labelled_by_hit.csv` | among labelled passages no current list found (a random draw of that route), the share on subject, for passages the new lists match and do not match |
| `check/terms_in_eighth_sample.csv` | hits per term on a fixed random eighth of passages |
| `check/term_screen.csv` | per term: labelled matches, share on subject, screen result |
| `check/coverage_specific_*.csv` | coverage recounted with broad terms removed |
| `check/record.json` | list hashes, passage counts, seed position, code commit |

Local only (`$REAP_DATA/env_lexicon/pilot/`): `sample.jsonl` (passage text),
GPT raw replies (`*.raw.json`, which quote passages), logs.

## Definitions in the coverage tables

- `current_keyword`: passages matching the first-build list `cp-keywords-v1`.
- `current_candidates`: passages found by any current route (that list, the wider
  list `c3-wide-v1`, or being next to a match). These are the passages the case-3
  labelling design labels in full or in part; the rest were labelled only by a
  small random share.
- `new_list`: passages any of the four new lists matches.
- `new_only`: matched by a new list and by no current route: text the current
  design could reach only through its random share.
- `union`: either.

Matching is on passage text only, not the 60 words of context before it.
