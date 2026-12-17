# Passage pool of the frozen REAP input (100 companies)

EXPLORATORY until the protocol amendment is approved. Driver:
`scripts/run_call_pilot.py input-pool`. Plan:
`docs/2026-11-19-overnight-run-plan.md`.

Keyword-matched passages (`cp-keywords-v1`, chunking rule `cp-chunk-v1`)
cut from cleaned speech only (`cp-clean-v1`: stage directions,
transcription notes, time stamps and editorial notes removed; spoken words
kept), so that every keyword comes from an eligible speaker and no passage
crosses a speaker turn:

- Calls: management prepared remarks, management answers and analyst
  questions of the chosen version of each call event of the 100 companies
  (`../p1_parse`).
- Presidential: the president's own turns in explore-side spoken White
  House documents: turns labelled "THE PRESIDENT" or with the sitting
  president's name; reporters, interviewers, guests and editorial notes are
  left out; documents with no speaker labels are one speaker's remarks and
  kept whole. `white_house_speakers.csv` gives, per document, labelled and
  kept turns and the characters kept and left out.

`pool.csv.gz` lists every passage with its dataset, company, stratum, date
or year, term, words, keywords and text hash; the text is kept outside the
repository (hash in `bundle.json`). The relevance filter (`../relevance`)
is applied next.
