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

## Build v3 (`input_pool_v3`)

Rebuilt with rule `cp-clean-v3` (`scripts/call_pilot/clean.py`), which fixes
defects of v1 found by scanning every v1 pool passage:

- Presidential speaker turns: period-style speaker labels ("Prime Minister
  Renzi. Thank you...") and bracketed notes that hand the floor to someone
  ("[At this point, Prime Minister Renzi spoke in English as follows.]") now
  end the president's turn, so other speakers' words are no longer kept as
  presidential. A label counts only with evidence, since presidents often
  name people at the start of a sentence; v1's false colon labels
  ("Remember:", "FEMA:") no longer drop presidential speech.
- Presidential text: the Presidency Project page text ("About Search", the
  citation line and footer), editorial subject headings of news
  conferences, and every square-bracket note are removed.
- Both sources: the notes v1 missed ("[ Laughter ]", "[ph]", inline time
  stamps, "[Author ID1: ...]" edit stamps, "[Multiple Speakers]", "(?)").

Passage ids follow the same scheme as v1, so a passage whose turn and text
are unchanged keeps its id.
