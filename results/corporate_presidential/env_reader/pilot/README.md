# Reader pilot: coding environmental and energy statements by concept

This pilot tests whether language-model readers,
working from a concept codebook rather than a word list, code presidential and
company text consistently enough to build on. No number here goes into the
chapter.

Script: `scripts/run_env_reader_pilot.py`. Codebook: `scripts/env_codebook.py`
(`env-concepts-v1`). Related: the vocabulary pilot in
`results/corporate_presidential/env_lexicon/pilot/`, whose four word lists set
the sampling strata here.

## Why a reader pilot

The vocabulary pilot showed that a word list alone cannot carry this measure:
some passages are on subject only through the words before them, the same
wording serves opposite stances, short acronyms (ELG, CCR, RIN, ZEC) have
unrelated senses, and some report text is not English or is broken by
extraction. Four independently built lists agreed on only 241 of more than
1,300 terms. The alternative tested here is to have readers decide, per
passage, what it says.

## Codebook (`env-concepts-v1`)

Per passage, read with the 60 words before it:

- `environmental`: a statement about environmental impact (effects of human
  activity on the natural environment and the response to them), or about
  environmental protection, rules or the movements for and against them.
  Statements against protection count.
- `subtopics`: climate, air, water, waste_toxics_cleanup, land_nature,
  regulation_compliance, efficiency, sustainability_esg.
- `energy`: a statement about energy as a system or business.
- `stance`: pro_environmental, neutral, non_environmental_framing,
  anti_environmental, none.
- `concept` (reader's own words), `outside_codebook` (a concept the codebook has
  no place for), `uses_context`, `evidence` (exact words, at most 15).
- Per batch, `codebook_feedback`: concepts missing, categories to remove or
  merge, definitions that were unclear.

## Design

1. **Sample** (`sample`, seed position 56 of `rr-analysis-v2`). For every source
   group (presidential spoken and written; call prepared remarks, answers and
   analyst questions; reports) and every calendar year with text (reports 2015
   to 2025; the rest 2013 to 2026): three passages drawn at random from those
   any word list matches (the four vocabulary-pilot lists, or a current case-3
   route) and three from the rest. 486 passages in all. Ids:
   `sample_ids.csv` (with stratum and reader).
2. **Split.** Within each cell the six are divided between two readers by
   salted-hash order, alternating which reader starts: GPT-terra codes 244,
   Claude codes 242. The halves do not overlap.
3. **First readers.**
   - GPT-terra (`gpt-6.1-terra`, low effort), 30 passages per request:
     `codes_terra.csv`, `feedback_terra.json`, `runs/terra.json`.
   - Claude, inline in the working session, from the same codebook text:
     `codes_claude.csv`, `feedback_claude.json`, `runs/claude.json`. Claude's
     codes were written in chunks and fixed (sha256 in `runs/claude.json` and
     the commit message) before any GPT code was read. The same commit also
     carried the terra codes, which had finished by then but had not been
     opened.
4. **Check reader** (`gpt sol`). GPT-6.2-sol (high effort) codes a check sample
   drawn from both halves without seeing their codes: per source group and per
   half, four passages the first reader coded on subject and four others
   (96 in all). Ids: `check_sample_ids.csv`. Codes: `codes_sol.csv`.
5. **Compare** (`compare`): `agreement.json` (each first reader against the
   check reader, overall and by source), `disagreements.csv`,
   `first_readers_by_group_stratum.csv`, and `codebook_feedback.csv` (every
   reader's notes on missing concepts, parts to remove or merge, unclear
   definitions, and per-passage concepts outside the codebook). Whether a
   further review round is needed is decided by the researcher.

Committed codes leave out the evidence quotes, which copy company text; full
codes, the sample text and raw replies are kept in `$REAP_DATA/env_reader/pilot/`.

## Sampling weights

Each cell draws equal numbers from two strata of very different size, so
shares from this sample are not shares of the corpus. The stratum sizes per
source and year come from the vocabulary pilot's coverage counts
(`current_candidates` and `new_list`); any estimate for the corpus has to
weight by them.

## Round 2 (codebook `env-concepts-v2`)

Folder `round2/`, same layout. Seed position 57; round-1 passages excluded. Per
source group and year: two matched passages and one unmatched (243 in all;
GPT-terra 122, Claude 121). Check sample: per source group and per half, three
passages the first reader coded on subject and two others (60). GPT requests
log cached prompt tokens, response ids and prompt and reply hashes; every raw
reply is kept locally under `$REAP_DATA/env_reader/pilot/round2/raw/`.

One Claude evidence quote (c118) does not match the passage exactly, most
likely a typographic apostrophe; the run record counts it and the code is left
as written.

Prompt caching: a probe of two identical requests showed gpt-6.1-terra caches
the codebook prefix (1,535 of 1,538 prompt tokens on the second call), but the
round-2 runs, with only 2 to 4 requests each, reported no cached tokens. The
codebook is about 1,500 of about 10,000 prompt tokens in a 40-passage request,
so caching can cut input cost by at most about 15%.

## Round 3 (codebook `env-concepts-v3`)

Folder `round3/`. Seed position 58; rounds 1 and 2 excluded. Two matched
passages per source group and year (162; GPT-terra 81, Claude 81); no
unmatched passages, since rounds 1 and 2 already put environmental statements
in unmatched text at 1 of 324. Check sample 60. v3 applies the researcher's
rule decisions: clean and renewable energy count as climate and energy;
descriptions in protective documents are pro-environmental; a
`reference_only` flag marks named orders or programs a passage acts on;
industrial accidents count only with a stated release; ordinary waste and
water business is not environmental.

One terra batch failed validation and was asked again; the repeated request
had 11,320 of 11,323 prompt tokens served from the prompt cache.
