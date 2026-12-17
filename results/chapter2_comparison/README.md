# Where a placed source sits beside its reference, and whether that repeats

For dissertation Chapter 2 (items F and G of `docs/2026-11-25-chapter2-additions-plan.md`).
Built by `scripts/get_chapter2_comparison.py`. No passage text is stored here.

The chapter asks three things of a group whose words are placed on a reference map: where they
sit, which fall outside, and which parts of the conversation the group leaves unsaid. These
tables measure the first and third with three measures that need no cutoff:

- the share of placed passages in the two topics that receive the most;
- the number of topics that receive none, and the share of the reference they hold;
- the total variation distance between the reference's shares and the placed source's shares
  over topics (0 when the two are spread alike, 1 when they share no topic).

## Files

| File | What it holds | Mark |
|---|---|---|
| `ai_art_by_seed_set.csv`, `ai_art_between_sets.csv` | AI-art artist probes and style-matched public passages on the maps of seed sets A, B, C, and the agreement between sets of where the same probes land | chapter benchmark pipeline |
| `case3_by_seed_set.csv`, `case3_between_sets.csv`, `case3_matched_shares_fixed_12.csv`, `case3_placements_by_seed_set.csv.gz` | Company passages placed by the case's own vote on the chapter's map and on the maps of seed sets A, B, C, at each set's rule K and at K 12 | the chapter's refit comparison |
| `where_words_sit_case3.csv` | Each of the chapter's 12 clusters: its share of the reference, and its share of the 11,218 company passages under the vote and under the projection head, with 95% intervals from 2,000 resamples of whole companies; by venue and term under the vote | the chapter's cluster table |
| `three_cases_summary.csv` | The three measures for the three cases in one table | as marked per row |

## How to read them

- The AI-art rows use the benchmark's pipeline: REAP's default head and K by the rule. They are
  not the paper's values (the paper used its own head and 20 topics, and reports 94.9% of probes
  in two topics and 15 topics with no probe).
- For the third case the vote is re-run on each rebuilt map. The projection head is not retrained
  on rebuilt maps: the case reports the vote and sets the head beside it on the chapter's map.
- A statement about where company language sits counts only where both placement rules give it.
- The tables describe where words fall. They make no claim about why, or about power.

## What the third-case table shows, read once from `where_words_sit_case3.csv`

- Under both rules, company language takes more than its reference share of clusters 0 and 2
  (rows `cluster` 0 and 2: `direction_vote` and `direction_head` both `above`).
- Under both rules, it takes less than its reference share of clusters 3, 4, 6, 7, 9, 10 and 11
  (both directions `below`).
- For clusters 1, 5 and 8 the direction depends on the placement rule (`rules_agree` false).
