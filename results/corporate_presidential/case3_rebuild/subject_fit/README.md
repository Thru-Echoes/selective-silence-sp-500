# Placement check: neighbour rule or projection head?

One of the four human checks of the map. The folder and
script keep their code name, `subject_fit`.


The question: when the neighbour rule and REAP's projection head put a company passage in
different clusters of the 12-cluster k-means cut (core map), which cluster fits the passage's
subject? Built by `scripts/get_case3_subject_fit.py`.

## Human result (two readings by one person, without the key)

From `human_result.json`. The codes are in `human_reading_1_subject_only.csv` and
`human_reading_2_form_counts.csv`; the filled workbook holds passage text and stays local.

| Reading | Neighbour rule's cluster better | Head's cluster better | Same | Neighbour share of decisive items [95%] |
|---|---|---|---|---|
| Human, subject only | 54 | 51 | 95 | 0.514 [0.42, 0.608] |
| Human, form counts too | 67 | 68 | 65 | 0.496 [0.413, 0.58] |
| Claude (not blind to the clusters) | 72 | 48 | 80 | 0.6 [0.511, 0.683] |

**What the human readings show:**
- **No winner on subject.**
  - On subject alone, the two rules are even (sign test p 0.8454).
  - For both rules the proposed cluster rarely fits the passage's subject. A cluster fits the
    exact subject in 0.015 of items for the neighbour rule and 0.01 for the head, and fits
    neither the subject nor the broad area in 0.63 and 0.635.
  - Claude's lean toward the neighbour rule did not hold with a reader who did not know the
    clusters.
- **Each rule matches a different kind of form.** Counting form matches, the rules are still
  even overall, but their form matches differ (`form_matches_in_reading_2`):
  - the head's are the cluster of presidential spoken remarks on disasters (G03, 45 of 51);
  - the neighbour rule's are the unscripted-talk cluster for analysts' questions and answers
    (G05, 39 of 48) and the federal legal-wording cluster for reports (G01, 8).
  - **Reading:** the head places company speech by the fact that it is speech. The neighbour
    rule places by the finer kind of text.
- **Agreement:** the two readings agree on the preferred rule at kappa 0.776.

**The defence of the placement rule** (used in chapter 2; no further human round is planned):
- **Primary rule:** the chapter uses the neighbour rule. On held-out map passages at the 12
  clusters it places 0.9255 in their own cluster, against 0.8399 for REAP's head, and it still
  leads when both use the same vote (`../head/env_pres_unit_core_centred/heldout_k12.json`).
- **Subject fit:** the human check finds no subject advantage for either rule on company text.
  Both place company passages largely by register, so the choice does not rest on a claim that
  one rule finds company subjects better.
- **Head:** reported in the supplement as REAP's out-of-sample step, tested on this map.

**Sample:** 200 placed out-of-sample company passages where the two rules disagree, 50 from
each source, seed 20261128. The seeded draw let in 24 company control passages, which are
threshold-setting near-miss and unrelated text rather than company environmental language. Each
was replaced by a random out-of-sample passage from the same source, keeping its item id and
A/B order (`replaced_control_items.csv`).

**What the reader sees:**
- the passage's first 100 words and its two candidate clusters as A and B, in a random order
  per item;
- each cluster under a neutral name (G01 to G12), described only by its distinctive words and
  five random presidential passages.

**What the reader codes:**
- each option's fit: subject, broad subject, form only or neither;
- which option fits better.

**Files here:**
- `sample_ids.csv`: the items;
- `key.csv`: which letter is which rule; never shown to a reader;
- `card_key.csv`: which card is which cluster;
- `claude_codes.txt`: Claude's codes, one line per item;
- `result.json`: the shares per reader.

The workbooks hold passage text and stay local:
- `placement_check_200.xlsx` for a human reader;
- `placement_check_200_claude.xlsx` with Claude's answers.

## Claude's reading (`result.json`), kept for the record

**Overall:** of the 200 items, the neighbour rule's cluster fits better in 0.36, the head's in
0.24, and neither better in 0.4.

| Source | Neighbour better | Head better | Same |
|---|---|---|---|
| Prepared remarks | 0.26 | 0.24 | 0.5 |
| Management answers | 0.34 | 0.24 | 0.42 |
| Analysts' questions | 0.4 | 0.24 | 0.36 |
| Reports | 0.44 | 0.24 | 0.32 |

**Fit grades:**
- **Neighbour rule's cluster:** subject 0.05, broad subject 0.41, form only 0.065, neither
  0.475.
- **Head's cluster:** subject 0.045, broad subject 0.33, form only 0.0, neither 0.625.

**Reading:**
- **Direction:** where the rules disagree, the neighbour rule's cluster fits somewhat more
  often (72 against 48 items). The difference is clearest in reports.
- **Not decisive:** a sign test on those items gives p 0.035, but it ignores that items from one
  company are not independent, and the reader is not a neutral party.
- **Weak fits for both rules:** in about half the items neither cluster fits the passage's
  subject. This can reflect slight environmental content, company topics the presidential map
  lacks, the first-100-words cut, or the cards.

## Limits

- **Claude is not a blind reader in the full sense.** It wrote the cluster descriptions in
  `cut_exploration/README.md` and knew that the head tends to pick the large clean-energy and
  disaster clusters. It did not open the key while coding, and A/B order was random, but it could
  sometimes guess which option came from which rule.
- **The human reading is the test that counts.** Compare a filled `placement_check_200.xlsx` with
  `python scripts/get_case3_subject_fit.py compare <filled.xlsx> <placement_check_200_claude.xlsx>`, which also
  reports agreement between the two readers.
