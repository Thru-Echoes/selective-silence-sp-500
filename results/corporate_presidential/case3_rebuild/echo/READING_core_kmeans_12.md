# Echo test, read for the chapter's map and cut

This reads the echo test on the chapter's map `env_pres_unit_core_centred` against a rule fixed in advance.

**The question:** does company environmental language move toward the sitting president's
environmental language?

**The two measures:**
- **Lean:** closeness to Trump-term map passages minus closeness to Obama- and Biden-term map
  passages. It does not depend on the cut.
- **Cluster lean:** the Trump-term share of a passage's cluster minus that share over the whole
  map. Here it uses the chapter's 12-cluster k-means cut.

**Sources:**
- `env_pres_unit_core_centred__rule_now/` for the contrasts, lean by term, within-company lean
  and cluster lean at 12 clusters;
- `env_pres_unit_core_centred/` for the added timing check and the nearest-term table.

The echo test treats the company control passages as its negative control, as planned. They are
not mixed into the company sets.

## The reading rule, item by item

**1. Positive control: passes.** Presidential passages not in the map lean toward their own
administration (`contrasts.csv`):
- speech: 0.14745 [0.13653, 0.15897];
- written text: 0.09202 [0.07025, 0.11253].

So the measure can see an echo.

**2. Company contrast above zero: passes for calls, borderline for reports.** Trump terms minus
Obama and Biden terms, lean (`contrasts.csv`):

| Source | Contrast | Interval |
|---|---|---|
| Management answers | 0.01595 | [0.00539, 0.02698] |
| Prepared remarks | 0.00813 | [0.00221, 0.01391] |
| Analysts' questions | 0.01251 | [0.00168, 0.02377] |
| Company speech (prepared remarks and answers) | 0.0114 | [0.00458, 0.01803] |
| Reports | 0.00242 | [−0.00012, 0.00479] |
| Reports, dated by publication | 0.00355 | [0.00088, 0.00611] |

**3. Larger than the negative control: passes for calls.** Off-subject company speech: −0.00105
[−0.00602, 0.0037].

**4. The four terms alternate: fails.** Company speech lean by term (`lean_by_term.csv`):

| Obama | Trump I | Biden | Trump II |
|---|---|---|---|
| 0.01043 | 0.00134 | −0.01628 | −0.00323 |

- **Shape:** Trump I is not above Obama. Within companies (`within_company.csv`) the shape is
  the same: Obama 0.01482, Trump I 0.0077, Biden −0.00811, Trump II −0.00146.
- **Cluster lean at 12 clusters** (`cluster_lean_by_term.csv`) has the same shape: Obama
  0.11858, Trump I 0.02673, Biden −0.10293, Trump II −0.00351.

**Verdict under the rule fixed in advance: no echo.** The positive contrast comes from a dip
under Biden, not from an alternating pattern. A dip in one term is what the plan says not to read
as an echo.

## What the dip is (timing check, added after the first reading)

**Biden-term company language sits close to Biden's own environmental language.**
- Company speech under Biden leans toward Biden-term over Obama-term presidential passages more
  than company speech under Obama does: Democratic timing lean 0.005 [0.00079, 0.00907]
  (`timing_contrasts.csv`).
- The off-subject controls show no such shift: 0.00119 [−0.0034, 0.00621].
- In the nearest-term table (`nearest_term.csv`), Biden-term company speech is nearest to
  Biden-term presidential passages in 0.3865 of cases, the largest share for any term.

**Trump II-term company language does not move toward Trump II's.**
- The Republican timing lean of company speech is −0.00108 [−0.00545, 0.00329].
- Trump II-term company speech is nearest to Trump II-term presidential passages in only 0.1787
  of cases, and nearest to Trump I-term passages in 0.3339.

## Reading for the chapter

- **Under Biden:** company environmental talk on calls shares the vocabulary of the sitting
  administration. The clean-energy investment cluster (Biden's tax-credit, electric-vehicle and
  jobs language) draws the most company passages, and Biden-term company speech is closest to
  Biden-term presidential speech.
- **Under Trump II:** companies do not take up the president's environmental language. Their
  lean moves back toward where it stood under Trump I.
- **Retreat, not echo:** combined with the hand codes (the ESG label and climate words fall in
  calls under Trump II), the pattern is a retreat from the previous administration's vocabulary.
  It is not a turn toward the new administration's vocabulary.
- **Timing is not party:** the Democratic timing lean shows companies sharing the language of
  the years they speak in, which includes the laws and events of those years. That is shared
  timing, not partisanship as such.
- **Limits:**
  - These are associations in passage similarity.
  - The effects are small in absolute terms: lean differences near 0.01 against a positive
    control of 0.147.
  - Reports move little.
