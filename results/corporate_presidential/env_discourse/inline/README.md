# Hand coding of company environmental passages (env-discourse-v1.1)

**EXPLORATORY.** One coder, no second-coder reliability check yet, small cells. Every number
below is in `shares.json` in this folder, written by `scripts/get_env_discourse_inline.py`.

## What was coded

2313 company environmental passages from the case-3 placement pools, each coded on the angles of
codebook `env-discourse-v1.1` (`scripts/env_discourse.py`): how central the environment is,
specificity, anchors (external standard, assurance, own metric), time frame, framing, hedging,
agency, climate vocabulary, the ESG and sustainability labels, policy references and stance,
fossil framing, promotional cues, trade-offs, environment recast as efficiency or cost, and what
analysts ask.

The coder (an AI model, working by hand without any API) saw only the source type and the first
100 words of each passage: no term, company or cluster. Some passages had appeared earlier in
cluster reading packs that showed their term; `shares.json` counts them by stratum.

| Stratum | Passages | Drawn from |
|---|---|---|
| Source by term | 96 | 6 per source and term, core map's pool |
| Biden and Trump II calls | 96 | 16 per call source and term |
| Obama and Trump I calls | 96 | 16 per call source and term (the Obama question pool holds 21) |
| Reports by term | 192 | three draws of 16 per term |
| Trump I and Trump II calls | 67 | 12 per call source and term (fewer where the pool is short) |
| Prepared remarks by term | 64 | 16 per term |
| Obama and Biden calls | 65 | 12 per call source and term (5 Obama questions were left in the pool) |
| Passing-mention clusters by term | 64 | reports and prepared remarks placed in the all-units map's passing-mention clusters, 8 per source and term |
| Cheap-talk contrast | 32 | reports and prepared remarks placed in passing-mention clusters or in other clusters, 8 per source and stratum |

## What the codes show

**Passing-mention clusters hold cheap-talk-like company language.** Report and prepared-remarks
passages placed in the all-units map's passing-mention clusters treat the environment as central
in 0.375 of cases, against 0.938 for those placed elsewhere (16 each). In prepared remarks placed
there, promotional tone runs from 0.75 to 1.0 in every term and no passage cites an anchor; what
changes over time is the label (ESG or sustainability), which is absent under Obama. The share of
placed call passages that land in these clusters rises from the Obama term to the later terms
(`case3_rebuild/placement/env_pres_unit_centred/passing_share_by_term.csv`); report passages stay
between 0.140 and 0.191 in every term.

**Earnings calls: labels and carbon words peak under Biden and fall back under Trump II.** Call
passages by term, from the random strata only (`stats/term_shares.csv`; prepared remarks, answers
and questions weighted equally):

| | Obama (206) | Trump I (430) | Biden (719) | Trump II (310) |
|---|---|---|---|---|
| Environment central | 0.439 | 0.579 | 0.493 | 0.454 |
| Passing or boilerplate | 0.505 | 0.355 | 0.398 | 0.461 |
| Explicit climate words | 0.004 | 0.033 | 0.053 | 0.019 |
| Climate or carbon words | 0.075 | 0.135 | 0.232 | 0.121 |
| ESG or sustainability label | 0.041 | 0.193 | 0.285 | 0.162 |
| Policy reference | 0.388 | 0.365 | 0.252 | 0.337 |
| Any anchor | 0.015 | 0.026 | 0.029 | 0.025 |
| Promotional tone | 0.140 | 0.258 | 0.311 | 0.245 |
| Recast as efficiency or cost (not reliable, see below) | 0.120 | 0.075 | 0.043 | 0.182 |

Climate and carbon words and the ESG and sustainability labels rise from Obama to Biden and fall
under Trump II. The rows for how central the environment is and for passing mentions are affected
by drift in the coding over the work (see **Coding drift** under Statistics) and should be read
from the within-stratum comparisons there, not from this table. Obama-era call language leans on
regulation (coal ash, mercury and air rules, the Clean Power Plan) with almost no climate words.

**Prepared remarks carry the label most clearly.** In prepared remarks, the part of a call that
management scripts, the ESG or sustainability label appears in 0.076 of passages under Obama,
0.288 under Trump I, 0.381 under Biden and 0.187 under Trump II. Promotional tone follows the
same arc (0.283, 0.557, 0.649, 0.509), while anchors stay rare in every term
(0.033 to 0.078).

**The recast row is not reliable.** A later blind re-code of 64 call passages (16 per term,
`self_check_c1c.json`) agrees with the first codes on recast as efficiency no better than chance
(kappa 0.053); 12 of its 14 disagreements are passages first coded as recast. The codebook's
definition does not settle whether an environmental business line described in cost or sales
terms counts, and the first coding counted many of them. The Obama and Biden call batch coded after these
checks applied the narrower reading, which adds a batch difference to this row. The Trump II recast share should not be
read as a finding until the definition is sharpened and the field re-coded. On the same 64
passages the label agrees fully (kappa 1.000), and the gap in passing mentions between Biden and
Trump II calls appears in both codings.

**Reports do not show the same turn.** Report passages by term, random strata only:

| | Obama (138) | Trump I (138) | Biden (138) | Trump II (138) |
|---|---|---|---|---|
| Environment central | 0.717 | 0.630 | 0.616 | 0.674 |
| Passing or boilerplate | 0.138 | 0.254 | 0.261 | 0.181 |
| Explicit climate words | 0.094 | 0.138 | 0.152 | 0.167 |
| Climate or carbon words | 0.246 | 0.355 | 0.391 | 0.435 |
| ESG or sustainability label | 0.370 | 0.471 | 0.377 | 0.464 |
| Policy reference | 0.152 | 0.130 | 0.130 | 0.159 |
| Any anchor | 0.391 | 0.333 | 0.370 | 0.391 |
| Promotional tone | 0.362 | 0.428 | 0.449 | 0.312 |
| Recast as efficiency or cost (not reliable, see below) | 0.007 | 0.022 | 0.022 | 0.036 |

Climate and carbon words, the label and anchors do not fall under Trump II in reports; anchors
are highest there (0.391). The reframing seen in calls is not visible in written
disclosures in this sample, though no report difference between terms is significant yet.

## Statistics

`scripts/get_env_discourse_stats.py` writes the tables in `stats/` (record in `stats/stats.json`).
Intervals are 95% percentile intervals from a company bootstrap (2000 replicates, seed
20261124): companies are resampled with all their passages, so passages from one company
do not count as independent. P-values are two-sided bootstrap p-values, Holm-adjusted across the
10 outcomes within each source and contrast. Passages drawn because of their cluster
placement are left out; 2217 of 2313 passages from 294 companies remain. "Calls" weights prepared
remarks, answers and questions equally. Every out-of-sample call passage in the core map's
placement pool is coded.

**Coding drift.** The coder marked the environment as passing more often late in the work than early.
A blind re-code of 40 call passages from the first batches, made after more than 1,600 further
passages (`self_check_c1d.json`), agrees on how central the environment is in 0.725 of passages (kappa
0.599), and 10 of its 11 disagreements move toward passing or boilerplate. The label (kappa
0.914), climate vocabulary (kappa 0.813) and tone (kappa 0.951) stay stable. The same drift shows in
`stats/call_shares_by_coding_phase.csv`: Biden call passages in the early random strata are passing
or boilerplate in 0.263 of cases, those in the Biden census coded last in 0.527. Pooled term
shares for centrality and passing mentions therefore mix the term with the time of coding.

**Comparisons within strata.** Each stratum was coded in one stretch, so comparing terms inside a
stratum removes the drift between stretches. `stats/term_contrasts_within_stratum.csv` gives the
passage-weighted mean difference over the strata that hold both terms, with the number of strata
pointing the same way:

| Contrast (calls) | Label | Climate or carbon words | Environment central | Passing or boilerplate |
|---|---|---|---|---|
| Obama to Trump I | +0.155 (5/5) | +0.093 (5/5) | +0.135 (4/5) | -0.160 (5/5) |
| Trump I to Biden | +0.040 (3/3) | +0.037 (2/3) | -0.064 (1/3) | +0.015 (2/3) |
| Biden to Trump II | -0.125 (4/5) | -0.123 (4/5) | -0.172 (5/5) | +0.191 (4/5) |
| Trump I to Trump II | -0.069 (3/4) | -0.077 (3/4) | -0.213 (4/4) | +0.185 (3/4) |

Within strata, Trump II calls use the label and climate or carbon words less than Biden calls,
treat the environment as central less often and mention it in passing more often; against Trump I,
the drop in centrality and the rise in passing mentions are as large while label and climate words
move less.

**Pooled tests on the stable fields.** For the label and climate vocabulary, which the re-codes show
to be stable, the pooled company-bootstrap contrasts from Biden to Trump II are: label
-0.123 [-0.204, -0.048], Holm p < 0.001; climate or carbon words -0.111 [-0.173, -0.047], Holm p < 0.001. In prepared remarks
the label changes by -0.194 [-0.280, -0.110], Holm p < 0.001. Among the 86 companies coded in both terms
(`within_company.csv`), the label fell in 34 and rose in 19 (sign test p 0.053) and climate or
carbon words fell in 32 and rose in 18 (p 0.065); the late Biden census weighs on these company
comparisons too.

**Reports show no significant change between terms** (138 passages per term); the smallest
adjusted p for a report contrast is 0.140.

**Spoken and written language diverge under Trump II on the label.** `stats/calls_vs_reports.csv` tests the
difference in differences: the change between terms in calls minus the change in reports, with
companies resampled once for both. From Biden to Trump II, calls lose the label by more than
reports do (-0.209 [-0.350, -0.069], adjusted p 0.030); the difference for climate or carbon words
points the same way (-0.155 [-0.299, -0.013], adjusted p 0.261). In reports, climate or carbon words keep rising
across terms (0.246, 0.355, 0.391, 0.435); within companies coded in both the Obama and Biden
terms they rose in 32 companies and fell in 15 (sign test p 0.019).

Limits: one coder; recast is unreliable and should not be read; the p-values describe sampling
variation across companies, not coder error, which the re-code checks put at kappa 0.588 to 0.679
for how central the environment is and 0.895 to 1.000 for the label.

## Checks

- **Same-coder re-code** (`self_check_c1.json`): 32 passages re-coded in the same working session;
  agreement 0.983 across fields. This is a weak check, since the earlier codes were still in
  memory; a second coder is needed for reliability.
- **Re-code after a break** (`self_check_c1b.json`, `scripts/get_env_discourse_recode.py`): 32
  other passages re-coded with no access to the earlier codes or memory of them. Agreement falls
  to 0.865 across fields. How central the environment is agrees on 0.750 of passages (kappa, which
  corrects for chance agreement, 0.588), with disagreements running both ways. Recast as efficiency
  agrees on 0.812 (kappa 0.207), and all 6 disagreements are passages first coded as recast and
  not recast on the re-code: the first codes applied it more freely, for example to environmental
  business lines described only in sales terms.
- **Term-balanced re-code of calls** (`self_check_c1c.json`): 64 call passages, 16 per term, the
  term hidden while re-coding. Agreement 0.858 across fields; label 1.000; climate vocabulary
  0.859 (kappa 0.704); how central the environment is 0.797 (kappa 0.679); recast 0.781 (kappa
  0.053). The file lists original and re-code shares side by side for each term. Specificity agrees on 0.500, mostly because analysts' questions were first
  coded as having no specificity and on re-code as description only.
- **Drift re-code** (`self_check_c1d.json`): 40 call passages from the first batches, re-coded blind
  after more than 1,600 further passages. Agreement 0.867 across fields; how central the
  environment is 0.725 (kappa 0.599), with most disagreements moving toward passing; label
  0.950, climate vocabulary 0.925, tone 0.975. See **Coding drift** under Statistics.
- **Coverage and consistency**: 27 to 68 passages per source and term; no passage coded twice;
  a policy stance always comes with a policy reference (the tabulation stops otherwise).
- **Blindness** (`calls_by_term_never_shown_with_term_tag` in `shares.json`): on the 973 call
  passages never shown with a term tag, the label and carbon vocabulary still peak under Biden
  (label 0.351, against 0.195 under Trump II) and passing mentions are still most frequent under
  Obama and Trump II (0.548 and 0.552); the difference in how often the environment is central
  is smaller (0.328 to 0.449 across terms).
- **Known limits**: `time_frame` future_target was used for forward-looking passages generally
  (use `target_year` for stated targets); hedging and assurance carry little information; two passages filed under a management source read as an analyst speaking.
