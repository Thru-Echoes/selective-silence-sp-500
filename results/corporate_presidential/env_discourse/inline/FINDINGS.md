# Case 3 hand coding: findings

**Status: EXPLORATORY.** Version 3. It follows the v1.2 re-code of the fields that had drifted, and
the human second coder's check of 208 passages, which reaches the provisional reporting level on every
field (`../intercoder/agreement_human_vs_v12.json`) (plan:
`docs/2026-11-24-env-discourse-next-steps-plan.md`). Every decimal below comes from a committed
file named in its own section, and `tests/test_env_discourse.py` checks this.

This file is the starting point for writing about corporate environmental language in case 3
(chapter 2 of the dissertation). The method and generated tables are in `README.md` here.

## What the numbers describe

Read every share below as a share of **selected environmental passages**, not of everything
companies said.

**The population of passages.**
- **Selection:** passages were selected as environmental and cut to their environmental units
  for the case-3 map pool. Each coded passage was read from its first 100 words and its source
  type only.
- **Calls:** every out-of-sample earnings-call passage in the core map's pool is coded.
- **Reports:** sustainability and annual reports are sampled, so report figures describe the
  sample.
- **What a falling share means:** a falling share means less of that feature among
  environmental passages. It does not mean less environmental talk overall.
- **Not measured:** how much companies talk about the environment per call or per word.

**Counts** (`stats_v12/stats.json`):
- passages coded: 2,313;
- passages in the term tables: 2,217, from 294 companies;
- strata drawn because of their map placement are left out of the term tables.

**The "calls" figure.** It is the mean of the shares for prepared remarks, management answers
and analysts' questions, with each source weighted equally. It is not the passage-weighted share
of call passages.

**Codes.**
- **Re-coded fields:** eight fields were re-coded under codebook `env-discourse-v1.2` by a
  separate blind session, in one random order (`codes_recode.csv`): how central the environment
  is, specificity, time frame, framing, agency, policy reference, claim cues and recast.
- **First-pass fields:** the other fields come from the first pass.
- **Merged table:** `codes_v12.csv`.
- **Tables:** `stats_v12/` holds every table on the merged codes. `stats/` keeps the first-pass
  tables unchanged.

**Statistics** (`stats_v12/stats.json`):
- intervals from 2000 bootstrap replicates that resample whole companies (seed 20261124);
- p-values two-sided and Holm-adjusted across the ten outcomes within each source and contrast.

## Findings

### 1. Calls: the label and climate words rise to a Biden peak and fall back under Trump II

Equal-source call shares (`stats_v12/term_shares.csv`):

| Calls | Obama | Trump I | Biden | Trump II |
|---|---|---|---|---|
| ESG or sustainability label | 0.041 | 0.193 | 0.285 | 0.162 |
| Climate or carbon words | 0.075 | 0.135 | 0.232 | 0.121 |
| Explicit climate words | 0.004 | 0.033 | 0.053 | 0.019 |
| Promotional tone | 0.14 | 0.258 | 0.311 | 0.245 |

Contrasts (`stats_v12/term_contrasts.csv`):

| Calls | Change | Interval | Adjusted p |
|---|---|---|---|
| Label, Obama to Trump I | +0.153 | | < 0.001 |
| Climate or carbon, Trump I to Biden | +0.097 | | < 0.001 |
| Label, Biden to Trump II | −0.123 | [−0.204, −0.048] | < 0.001 |
| Climate or carbon, Biden to Trump II | −0.111 | [−0.173, −0.047] | < 0.001 |
| Explicit climate, Biden to Trump II | −0.034 | | < 0.001 |
| Label, Trump I to Trump II | −0.031 | | 1.0 |
| Climate or carbon, Trump I to Trump II | −0.014 | | 1.0 |

**Within batches coded in one stretch** (`stats_v12/term_contrasts_within_stratum.csv`), Biden
to Trump II:
- label −0.125 (4 of 5 batches agree);
- climate or carbon −0.123 (4 of 5).

**Inside the same companies** (`stats_v12/within_company.csv`), 86 companies with call
passages in both terms:
- the label fell in 34 and rose in 19 (sign test p 0.0534);
- climate or carbon fell in 32 and rose in 18 (p 0.0649).

**Reading:** a build-up across terms, then a decline under Trump II.
- **Trump I comparison:** that the Trump II level is near Trump I's is a description. A
  non-significant difference is not evidence that the two terms are the same.
- **Strength:** strong for the change within this passage pool. These fields agreed well
  between codings.

### 2. Both sides of the call change, in different ways

Biden to Trump II by part of the call (`stats_v12/term_contrasts.csv`):

| Part of the call | Measure | Change | Interval | Adjusted p |
|---|---|---|---|---|
| Prepared remarks | label | −0.194 | [−0.28, −0.11] | < 0.001 |
| Management answers | label | −0.122 | | 0.23 |
| Analysts' questions | climate or carbon | −0.202 | [−0.313, −0.098] | < 0.001 |
| Analysts' questions | label | −0.052 | | 1.0 |

**Reading:**
- Management drops the label from scripted remarks.
- The analysts' questions in this pool drop climate and carbon words.
- **Limits:** this does not measure how many questions analysts ask, and analysts are not all
  investors.

### 3. Calls and reports split on the label

Report shares (`stats_v12/term_shares.csv`):

| Reports | Obama | Trump I | Biden | Trump II |
|---|---|---|---|---|
| Climate or carbon words | 0.246 | 0.355 | 0.391 | 0.435 |
| Label | 0.37 | 0.471 | 0.377 | 0.464 |

- **No significant term change in reports:** the smallest adjusted p is 0.14
  (`stats_v12/term_contrasts.csv`).
- **The split:** from Biden to Trump II, calls lose the label 0.209 more than reports [−0.35,
  −0.069], adjusted p 0.03 (`stats_v12/calls_vs_reports.csv`).
- **Climate words:** the same comparison for climate or carbon words is −0.155, adjusted p
  0.261, which is not significant.

**Reading:**
- **What holds:** the venue split on the label is established in this pool.
- **What "no significant change" means:** it is not proof that reports are stable, and the
  rising report shares for climate words are not a significant trend.
- **Greenhushing:** companies saying less in public about environmental work they keep doing.
  It is one explanation for the split, not a finding, because the work itself is not measured.

### 4. Calls and reports do different work in every term

From `stats_v12/term_shares.csv`:
- **Anchors:** reports tie claims to a standard, assurance or metric in 0.333 to 0.391 of
  passages; calls do so in 0.015 to 0.029.
- **Policy:** calls refer to policy in 0.254 to 0.379 of passages; reports in 0.159 to 0.225.

### 5. Under Trump II the environment is more often peripheral in calls, within companies

How central the environment is, v1.2 re-code.

**Pooled, equal-source** (`stats_v12/term_shares.csv`):

| Calls | Obama | Trump I | Biden | Trump II |
|---|---|---|---|---|
| Central | 0.163 | 0.356 | 0.307 | 0.248 |
| Passing or boilerplate | 0.642 | 0.469 | 0.485 | 0.552 |

**Contrasts:**
- **Pooled** (`stats_v12/term_contrasts.csv`):
  - Biden to Trump II: central −0.059, adjusted p 1.0;
  - prepared remarks alone: central −0.11 [−0.172, −0.048], adjusted p < 0.001;
  - Trump I to Trump II, prepared remarks: −0.128, adjusted p 0.04;
  - Obama to Trump I: central +0.193, adjusted p < 0.001.
- **Inside the same companies** (`stats_v12/within_company.csv`), 86 companies, Biden to Trump
  II:
  - central fell in 36 and rose in 15 (sign test p 0.0046);
  - passing or boilerplate rose in 49 and fell in 23 (p 0.0029).
- **Within batches** (`stats_v12/term_contrasts_within_stratum.csv`):
  - Biden to Trump II: central −0.138 and passing +0.106, both in 5 of 5 batches;
  - Trump I to Trump II: central −0.197 (4 of 4).

**Reading:**
- **What holds:** a company-level and within-batch asymmetry. More companies' environmental
  content became less central than more central from Biden to Trump II, and passing mentions
  rose.
- **A different measure:** this is not the same quantity as the pooled share, which shows no
  significant decline. The finding is not a general decline in centrality across calls.
- **Why pooled and within-company results differ:** not yet shown. Possible reasons include
  which companies each batch holds and how many passages each company contributes.
- **Obama:** Obama-era call passages are the most peripheral of all.
- **The fixed-effects regression** (`../regression/README.md`), comparing each company only with
  itself:
  - centrality falls in prepared remarks in every model;
  - across calls as a whole, neither the fall in centrality nor the rise in passing mentions
    is significant after adjustment.

  So the firm statement is about prepared remarks. The company-level sign test across all calls
  is a weaker signal. The human second coder is stricter about centrality on calls, which also
  argues for stating centrality cautiously.
- **Strength:** provisional. One coding model; the drift checks ran in the same session as the
  coding; no human second coder yet.

### 6. Sectors (descriptive)

Call shares by sector and term (`stats_v12/sector_term_shares.csv`). Cells are small and no
interaction between sector and term has been tested.
- **Label:** utilities stay at or below 0.068 in every term. Financial services ranges from
  0.625 to 0.767 after the Obama term.
- **Climate or carbon:** energy reaches 0.611 under Biden.
- **Biden to Trump II, by sector group** (`stats_v12/term_contrasts.csv`):

  | Sector group | Label | Climate or carbon | Central |
  |---|---|---|---|
  | Outside utilities and energy | −0.187 (adjusted p < 0.001) | −0.126 (adjusted p 0.008) | |
  | Utilities and energy | −0.045 (adjusted p 0.693) | | −0.135 (adjusted p 1.0) |

**Reading:** the label decline is concentrated outside utilities and energy, where labels were
common to begin with. Treat "branded against operational talk" as a hypothesis to test with a
direct interaction and a direct code for each kind of talk.

### 7. The map's unplaced passages are mostly passing mentions (all-units map)

From `stats_v12/cluster_shares.csv`. This uses the all-units map, not the core map chosen for the
chapter, and includes passages drawn because of their cluster, so it is descriptive.
- **Unplaced:** passages the map does not place are passing mentions in 0.799 of prepared
  remarks and 0.726 of answers.
- **Placed:** in cluster 1 the environment is central in 0.938 of report passages.
- **Still to do:** repeat this on the core map at 12 clusters before it is used as validation.

## Reliability

**First pass against the v1.2 re-code, all 2,313 passages** (`self_check_first_vs_v12.json`):

| Field | Agreement | Kappa |
|---|---|---|
| env_role | 0.66 | 0.483 |
| specificity | 0.636 | 0.546 |
| agency | 0.811 | 0.679 |
| policy_reference | 0.891 | 0.738 |
| recast_as_efficiency | 0.92 | 0.254 |

The two codings used different codebook versions, so these numbers mix the first pass's drift
with the new v1.2 definitions.

**The re-code's own drift checks** (`recode_drift_checks.json`): five checks of 20 passages
each, none failed. They were coded in the same session as the originals, so they show
consistency within one session, not independent reliability.

**Fields that did not drift in the first pass:** label, climate vocabulary and tone (kappa
0.914, 0.813 and 0.951 in `self_check_c1d.json`).

**Human second coder, 208 passages** (`../intercoder/agreement_human_vs_v12.json`,
`../intercoder/human_vs_claude_outcomes.json`). A human coded the sample independently.
- **Agreement:** against the final v1.2 codes, kappa is between 0.703 and 0.959 on all ten
  fields, so every field reaches the provisional reporting level (kappa 0.7).
- **The re-code holds up:** on the re-coded fields the human agrees far more with the re-code
  than with the first pass. For env_role, kappa is 0.739 against the re-code and 0.442 against
  the first pass (`../intercoder/agreement_human_vs_first_pass.json`).
- **One systematic difference:** the human codes fewer call passages as central (0.308 against
  0.399 overall) and more as passing (0.514 against 0.404). So Claude's centrality shares on
  calls are likely too high in level. For the label and climate words the two coders show the
  same direction of change across terms.

## Patterns that can be stated (with their limits)

Each pattern is stated in the form the evidence supports. Numbers come from
`stats_v12/calls_vs_reports.csv` and `stats_v12/term_shares.csv`.

1. **Rise and retreat on calls.** Within selected environmental passages on earnings calls, the
   ESG label and climate-carbon vocabulary rise across the Obama, Trump I and Biden terms and
   decline under Trump II. Finding 1.
   - **Climate words:** with company effects, the drop in climate-carbon words holds in every
     model.
   - **The label:** the label drop holds in direction everywhere, but is significant only in
     some models (`../regression/README.md`).
2. **Calls and reports diverge.** The label falls on calls but not in reports (difference
   −0.209). Greenhushing is one explanation to discuss, not a result. Finding 3.
3. **Both management and analysts change.** Prepared remarks drop the label, and analysts'
   questions drop climate and carbon words. Finding 2.
4. **The environment moves to the edge of the prepared remarks (provisional).** Within the same
   companies, environmental content in prepared remarks is less often the main subject under
   Trump II than under Biden, in every fixed-effects model. Across calls as a whole the shift
   is not significant. State it for prepared remarks, with the human second coder
   stricter about centrality on calls. Finding 5.
5. **Explicit climate words were always uncommon on calls.** "Climate change" and its kin appear
   in at most 0.053 of call passages in any term, in first-100-word coding with the
   equal-source statistic. Finding 1.
6. **Hypotheses, not findings:**
   - the label decline falls mainly on branded talk outside utilities and energy (finding 6);
   - company passages sit near presidential passages of similar register as well as subject
     (`case3_rebuild/cut_exploration/README.md`).

**Explanations to discuss as competing hypotheses** (none is tested by term contrasts):
- political risk after the 2025 change of administration;
- the state-level anti-ESG backlash;
- opportunity framing under the 2022 climate and infrastructure laws;
- reporting standards and assurance that hold written disclosure in place;
- changing analyst and investor interest.

## Threats to validity

- **Coders:** one coding model, checked against a human second coder on 208 passages (every field at
  the provisional reporting level). The human is stricter about when the environment is central in a
  call passage.
- **Selection:** the labels that selected environmental passages were checked by a human on 300
  passages; whether a passage is about climate or energy agrees closely with the production model
  (results/corporate_presidential/case3_rebuild/audit/agreement.json, production against hand).
- **Units:** the environmental units that form the map were checked by a human on 60 passages;
  the environmental sentences and centrality agree closely with the model's coding
  (results/corporate_presidential/env_coding/unit/README.md).
- **Reading:** the coder read the first 100 words of each passage only.
- **Population:** the shares describe a selected pool of environmental passages, and reports are
  a sample.
- **Weighting:** the calls figure weights call sources equally.
- **Time:** terms are confounded with time trends such as reporting standards, investor
  pressure and company composition. Trump I against Trump II holds the president's identity
  constant, but not time or policy.
- **Batches:** the census batches differ in which companies they hold, which is why the
  within-company and within-batch contrasts matter.

## Corrections to the first version of this file

- **Analysts' questions.** The first version's chat summary said the call retreat looked like a
  management choice. The questions also changed (finding 2).
- **Pooled passing mentions.** A mid-run claim of a significant pooled rise in passing mentions
  did not hold with all batches coded.
- **Batch comparisons.** "Comparing within batches removes the drift" overstated what that
  design does. It controls differences between batches, not drift within a batch.
- **Centrality and Trump I.** The first-pass centrality results (Trump II not a repeat of Trump
  I, a large within-batch drop) are replaced by the v1.2 results in finding 5. The early
  420-passage look at the re-code overstated the pooled centrality drop.
- **Report trend.** "Reports keep growing their climate wording" is withdrawn. The report trend
  is not significant.
