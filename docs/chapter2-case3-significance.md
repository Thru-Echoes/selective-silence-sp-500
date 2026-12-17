# What the results mean for Chapter 2: US presidents and S&P 500 companies

Built from `docs/chapter2-case3-significance.json` by
`python scripts/get_chapter2_case3_significance.py write`. Change the JSON file, not
this page. `check` reads every number below from its committed table again.

Chapter read: version 26 of 8 December 2026 (`dissertation project, chapters/02-reap/draft/chapter2-draft-2026-12-08-v26.docx`, SHA-256
`9243543509da43d3545fa9fd1e2463233dd972771834aa70bb92cdd693e75afe`), on 2026-12-08.

## In short

The chapter's story stands and no number in it changes. Two sets of results bear on version 26. The tables by source, presidential term and sector are already in the chapter. The comparison of the sampling word lists with the terms other studies use corrects one sentence of the supplement and makes the chapter's claims stronger and wider. The fall on earnings calls appears with other studies' own terms and no model. In their reports companies kept the subject and changed its words, while aloud they said half as much in any words. Counts of words misled in both directions, which adds a second dimension to the chapter's thesis: what a study finds depends on the record it reads and on whether it counts words or statements. On the map, presidents' speech and writing differ in subject and moved together, while companies' calls and reports share their subjects and moved apart.

## Changes proposed for the chapter

The author's rule: proposed wording states each claim as strongly and as widely as its numbers carry it, and no change is proposed that qualifies, weakens or adds a reservation to a claim of the chapter. What a result does not show is kept with the result, so that the text never claims it.

1. **Abstract.** Replace the sentence that begins "Sustainability reports said no less (47.9%, then 49.9%)":

   > Sustainability reports said no less (47.9%, then 49.9%), and more about climate with each term (17.1%, 20.6%, 27.7%, 29.1%), in different words: the term ESG fell by three quarters, from 130.4 to 33.2 of every 1,000 report passages.

   (recommended; proposed; from `words-changed-in-reports`)

2. **Abstract.** Replace the sentence that begins "What a study finds depends on the record it reads and, on a REAP map, no longer on which run was kept.":

   > What a study finds depends on the record it reads and on whether it counts words or statements and, on a REAP map, no longer on which run was kept.

   (recommended; proposed; from `keyword-counts-miss-the-fall`)

3. **3.1, paragraph 'Earnings calls from Biden's term to Trump's second'.** Insert after the sentence that begins "The fall came in two steps: from 5.3% in 2021":

   > The fall is not a product of where the word lists looked: among the 736 sampled call passages of Trump's second term that no list identified, none was environmental, so such text could add at most 0.27 points to the share.

   (recommended; proposed; from `text-no-list-identified`)

4. **3.1, paragraph 'Earnings calls from Biden's term to Trump's second'.** Insert after the sentence that begins "The fall came in two steps: from 5.3% in 2021":

   > Nor does the fall depend on our codebook or on the model that applied it. The 100 leading climate bigrams of Sautner et al. (2023), counted in the same calls, follow the same course: 0.49%, 0.83%, 1.55%, and 0.74% of call passages over the four terms. Among the 304 companies with a sampled call in both terms the share fell by 0.80 points (95% interval 0.53 to 1.12), and the climate terms of Baz et al. (2026) fell from 0.41% to 0.12%.

   (recommended; proposed; from `other-studies-terms-on-calls`)

5. **3.1, paragraph 'Earnings calls from Biden's term to Trump's second'.** Insert after the sentence that begins "Environmental passages went from 3.7% of call passages to 1.9% (Table 2.3).":

   > Companies did not stop talking about energy: passages about energy were 8.25% of call passages in Biden's term and 9.18% in Trump's second. What left the call was the environmental statement.

   (recommended; proposed; from `energy-held-on-calls`)

6. **3.3, paragraph 'Earnings calls and sustainability reports'.** Replace the sentence that begins "Of the 304 presidential units in that cluster, 301 are written documents":

   > Regulatory language belongs to the written record of both presidents and companies: the cluster holds 42.1% of the presidents' written units and 0.2% of their units of speech, and 19.0% of companies' report passages against 7.0% of their call passages.

   (recommended; proposed; from `regulatory-language-is-written`)

7. **3.3, first paragraph.** Insert after the sentence that begins "The 95% intervals are for the company percentages, from resampling whole companies.":

   > The percentages count sampled passages; with each passage weighted by its sampling weight, no cluster's share of a source moves by more than 1.3 points.

   (optional; proposed; from `weights-move-little`)

8. **3.4, paragraph 'Earnings calls'.** Insert after the sentence that begins "From Biden's term to Trump's second its share fell by 18.1 percentage points":

   > The fall holds with sampling weights (18.5 points), in each part of the call (prepared remarks 47.0% to 31.3%, management's answers 47.3% to 29.6%, analysts' questions 56.2% to 21.1%), and without the screening step (45.8% to 30.1%).

   (recommended; proposed; from `changes-hold-under-every-check`)

9. **3.4, paragraph 'Sustainability reports'.** Insert after the sentence that begins "From Biden's term to Trump's second its share rose by 4.5 points (2.0 to 7.0).":

   > The rise holds with sampling weights (5.0 points), among the 254 companies with projected report passages in both terms (5.1 points), and without the screening step (23.3% to 26.3%).

   (recommended; proposed; from `changes-hold-under-every-check`)

10. **3.4, paragraph 'Sustainability reports'.** Insert after the sentence that begins "Climate change as a global problem held 27.3% and then 26.3%.":

   > The three changes stated here (on calls, the fall of climate change as a global problem and the rise of unscripted talk; in reports, the rise of regulatory language) keep intervals that exclude zero when the intervals are widened for all 24 changes of that step.

   (optional; proposed; from `stated-changes-survive-many-comparisons`)

11. **4, first paragraph.** Insert after the sentence that begins "Companies' silence was therefore selective: by record, by presidential term, and by subject.":

   > The politically loaded vocabulary retreated in both records, and the subject retreated in only one.

   (recommended; proposed; from `words-changed-in-reports`)

12. **4.1, third paragraph.** Insert after the sentence that begins "The split between speech and writing is therefore a finding about companies.":

   > On the map the two actors mirror each other. The presidents' speech and writing differ in their subjects (a total variation distance of 0.775 between their distributions over the 12 clusters) and moved together in amount. Companies' calls and reports share their subjects (0.196) and moved apart in amount. Both company records sit closer to presidential speech (0.178 for calls and 0.267 for reports) than to presidential writing (0.722 and 0.543): companies write about the subjects that presidents speak about, not the ones that presidents sign.

   (recommended; proposed; from `company-records-share-their-subjects`)

13. **4.1, paragraph 'Studies of single records since the 2024 election'.** Insert after the sentence that begins "Bochkay et al. (2026) reported a shift from politically loaded terms to neutral terms in 10-K filings.":

   > We found that shift in sustainability reports and not on earnings calls. Among the 266 companies with a sampled report in both terms, the share of report passages with one of their loaded terms fell by 8.5 points (95% interval 6.2 to 10.8) from Biden's term to Trump's second, and the share with one of their neutral terms rose by 5.5 points (2.9 to 8.2). The term ESG went from 130.4 to 33.2 of every 1,000 report passages while the environmental share of reports went from 47.9% to 49.9%. Among the 304 companies with a sampled call in both terms, the loaded share fell by 0.80 points (0.59 to 1.02) and the neutral share fell as well, by 0.45 points (0.05 to 0.84). In writing, companies kept the subject and changed its words. Aloud, they said half as much in any words.

   (recommended; proposed; from `words-changed-in-reports`)

14. **4.1, paragraph 'Studies of single records since the 2024 election'.** Replace the sentence that begins "A measure of corporate attention to climate that is built from earnings calls alone":

   > A measure of corporate attention to climate that is built from earnings calls alone, as the exposure measure of Sautner et al. (2023) is, records the retreat and nothing else. We counted that measure's own bigrams in both records of the same companies: from Biden's term to Trump's second the share of passages that contain one halved on calls (1.55% to 0.75%) and did not move in reports (21.5% and 21.3%), where passages about climate reached their largest share of the four terms (29.1%).

   (recommended; proposed; from `calls-only-measure-on-both-records`)

15. **4.1, paragraph 'Studies of single records since the 2024 election'.** Insert after the sentence that begins "Environmental keywords in 10-K filings did not change significantly from 2024 to 2025":

   > A count of those keywords cannot see the fall we measured. On our earnings calls the same 19 keywords appear in 6.48% of passages in Biden's term and in 6.48% in Trump's second, while environmental statements halved. The bare word 'environment' accounts for 1,298 of the 1,481 call passages with a keyword in Biden's term, and only 17% and then 6% of the call passages with a keyword made an environmental statement.

   (recommended; proposed; from `keyword-counts-miss-the-fall`)

16. **4.1, paragraph 'Studies of single records since the 2024 election'.** Insert after the sentence that begins "Analysts' discussion on more than 10,000 earnings calls was more informative than management's presentation":

   > Word counts misled in both directions. In reports the loaded terms fell by 8.5 points while the environmental share held, and on calls a published keyword list stayed flat while the environmental share halved. What a study finds depends on whether it counts words or statements, as well as on the record it reads.

   (recommended; proposed; from `keyword-counts-miss-the-fall`)

17. **5, last paragraph.** Replace the sentence that begins "What a study finds depends on the record it reads and, on a REAP map, no longer on which run was kept.":

   > What a study finds depends on the record it reads and on whether it counts words or statements and, on a REAP map, no longer on which run was kept.

   (recommended; proposed; from `keyword-counts-miss-the-fall`)

18. **Supplement 2.A, paragraph 'Sampling of passages'.** Replace the sentence that begins "A passage was identified by a vocabulary list when any of four lists found it.":

   > A passage was identified when one of seven word lists found it, or when it sat next to a passage that the first keyword list found. Four of the lists were written for this sample, and three had been used earlier to build the passage table.

   (required; proposed; from `sampling-sentence`)

19. **Supplement 2.A, paragraph 'Sampling of passages'.** Insert after the sentence that begins "We recorded each passage's inclusion probability when we drew it":

   > The lists missed little. Of the 8,137 sampled passages that no list identified, 46 were environmental, 2 of them on earnings calls. We compared the lists with the 329 terms that 11 other studies use to find climate and environmental language: none of the 46 passages contains an environmental term from any of those studies, so their environmental word lists would not have found what ours missed.

   (recommended; proposed; from `lists-missed-little`)

20. **Supplement 2.D.** Add:

   > Table 2.D4. Share of passages that contain a term of each published list, by source and presidential term, with 95% intervals, and the change from Biden's term to Trump's second among the same companies. Rows: the 100 leading climate bigrams of Sautner et al. (2023), the climate terms of Baz et al. (2026), the loaded and the neutral environmental terms of Bochkay et al. (2026), and the environmental keywords of Artiga González et al. (2025). Values: `outside_lists_by_source_and_term.csv` and `outside_lists_change_same_companies.csv` in `results/chapter2_case3_vocabulary_check/`.

   (recommended; proposed; from `other-studies-terms-on-calls`)

## What each result means

### Tables by source, presidential term and sector (`results/chapter2_case3_by_source`, 2026-12-07)

| Result | Where in the chapter | Relation | What it means | Status |
|---|---|---|---|---|
| `cluster-table-by-source` | 2.3; 3.2; 3.3; 4.1; Table 2.4 | supports | This is the table behind Table 2.4. Version 26 gives each company source its own column and interval, as the review of the chapter asked. | applied |
| `regulatory-language-is-written` | 3.3; 4.1; Table 2.4 | extends | The chapter can state the finding at its full width: regulatory language is a language of writing for presidents and for companies alike. The proposed sentence gives both pairs of shares, which says more than the count of units it replaces. | proposed |
| `presidential-share-treated-as-fixed` | 3.3; 4.1; Table 2.4 | qualifies | The chapter's statements about clean-energy investment, and about climate change as a global problem on calls, hold under every version of the comparison. Section 3.3 states the rule it reads by (an interval that excludes the presidential percentage), so nothing in the text follows from this. | no change |
| `company-records-share-their-subjects` | 3.1; 3.3; 4; 4.1; 5; Abstract; Table 2.3; Table 2.4; Title | extends | This gives the chapter a second finding about speech and writing, the reverse of the first: for presidents the two records differ in subject and move together in amount; for companies they share their subjects and move apart. | proposed |
| `changes-hold-under-every-check` | 3.4; 4.1; Abstract; Table 2.D1; Table 2.D2 | supports | The two changes that the chapter reads from the map do not depend on weights, on which companies are present, on the part of the call, or on the screening step. The text can say so in one sentence each. | proposed |
| `stated-changes-survive-many-comparisons` | 3.4; 4.1; Abstract; Table 2.D1; Table 2.D2 | supports | The changes the chapter states are the ones that survive an allowance for all the comparisons of that step, which a reader of Tables 2.D1 and 2.D2 will ask about. | proposed |
| `weights-move-little` | 3.3; 3.4; 4.1; Abstract; Table 2.4; Table 2.D1; Table 2.D2 | supports | Table 2.4 can be read as it stands: weighting does not move it. | proposed |
| `screening-passes-subjects-unevenly` | 3.3; 3.4; 4.1; Abstract; Table 2.4; Table 2.D1; Table 2.D2 | limits | The direction of every stated result is the same with and without the screening step, so nothing in the text follows from this. | no change |
| `subject-tied-to-amount` | 3.1; 3.4; 4.1; Abstract; Table 2.3; Table 2.D1; Table 2.D2 | supports | This ties what the map shows to how much was said. Version 26 carries it in 3.4, in the discussion and in the abstract: about half of the fall on calls was language about climate change as a global problem. | applied |
| `shares-by-year` | 3.1; 4.1; Abstract; Figure 2.2; Table 2.3 | supports | Version 26 carries it in Figure 2.2 and in 3.1: the fall came in two steps. | applied |
| `report-dates` | 2.1; 3.1; 4.1; 5; Abstract; Table 2.3 | supports | The finding that reports held does not depend on how a report is assigned to a term. Version 26 states the rule in 2.1 and both sets of shares in 3.1 and 4.1. | applied |
| `sector-groups` | 3.1; 4.1; Abstract; Table 2.3; Table 2.D3 | supports | The rise and the fall on calls are not the work of one group of sectors. Version 26 carries it in 3.1 and Table 2.D3. | applied |
| `refit-by-source` | 3.5; 5; Abstract; Table 2.5 | supports | Version 26 carries it in 3.5 and in the conclusion. | applied |

### Sampling word lists compared with the terms other studies use (`results/chapter2_case3_vocabulary_check`, 2026-12-08)

| Result | Where in the chapter | Relation | What it means | Status |
|---|---|---|---|---|
| `sampling-sentence` | 2.1; Supplement 2.A | corrects | No estimate depends on the sentence. The corrected sentence describes the rule that the code applied. | proposed |
| `lists-missed-little` | 2.1; Supplement 2.A | supports | The sample was steered widely enough that the environmental word lists of other studies add nothing to it. The lists need no update and no new sample is called for. | proposed |
| `text-no-list-identified` | 2.1; 3.1; 4.1; Abstract; Supplement 2.A; Table 2.3 | supports | The fall on calls is not a product of where the lists looked. Companies did not keep the subject in words that the lists do not hold. | proposed |
| `other-studies-terms-on-calls` | 3.1; 4.1; Abstract; Table 2.3 | supports | The headline for calls does not rest on the codebook or on the model that applied it: a published word list built for earnings calls shows the same rise and the same fall in this collection of calls. | proposed |
| `words-changed-in-reports` | 1; 3.1; 4; 4.1; 5; Abstract; Table 2.3; Title | extends | Reports kept the subject and changed its words; calls lost both kinds of words. The two records differ in kind, not only in amount. This is the shift that Bochkay et al. found in 10-K filings, now found in sustainability reports and set beside the same companies' calls, which the introduction says no study had done. | proposed |
| `calls-only-measure-on-both-records` | 3.1; 4.1; 5; Abstract; Table 2.3 | supports | The chapter's claim about a calls-only measure is now tested with that measure's own vocabulary on both records of the same companies: it halves on calls and does not move in reports. | proposed |
| `keyword-counts-miss-the-fall` | 1; 4; 4.1; 5; Abstract; Title | extends | This adds a second dimension to the chapter's thesis. What a study finds depends on the record it reads and on whether it counts words or statements: a word count stayed flat through a halving on calls, and a word count fell while the subject held in reports. It also accounts for why studies of single records since the 2024 election disagree. | proposed |
| `energy-held-on-calls` | 3.1; 4; 4.1; 5; Abstract; Table 2.3; Title | extends | Companies did not stop talking about energy on calls. What left the call was the environmental statement, which says exactly what the silence consists of. | proposed |
| `map-from-identified-text` | 2.3; 3.2; 3.3; 3.4; 4.1; Abstract; Table 2.4; Table 2.D1; Table 2.D2 | limits | Table 2.3 is unaffected, because its shares are weighted. The map tables describe environmental language that a list identified, which for companies is nearly all of it (2.5% of the environmental passages of calls and 0.6% of reports lie outside). Nothing in the text follows from this. | no change |
| `second-reader` | 2.1; 3.1; 4.1; 5; Abstract; Supplement 2.A; Table 2.3 | qualifies | If the second reader is right, the shares for reports and for presidential written documents are slightly higher than reported, which strengthens 'no less in writing'. The estimates for calls are not touched. Nothing in the text follows from this. | no change |
| `unlisted-wording-in-2025-reports` | 3.1; 4.1; 5; Abstract; Table 2.3 | supports | A side result that points the same way as the finding that reports kept the subject in other words: in the reports that cover 2025, more of the environmental passages hold none of the words of the seven lists. Nothing in the text follows from it. | no change |

## What does not change

- No number in the chapter changes. Both sets of results tabulate saved codes and saved placements: no model was run, no sample was drawn and no map was fitted.
- The title, the findings of the abstract and the three-part question stand.
- The shares of Table 2.3 already count text that no list identified, because they are weighted.
- The word lists need no update.

## The chapter's main points

### `presidents-fell-silent`

Environmental language all but left presidential speech each time the presidency passed to Trump.

Where: Abstract; 3.1; Table 2.3; 4.

> its share fell from 9.3% to 1.7% after Obama and from 10.8% to 1.5% after Biden

- Environmental share of presidential speech, Obama's second term: 9.3% (`results/corporate_presidential/env_coding/floor/estimates/by_part_term.csv`)
- Environmental share of presidential speech, Trump's first term: 1.7% (`results/corporate_presidential/env_coding/floor/estimates/by_part_term.csv`)
- Environmental share of presidential speech, Biden's term: 10.8% (`results/corporate_presidential/env_coding/floor/estimates/by_part_term.csv`)
- Environmental share of presidential speech, Trump's second term: 1.5% (`results/corporate_presidential/env_coding/floor/estimates/by_part_term.csv`)

### `calls-halved`

On earnings calls the environmental share rose through Biden's term and halved in Trump's second: half as much aloud.

Where: Abstract; 3.1; Table 2.3; 4.1.

> On earnings calls the environmental share more than doubled from Obama's second term to Trump's first (0.9% to 2.0%), rose again under Biden (3.7%), and halved in Trump's second (1.9%)

- Environmental share of call passages, Obama's second term: 0.9% (`results/corporate_presidential/env_coding/floor/estimates/by_part_term.csv`)
- Environmental share of call passages, Trump's first term: 2.0% (`results/corporate_presidential/env_coding/floor/estimates/by_part_term.csv`)
- Environmental share of call passages, Biden's term: 3.7% (`results/corporate_presidential/env_coding/floor/estimates/by_part_term.csv`)
- Environmental share of call passages, Trump's second term: 1.9% (`results/corporate_presidential/env_coding/floor/estimates/by_part_term.csv`)

### `every-part-of-the-call`

The fall came in every part of the call: management's prepared remarks, management's answers and analysts' questions.

Where: Abstract; 3.1; Table 2.3; 4.1.

> The share more than halved in management's prepared remarks (9.50% to 4.30%) and in analysts' questions (1.48% to 0.56%)

- Environmental share of prepared remarks, Biden's term: 9.50% (`results/corporate_presidential/env_coding/floor/estimates/by_section_term.csv`)
- Environmental share of prepared remarks, Trump's second term: 4.30% (`results/corporate_presidential/env_coding/floor/estimates/by_section_term.csv`)
- Environmental share of analysts' questions, Biden's term: 1.48% (`results/corporate_presidential/env_coding/floor/estimates/by_section_term.csv`)
- Environmental share of analysts' questions, Trump's second term: 0.56% (`results/corporate_presidential/env_coding/floor/estimates/by_section_term.csv`)

### `reports-held`

Sustainability reports said no less about the environment, and more about climate with each term.

Where: Abstract; 3.1; Table 2.3; 4.1; 5.

> Sustainability reports said no less (47.9%, then 49.9%), and more about climate with each term (17.1%, 20.6%, 27.7%, 29.1%)

- Environmental share of report passages, Biden's term: 47.9% (`results/corporate_presidential/env_coding/floor/estimates/by_part_term.csv`)
- Environmental share of report passages, Trump's second term: 49.9% (`results/corporate_presidential/env_coding/floor/estimates/by_part_term.csv`)
- Climate share of report passages, Obama's second term: 17.1% (`results/corporate_presidential/env_coding/floor/estimates/by_part_term.csv`)
- Climate share of report passages, Trump's first term: 20.6% (`results/corporate_presidential/env_coding/floor/estimates/by_part_term.csv`)
- Climate share of report passages, Biden's term: 27.7% (`results/corporate_presidential/env_coding/floor/estimates/by_part_term.csv`)
- Climate share of report passages, Trump's second term: 29.1% (`results/corporate_presidential/env_coding/floor/estimates/by_part_term.csv`)

### `selective-silence`

Companies' silence was selective, by record, by presidential term and by subject, so a study of sustainability reports alone would have found no silence.

Where: Title; Abstract; 4; 5.

> Companies' silence was therefore selective: by record, by presidential term, and by subject.

### `what-left-the-calls`

On the presidential map, about half of the fall on calls was language about climate change as a global problem, while reports gave regulatory language a growing share.

Where: Abstract; 3.4; 4.1; Table 2.D1; Table 2.D2.

> passages assigned to the cluster on climate change as a global problem accounted for 0.9 points of the 1.8-point fall in the environmental share of earnings calls

- Global-climate cluster, share of projected call passages, Biden's term: 48.1% (`results/chapter2_case3_by_source/cluster_shares_by_term.csv`)
- Global-climate cluster, share of projected call passages, Trump's second term: 30.0% (`results/chapter2_case3_by_source/cluster_shares_by_term.csv`)
- Regulatory cluster, share of projected report passages, Biden's term: 19.6% (`results/chapter2_case3_by_source/cluster_shares_by_term.csv`)
- Regulatory cluster, share of projected report passages, Trump's second term: 24.1% (`results/chapter2_case3_by_source/cluster_shares_by_term.csv`)

### `company-shares-against-presidents`

Measured against the presidents, both company sources gave more of their environmental language to clean-energy investment and to climate change as a global problem, and regulatory language separated the two sources.

Where: 3.3; Table 2.4; 4.1.

> Both sources gave more of their environmental language than the presidents did to clean-energy investment and to climate change as a global problem, and regulatory language separated the two sources.

- Clean-energy cluster, share of projected call passages: 24.2% (`results/chapter2_case3_by_source/cluster_shares_by_source.csv`)
- Clean-energy cluster, share of projected report passages: 22.4% (`results/chapter2_case3_by_source/cluster_shares_by_source.csv`)
- Global-climate cluster, share of projected call passages: 37.4% (`results/chapter2_case3_by_source/cluster_shares_by_source.csv`)
- Global-climate cluster, share of projected report passages: 25.4% (`results/chapter2_case3_by_source/cluster_shares_by_source.csv`)
- Regulatory cluster, share of projected call passages: 7.0% (`results/chapter2_case3_by_source/cluster_shares_by_source.csv`)
- Regulatory cluster, share of projected report passages: 19.0% (`results/chapter2_case3_by_source/cluster_shares_by_source.csv`)
- Clean-energy cluster, share of presidential units: 16.1% (`results/chapter2_case3_by_source/reference_units_by_text_type.csv`)
- Global-climate cluster, share of presidential units: 22.9% (`results/chapter2_case3_by_source/reference_units_by_text_type.csv`)
- Regulatory cluster, share of presidential units: 14.0% (`results/chapter2_case3_by_source/reference_units_by_text_type.csv`)

### `two-steps-by-year`

By year, the fall on calls came in two steps: after 2021, and in 2025.

Where: Abstract; 3.1; Figure 2.2; 4.1.

> The fall came in two steps: from 5.3% in 2021 to about 3% from 2022 to 2024, and then to 1.9% in 2025.

- Environmental share of call passages, 2021: 5.3% (`results/corporate_presidential/env_coding/floor/estimates/by_part_year.csv`)
- Environmental share of call passages, 2024: 2.9% (`results/corporate_presidential/env_coding/floor/estimates/by_part_year.csv`)
- Environmental share of call passages, 2025: 1.9% (`results/corporate_presidential/env_coding/floor/estimates/by_part_year.csv`)

### `sector-groups`

In both sector groups the environmental share of calls rose through Biden's term and then fell.

Where: 3.1; Table 2.D3.

> In both groups of companies the environmental share of earnings calls rose through Biden's term and then fell, by about half in the first group and by more than half in the second.

### `report-dates`

A report belongs to the term of the year it covers, and the shares of reports hold when reports are grouped by the date their files were made.

Where: 2.1; 3.1; 4.1.

> With each report assigned to the term of its file date, the environmental shares were 43.1%, 42.9%, 46.8%, and 50.2% over the four terms, so the result holds when reports are grouped by the date their files were made.

### `stable-on-refit`

Refitting the map changed each cluster's share of company passages by at most 2 percentage points.

Where: Abstract; 3.5; Table 2.5; 5.

> the largest change of a cluster's share between the reported map and a refit map was 1.54 percentage points for earnings calls and 1.79 for sustainability reports

### `single-record-studies`

Studies of one record since the 2024 election each found part of the pattern, and none put what the same companies said aloud beside what they wrote.

Where: 1; 4.1.

> Bochkay et al. (2026) reported a shift from politically loaded terms to neutral terms in 10-K filings. We counted whether a passage made an environmental statement, not whether it used a particular term, and the share fell in every part of the call.

### `calls-only-measure`

A climate measure built from earnings calls alone would record the retreat on calls and miss what reports did.

Where: 4.1.

> A measure of corporate attention to climate that is built from earnings calls alone, as the exposure measure of Sautner et al. (2023) is, would record the retreat and miss the rise.

- Climate share of call passages, Biden's term: 2.34% (`results/corporate_presidential/env_coding/floor/estimates/by_part_term.csv`)
- Climate share of call passages, Trump's second term: 0.97% (`results/corporate_presidential/env_coding/floor/estimates/by_part_term.csv`)

### `keywords-in-filings`

The chapter cites an unchanged count of environmental keywords in 10-K filings beside its own finding that the written record held.

Where: 1; 4.1.

> Environmental keywords in 10-K filings did not change significantly from 2024 to 2025 (Artiga González et al. 2025).

### `sampling-of-passages`

The shares come from a weighted probability sample of 83,402 passages, in which word lists decided how often a passage was sampled.

Where: 2.1; Supplement 2.A.

> A passage was identified by a vocabulary list when any of four lists found it.

### `reference-map`

The reference map is built from 2,174 presidential units, and 1,365 call passages and 9,853 report passages are projected onto it.

Where: 2.3; 3.2; 3.3; Table 2.4.

> We built the reference map from 2,174 presidential reference units.

- Presidential units of the reference map: 2,174 (`results/chapter2_case3_vocabulary_check/presidential_reference_units_by_how_found.csv`)
- Projected call passages: 1,365 (`results/chapter2_case3_vocabulary_check/eligible_company_passages_by_how_found.csv`)
- Projected report passages: 9,853 (`results/chapter2_case3_vocabulary_check/eligible_company_passages_by_how_found.csv`)

### `coding-by-a-model`

A language model coded each sampled passage against a written codebook, and a second model and an expert checked the selection.

Where: 2.1; 3.1; Supplement 2.A.

> The two models that selected environmental passages agreed on environmental status for 98.3% of the 2,000 passages that both read, with a kappa of 0.95

## Each result in full

### `cluster-table-by-source`

Bears on: `company-shares-against-presidents`, `reference-map` (supports; applied).

Each cluster's share of the 1,365 projected call passages and of the 9,853 projected report passages, with a 95% interval from resampling whole companies (181 companies for calls, 372 for reports), beside its share of the 2,174 presidential units.

- Projected call passages: 1,365 (`results/chapter2_case3_by_source/cluster_shares_by_source.csv`)
- Projected report passages: 9,853 (`results/chapter2_case3_by_source/cluster_shares_by_source.csv`)
- Companies with projected call passages: 181 (`results/chapter2_case3_by_source/cluster_shares_by_source.csv`)
- Companies with projected report passages: 372 (`results/chapter2_case3_by_source/cluster_shares_by_source.csv`)
- Presidential units: 2,174 (`results/chapter2_case3_by_source/reference_units_by_text_type.csv`)

What it means: This is the table behind Table 2.4. Version 26 gives each company source its own column and interval, as the review of the chapter asked.

### `regulatory-language-is-written`

Bears on: `company-shares-against-presidents` (extends; proposed).

Executive-order and regulatory language holds 42.1% of the presidents' written units and 0.2% of their units of speech: 301 of the cluster's 304 presidential units are written documents. It holds 19.0% of projected report passages and 7.0% of projected call passages, against 14.0% of all presidential units. In both actors the written record carries it.

- Regulatory cluster, share of presidential written units: 42.1% (`results/chapter2_case3_by_source/readings_by_check.csv`)
- Regulatory cluster, share of presidential units of speech: 0.2% (`results/chapter2_case3_by_source/readings_by_check.csv`)
- Regulatory cluster, share of projected report passages: 19.0% (`results/chapter2_case3_by_source/readings_by_check.csv`)
- Regulatory cluster, share of projected call passages: 7.0% (`results/chapter2_case3_by_source/readings_by_check.csv`)
- Regulatory cluster, share of all presidential units: 14.0% (`results/chapter2_case3_by_source/readings_by_check.csv`)
- Regulatory cluster, presidential written units: 301 (`results/chapter2_case3_by_source/reference_units_by_text_type.csv`)
- Regulatory cluster, presidential units: 304 (`results/chapter2_case3_by_source/reference_units_by_text_type.csv`)
- Reports minus presidential written documents: -23.1 points (`results/chapter2_case3_by_source/readings_by_check.csv`)
- Reports minus all presidential units: 5.0 points (`results/chapter2_case3_by_source/readings_by_check.csv`)
- The same, presidential share resampled, lower bound: 2.0 points (`results/chapter2_case3_by_source/readings_by_check.csv`)
- The same, presidential share resampled, upper bound: 8.0 points (`results/chapter2_case3_by_source/readings_by_check.csv`)
- The same, without the allowance for the share of documents sampled, lower bound: -0.1 points (`results/chapter2_case3_by_source/readings_by_check.csv`)
- The same, without the allowance, upper bound: 9.8 points (`results/chapter2_case3_by_source/readings_by_check.csv`)
- The same, with weights and widening, lower bound: -0.8 points (`results/chapter2_case3_by_source/readings_by_check.csv`)
- The same, with weights and widening, upper bound: 8.6 points (`results/chapter2_case3_by_source/readings_by_check.csv`)

What it means: The chapter can state the finding at its full width: regulatory language is a language of writing for presidents and for companies alike. The proposed sentence gives both pairs of shares, which says more than the count of units it replaces.

**3.3, paragraph 'Earnings calls and sustainability reports'.** Replace the sentence that begins "Of the 304 presidential units in that cluster, 301 are written documents":

> Regulatory language belongs to the written record of both presidents and companies: the cluster holds 42.1% of the presidents' written units and 0.2% of their units of speech, and 19.0% of companies' report passages against 7.0% of their call passages.

What it does not show:

- That reports give the cluster more than the presidents' written documents do: reports are above the presidents' text as a whole (14.0%) and 23.1 points below the presidents' written documents (42.1%).
- A reports' excess over all presidential units that is firm under every version of the comparison: with the presidential share resampled as well, the excess of 5.0 points has an interval of 2.0 to 8.0, of -0.1 to 9.8 without the allowance for the share of presidential documents sampled, and of -0.8 to 8.6 with weights and widening added.

### `presidential-share-treated-as-fixed`

Bears on: `company-shares-against-presidents` (qualifies; no change).

The intervals of the cluster table resample companies and treat the presidential share as fixed. Clean-energy investment in reports (22.4%) is above the presidential share under every version of the comparison, against all presidential units (16.1%) and against presidential written documents (10.2%); on calls (24.2%) it is above the share of all presidential units under every version. Climate change as a global problem on calls (37.4%) is above the share of all presidential units (22.9%) under every version.

- Clean-energy cluster, share of projected report passages: 22.4% (`results/chapter2_case3_by_source/readings_by_check.csv`)
- Clean-energy cluster, share of all presidential units: 16.1% (`results/chapter2_case3_by_source/readings_by_check.csv`)
- Clean-energy cluster, share of presidential written units: 10.2% (`results/chapter2_case3_by_source/readings_by_check.csv`)
- Clean-energy cluster, share of projected call passages: 24.2% (`results/chapter2_case3_by_source/readings_by_check.csv`)
- Global-climate cluster, share of projected call passages: 37.4% (`results/chapter2_case3_by_source/readings_by_check.csv`)
- Global-climate cluster, share of all presidential units: 22.9% (`results/chapter2_case3_by_source/readings_by_check.csv`)
- Global-climate cluster, share of projected report passages: 25.4% (`results/chapter2_case3_by_source/readings_by_check.csv`)
- Reports minus all presidential units, global-climate cluster: 2.6 points (`results/chapter2_case3_by_source/readings_by_check.csv`)
- The same, presidential share resampled, lower bound: -0.1 points (`results/chapter2_case3_by_source/readings_by_check.csv`)
- The same, presidential share resampled, upper bound: 5.2 points (`results/chapter2_case3_by_source/readings_by_check.csv`)

What it means: The chapter's statements about clean-energy investment, and about climate change as a global problem on calls, hold under every version of the comparison. Section 3.3 states the rule it reads by (an interval that excludes the presidential percentage), so nothing in the text follows from this.

What it does not show:

- That reports gave climate change as a global problem more than the presidents did once the presidential share is resampled as well: reports give it 25.4%, the difference is 2.6 points, and its interval is -0.1 to 5.2.

### `company-records-share-their-subjects`

Bears on: `company-shares-against-presidents`, `selective-silence`, `presidents-fell-silent` (extends; proposed).

Over the 12 clusters, the distributions of calls and reports differ by a total variation distance of 0.196, against 0.775 between presidential speech and presidential written documents. Calls sit 0.178 from presidential speech and 0.722 from presidential written documents; reports sit 0.267 from presidential speech and 0.543 from presidential written documents.

- Total variation distance, earnings calls and sustainability reports: 0.196 (`results/chapter2_case3_by_source/total_variation_between_sources.csv`)
- Total variation distance, presidential speech and presidential written documents: 0.775 (`results/chapter2_case3_by_source/total_variation_between_sources.csv`)
- Total variation distance, earnings calls and presidential speech: 0.178 (`results/chapter2_case3_by_source/total_variation_between_sources.csv`)
- Total variation distance, earnings calls and presidential written documents: 0.722 (`results/chapter2_case3_by_source/total_variation_between_sources.csv`)
- Total variation distance, sustainability reports and presidential speech: 0.267 (`results/chapter2_case3_by_source/total_variation_between_sources.csv`)
- Total variation distance, sustainability reports and presidential written documents: 0.543 (`results/chapter2_case3_by_source/total_variation_between_sources.csv`)

What it means: This gives the chapter a second finding about speech and writing, the reverse of the first: for presidents the two records differ in subject and move together in amount; for companies they share their subjects and move apart.

**4.1, third paragraph.** Insert after the sentence that begins "The split between speech and writing is therefore a finding about companies.":

> On the map the two actors mirror each other. The presidents' speech and writing differ in their subjects (a total variation distance of 0.775 between their distributions over the 12 clusters) and moved together in amount. Companies' calls and reports share their subjects (0.196) and moved apart in amount. Both company records sit closer to presidential speech (0.178 for calls and 0.267 for reports) than to presidential writing (0.722 and 0.543): companies write about the subjects that presidents speak about, not the ones that presidents sign.

What it does not show:

- Likeness of wording: the distances compare distributions over these 12 clusters of the projected passages, counted without weights.

### `changes-hold-under-every-check`

Bears on: `what-left-the-calls` (supports; proposed).

From Biden's term to Trump's second, the share of projected call passages in the cluster on climate change as a global problem fell by 18.1 points (9.8 to 27.0). It fell by 18.5 points (10.0 to 28.5) with sampling weights, by 17.7 points (7.7 to 27.7) among the 67 companies with projected call passages in both terms, in each part of the call (prepared remarks 47.0% to 31.3%, management's answers 47.3% to 29.6%, analysts' questions 56.2% to 21.1%), and without the screening step (45.8% to 30.1%). The regulatory cluster's share of projected report passages rose by 4.5 points (2.0 to 7.0): by 5.0 points (2.6 to 7.5) with sampling weights, by 5.1 points (2.6 to 7.5) among the 254 companies with projected report passages in both terms, and from 23.3% to 26.3% without the screening step.

- Calls, global-climate cluster, change in share of projected passages: -18.1 points (`results/chapter2_case3_by_source/cluster_share_changes_between_terms.csv`)
- Calls, global-climate cluster, change in share of projected passages, lower bound: -27.0 points (`results/chapter2_case3_by_source/cluster_share_changes_between_terms.csv`)
- Calls, global-climate cluster, change in share of projected passages, upper bound: -9.8 points (`results/chapter2_case3_by_source/cluster_share_changes_between_terms.csv`)
- The same with sampling weights: -18.5 points (`results/chapter2_case3_by_source/cluster_share_changes_between_terms_weighted.csv`)
- The same with sampling weights, lower bound: -28.5 points (`results/chapter2_case3_by_source/cluster_share_changes_between_terms_weighted.csv`)
- The same with sampling weights, upper bound: -10.0 points (`results/chapter2_case3_by_source/cluster_share_changes_between_terms_weighted.csv`)
- The same among the companies in both terms: -17.7 points (`results/chapter2_case3_by_source/cluster_share_changes_common_companies.csv`)
- The same among the companies in both terms, lower bound: -27.7 points (`results/chapter2_case3_by_source/cluster_share_changes_common_companies.csv`)
- The same among the companies in both terms, upper bound: -7.7 points (`results/chapter2_case3_by_source/cluster_share_changes_common_companies.csv`)
- Companies with projected call passages in both terms: 67 (`results/chapter2_case3_by_source/cluster_share_changes_common_companies.csv`)
- Global-climate cluster, share of projected prepared remarks, Biden's term: 47.0% (`results/chapter2_case3_by_source/cluster_shares_by_call_part_and_term.csv`)
- Global-climate cluster, share of projected prepared remarks, Trump's second term: 31.3% (`results/chapter2_case3_by_source/cluster_shares_by_call_part_and_term.csv`)
- Global-climate cluster, share of projected management's answers, Biden's term: 47.3% (`results/chapter2_case3_by_source/cluster_shares_by_call_part_and_term.csv`)
- Global-climate cluster, share of projected management's answers, Trump's second term: 29.6% (`results/chapter2_case3_by_source/cluster_shares_by_call_part_and_term.csv`)
- Global-climate cluster, share of projected analysts' questions, Biden's term: 56.2% (`results/chapter2_case3_by_source/cluster_shares_by_call_part_and_term.csv`)
- Global-climate cluster, share of projected analysts' questions, Trump's second term: 21.1% (`results/chapter2_case3_by_source/cluster_shares_by_call_part_and_term.csv`)
- Global-climate cluster, share of eligible call passages without the screening step, Biden's term: 45.8% (`results/chapter2_case3_by_source/cluster_shares_by_term_without_screening.csv`)
- Global-climate cluster, share of eligible call passages without the screening step, Trump's second term: 30.1% (`results/chapter2_case3_by_source/cluster_shares_by_term_without_screening.csv`)
- Reports, regulatory cluster, change in share of projected passages: 4.5 points (`results/chapter2_case3_by_source/cluster_share_changes_between_terms.csv`)
- Reports, regulatory cluster, change in share of projected passages, lower bound: 2.0 points (`results/chapter2_case3_by_source/cluster_share_changes_between_terms.csv`)
- Reports, regulatory cluster, change in share of projected passages, upper bound: 7.0 points (`results/chapter2_case3_by_source/cluster_share_changes_between_terms.csv`)
- The same with sampling weights: 5.0 points (`results/chapter2_case3_by_source/cluster_share_changes_between_terms_weighted.csv`)
- The same with sampling weights, lower bound: 2.6 points (`results/chapter2_case3_by_source/cluster_share_changes_between_terms_weighted.csv`)
- The same with sampling weights, upper bound: 7.5 points (`results/chapter2_case3_by_source/cluster_share_changes_between_terms_weighted.csv`)
- The same among the companies in both terms: 5.1 points (`results/chapter2_case3_by_source/cluster_share_changes_common_companies.csv`)
- The same among the companies in both terms, lower bound: 2.6 points (`results/chapter2_case3_by_source/cluster_share_changes_common_companies.csv`)
- The same among the companies in both terms, upper bound: 7.5 points (`results/chapter2_case3_by_source/cluster_share_changes_common_companies.csv`)
- Companies with projected report passages in both terms: 254 (`results/chapter2_case3_by_source/cluster_share_changes_common_companies.csv`)
- Regulatory cluster, share of eligible report passages without the screening step, Biden's term: 23.3% (`results/chapter2_case3_by_source/cluster_shares_by_term_without_screening.csv`)
- Regulatory cluster, share of eligible report passages without the screening step, Trump's second term: 26.3% (`results/chapter2_case3_by_source/cluster_shares_by_term_without_screening.csv`)

What it means: The two changes that the chapter reads from the map do not depend on weights, on which companies are present, on the part of the call, or on the screening step. The text can say so in one sentence each.

**3.4, paragraph 'Earnings calls'.** Insert after the sentence that begins "From Biden's term to Trump's second its share fell by 18.1 percentage points":

> The fall holds with sampling weights (18.5 points), in each part of the call (prepared remarks 47.0% to 31.3%, management's answers 47.3% to 29.6%, analysts' questions 56.2% to 21.1%), and without the screening step (45.8% to 30.1%).

**3.4, paragraph 'Sustainability reports'.** Insert after the sentence that begins "From Biden's term to Trump's second its share rose by 4.5 points (2.0 to 7.0).":

> The rise holds with sampling weights (5.0 points), among the 254 companies with projected report passages in both terms (5.1 points), and without the screening step (23.3% to 26.3%).

### `stated-changes-survive-many-comparisons`

Bears on: `what-left-the-calls` (supports; proposed).

Of the 72 changes in cluster shares between consecutive terms, 19 have a 95% interval that excludes zero, and 9 of those still do when the interval is widened for the 24 changes of their pair of terms. The three changes that version 26 states for the step from Biden's term to Trump's second are among the 9: on calls the fall of climate change as a global problem and the rise of unscripted talk, in reports the rise of regulatory language.

- Changes between consecutive terms: 72 (`results/chapter2_case3_by_source/cluster_share_changes_between_terms.csv`)
- Changes with an interval that excludes zero: 19 (`results/chapter2_case3_by_source/cluster_share_changes_between_terms.csv`)
- Changes that still exclude zero after widening: 9 (`results/chapter2_case3_by_source/cluster_share_changes_between_terms.csv`)
- Calls, climate change as a global problem: widened interval excludes zero (1 means yes): 1 (`results/chapter2_case3_by_source/cluster_share_changes_between_terms.csv`)
- Calls, unscripted talk: widened interval excludes zero (1 means yes): 1 (`results/chapter2_case3_by_source/cluster_share_changes_between_terms.csv`)
- Reports, regulatory language: widened interval excludes zero (1 means yes): 1 (`results/chapter2_case3_by_source/cluster_share_changes_between_terms.csv`)

What it means: The changes the chapter states are the ones that survive an allowance for all the comparisons of that step, which a reader of Tables 2.D1 and 2.D2 will ask about.

**3.4, paragraph 'Sustainability reports'.** Insert after the sentence that begins "Climate change as a global problem held 27.3% and then 26.3%.":

> The three changes stated here (on calls, the fall of climate change as a global problem and the rise of unscripted talk; in reports, the rise of regulatory language) keep intervals that exclude zero when the intervals are widened for all 24 changes of that step.

What it does not show:

- That the other differences between terms in Tables 2.D1 and 2.D2 are changes: 63 of the 72 do not keep an interval that excludes zero after widening.

### `weights-move-little`

Bears on: `company-shares-against-presidents`, `what-left-the-calls` (supports; proposed).

The cluster tables count sampled passages without weights. With each passage weighted by its sampling weight, no cluster's share of a source moves by more than 1.3 points, and no share within a term by more than 2.9 points on calls or 1.9 in reports. Trump's second term holds 28.1% of the projected report passages and 12.6% of their weighted total.

- Global-climate cluster, weighted share of projected call passages: 38.7% (`results/chapter2_case3_by_source/cluster_shares_by_source_weighted.csv`)
- Regulatory cluster, weighted share of projected report passages: 18.1% (`results/chapter2_case3_by_source/cluster_shares_by_source_weighted.csv`)

What it means: Table 2.4 can be read as it stands: weighting does not move it.

**3.3, first paragraph.** Insert after the sentence that begins "The 95% intervals are for the company percentages, from resampling whole companies.":

> The percentages count sampled passages; with each passage weighted by its sampling weight, no cluster's share of a source moves by more than 1.3 points.

### `screening-passes-subjects-unevenly`

Bears on: `company-shares-against-presidents`, `what-left-the-calls` (limits; no change).

The screening step passes subjects at different rates: in reports it passed 64% of the passages voted into the regulatory cluster and 85% of those voted into the clean-energy cluster. With every eligible passage counted in the cluster its vote chooses, the regulatory cluster holds 22.3% of eligible report passages, against 19.0% of projected ones.

- Regulatory cluster in reports, share of voted passages that passed the screening: 64% (`results/chapter2_case3_by_source/cluster_shares_by_source_without_screening.csv`)
- Clean-energy cluster in reports, share of voted passages that passed the screening: 85% (`results/chapter2_case3_by_source/cluster_shares_by_source_without_screening.csv`)
- Regulatory cluster, share of eligible report passages without the screening step: 22.3% (`results/chapter2_case3_by_source/cluster_shares_by_source_without_screening.csv`)
- Regulatory cluster, share of projected report passages: 19.0% (`results/chapter2_case3_by_source/cluster_shares_by_source.csv`)

What it means: The direction of every stated result is the same with and without the screening step, so nothing in the text follows from this.

What it does not show:

- Shares of all eligible passages: the shares of the cluster table are shares of the passages that passed the screening, as the methods state.

### `subject-tied-to-amount`

Bears on: `what-left-the-calls`, `calls-halved` (supports; applied).

From Biden's term to Trump's second the environmental share of all call passages fell from 3.67% to 1.87%. Passages in the cluster on climate change as a global problem went from 1.29% to 0.38% of all call passages, passages in the clean-energy cluster from 0.67% to 0.34%, and the cluster of unscripted talk from 0.31% to 0.30%. In reports the environmental share went from 47.93% to 49.92%, and passages in the regulatory cluster from 5.37% to 6.99% of all report passages.

- Environmental passages, share of all call passages, Biden's term: 3.67% (`results/chapter2_case3_by_source/environmental_share_by_cluster_and_term.csv`)
- Environmental passages, share of all call passages, Trump's second term: 1.87% (`results/chapter2_case3_by_source/environmental_share_by_cluster_and_term.csv`)
- Global-climate cluster, share of all call passages, Biden's term: 1.29% (`results/chapter2_case3_by_source/environmental_share_by_cluster_and_term.csv`)
- Global-climate cluster, share of all call passages, Trump's second term: 0.38% (`results/chapter2_case3_by_source/environmental_share_by_cluster_and_term.csv`)
- Clean-energy cluster, share of all call passages, Biden's term: 0.67% (`results/chapter2_case3_by_source/environmental_share_by_cluster_and_term.csv`)
- Clean-energy cluster, share of all call passages, Trump's second term: 0.34% (`results/chapter2_case3_by_source/environmental_share_by_cluster_and_term.csv`)
- Unscripted talk, share of all call passages, Biden's term: 0.31% (`results/chapter2_case3_by_source/environmental_share_by_cluster_and_term.csv`)
- Unscripted talk, share of all call passages, Trump's second term: 0.30% (`results/chapter2_case3_by_source/environmental_share_by_cluster_and_term.csv`)
- Environmental passages, share of all report passages, Biden's term: 47.93% (`results/chapter2_case3_by_source/environmental_share_by_cluster_and_term.csv`)
- Environmental passages, share of all report passages, Trump's second term: 49.92% (`results/chapter2_case3_by_source/environmental_share_by_cluster_and_term.csv`)
- Regulatory cluster, share of all report passages, Biden's term: 5.37% (`results/chapter2_case3_by_source/environmental_share_by_cluster_and_term.csv`)
- Regulatory cluster, share of all report passages, Trump's second term: 6.99% (`results/chapter2_case3_by_source/environmental_share_by_cluster_and_term.csv`)

What it means: This ties what the map shows to how much was said. Version 26 carries it in 3.4, in the discussion and in the abstract: about half of the fall on calls was language about climate change as a global problem.

### `shares-by-year`

Bears on: `two-steps-by-year`, `calls-halved` (supports; applied).

By year, environmental passages were 5.3% of call passages in 2021, 3.1%, 3.1% and 2.9% in 2022 to 2024, 1.9% in 2025 and 1.7% in the part of 2026 that the calls cover.

- Environmental share of call passages, 2021: 5.3% (`results/corporate_presidential/env_coding/floor/estimates/by_part_year.csv`)
- Environmental share of call passages, 2022: 3.1% (`results/corporate_presidential/env_coding/floor/estimates/by_part_year.csv`)
- Environmental share of call passages, 2023: 3.1% (`results/corporate_presidential/env_coding/floor/estimates/by_part_year.csv`)
- Environmental share of call passages, 2024: 2.9% (`results/corporate_presidential/env_coding/floor/estimates/by_part_year.csv`)
- Environmental share of call passages, 2025: 1.9% (`results/corporate_presidential/env_coding/floor/estimates/by_part_year.csv`)
- Environmental share of call passages, 2026: 1.7% (`results/corporate_presidential/env_coding/floor/estimates/by_part_year.csv`)

What it means: Version 26 carries it in Figure 2.2 and in 3.1: the fall came in two steps.

### `report-dates`

Bears on: `report-dates`, `reports-held` (supports; applied).

Grouped by the term of the date their files were made, the environmental share of reports is 43.1%, 42.9%, 46.8% and 50.2% over the four terms, against 43.6%, 43.4%, 47.9% and 49.9% by the year covered.

- Environmental share of reports by file date, Obama's second term: 43.1% (`results/chapter2_case3_by_source/reports_environmental_share_by_term_rule.csv`)
- Environmental share of reports by file date, Trump's first term: 42.9% (`results/chapter2_case3_by_source/reports_environmental_share_by_term_rule.csv`)
- Environmental share of reports by file date, Biden's term: 46.8% (`results/chapter2_case3_by_source/reports_environmental_share_by_term_rule.csv`)
- Environmental share of reports by file date, Trump's second term: 50.2% (`results/chapter2_case3_by_source/reports_environmental_share_by_term_rule.csv`)
- Environmental share of reports by year covered, Obama's second term: 43.6% (`results/chapter2_case3_by_source/reports_environmental_share_by_term_rule.csv`)
- Environmental share of reports by year covered, Trump's first term: 43.4% (`results/chapter2_case3_by_source/reports_environmental_share_by_term_rule.csv`)
- Environmental share of reports by year covered, Biden's term: 47.9% (`results/chapter2_case3_by_source/reports_environmental_share_by_term_rule.csv`)
- Environmental share of reports by year covered, Trump's second term: 49.9% (`results/chapter2_case3_by_source/reports_environmental_share_by_term_rule.csv`)

What it means: The finding that reports held does not depend on how a report is assigned to a term. Version 26 states the rule in 2.1 and both sets of shares in 3.1 and 4.1.

What it does not show:

- A date of publication: the file date is the creation date in the file's metadata.

### `sector-groups`

Bears on: `sector-groups`, `calls-halved` (supports; applied).

The environmental share of call passages over the four terms is 2.12%, 4.06%, 7.99% and 4.10% for utilities, energy, industrials and basic materials, and 0.27%, 0.95%, 1.73% and 0.66% for the other sectors.

- Environmental share of call passages, utilities, energy, industrials and basic materials, Obama's second term: 2.12% (`results/chapter2_case3_by_source/environmental_share_by_sector_group_and_term.csv`)
- Environmental share of call passages, utilities, energy, industrials and basic materials, Trump's first term: 4.06% (`results/chapter2_case3_by_source/environmental_share_by_sector_group_and_term.csv`)
- Environmental share of call passages, utilities, energy, industrials and basic materials, Biden's term: 7.99% (`results/chapter2_case3_by_source/environmental_share_by_sector_group_and_term.csv`)
- Environmental share of call passages, utilities, energy, industrials and basic materials, Trump's second term: 4.10% (`results/chapter2_case3_by_source/environmental_share_by_sector_group_and_term.csv`)
- Environmental share of call passages, other sectors, Obama's second term: 0.27% (`results/chapter2_case3_by_source/environmental_share_by_sector_group_and_term.csv`)
- Environmental share of call passages, other sectors, Trump's first term: 0.95% (`results/chapter2_case3_by_source/environmental_share_by_sector_group_and_term.csv`)
- Environmental share of call passages, other sectors, Biden's term: 1.73% (`results/chapter2_case3_by_source/environmental_share_by_sector_group_and_term.csv`)
- Environmental share of call passages, other sectors, Trump's second term: 0.66% (`results/chapter2_case3_by_source/environmental_share_by_sector_group_and_term.csv`)

What it means: The rise and the fall on calls are not the work of one group of sectors. Version 26 carries it in 3.1 and Table 2.D3.

### `refit-by-source`

Bears on: `stable-on-refit` (supports; applied).

Between the reported map and a refit map, the largest change of a cluster's share is 1.54 points for calls and 1.79 points for reports.

- Largest change of a cluster's share on a refit map, calls: 1.54 points (`results/chapter2_case3_by_source/refit_summary_by_source.csv`)
- Largest change of a cluster's share on a refit map, reports: 1.79 points (`results/chapter2_case3_by_source/refit_summary_by_source.csv`)

What it means: Version 26 carries it in 3.5 and in the conclusion.

### `sampling-sentence`

Bears on: `sampling-of-passages` (corrects; proposed).

The sampling rule identified a passage when one of seven word lists found it (four written for this sample and three used earlier to build the passage table) or when it sat next to a passage that the first keyword list found. Of the 189,215 identified passages in the sampled documents, 24,915 were identified only by an earlier list or by their place next to a keyword match; in calls 8,978 of 27,660.

- Identified passages, all sources: 189,215 (`results/chapter2_case3_vocabulary_check/how_passages_were_found.csv`)
- Identified only by an earlier list or a place next to a keyword match, all sources: 24,915 (`results/chapter2_case3_vocabulary_check/how_passages_were_found.csv`)
- Identified passages, calls: 27,660 (`results/chapter2_case3_vocabulary_check/how_passages_were_found.csv`)
- Identified only by an earlier list or a place next to a keyword match, calls: 8,978 (`results/chapter2_case3_vocabulary_check/how_passages_were_found.csv`)

What it means: No estimate depends on the sentence. The corrected sentence describes the rule that the code applied.

**Supplement 2.A, paragraph 'Sampling of passages'.** Replace the sentence that begins "A passage was identified by a vocabulary list when any of four lists found it.":

> A passage was identified when one of seven word lists found it, or when it sat next to a passage that the first keyword list found. Four of the lists were written for this sample, and three had been used earlier to build the passage table.

### `lists-missed-little`

Bears on: `sampling-of-passages` (supports; proposed).

Of the 8,137 sampled passages that no list identified, the codebook coded 46 environmental, 2 of them on earnings calls. For 261 of the 329 terms taken from 11 other studies the sampling rule identified every passage with the term, and none of the 46 passages contains an environmental term of any of those studies.

- Sampled passages that no list identified: 8,137 (`results/chapter2_case3_vocabulary_check/passages_nothing_found.csv`)
- Of those, coded environmental: 46 (`results/chapter2_case3_vocabulary_check/passages_nothing_found.csv`)
- Of those, on earnings calls: 2 (`results/chapter2_case3_vocabulary_check/passages_nothing_found.csv`)

What it means: The sample was steered widely enough that the environmental word lists of other studies add nothing to it. The lists need no update and no new sample is called for.

**Supplement 2.A, paragraph 'Sampling of passages'.** Insert after the sentence that begins "We recorded each passage's inclusion probability when we drew it":

> The lists missed little. Of the 8,137 sampled passages that no list identified, 46 were environmental, 2 of them on earnings calls. We compared the lists with the 329 terms that 11 other studies use to find climate and environmental language: none of the 46 passages contains an environmental term from any of those studies, so their environmental word lists would not have found what ours missed.

What it does not show:

- Every study in the field: the 11 studies are the ones that were held and read.

### `text-no-list-identified`

Bears on: `calls-halved`, `sampling-of-passages` (supports; proposed).

Passages that no list identified were sampled at one in twenty, coded like the rest and weighted up, so the shares already count them. On calls in Trump's second term none of the 736 sampled passages of this kind was coded environmental, so such text could add at most 0.27 percentage points to the environmental share, which fell from 3.67% to 1.87%.

- Sampled call passages that no list identified, Trump's second term: 736 (`results/chapter2_case3_vocabulary_check/passages_nothing_found.csv`)
- Of those, coded environmental: 0 (`results/chapter2_case3_vocabulary_check/passages_nothing_found.csv`)
- Most that such text could add to the environmental share of calls (95% upper bound): 0.27 points (`results/chapter2_case3_vocabulary_check/passages_nothing_found.csv`)
- Environmental share of call passages, Biden's term: 3.67% (`results/corporate_presidential/env_coding/floor/estimates/by_part_term.csv`)
- Environmental share of call passages, Trump's second term: 1.87% (`results/corporate_presidential/env_coding/floor/estimates/by_part_term.csv`)

What it means: The fall on calls is not a product of where the lists looked. Companies did not keep the subject in words that the lists do not hold.

**3.1, paragraph 'Earnings calls from Biden's term to Trump's second'.** Insert after the sentence that begins "The fall came in two steps: from 5.3% in 2021":

> The fall is not a product of where the word lists looked: among the 736 sampled call passages of Trump's second term that no list identified, none was environmental, so such text could add at most 0.27 points to the share.

What it does not show:

- An exact count: the bound treats the sampled passages as independent draws.

### `other-studies-terms-on-calls`

Bears on: `calls-halved`, `calls-only-measure` (supports; proposed).

Counting the 100 leading climate bigrams of Sautner et al. (2023), with no model involved, gives the same course on calls: 0.49%, 0.83%, 1.55% and 0.74% of call passages over the four terms. Among the 304 companies with a sampled call in both of the last two terms the share fell by 0.80 points (0.53 to 1.12). The climate terms of Baz et al. (2026) fell from 0.41% to 0.12% among the same companies.

- Call passages with a bigram of Sautner et al., Obama's second term: 0.49% (`results/chapter2_case3_vocabulary_check/outside_lists_by_source_and_term.csv`)
- Call passages with a bigram of Sautner et al., Trump's first term: 0.83% (`results/chapter2_case3_vocabulary_check/outside_lists_by_source_and_term.csv`)
- Call passages with a bigram of Sautner et al., Biden's term: 1.55% (`results/chapter2_case3_vocabulary_check/outside_lists_by_source_and_term.csv`)
- Call passages with a bigram of Sautner et al., Trump's second term: 0.74% (`results/chapter2_case3_vocabulary_check/outside_lists_by_source_and_term.csv`)
- Change among the same companies, bigrams of Sautner et al., calls: -0.80 points (`results/chapter2_case3_vocabulary_check/outside_lists_change_same_companies.csv`)
- Change among the same companies, bigrams of Sautner et al., calls, lower bound: -1.12 points (`results/chapter2_case3_vocabulary_check/outside_lists_change_same_companies.csv`)
- Change among the same companies, bigrams of Sautner et al., calls, upper bound: -0.53 points (`results/chapter2_case3_vocabulary_check/outside_lists_change_same_companies.csv`)
- Companies with a sampled call in both terms: 304 (`results/chapter2_case3_vocabulary_check/outside_lists_change_same_companies.csv`)
- Call passages with a climate term of Baz et al., same companies, Biden's term: 0.41% (`results/chapter2_case3_vocabulary_check/outside_lists_change_same_companies.csv`)
- Call passages with a climate term of Baz et al., same companies, Trump's second term: 0.12% (`results/chapter2_case3_vocabulary_check/outside_lists_change_same_companies.csv`)

What it means: The headline for calls does not rest on the codebook or on the model that applied it: a published word list built for earnings calls shows the same rise and the same fall in this collection of calls.

**3.1, paragraph 'Earnings calls from Biden's term to Trump's second'.** Insert after the sentence that begins "The fall came in two steps: from 5.3% in 2021":

> Nor does the fall depend on our codebook or on the model that applied it. The 100 leading climate bigrams of Sautner et al. (2023), counted in the same calls, follow the same course: 0.49%, 0.83%, 1.55%, and 0.74% of call passages over the four terms. Among the 304 companies with a sampled call in both terms the share fell by 0.80 points (95% interval 0.53 to 1.12), and the climate terms of Baz et al. (2026) fell from 0.41% to 0.12%.

**Supplement 2.D.** Add:

> Table 2.D4. Share of passages that contain a term of each published list, by source and presidential term, with 95% intervals, and the change from Biden's term to Trump's second among the same companies. Rows: the 100 leading climate bigrams of Sautner et al. (2023), the climate terms of Baz et al. (2026), the loaded and the neutral environmental terms of Bochkay et al. (2026), and the environmental keywords of Artiga González et al. (2025). Values: `outside_lists_by_source_and_term.csv` and `outside_lists_change_same_companies.csv` in `results/chapter2_case3_vocabulary_check/`.

What it does not show:

- The exposure measure of Sautner et al. itself, which counts bigrams over a whole transcript: the count here is the share of passages with at least one of the 100 bigrams they print, matched approximately because they are printed in a reduced form.

### `words-changed-in-reports`

Bears on: `reports-held`, `selective-silence`, `single-record-studies` (extends; proposed).

Among the 266 companies with a sampled report in both terms, the share of report passages with a politically loaded term of Bochkay, Sellhorn and Weiß (2026) fell by 8.5 points (6.2 to 10.8) from Biden's term to Trump's second, and the share with one of their neutral terms rose by 5.5 points (2.9 to 8.2). 'ESG' went from 130.4 to 33.2 per 1,000 report passages. Among the 304 companies with a sampled call in both terms, the loaded share fell by 0.80 points (0.59 to 1.02) and the neutral share by 0.45 points (0.05 to 0.84).

- Companies with a sampled report in both terms: 266 (`results/chapter2_case3_vocabulary_check/outside_lists_change_same_companies.csv`)
- Reports, loaded terms, change among the same companies: -8.5 points (`results/chapter2_case3_vocabulary_check/outside_lists_change_same_companies.csv`)
- Reports, loaded terms, change among the same companies, lower bound: -10.8 points (`results/chapter2_case3_vocabulary_check/outside_lists_change_same_companies.csv`)
- Reports, loaded terms, change among the same companies, upper bound: -6.2 points (`results/chapter2_case3_vocabulary_check/outside_lists_change_same_companies.csv`)
- Reports, neutral terms, change among the same companies: 5.5 points (`results/chapter2_case3_vocabulary_check/outside_lists_change_same_companies.csv`)
- Reports, neutral terms, change among the same companies, lower bound: 2.9 points (`results/chapter2_case3_vocabulary_check/outside_lists_change_same_companies.csv`)
- Reports, neutral terms, change among the same companies, upper bound: 8.2 points (`results/chapter2_case3_vocabulary_check/outside_lists_change_same_companies.csv`)
- 'ESG' in reports, Biden's term: 130.4 per 1,000 passages (`results/chapter2_case3_vocabulary_check/outside_terms_by_source_and_term.csv`)
- 'ESG' in reports, Trump's second term: 33.2 per 1,000 passages (`results/chapter2_case3_vocabulary_check/outside_terms_by_source_and_term.csv`)
- Companies with a sampled call in both terms: 304 (`results/chapter2_case3_vocabulary_check/outside_lists_change_same_companies.csv`)
- Calls, loaded terms, change among the same companies: -0.80 points (`results/chapter2_case3_vocabulary_check/outside_lists_change_same_companies.csv`)
- Calls, loaded terms, change among the same companies, lower bound: -1.02 points (`results/chapter2_case3_vocabulary_check/outside_lists_change_same_companies.csv`)
- Calls, loaded terms, change among the same companies, upper bound: -0.59 points (`results/chapter2_case3_vocabulary_check/outside_lists_change_same_companies.csv`)
- Calls, neutral terms, change among the same companies: -0.45 points (`results/chapter2_case3_vocabulary_check/outside_lists_change_same_companies.csv`)
- Calls, neutral terms, change among the same companies, lower bound: -0.84 points (`results/chapter2_case3_vocabulary_check/outside_lists_change_same_companies.csv`)
- Calls, neutral terms, change among the same companies, upper bound: -0.05 points (`results/chapter2_case3_vocabulary_check/outside_lists_change_same_companies.csv`)
- Call passages with a neutral term that the codebook coded environmental, Biden's term: 71% (`results/chapter2_case3_vocabulary_check/outside_lists_by_source_and_term.csv`)
- Call passages with a neutral term that the codebook coded environmental, Trump's second term: 39% (`results/chapter2_case3_vocabulary_check/outside_lists_by_source_and_term.csv`)

What it means: Reports kept the subject and changed its words; calls lost both kinds of words. The two records differ in kind, not only in amount. This is the shift that Bochkay et al. found in 10-K filings, now found in sustainability reports and set beside the same companies' calls, which the introduction says no study had done.

**Abstract.** Replace the sentence that begins "Sustainability reports said no less (47.9%, then 49.9%)":

> Sustainability reports said no less (47.9%, then 49.9%), and more about climate with each term (17.1%, 20.6%, 27.7%, 29.1%), in different words: the term ESG fell by three quarters, from 130.4 to 33.2 of every 1,000 report passages.

**4, first paragraph.** Insert after the sentence that begins "Companies' silence was therefore selective: by record, by presidential term, and by subject.":

> The politically loaded vocabulary retreated in both records, and the subject retreated in only one.

**4.1, paragraph 'Studies of single records since the 2024 election'.** Insert after the sentence that begins "Bochkay et al. (2026) reported a shift from politically loaded terms to neutral terms in 10-K filings.":

> We found that shift in sustainability reports and not on earnings calls. Among the 266 companies with a sampled report in both terms, the share of report passages with one of their loaded terms fell by 8.5 points (95% interval 6.2 to 10.8) from Biden's term to Trump's second, and the share with one of their neutral terms rose by 5.5 points (2.9 to 8.2). The term ESG went from 130.4 to 33.2 of every 1,000 report passages while the environmental share of reports went from 47.9% to 49.9%. Among the 304 companies with a sampled call in both terms, the loaded share fell by 0.80 points (0.59 to 1.02) and the neutral share fell as well, by 0.45 points (0.05 to 0.84). In writing, companies kept the subject and changed its words. Aloud, they said half as much in any words.

What it does not show:

- What a passage says: these are counts of words, which is why the chapter's shares rest on the codebook and not on them.
- A change within each company: the comparison is of one set of companies in two terms.
- That a neutral term on a call marks an environmental passage: the codebook coded 71% of the call passages with a neutral term environmental in Biden's term and 39% in Trump's second.

### `calls-only-measure-on-both-records`

Bears on: `reports-held`, `calls-only-measure` (supports; proposed).

Among the same companies, the share of passages with one of the bigrams of Sautner et al. went from 1.55% to 0.75% on calls and from 21.5% to 21.3% in reports, a change of -0.26 points (-1.70 to 1.48). The climate terms of Baz et al. changed by 0.79 points (-0.43 to 2.11) in reports. By the codebook, passages about climate reached 29.1% of report passages in Trump's second term, their largest share of the four terms (17.1%, 20.6%, 27.7%, 29.1%).

- Calls with a bigram of Sautner et al., same companies, Biden's term: 1.55% (`results/chapter2_case3_vocabulary_check/outside_lists_change_same_companies.csv`)
- Calls with a bigram of Sautner et al., same companies, Trump's second term: 0.75% (`results/chapter2_case3_vocabulary_check/outside_lists_change_same_companies.csv`)
- Reports with a bigram of Sautner et al., same companies, Biden's term: 21.5% (`results/chapter2_case3_vocabulary_check/outside_lists_change_same_companies.csv`)
- Reports with a bigram of Sautner et al., same companies, Trump's second term: 21.3% (`results/chapter2_case3_vocabulary_check/outside_lists_change_same_companies.csv`)
- Change among the same companies, bigrams of Sautner et al., reports: -0.26 points (`results/chapter2_case3_vocabulary_check/outside_lists_change_same_companies.csv`)
- Change among the same companies, bigrams of Sautner et al., reports, lower bound: -1.70 points (`results/chapter2_case3_vocabulary_check/outside_lists_change_same_companies.csv`)
- Change among the same companies, bigrams of Sautner et al., reports, upper bound: 1.48 points (`results/chapter2_case3_vocabulary_check/outside_lists_change_same_companies.csv`)
- Change among the same companies, climate terms of Baz et al., reports: 0.79 points (`results/chapter2_case3_vocabulary_check/outside_lists_change_same_companies.csv`)
- Change among the same companies, climate terms of Baz et al., reports, lower bound: -0.43 points (`results/chapter2_case3_vocabulary_check/outside_lists_change_same_companies.csv`)
- Change among the same companies, climate terms of Baz et al., reports, upper bound: 2.11 points (`results/chapter2_case3_vocabulary_check/outside_lists_change_same_companies.csv`)
- Climate share of report passages, Biden's term, lower bound: 25.9% (`results/corporate_presidential/env_coding/floor/estimates/by_part_term.csv`)
- Climate share of report passages, Biden's term, upper bound: 29.6% (`results/corporate_presidential/env_coding/floor/estimates/by_part_term.csv`)
- Climate share of report passages, Trump's second term, lower bound: 27.1% (`results/corporate_presidential/env_coding/floor/estimates/by_part_term.csv`)
- Climate share of report passages, Trump's second term, upper bound: 31.3% (`results/corporate_presidential/env_coding/floor/estimates/by_part_term.csv`)

What it means: The chapter's claim about a calls-only measure is now tested with that measure's own vocabulary on both records of the same companies: it halves on calls and does not move in reports.

**4.1, paragraph 'Studies of single records since the 2024 election'.** Replace the sentence that begins "A measure of corporate attention to climate that is built from earnings calls alone":

> A measure of corporate attention to climate that is built from earnings calls alone, as the exposure measure of Sautner et al. (2023) is, records the retreat and nothing else. We counted that measure's own bigrams in both records of the same companies: from Biden's term to Trump's second the share of passages that contain one halved on calls (1.55% to 0.75%) and did not move in reports (21.5% and 21.3%), where passages about climate reached their largest share of the four terms (29.1%).

What it does not show:

- A rise in the climate share of reports at the last step alone: it went from 27.7% (25.9 to 29.6) to 29.1% (27.1 to 31.3), the two intervals overlap, and no interval for the change has been computed. The proposed wording rests on the level of the last term and on the count of bigrams, which both hold.

### `keyword-counts-miss-the-fall`

Bears on: `keywords-in-filings`, `single-record-studies`, `selective-silence` (extends; proposed).

The 19 environmental keywords of Artiga González, Calluzzo and Gopal (2025) appear in 6.48% of call passages in Biden's term and in 6.48% in Trump's second, a change of 0.01 points (-0.69 to 0.68) among the same 304 companies, while the environmental share of call passages halved. The bare word 'environment' accounts for 1,298 of the 1,481 call passages with a keyword in Biden's term, and the codebook coded 17% and then 6% of the call passages with a keyword environmental. In reports the loaded terms of Bochkay et al. fell by 8.5 points among the same companies while the environmental share held.

- Call passages with a keyword of Artiga González et al., Biden's term: 6.48% (`results/chapter2_case3_vocabulary_check/outside_lists_by_source_and_term.csv`)
- Call passages with a keyword of Artiga González et al., Trump's second term: 6.48% (`results/chapter2_case3_vocabulary_check/outside_lists_by_source_and_term.csv`)
- Change among the same companies, keywords of Artiga González et al., calls: 0.01 points (`results/chapter2_case3_vocabulary_check/outside_lists_change_same_companies.csv`)
- Change among the same companies, keywords of Artiga González et al., calls, lower bound: -0.69 points (`results/chapter2_case3_vocabulary_check/outside_lists_change_same_companies.csv`)
- Change among the same companies, keywords of Artiga González et al., calls, upper bound: 0.68 points (`results/chapter2_case3_vocabulary_check/outside_lists_change_same_companies.csv`)
- Companies with a sampled call in both terms: 304 (`results/chapter2_case3_vocabulary_check/outside_lists_change_same_companies.csv`)
- Call passages with the word 'environment', Biden's term: 1,298 (`results/chapter2_case3_vocabulary_check/outside_terms_by_source_and_term.csv`)
- Call passages with a keyword, Biden's term: 1,481 (`results/chapter2_case3_vocabulary_check/outside_lists_by_source_and_term.csv`)
- Call passages with a keyword that the codebook coded environmental, Biden's term: 17% (`results/chapter2_case3_vocabulary_check/outside_lists_by_source_and_term.csv`)
- Call passages with a keyword that the codebook coded environmental, Trump's second term: 6% (`results/chapter2_case3_vocabulary_check/outside_lists_by_source_and_term.csv`)
- Reports, loaded terms, change among the same companies: -8.5 points (`results/chapter2_case3_vocabulary_check/outside_lists_change_same_companies.csv`)

What it means: This adds a second dimension to the chapter's thesis. What a study finds depends on the record it reads and on whether it counts words or statements: a word count stayed flat through a halving on calls, and a word count fell while the subject held in reports. It also accounts for why studies of single records since the 2024 election disagree.

**Abstract.** Replace the sentence that begins "What a study finds depends on the record it reads and, on a REAP map, no longer on which run was kept.":

> What a study finds depends on the record it reads and on whether it counts words or statements and, on a REAP map, no longer on which run was kept.

**4.1, paragraph 'Studies of single records since the 2024 election'.** Insert after the sentence that begins "Environmental keywords in 10-K filings did not change significantly from 2024 to 2025":

> A count of those keywords cannot see the fall we measured. On our earnings calls the same 19 keywords appear in 6.48% of passages in Biden's term and in 6.48% in Trump's second, while environmental statements halved. The bare word 'environment' accounts for 1,298 of the 1,481 call passages with a keyword in Biden's term, and only 17% and then 6% of the call passages with a keyword made an environmental statement.

**4.1, paragraph 'Studies of single records since the 2024 election'.** Insert after the sentence that begins "Analysts' discussion on more than 10,000 earnings calls was more informative than management's presentation":

> Word counts misled in both directions. In reports the loaded terms fell by 8.5 points while the environmental share held, and on calls a published keyword list stayed flat while the environmental share halved. What a study finds depends on whether it counts words or statements, as well as on the record it reads.

**5, last paragraph.** Replace the sentence that begins "What a study finds depends on the record it reads and, on a REAP map, no longer on which run was kept.":

> What a study finds depends on the record it reads and on whether it counts words or statements and, on a REAP map, no longer on which run was kept.

What it does not show:

- What the keywords do in 10-K filings, or how that study counted them: they were counted here by plain matching in the passages of calls and reports. The proposed wording states what the keyword list does in the chapter's own two records.

### `energy-held-on-calls`

Bears on: `calls-halved`, `selective-silence` (extends; proposed).

Call passages about energy were 8.25% (6.51 to 10.26) of call passages in Biden's term and 9.18% (7.48 to 11.26) in Trump's second, while environmental passages went from 3.67% to 1.87%.

- Energy share of call passages, Biden's term: 8.25% (`results/corporate_presidential/env_coding/floor/estimates/by_part_term.csv`)
- Energy share of call passages, Biden's term, lower bound: 6.51% (`results/corporate_presidential/env_coding/floor/estimates/by_part_term.csv`)
- Energy share of call passages, Biden's term, upper bound: 10.26% (`results/corporate_presidential/env_coding/floor/estimates/by_part_term.csv`)
- Energy share of call passages, Trump's second term: 9.18% (`results/corporate_presidential/env_coding/floor/estimates/by_part_term.csv`)
- Energy share of call passages, Trump's second term, lower bound: 7.48% (`results/corporate_presidential/env_coding/floor/estimates/by_part_term.csv`)
- Energy share of call passages, Trump's second term, upper bound: 11.26% (`results/corporate_presidential/env_coding/floor/estimates/by_part_term.csv`)
- Environmental share of call passages, Biden's term: 3.67% (`results/corporate_presidential/env_coding/floor/estimates/by_part_term.csv`)
- Environmental share of call passages, Trump's second term: 1.87% (`results/corporate_presidential/env_coding/floor/estimates/by_part_term.csv`)

What it means: Companies did not stop talking about energy on calls. What left the call was the environmental statement, which says exactly what the silence consists of.

**3.1, paragraph 'Earnings calls from Biden's term to Trump's second'.** Insert after the sentence that begins "Environmental passages went from 3.7% of call passages to 1.9% (Table 2.3).":

> Companies did not stop talking about energy: passages about energy were 8.25% of call passages in Biden's term and 9.18% in Trump's second. What left the call was the environmental statement.

What it does not show:

- That the same statements were recast as statements about energy: the energy passages have not been split by whether they also carry an environmental code.

### `map-from-identified-text`

Bears on: `reference-map`, `what-left-the-calls` (limits; no change).

The reference map and the projected passages come from text that a list identified: 2 of the 2,174 presidential units, none of the 1,713 eligible call passages and 5 of the 13,134 eligible report passages came from text that no list identified.

- Presidential units of the reference map from text that no list identified: 2 (`results/chapter2_case3_vocabulary_check/presidential_reference_units_by_how_found.csv`)
- Eligible call passages: 1,713 (`results/chapter2_case3_vocabulary_check/eligible_company_passages_by_how_found.csv`)
- Eligible call passages from text that no list identified: 0 (`results/chapter2_case3_vocabulary_check/eligible_company_passages_by_how_found.csv`)
- Eligible report passages: 13,134 (`results/chapter2_case3_vocabulary_check/eligible_company_passages_by_how_found.csv`)
- Eligible report passages from text that no list identified: 5 (`results/chapter2_case3_vocabulary_check/eligible_company_passages_by_how_found.csv`)
- Share of environmental passages in text that no list identified, presidential speech: 7.4% (`results/chapter2_case3_vocabulary_check/passages_nothing_found.csv`)
- Share of environmental passages in text that no list identified, presidential written documents: 8.0% (`results/chapter2_case3_vocabulary_check/passages_nothing_found.csv`)
- Share of environmental passages in text that no list identified, calls: 2.5% (`results/chapter2_case3_vocabulary_check/passages_nothing_found.csv`)
- Share of environmental passages in text that no list identified, reports: 0.6% (`results/chapter2_case3_vocabulary_check/passages_nothing_found.csv`)
- Share of environmental passages in text that no list identified, presidential speech in Trump's first term: 24.6% (`results/chapter2_case3_vocabulary_check/passages_nothing_found.csv`)
- Share of environmental passages in text that no list identified, presidential speech in Trump's second term: 18.6% (`results/chapter2_case3_vocabulary_check/passages_nothing_found.csv`)
- Sampled environmental passages behind it, Trump's first term: 5 (`results/chapter2_case3_vocabulary_check/passages_nothing_found.csv`)
- Sampled environmental passages behind it, Trump's second term: 3 (`results/chapter2_case3_vocabulary_check/passages_nothing_found.csv`)

What it means: Table 2.3 is unaffected, because its shares are weighted. The map tables describe environmental language that a list identified, which for companies is nearly all of it (2.5% of the environmental passages of calls and 0.6% of reports lie outside). Nothing in the text follows from this.

What it does not show:

- The subjects of the presidential environmental passages that no list identified: weighted, they are 7.4% of the environmental passages of presidential speech and 8.0% of presidential written documents, and 24.6% and 18.6% for presidential speech in Trump's two terms, from 5 and 3 sampled passages.

### `second-reader`

Bears on: `coding-by-a-model`, `reports-held` (qualifies; no change).

In the earlier check of the codes, a second, stronger reader coded 8 of 400 passages that no list identified as environmental, against 4 for the reader that coded the whole sample: 5 against 2 in reports, 3 against 2 in presidential written documents, and none for either reader in calls or in presidential speech.

- All sources, of 400, reader of the whole sample: 4 (`results/chapter2_case3_vocabulary_check/two_readers_on_passages_nothing_found.csv`)
- All sources, of 400, second reader: 8 (`results/chapter2_case3_vocabulary_check/two_readers_on_passages_nothing_found.csv`)
- Reports, of 100, reader of the whole sample: 2 (`results/chapter2_case3_vocabulary_check/two_readers_on_passages_nothing_found.csv`)
- Reports, of 100, second reader: 5 (`results/chapter2_case3_vocabulary_check/two_readers_on_passages_nothing_found.csv`)
- Presidential written documents, of 100, reader of the whole sample: 2 (`results/chapter2_case3_vocabulary_check/two_readers_on_passages_nothing_found.csv`)
- Presidential written documents, of 100, second reader: 3 (`results/chapter2_case3_vocabulary_check/two_readers_on_passages_nothing_found.csv`)
- Calls, of 100, reader of the whole sample: 0 (`results/chapter2_case3_vocabulary_check/two_readers_on_passages_nothing_found.csv`)
- Calls, of 100, second reader: 0 (`results/chapter2_case3_vocabulary_check/two_readers_on_passages_nothing_found.csv`)
- Presidential speech, of 100, reader of the whole sample: 0 (`results/chapter2_case3_vocabulary_check/two_readers_on_passages_nothing_found.csv`)
- Presidential speech, of 100, second reader: 0 (`results/chapter2_case3_vocabulary_check/two_readers_on_passages_nothing_found.csv`)

What it means: If the second reader is right, the shares for reports and for presidential written documents are slightly higher than reported, which strengthens 'no less in writing'. The estimates for calls are not touched. Nothing in the text follows from this.

What it does not show:

- A reading by a person: both readers are language models.

### `unlisted-wording-in-2025-reports`

Bears on: `reports-held` (supports; no change).

Of the sampled report passages that no list identified, the codebook coded 12 of 385 environmental in Trump's second term, against 3 of 589 in Biden's term. Weighted, such text holds 1.0% of the environmental passages of reports in Trump's second term and 0.2% in Biden's.

- Sampled report passages that no list identified, Trump's second term: 385 (`results/chapter2_case3_vocabulary_check/passages_nothing_found.csv`)
- Of those, coded environmental: 12 (`results/chapter2_case3_vocabulary_check/passages_nothing_found.csv`)
- Sampled report passages that no list identified, Biden's term: 589 (`results/chapter2_case3_vocabulary_check/passages_nothing_found.csv`)
- Of those, coded environmental: 3 (`results/chapter2_case3_vocabulary_check/passages_nothing_found.csv`)
- Share of environmental report passages in text that no list identified, Trump's second term: 1.0% (`results/chapter2_case3_vocabulary_check/passages_nothing_found.csv`)
- Share of environmental report passages in text that no list identified, Biden's term: 0.2% (`results/chapter2_case3_vocabulary_check/passages_nothing_found.csv`)

What it means: A side result that points the same way as the finding that reports kept the subject in other words: in the reports that cover 2025, more of the environmental passages hold none of the words of the seven lists. Nothing in the text follows from it.

What it does not show:

- A change of wording on its own account: it rests on 12 and 3 sampled passages.

## Results behind the chapter with no entry yet

- The reference map, its expert reading and its stability across seeds (Sections 3.2 and 3.5): results/corporate_presidential/case3_rebuild/
- The comparison with five existing methods on three corpora (Supplement 2.C): results/chapter2_comparison/
- The further coding of 2,313 company passages and the expert checks (Supplement 2.A)
- The case studies of generative AI and art and of Korean forest policy (Sections 2.5 and 3.6)
- The saved estimates behind Table 2.3 serve here as the source of numbers and have no entry of their own: results/corporate_presidential/env_coding/floor/estimates/
