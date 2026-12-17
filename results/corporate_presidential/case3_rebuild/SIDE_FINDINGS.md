# Case 3: side results worth keeping

Working notes: results that came out along the way and are not part of the chapter's line of argument, each with the
file its numbers come from. Some come from earlier builds, so their counts and dates can differ from the chapter's.

Entries 9 to 20 come from the record of topic counts by source and period
(`counts/topic_metrics.json`, written by `run_case3_rebuild.py metrics`;
schema in `scripts/case3_rebuild/metrics.py`).

Unless marked otherwise the numbers are for 430 companies and all
presidential documents in the table, as of 21 November 2026. Report figures
(entries 13 to 15, 23 and 24) are as of 22 November 2026, when the reports
of all companies in use were added: 2,258 report files of 377 companies in
place of 696 files of 100 (`table/summary.json`). Counts of
documents and calls "with a climate statement" are lower bounds: passages
that were not labelled can only add documents.

## 1. Climate statements nearly vanish from presidential text in both Trump terms

Documents with at least one climate statement
(`counts/counts.json`, `documents_over_time.by_kind_and_term`). The unit is
the document or the call, not the passage.

| Term | Presidential spoken documents | Presidential written documents | Company calls |
|---|---|---|---|
| Obama, second term | 289 of 1,009 (29%) | 36 of 985 (4%) | 288 of 5,345 (5%) |
| Trump, first term | 50 of 1,199 (4%) | 6 of 1,120 (1%) | 703 of 6,032 (12%) |
| Biden | 403 of 1,105 (36%) | 121 of 1,481 (8%) | 1,990 of 6,148 (32%) |
| Trump, second term so far | 42 of 579 (7%) | 9 of 693 (1%) | 248 of 1,659 (15%) |

In both Trump terms fewer than one spoken document in ten carries a climate
statement, against about three in ten under Obama and more than a third
under Biden.

The same at the level of passages, presidential speech only
(`counts/counts.json`, `by_group_term`; estimates):

| Term | Passages | About climate | Share |
|---|---|---|---|
| Obama, second term | 14,107 | 774 | 5.5% |
| Trump, first term | 36,392 | 103 | 0.3% |
| Biden | 19,128 | 1,112 | 5.8% |
| Trump, second term so far | 32,319 | 69 | 0.2% |

## 2. Company climate talk does not simply follow the president

Same table, last column. The share of calls with a climate statement rose
through Trump's first term while presidential climate talk collapsed,
peaked under Biden, and fell in Trump's second term but stayed above its
first-term level. The second Trump term is partial.

## 3. Which sectors talk about climate on their calls

Calls with at least one climate statement, and with any climate or energy
statement, by sector (`counts/counts.json`,
`documents_over_time.calls_by_sector`):

| Sector | Calls with a climate statement | Calls with a climate or energy statement |
|---|---|---|
| Utilities | 765 of 1,107 (69%) | 1,097 of 1,107 (99%) |
| Energy | 340 of 902 (38%) | 902 of 902 (100%) |
| Basic Materials | 252 of 700 (36%) | 649 of 700 (93%) |
| Industrials | 632 of 2,911 (22%) | 2,301 of 2,911 (79%) |
| Consumer Cyclical | 319 of 2,646 (12%) | 1,272 of 2,646 (48%) |
| Financial Services | 311 of 2,787 (11%) | 1,218 of 2,787 (44%) |
| Real Estate | 149 of 1,393 (11%) | 601 of 1,393 (43%) |
| Consumer Defensive | 123 of 1,261 (10%) | 611 of 1,261 (48%) |
| Technology | 236 of 2,753 (9%) | 1,341 of 2,753 (49%) |
| Communication Services | 24 of 637 (4%) | 112 of 637 (18%) |
| Healthcare | 78 of 2,087 (4%) | 315 of 2,087 (15%) |

## 4. A few companies hold much of the talk

Among labelled call passages (`counts/counts.json`, `companies`):
26 companies hold half of the climate passages, of
321 companies with any; 36 companies hold half of the passages on
subject, of 417.

## 5. Analysts rarely ask about climate, and mostly get a climate answer when they do

Of 528,222 analyst question turns, 22,560 are on subject and
1,033 are about climate; 797 of those climate questions are
followed by an answer about climate (`counts/counts.json`, `questions`).

## 6. A keyword list finds climate statements but misses half of the energy talk on calls

First build, from the audit (`audit/agreement.json`, `estimates`): the
earlier keyword list finds 67% of on-subject passages in presidential
speech and 67% in prepared remarks, but 49% in answers and 53% in
analyst questions.

## 7. The added companies talk about the subject less

Among labelled call passages that match a keyword, 544 of 670 are
on subject in the pilot of the added companies, against 26,124 of 29,860 in
the first build, which was half energy-exposed companies by design
(`extension/label_plan.json`).

## 8. Method side results (written up elsewhere)

- On raw text vectors a map of several kinds of speech sorts by who is
  speaking; removing each source's average changes that
  (`README.md`, "The speech maps").
- Placement by closeness alone puts about a third of unrelated text on the
  map; a comparison with a background of off-subject text separates it
  (`preliminary/README.md`; `docs/2026-11-21-case3-background-comparison.md`).
- Forty of the 330 added companies open their calls under an earlier or
  shorter name, which a name check has to know about
  (`extension/README.md`).

## 9. In Trump's second term the president talks about energy more than in any other term, and almost never as climate

Spoken presidential documents (`counts/topic_metrics.json`, rows for `pres_speech` by term):

| Term | With a climate or energy statement | With a climate statement |
|---|---|---|
| Obama, second term | 438 of 1,009 (43%) | 289 of 1,009 (29%) |
| Trump, first term | 290 of 1,199 (24%) | 50 of 1,199 (4%) |
| Biden | 521 of 1,105 (47%) | 403 of 1,105 (36%) |
| Trump, second term so far | 320 of 579 (55%) | 42 of 579 (7%) |

## 10. How much of presidential climate talk is a commitment

Share of climate statements whose main statement is a target, pledge or plan (estimates; same file):

| Term | In speech | In written documents |
|---|---|---|
| Obama, second term | 69 of 774 (9%) | 7 of 87 (8%) |
| Trump, first term | 6 of 103 (6%) | 0 of 14 (0%) |
| Biden | 225 of 1,112 (20%) | 45 of 255 (18%) |
| Trump, second term so far | 1 of 69 (1%) | 0 of 19 (0%) |

## 11. On calls, climate is brought up by management in the script, not by analysts

Of 19,184 calls, 3,229 carry a climate statement. In 2,679 of them it is in the prepared remarks; in 550 it appears only in the questions and answers. An analyst's question carries a climate statement in 695 calls (`counts/calls_who_raises_climate.csv`). All are lower bounds.

| Term | Calls | Climate in the prepared remarks | Climate in an analyst's question | Climate only after the prepared remarks |
|---|---|---|---|---|
| Obama, second term | 5,345 | 193 of 5,345 (4%) | 61 of 5,345 (1%) | 95 of 5,345 (2%) |
| Trump, first term | 6,032 | 551 of 6,032 (9%) | 136 of 6,032 (2%) | 152 of 6,032 (3%) |
| Biden | 6,148 | 1,750 of 6,148 (28%) | 449 of 6,148 (7%) | 240 of 6,148 (4%) |
| Trump, second term so far | 1,659 | 185 of 1,659 (11%) | 49 of 1,659 (3%) | 63 of 1,659 (4%) |

## 12. Company climate talk became more of a passing mention, and its commitments fell back

Management speech on calls (estimates; `counts/topic_metrics.json`). Passing: the climate statement is a clause or a list item in a passage about something else.

| Term | Prepared remarks: climate passages | Passing | Commitments | Answers: climate passages | Passing | Commitments |
|---|---|---|---|---|---|---|
| Obama, second term | 314 | 15% | 14% | 268 | 7% | 4% |
| Trump, first term | 1,158 | 22% | 23% | 783 | 16% | 11% |
| Biden | 4,142 | 30% | 21% | 2,738 | 19% | 11% |
| Trump, second term so far | 349 | 33% | 10% | 250 | 21% | 8% |

## 13. Reports keep talking about climate when calls stop

Report files and calls with a climate statement, by the term of the year covered or of the call (`counts/topic_metrics.json`, rows by term). Reports are those of the 377 companies in use that have report files; only a sample of report passages is labelled, so the report figures are lower bounds. Updated on 22 November 2026: on the first 100 companies the report column read 52 of 73, 177 of 219, 303 of 326 and 70 of 78.

| Term | Report files | Calls (prepared remarks) |
|---|---|---|
| Obama, second term | 142 of 200 (71%) | 193 of 5,343 (4%) |
| Trump, first term | 539 of 692 (78%) | 551 of 6,030 (9%) |
| Biden | 987 of 1,090 (91%) | 1,750 of 6,147 (28%) |
| Trump, second term so far | 248 of 276 (90%) | 185 of 1,659 (11%) |

In reports for 2025, 90% of files still carry a climate statement, while the share of calls with one in the prepared remarks fell from 28% to 11%.

## 14. What sits next to the subject: other environmental matters

Estimated passages over the whole window (`counts/topic_metrics.json`, rows for `all`). Other environment is water, waste, pollution, nature, and weather or disasters with no stated tie to climate.

| Source | On subject (climate or energy) | Of which climate | Other environment |
|---|---|---|---|
| Presidential speech | 6,040 | 2,063 | 3,575 |
| Presidential written | 1,179 | 375 | 1,351 |
| Calls: prepared remarks | 44,390 | 5,961 | 17,941 |
| Calls: answers | 54,988 | 4,041 | 16,236 |
| Calls: analyst questions | 27,468 | 1,093 | 6,649 |
| Reports | 118,801 | 88,642 | 88,155 |

Presidential written documents say more about other environmental matters than about climate and energy.

## 15. What kind of statement each source makes

Share of on-subject passages by the kind of their main statement, and the same for climate statements only (estimates; same rows):

| Source | Commitment | Action | Claim | Question | Climate: commitment | Climate: action | Climate: claim |
|---|---|---|---|---|---|---|---|
| Presidential speech | 10% | 25% | 63% | 2% | 15% | 31% | 53% |
| Presidential written | 10% | 60% | 31% | 0% | 14% | 52% | 34% |
| Calls: prepared remarks | 7% | 30% | 63% | 0% | 20% | 42% | 37% |
| Calls: answers | 4% | 14% | 80% | 1% | 10% | 20% | 70% |
| Calls: analyst questions | 0% | 0% | 7% | 93% | 0% | 0% | 3% |
| Reports | 12% | 46% | 41% | 0% | 15% | 46% | 39% |

## 16. Marker phrases, counted in the text with no label involved

Share of documents that use the phrase at least once (`counts/marker_phrases.csv`; patterns in `counts/topic_metrics.json`).

| Phrase | Presidential speech: Obama | Trump I | Biden | Trump II | Calls: Obama | Trump I | Biden | Trump II |
|---|---|---|---|---|---|---|---|---|
| climate change | 24.7% | 0.6% | 18.2% | 2.2% | 0.3% | 2.1% | 5.3% | 1.0% |
| global warming | 0.6% | 0.6% | 5.7% | 2.8% | 0.2% | 0.4% | 0.4% | 0.1% |
| net zero | 0.0% | 0.2% | 2.5% | 0.0% | 0.3% | 0.8% | 7.1% | 0.9% |
| carbon neutral | 0.1% | 0.0% | 0.0% | 0.0% | 0.0% | 0.6% | 2.8% | 0.2% |
| ESG | 0.0% | 0.0% | 0.0% | 0.7% | 0.4% | 5.0% | 17.0% | 1.1% |
| sustainability | 7.3% | 1.2% | 5.1% | 2.4% | 45.7% | 51.4% | 62.3% | 52.0% |
| energy transition | 0.0% | 0.0% | 1.5% | 0.0% | 0.1% | 0.8% | 7.1% | 2.9% |
| clean energy | 19.3% | 0.1% | 18.6% | 0.0% | 1.4% | 3.0% | 7.7% | 4.7% |
| renewable | 6.1% | 0.3% | 3.2% | 0.3% | 6.4% | 9.3% | 17.1% | 9.9% |
| fossil fuel | 2.2% | 0.2% | 2.7% | 0.5% | 0.3% | 0.8% | 1.7% | 0.7% |
| energy independence | 2.0% | 2.2% | 0.6% | 0.5% | 0.2% | 0.2% | 0.5% | 0.9% |
| energy dominance | 0.0% | 0.8% | 0.0% | 1.9% | 0.0% | 0.0% | 0.0% | 0.7% |
| energy security | 1.3% | 0.8% | 1.8% | 0.0% | 0.1% | 0.3% | 1.6% | 2.8% |
| drilling | 0.5% | 1.3% | 2.0% | 10.2% | 17.9% | 14.6% | 13.5% | 13.9% |
| carbon capture | 0.1% | 0.0% | 1.1% | 0.0% | 0.1% | 0.7% | 3.8% | 1.4% |
| hydrogen | 0.1% | 0.0% | 2.4% | 1.0% | 0.8% | 1.5% | 6.3% | 1.4% |
| electric vehicle | 0.4% | 0.0% | 11.7% | 4.3% | 1.3% | 5.7% | 13.6% | 9.3% |
| data center | 0.0% | 0.0% | 0.6% | 2.4% | 7.8% | 10.8% | 16.5% | 29.5% |
| Inflation Reduction Act | 0.0% | 0.0% | 11.6% | 0.7% | 0.0% | 0.0% | 3.0% | 1.4% |
| Paris agreement | 2.4% | 2.3% | 2.5% | 2.1% | 0.0% | 0.2% | 0.9% | 0.0% |
| Green New Deal | 0.0% | 1.0% | 0.0% | 6.9% | 0.0% | 0.0% | 0.0% | 0.0% |
| tariff | 1.8% | 16.7% | 0.8% | 50.1% | 3.0% | 17.6% | 5.1% | 61.5% |

On calls by year, for four phrases:

| Year | Calls | ESG | net zero | data center | tariff |
|---|---|---|---|---|---|
| 2013 | 1,073 | 0.3% | 0.2% | 6.6% | 3.4% |
| 2014 | 1,362 | 0.4% | 0.4% | 8.4% | 2.7% |
| 2015 | 1,431 | 0.1% | 0.2% | 7.8% | 2.8% |
| 2016 | 1,456 | 0.5% | 0.3% | 8.2% | 3.2% |
| 2017 | 1,476 | 0.8% | 0.2% | 10.2% | 5.2% |
| 2018 | 1,482 | 2.0% | 0.1% | 10.3% | 24.8% |
| 2019 | 1,534 | 4.4% | 0.6% | 10.6% | 28.9% |
| 2020 | 1,548 | 12.2% | 2.3% | 11.9% | 11.3% |
| 2021 | 1,546 | 27.3% | 9.4% | 13.6% | 5.8% |
| 2022 | 1,533 | 25.4% | 9.6% | 14.3% | 3.3% |
| 2023 | 1,512 | 11.4% | 6.0% | 14.4% | 2.1% |
| 2024 | 1,552 | 4.1% | 3.6% | 23.5% | 8.8% |
| 2025 | 1,009 | 1.4% | 1.1% | 28.0% | 72.1% |
| 2026 | 670 | 0.6% | 0.6% | 31.6% | 44.8% |

The last two years hold fewer calls than the others, so their shares rest on a partial set.

## 17. The yearly course

Calls with a climate statement anywhere, and with one in an analyst's question (`counts/calls_who_raises_climate.csv`), next to spoken presidential documents with a climate statement (`counts/topic_metrics_rows.csv`):

| Year | Calls with a climate statement | Analyst asked about climate | Presidential spoken documents with a climate statement |
|---|---|---|---|
| 2013 | 53 of 1,073 (5%) | 11 of 1,073 (1%) | 45 of 229 (20%) |
| 2014 | 67 of 1,362 (5%) | 22 of 1,362 (2%) | 69 of 263 (26%) |
| 2015 | 87 of 1,431 (6%) | 17 of 1,431 (1%) | 77 of 268 (29%) |
| 2016 | 81 of 1,456 (6%) | 11 of 1,456 (1%) | 96 of 240 (40%) |
| 2017 | 88 of 1,476 (6%) | 11 of 1,476 (1%) | 18 of 335 (5%) |
| 2018 | 111 of 1,482 (7%) | 14 of 1,482 (1%) | 5 of 286 (2%) |
| 2019 | 196 of 1,534 (13%) | 32 of 1,534 (2%) | 11 of 271 (4%) |
| 2020 | 303 of 1,548 (20%) | 78 of 1,548 (5%) | 17 of 311 (5%) |
| 2021 | 585 of 1,546 (38%) | 159 of 1,546 (10%) | 98 of 277 (35%) |
| 2022 | 565 of 1,533 (37%) | 124 of 1,533 (8%) | 121 of 286 (42%) |
| 2023 | 457 of 1,512 (30%) | 82 of 1,512 (5%) | 110 of 274 (40%) |
| 2024 | 386 of 1,552 (25%) | 84 of 1,552 (5%) | 71 of 258 (28%) |
| 2025 | 168 of 1,009 (17%) | 32 of 1,009 (3%) | 29 of 371 (8%) |
| 2026 | 82 of 670 (12%) | 18 of 670 (3%) | 17 of 223 (8%) |

## 18. The same companies followed over time: the rise and the fall are not a change in who is covered

Calls with a climate statement, for fixed sets of companies (`counts/same_companies_over_time.csv`):

The 378 companies with a call in each of the four terms:

| Term | Calls with a climate statement | Companies with at least one |
|---|---|---|
| Obama, second term | 284 of 5,010 (6%) | 83 |
| Trump, first term | 652 of 5,654 (12%) | 161 |
| Biden | 1,816 of 5,746 (32%) | 274 |
| Trump, second term so far | 213 of 1,500 (14%) | 88 |

The 247 companies with a call in every year from 2013 to 2024:

| Year | Calls with a climate statement | Companies with at least one |
|---|---|---|
| 2013 | 50 of 900 (6%) | 29 |
| 2014 | 57 of 958 (6%) | 30 |
| 2015 | 68 of 966 (7%) | 35 |
| 2016 | 66 of 962 (7%) | 30 |
| 2017 | 75 of 971 (8%) | 37 |
| 2018 | 81 of 964 (8%) | 40 |
| 2019 | 143 of 972 (15%) | 71 |
| 2020 | 207 of 967 (21%) | 95 |
| 2021 | 388 of 966 (40%) | 157 |
| 2022 | 371 of 971 (38%) | 145 |
| 2023 | 308 of 969 (32%) | 122 |
| 2024 | 257 of 973 (26%) | 103 |
| 2025 | 100 of 618 (16%) | 54 |
| 2026 | 47 of 385 (12%) | 38 |

Company by company, between consecutive terms (`counts/company_change_between_terms.csv`): the share of a company's calls with a climate statement

| From | To | Companies with calls in both | Rose | Fell | Unchanged | Median change |
|---|---|---|---|---|---|---|
| Obama, second term | Trump, first term | 403 | 141 | 28 | 234 | +0.0 points |
| Trump, first term | Biden | 406 | 276 | 29 | 101 | +12.5 points |
| Biden | Trump, second term so far | 405 | 21 | 269 | 115 | -12.5 points |

## 19. Timing: presidential climate talk switches at the inauguration; company climate talk moves earlier and gradually

Share of calls, and of spoken presidential documents, with a climate statement by calendar quarter (`counts/by_quarter.csv`). Quarters with few documents are shown with their counts; calls are thin from 2025Q3.

| Quarter | Calls | Presidential spoken documents |
|---|---|---|
| 2016Q1 | 22 of 355 (6%) | 24 of 65 (37%) |
| 2016Q2 | 21 of 369 (6%) | 18 of 58 (31%) |
| 2016Q3 | 20 of 364 (5%) | 23 of 58 (40%) |
| 2016Q4 | 18 of 368 (5%) | 31 of 59 (53%) |
| 2017Q1 | 23 of 367 (6%) | 3 of 105 (3%) |
| 2017Q2 | 21 of 370 (6%) | 5 of 66 (8%) |
| 2017Q3 | 19 of 366 (5%) | 7 of 85 (8%) |
| 2017Q4 | 25 of 373 (7%) | 3 of 79 (4%) |
| 2018Q1 | 29 of 386 (8%) | 2 of 79 (3%) |
| 2018Q2 | 27 of 366 (7%) | 1 of 77 (1%) |
| 2018Q3 | 26 of 363 (7%) | 1 of 59 (2%) |
| 2018Q4 | 29 of 367 (8%) | 1 of 71 (1%) |
| 2019Q1 | 38 of 382 (10%) | 0 of 54 (0%) |
| 2019Q2 | 45 of 382 (12%) | 5 of 62 (8%) |
| 2019Q3 | 48 of 387 (12%) | 3 of 88 (3%) |
| 2019Q4 | 65 of 383 (17%) | 3 of 67 (4%) |
| 2020Q1 | 83 of 386 (22%) | 2 of 88 (2%) |
| 2020Q2 | 45 of 384 (12%) | 4 of 97 (4%) |
| 2020Q3 | 74 of 391 (19%) | 11 of 105 (10%) |
| 2020Q4 | 101 of 387 (26%) | 0 of 21 (0%) |
| 2021Q1 | 141 of 391 (36%) | 11 of 55 (20%) |
| 2021Q2 | 142 of 382 (37%) | 20 of 65 (31%) |
| 2021Q3 | 141 of 385 (37%) | 32 of 83 (39%) |
| 2021Q4 | 161 of 388 (41%) | 35 of 74 (47%) |
| 2022Q1 | 162 of 387 (42%) | 26 of 70 (37%) |
| 2022Q2 | 142 of 380 (37%) | 31 of 74 (42%) |
| 2022Q3 | 139 of 382 (36%) | 32 of 76 (42%) |
| 2022Q4 | 122 of 384 (32%) | 32 of 66 (48%) |
| 2023Q1 | 117 of 381 (31%) | 17 of 58 (29%) |
| 2023Q2 | 127 of 380 (33%) | 34 of 81 (42%) |
| 2023Q3 | 106 of 374 (28%) | 35 of 70 (50%) |
| 2023Q4 | 107 of 377 (28%) | 24 of 65 (37%) |
| 2024Q1 | 104 of 386 (27%) | 21 of 64 (33%) |
| 2024Q2 | 89 of 387 (23%) | 20 of 61 (33%) |
| 2024Q3 | 102 of 386 (26%) | 17 of 76 (22%) |
| 2024Q4 | 91 of 393 (23%) | 13 of 57 (23%) |
| 2025Q1 | 72 of 387 (19%) | 14 of 113 (12%) |
| 2025Q2 | 54 of 338 (16%) | 4 of 86 (5%) |
| 2025Q3 | 22 of 140 (16%) | 4 of 97 (4%) |
| 2025Q4 | 20 of 144 (14%) | 7 of 75 (9%) |
| 2026Q1 | 34 of 273 (12%) | 5 of 63 (8%) |
| 2026Q2 | 48 of 397 (12%) | 3 of 61 (5%) |
| 2026Q3 | no calls | 3 of 79 (4%) |
| 2026Q4 | no calls | 6 of 20 (30%) |

## 20. Every sector rose under Biden and fell in Trump's second term

Calls with a climate statement by company sector and term (`counts/calls_by_sector_and_term.csv`):

| Sector | Obama, second term | Trump, first term | Biden | Trump, second term so far |
|---|---|---|---|---|
| Utilities | 170 of 314 (54%) | 231 of 339 (68%) | 325 of 360 (90%) | 39 of 94 (41%) |
| Energy | 16 of 310 (5%) | 86 of 276 (31%) | 198 of 235 (84%) | 40 of 81 (49%) |
| Basic Materials | 10 of 181 (6%) | 54 of 206 (26%) | 159 of 239 (67%) | 29 of 74 (39%) |
| Industrials | 39 of 776 (5%) | 95 of 886 (11%) | 444 of 969 (46%) | 54 of 280 (19%) |
| Consumer Cyclical | 19 of 786 (2%) | 85 of 855 (10%) | 197 of 779 (25%) | 18 of 226 (8%) |
| Financial Services | 16 of 812 (2%) | 55 of 870 (6%) | 211 of 882 (24%) | 29 of 223 (13%) |
| Consumer Defensive | 3 of 372 (1%) | 19 of 399 (5%) | 91 of 398 (23%) | 10 of 92 (11%) |
| Real Estate | 5 of 360 (1%) | 32 of 460 (7%) | 101 of 451 (22%) | 11 of 122 (9%) |
| Technology | 6 of 694 (1%) | 35 of 884 (4%) | 182 of 942 (19%) | 13 of 233 (6%) |
| Healthcare | 1 of 562 (0%) | 5 of 654 (1%) | 67 of 690 (10%) | 5 of 181 (3%) |
| Communication Services | 3 of 178 (2%) | 6 of 203 (3%) | 15 of 203 (7%) | 0 of 53 (0%) |

## 21. On the new map, the clusters companies moved into and out of

Company passages per cluster and term on the centred map of 430 companies, two levels (`placement/extended_centred/cluster_term_sector_two_level.csv.gz`; passages that form the map and passages placed on it). Updated on 22 November 2026: the report passages of all companies in use were added to the placement, and calls and reports are now shown apart.

Calls (prepared remarks, answers and analyst questions). Terms differ in length: there are 5,343, 6,030, 6,147, 1,659 calls with prepared remarks in the four terms, so compare across clusters within a term, or divide by the calls.

| Cluster | Words | Who | Obama, second term | Trump, first term | Biden | Trump, second term so far |
|---|---|---|---|---|---|---|
| 0 | plan, energy, customers, state, rate, generation, gas | companies | 2,597 | 2,812 | 3,495 | 1,042 |
| 1 | growth, gas, million, prices, business, oil, fuel | companies | 15,457 | 9,827 | 7,981 | 2,522 |
| 2 | climate, energy, jobs, america, clean, world, change | presidents | 36 | 85 | 190 | 20 |
| 3 | customers, market, power, growth, business, energy, electric | companies | 582 | 1,571 | 3,363 | 874 |
| 4 | coal, country, american, energy, climate, beautiful, scam | presidents | 15 | 17 | 4 | 4 |
| 5 | prices, oil, price, gasoline, gas, inflation, gallon | shared | 268 | 112 | 101 | 24 |
| 6 | oil, russia, energy, venezuela, world, country, doing | presidents | 162 | 105 | 85 | 51 |
| 7 | carbon, hydrogen, energy, projects, capture, project, gas | companies | 545 | 897 | 2,088 | 383 |
| 8 | ethanol, demand, renewable, renewable diesel, diesel, feedstocks, soybean | shared | 166 | 176 | 372 | 111 |
| 9 | emissions, sustainability, carbon, esg, customers, energy, company | companies | 14 | 120 | 583 | 36 |
| 10 | climate, esg, risk, clients, change, data, climate change | companies | 13 | 99 | 407 | 51 |

Reports. There are 200, 692, 1,090, 276 report files in the four terms.

| Cluster | Words | Who | Obama, second term | Trump, first term | Biden | Trump, second term so far |
|---|---|---|---|---|---|---|
| 0 | plan, energy, customers, state, rate, generation, gas | companies | 31 | 79 | 282 | 70 |
| 1 | growth, gas, million, prices, business, oil, fuel | companies | 118 | 284 | 680 | 160 |
| 2 | climate, energy, jobs, america, clean, world, change | presidents | 13 | 52 | 155 | 30 |
| 3 | customers, market, power, growth, business, energy, electric | companies | 47 | 187 | 415 | 105 |
| 4 | coal, country, american, energy, climate, beautiful, scam | presidents | 1 | 0 | 4 | 2 |
| 5 | prices, oil, price, gasoline, gas, inflation, gallon | shared | 1 | 1 | 8 | 2 |
| 6 | oil, russia, energy, venezuela, world, country, doing | presidents | 0 | 2 | 6 | 1 |
| 7 | carbon, hydrogen, energy, projects, capture, project, gas | companies | 26 | 123 | 351 | 74 |
| 8 | ethanol, demand, renewable, renewable diesel, diesel, feedstocks, soybean | shared | 1 | 11 | 29 | 9 |
| 9 | emissions, sustainability, carbon, esg, customers, energy, company | companies | 35 | 179 | 422 | 87 |
| 10 | climate, esg, risk, clients, change, data, climate change | companies | 12 | 119 | 396 | 109 |

On calls, the two company clusters about sustainability and about climate risk (9 and 10) grow four to five times from Trump's first term to Biden's and shrink again in Trump's second term, faster than the number of calls. In reports the same two clusters keep their weight in the second Trump term.

## 22. On the new map, Obama and Biden share a cluster and Trump has his own

Presidential passages per cluster and term, speech and written text together (same file), for the clusters with more than a handful:

| Cluster | Words | Who | Obama, second term | Trump, first term | Biden | Trump, second term so far |
|---|---|---|---|---|---|---|
| 2 | climate, energy, jobs, america, clean, world, change | presidents | 607 | 57 | 934 | 16 |
| 4 | coal, country, american, energy, climate, beautiful, scam | presidents | 8 | 160 | 33 | 210 |
| 5 | prices, oil, price, gasoline, gas, inflation, gallon | shared | 14 | 45 | 150 | 178 |
| 6 | oil, russia, energy, venezuela, world, country, doing | presidents | 28 | 125 | 40 | 286 |
| 8 | ethanol, demand, renewable, renewable diesel, diesel, feedstocks, soybean | shared | 1 | 15 | 0 | 5 |

## 23. Reports: climate text per report more than doubled and stayed; the share that is a commitment fell back after 2021

Report files by the year they cover (`counts/topic_metrics.json`, rows for reports by year; 377 companies). Passages are estimates from the labelled sample; a file "with a climate statement" is a lower bound.

| Year | Report files | With a climate statement | Estimated climate passages per file | Of climate passages: commitments | Of climate passages: passing mentions |
|---|---|---|---|---|---|
| 2015 | 92 | 67 (73%) | 22 | 11% | 27% |
| 2016 | 108 | 75 (69%) | 21 | 13% | 23% |
| 2017 | 128 | 86 (67%) | 20 | 10% | 24% |
| 2018 | 151 | 115 (76%) | 19 | 14% | 26% |
| 2019 | 185 | 142 (77%) | 26 | 17% | 24% |
| 2020 | 228 | 196 (86%) | 35 | 18% | 25% |
| 2021 | 255 | 224 (88%) | 45 | 19% | 22% |
| 2022 | 269 | 253 (94%) | 50 | 17% | 18% |
| 2023 | 285 | 261 (92%) | 53 | 14% | 20% |
| 2024 | 281 | 249 (89%) | 47 | 12% | 19% |
| 2025 | 276 | 248 (90%) | 47 | 11% | 18% |

The amount of climate text per report rose from 2019, peaked in the report year 2023 and stayed close to it in 2025. What fell is the share of that text that commits the company to something: it peaked in 2021 and by 2025 was back at the level of 2015 to 2017. More companies have report files in later years, so part of the rise in files is coverage.

## 24. Marker phrases in reports: the ESG label retreats, net zero stays

Share of report files that use a phrase, by the year covered, counted in the text with no label involved (`counts/marker_phrases.csv`, kind `reports`; 377 companies).

| Phrase | 2015 | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ESG | 24% | 29% | 37% | 52% | 72% | 88% | 96% | 97% | 90% | 70% | 61% |
| net zero | 4% | 5% | 7% | 9% | 15% | 43% | 66% | 66% | 64% | 65% | 63% |
| carbon neutral | 11% | 7% | 16% | 17% | 25% | 34% | 39% | 38% | 33% | 28% | 21% |
| Paris agreement | 9% | 12% | 24% | 17% | 26% | 41% | 45% | 47% | 37% | 26% | 20% |
| climate change | 84% | 80% | 84% | 81% | 85% | 89% | 93% | 95% | 95% | 90% | 86% |
| energy transition | 3% | 0% | 2% | 5% | 8% | 14% | 24% | 27% | 33% | 28% | 32% |
| energy security | 9% | 6% | 7% | 6% | 6% | 4% | 7% | 12% | 13% | 11% | 17% |
| data center | 29% | 26% | 30% | 26% | 28% | 30% | 34% | 33% | 39% | 41% | 47% |
| tariff | 4% | 6% | 5% | 9% | 12% | 14% | 14% | 18% | 20% | 32% | 36% |

"ESG" was in nearly every report for 2021 and 2022 and is in about three in five for 2025. "Paris agreement" and "carbon neutral" fall back in the same way. "Net zero" holds and "climate change" slips only a little. On calls the ESG label almost vanished (entry 16); in reports it is only in retreat.

## 25. A finer cut of the new map separates Obama's and Biden's themes

The same map cut more finely (`speech_map/extended_centred/finer_clusters.json`). The two-level rule as it stands gives 11 clusters that repeat almost exactly across seeds (agreement 0.99); with a lower bar for a split and a smaller smallest cluster it gives 23 (agreement 0.87). Islands of density give more clusters still, but they repeat less (18 clusters at 0.62, 68 at 0.46).

Presidential passages that form the map, by term, in the clusters of the 23-cluster cut that are at least nine tenths presidential speech:

| Words | Obama, second term | Trump, first term | Biden | Trump, second term so far |
|---|---|---|---|---|
| jobs, america, clean, electric, energy, american | 49 | 4 | 236 | 2 |
| climate, climate change, change, countries, united, united states | 180 | 12 | 113 | 1 |
| jobs, energy, america, health, american, foreign oil | 96 | 8 | 2 | 1 |
| climate, state, climate change, power, change, storms | 21 | 14 | 92 | 0 |
| coal, country, american, energy, beautiful, climate | 4 | 96 | 21 | 80 |
| oil, russia, venezuela, energy, country, world | 16 | 74 | 20 | 107 |

Obama and Biden share one cluster in the coarser cut. Here Biden's passages gather under jobs, clean and electric and under weather and power, Obama's under international climate talks and under jobs and foreign oil, and both Trump terms under coal and under oil and foreign countries. These are the passages that form the map only; passages are not yet placed under this cut.

## 26. Method: redrawing the background moves the placement a little

When the reports of all companies in use were added, the report part of the background and the report average changed, and with them every source's threshold. The passages of the other sources were the same in both runs (`placement/extended_centred/placement_summary.json`; the earlier figures are in that file at commit 9a59e08).

| Source | Eligible, not in the map | Passed, earlier background | Passed, new background | Threshold, earlier | Threshold, new |
|---|---|---|---|---|---|
| Presidential speech | 1,570 | 1,470 | 1,473 | 0.0176 | 0.0176 |
| Calls: prepared remarks | 24,025 | 22,447 | 22,866 | 0.0149 | 0.0089 |
| Calls: answers | 32,016 | 26,237 | 26,252 | 0.0172 | 0.0173 |
| Calls: analyst questions | 16,485 | 12,834 | 12,772 | 0.0194 | 0.0202 |
| Presidential written | 721 | 435 | 425 | -0.0430 | -0.0398 |

The largest change is in prepared remarks, where about 2% more passages pass. The background is one draw of 500 passages per source; a placement figure should be read with that much play, and several background draws would give its spread.

## 27. REAP's projection head against the neighbour rule: the held-out check

Each method was fitted on four fifths of the map's documents and asked to place the passages of the remaining fifth, five times over, so that every one of the 6,000 map passages was placed once by a method that had not seen its document (`head/extended_centred/heldout.json`; plan in `docs/2026-11-22-case3-projection-head-plan.md`). The head is the one of the REAP package under four settings; the neighbour rule gives a passage the similarity-weighted mean position of its five nearest map passages. A passage's cluster is the vote of the five map passages nearest to its predicted position. Distances are in units of the median distance from a map passage to its nearest neighbour.

| Method | In own cluster, 11-cluster cut | In own cluster, 23-cluster cut | Adjusted Rand | Neighbour recall | Miss, median | Miss, ninth decile | Distance correlation | Trustworthiness | To nearest map passage | From centre, against true |
|---|---|---|---|---|---|---|---|---|---|---|
| Neighbour rule | 85.8% | 73.2% | 0.757 | 0.227 | 44 | 188 | 0.900 | 0.775 | 22 | 0.89 |
| REAP head, 128 and 64 units, dropout 0.3 | 73.8% | 50.3% | 0.585 | 0.030 | 110 | 257 | 0.787 | 0.745 | 71 | 0.75 |
| REAP head, 512 and 128 units, dropout 0.3 | 75.1% | 53.1% | 0.601 | 0.042 | 104 | 243 | 0.802 | 0.755 | 68 | 0.77 |
| REAP head, 512 and 128 units, dropout 0.1 | 76.2% | 55.2% | 0.614 | 0.048 | 104 | 244 | 0.805 | 0.758 | 71 | 0.78 |
| REAP head, 1,024 and 256 units, dropout 0.1 | 76.1% | 54.9% | 0.612 | 0.050 | 101 | 241 | 0.802 | 0.762 | 67 | 0.77 |
| Linear head (baseline) | 49.7% | 27.9% | 0.284 | 0.007 | 204 | 407 | 0.491 | 0.775 | 143 | 0.56 |
| True position (ceiling) | 99.8% | 99.3% | 1 | 1 | 0 | 0 | 1 | 0.838 | 1 | 1 |

- **The neighbour rule leads on every measure,** except trustworthiness, where it ties with the linear head. The four head settings lie within two and a half points of each other.
- **No head setting leads on everything.** The setting with 512 and 128 units and dropout 0.1 leads on the cluster measures and distance correlation, the one with 1,024 and 256 units on the miss, neighbour recall and trustworthiness (`best_head_by_measure`).
- **The head always commits.** One cluster holds the majority of the five votes for all but a handful of passages under every head, right or wrong. The neighbour rule as the placement uses it (a weighted vote in text-vector space, no cluster when none holds half the vote) gives a cluster to 85.8% of held-out passages, and 96.6% of those are in their own cluster; at the 23-cluster cut 73.3% and 96.2%.
- **By fold** the share in their own cluster moves by one to three points for every method (`in_own_cluster_by_fold`), so the gap between the neighbour rule and the heads is not a matter of one fold.
- **Weakest clusters under the head:** climate risk (cluster 10, 36.9% against 71.4% under the neighbour rule), coal (cluster 4, 41.6% against 74.6%) and sustainability (cluster 9, 51.8% against 70.0%), for the head with 512 and 128 units and dropout 0.1. The table of own against voted cluster is in the record.

The folds are by document and the settings were not chosen on these folds beforehand, so no figure here is a selected best. The comparison can be worked out again from the files in `head/extended_centred/` alone (its `README.md` says how); a second training of the four heads on the whole map gave the same positions for all 84,658 pool passages with no difference at all (`head/extended_centred/models/`). One fold trains on one passage fewer than it has, because the package's head cannot train on a last batch of one passage.

## 28. Why the head and the neighbour rule differ: the head pulls passages towards the middle of the map

The last two columns of the table in entry 27 show it for held-out passages: a head's positions sit 67 to 71 units from the nearest map passage (the neighbour rule's 22, true positions 1), and their distance from the centre of the map is 0.75 to 0.78 of the true positions' (0.89 for the neighbour rule). A head that is unsure of a passage predicts a position between the clusters and nearer the middle, and the vote then goes to whichever cluster lies there.

Placing the whole pool shows the consequence (`head/extended_centred/projection.json`, `head_positions`, and the cluster tables beside it). Map passages sit 321 units from the centre on average. Under the head with 512 and 128 units and dropout 0.1 the pool's passages sit at: presidential speech 348, prepared remarks 214, answers 196, analyst questions 189, presidential written text 195, reports 159, and the unrelated control of reports 152. Reports and off-subject text sit furthest in. Presidential written text sits among the company clusters, far inside the presidents' clusters, whose centres lie 451 to 496 units out.

Passages per cluster, those that form the map and those placed, at the 11-cluster cut:

| Cluster | Words | Centre of the cluster from the centre of the map | Neighbour rule | Head 128 and 64 units, dropout 0.3 | Head 512 and 128 units, dropout 0.3 | Head 512 and 128 units, dropout 0.1 | Head 1,024 and 256 units, dropout 0.1 |
|---|---|---|---|---|---|---|---|
| 0 | plan, energy, customers, state, rate | 307 | 10,446 | 8,688 | 7,962 | 8,309 | 8,760 |
| 1 | growth, gas, million, prices, business | 251 | 37,059 | 41,172 | 42,451 | 42,167 | 41,552 |
| 2 | climate, energy, jobs, america, clean | 470 | 2,195 | 1,787 | 1,684 | 1,722 | 1,745 |
| 3 | customers, market, power, growth, business | 225 | 7,183 | 8,710 | 9,312 | 9,336 | 9,006 |
| 4 | coal, country, american, energy, climate | 496 | 458 | 281 | 274 | 293 | 299 |
| 5 | prices, oil, price, gasoline, gas | 431 | 904 | 702 | 568 | 563 | 536 |
| 6 | oil, russia, energy, venezuela, world | 451 | 891 | 588 | 497 | 498 | 531 |
| 7 | carbon, hydrogen, energy, projects, capture | 219 | 4,604 | 12,448 | 11,523 | 11,443 | 11,791 |
| 8 | ethanol, demand, renewable, renewable diesel, diesel | 364 | 896 | 702 | 784 | 779 | 747 |
| 9 | emissions, sustainability, carbon, esg, customers | 300 | 1,482 | 959 | 956 | 901 | 998 |
| 10 | climate, esg, risk, clients, change | 349 | 1,217 | 419 | 448 | 444 | 491 |

The three clusters whose centres lie nearest the centre of the map (7, 3 and 1) gain passages under every head; every other cluster loses.

## 29. What changes under the head, by source and in the clusters the findings rest on

Agreement between the head (512 and 128 units, dropout 0.1) and the neighbour rule at the 11-cluster cut (`head/extended_centred/projection.json`). Both rules use the same test of whether a passage belongs on the map; the head then gives almost every passing passage a cluster, the neighbour rule fewer.

| Source | Pass the background comparison | Placed by the neighbour rule | Placed by the head | Placed by both | Of those, same cluster | Head: to presidents' / shared / company clusters | Neighbour rule: the same |
|---|---|---|---|---|---|---|---|
| Presidential speech | 1,473 | 1,356 | 1,473 | 1,356 | 1,024 (76%) | 1,015 / 274 / 184 | 1,079 / 195 / 82 |
| Calls: prepared remarks | 22,866 | 21,343 | 22,864 | 21,341 | 18,424 (86%) | 19 / 140 / 22,705 | 129 / 196 / 21,018 |
| Calls: answers | 26,252 | 22,488 | 26,251 | 22,487 | 18,879 (84%) | 30 / 385 / 25,836 | 485 / 719 / 21,284 |
| Calls: analyst questions | 12,772 | 11,132 | 12,772 | 11,132 | 9,488 (85%) | 8 / 189 / 12,575 | 103 / 299 / 10,730 |
| Presidential written | 425 | 297 | 425 | 297 | 142 (48%) | 100 / 32 / 293 | 176 / 28 / 93 |
| Reports | 6,672 | 4,719 | 6,670 | 4,717 | 2,254 (48%) | 35 / 21 / 6,614 | 266 / 62 / 4,391 |

Over all sources a head gives the same cluster as the neighbour rule to 81% to 82% of the passages both place at the 11-cluster cut, and to 57% to 61% at the 23-cluster cut. For call speech, which the map is formed from, agreement is about 85%. For written text it is about half: the head was trained on speech only, and under it most presidential written text lands in company clusters.

The clusters that the findings on companies rest on, by presidential term (`clusters__neighbour__two_level.csv` and `clusters__reap_512_128_d0.1__two_level.csv` in the same folder):

| Cluster and source | Rule | Obama, second term | Trump, first term | Biden | Trump, second term so far |
|---|---|---|---|---|---|
| 9 (emissions, sustainability, carbon): calls | neighbour rule | 14 | 120 | 583 | 36 |
| 9 (emissions, sustainability, carbon): calls | head | 10 | 118 | 531 | 36 |
| 10 (climate, esg, risk): calls | neighbour rule | 13 | 99 | 407 | 51 |
| 10 (climate, esg, risk): calls | head | 6 | 75 | 254 | 32 |
| 9 (emissions, sustainability, carbon): reports | neighbour rule | 35 | 179 | 422 | 87 |
| 9 (emissions, sustainability, carbon): reports | head | 2 | 32 | 150 | 21 |
| 10 (climate, esg, risk): reports | neighbour rule | 12 | 119 | 396 | 109 |
| 10 (climate, esg, risk): reports | head | 1 | 11 | 51 | 13 |
| 2 (climate, energy, jobs): presidential text | neighbour rule | 607 | 57 | 934 | 16 |
| 2 (climate, energy, jobs): presidential text | head | 604 | 50 | 925 | 19 |
| 2 (climate, energy, jobs): calls | neighbour rule | 36 | 85 | 190 | 20 |
| 2 (climate, energy, jobs): calls | head | 5 | 19 | 53 | 12 |

- **Holds under both rules:** on calls, the sustainability cluster (9) grows four to five times from Trump's first term to Biden's and falls back in Trump's second term; presidential text in the presidents' climate cluster (2) is nearly the same under both rules.
- **Depends on the rule:** the climate-risk cluster (10) on calls is a quarter to two fifths smaller under the head, though it keeps its rise and fall; report passages in clusters 9 and 10 shrink to a fraction; and call passages inside the presidents' climate cluster (2) are far fewer under the head (53 against 190 under Biden).

A reader should take a finding as firm where the two rules agree and as open where they differ.

## 30. The HDBSCAN islands under the head follow the same pattern as the two-level cut

Source: `review/extended_centred/pairings.json` and
`placed_by_pairing.csv.gz`, head `reap_1024_256_d0.1`. The islands were
not worked out under a head before. Map passages in no island are left out
of the vote under both rules.

| Source | Placed by both rules | Of those, same island |
|---|---|---|
| Presidential speech | 1,396 | 1,244 (89%) |
| Calls: prepared remarks | 21,131 | 18,315 (87%) |
| Calls: answers | 22,161 | 18,080 (82%) |
| Calls: analyst questions | 10,895 | 9,131 (84%) |
| Presidential written | 302 | 142 (47%) |
| Reports | 4,716 | 2,065 (44%) |

Over all sources the head gives the same island as the neighbour rule to
48,977 of 60,601 passages (81%), close to the 82% at the 11-cluster cut
(entry 29). As there, the speech the map is formed from agrees well and
written text agrees about half the time. The head also places 9,856
passages the neighbour rule leaves without an island, because its five
votes nearly always give a majority. The neighbour rule leaves out 3.

## 31. The benchmark's K rule does not settle on the chapter's 12 clusters

Added 25 November 2026. REAP's benchmark driver chooses K by the highest silhouette with k-means
seed 42. On the 30-seed maps of seed sets A, B and C it chose 13, 12 and 13; on the first and
second ten-seed draws of the search it chose 11 and 12 (with the chapter's k-means seed, position
39, it chose 12 on both). The agreement between seed sets hardly moves with this: mean ARI 0.980 at
the rule's K and 0.970 at K 12. Sources: `benchmark/tables/k_by_set.csv`,
`benchmark/tables/two_draws.json`, `benchmark/tables/seed_agreement.csv`.

## 32. At K 12, the k-means seed moves agreement between seed sets more than the UMAP seeds do

Added 25 November 2026. With the 30-seed maps held fixed, the mean of the three pair ARIs at K 12
ranges from 0.825 to 0.978 over ten k-means seeds (mean 0.910). With k-means seed 42 it is 0.970.
Source: `benchmark/tables/seed_agreement_kmeans_seeds.csv`.

## 33. Company language lands in the same clusters on rebuilt maps

Added 25 November 2026. Placing the 11,218 company passages with the case's own vote on the maps
of seed sets A, B and C gives the same clusters as on the chapter's map at ARI 0.947 to 0.984
(K 12), and each matched cluster's share of company passages moves by at most 0.02, except the
executive-order cluster on set C (0.193 against 0.176). Source:
`results/chapter2_comparison/case3_between_sets.csv`, `case3_matched_shares_fixed_12.csv`.
