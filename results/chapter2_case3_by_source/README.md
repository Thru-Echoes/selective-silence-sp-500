# US presidents and S&P 500 companies: tables by source, term and sector group

For dissertation Chapter 2. Built by `scripts/get_chapter2_case3_by_source.py` from saved
outputs: no map was fitted, no passage coded and no data collected. No passage text is stored
here. `NUMBERS.md` prints every table as the text would quote it, and the CSV files hold the
values at full precision. The status of this case study's numbers is in
`results/corporate_presidential/case3_rebuild/benchmark/STATUS.md`.

## Why these tables

The chapter's cluster table pools the 11,218 company passages projected onto the presidential
reference map (`env_pres_unit_core_centred`, 12 clusters). 9,853 of them come from
sustainability reports and 1,365 from earnings calls, so a pooled share is mostly a share of
report passages. These tables report the two sources apart, follow the clusters over the four
presidential terms, split the companies into two sector groups, and state how reports relate to
presidential terms.

## Files

| File | What it holds |
|---|---|
| `cluster_shares_by_source.csv` | Each cluster's passages and share for earnings calls, sustainability reports and both together, with a 95% interval and its reading against the share of all presidential units. The `pooled` rows repeat the chapter's pooled table, interval for interval |
| `cluster_shares_by_term.csv` | The same shares within each presidential term, for calls and for reports |
| `cluster_share_changes_between_terms.csv` | The change of each share from one term to the next, with its interval |
| `cluster_share_changes_common_companies.csv` | The same changes among the companies that have projected passages in both terms |
| `*_weighted.csv` | The first three tables with each passage weighted by its inverse inclusion probability |
| `reference_units_by_text_type.csv` | The presidential reference units in each cluster: all, speech, and written documents |
| `readings_by_check.csv` | Each source's share set against two benchmarks (all presidential units; the presidential text of the source's own kind), with the reading under seven versions of the comparison |
| `total_variation_between_sources.csv` | How alike two sources are spread over the clusters |
| `cluster_shares_by_call_part_and_term.csv` | The term table within each part of a call: prepared remarks, management's answers, analysts' questions |
| `cluster_shares_of_reports_by_term_of_file_date.csv` | The term table for reports when each report goes to the term of its file date |
| `eligible_passages_voted.csv.gz`, `cluster_shares_by_source_without_screening.csv`, `cluster_shares_by_term_without_screening.csv`, `environmental_share_by_cluster_and_term_without_screening.csv` | The cluster of every eligible company passage, including the passages the screening step did not project; the cluster shares without that step; and the environmental share of all passages split by cluster without it |
| `environmental_share_by_cluster_and_term.csv`, `environmental_share_by_cluster_and_year.csv`, `projected_passages_by_year.csv` | The share of all passages of a source that is environmental, split into the 12 clusters and the environmental passages that were not projected; and the projected passages, documents and companies behind each year |
| `report_dates_summary.json`, `report_dates_by_gap.csv`, `report_terms_by_rule.csv`, `report_file_terms.csv` | File dates of the 2,258 report files against the year each report covers |
| `reports_environmental_share_by_term_rule.csv` | The environmental share of reports by term under four rules for assigning a report to a term |
| `sector_groups.csv` | Companies and projected passages per sector and per sector group |
| `cluster_shares_by_sector_group.csv`, `cluster_share_difference_between_sector_groups.csv`, `cluster_shares_by_sector_group_and_term.csv` | Cluster shares for each sector group and source, the difference between the groups, and the shares by term |
| `environmental_share_by_sector_group_and_term.csv`, `environmental_share_by_cluster_sector_group_and_term.csv` | The environmental share of calls and of reports by sector group and term, and that share split by cluster |
| `refit_shares_by_source.csv`, `refit_summary_by_source.csv` | Each cluster's share on the reported map and on the three refit maps, by source, and the largest change |
| `coverage.json` | First and last date of each source |
| `NUMBERS.md` | Every table formatted for the text, with its source file |
| `record.json` | Code commit, seeds, parameters, and the SHA-256 of every input and output |

Figures drawn from these tables are in `manuscript/figures/chapter2/` (see its README).

## How the numbers are made

- **Shares.** A share is a count of projected passages divided by the projected passages of the
  source (and term). Passages are counted once each, without sampling weights, as in the
  chapter's pooled table. The `_weighted` files count each passage by its inverse inclusion
  probability (the probability of drawing its document times that of drawing the passage
  within it), which estimates the share among all eligible passages of the source. The
  unweighted shares describe the sampled passages; a statement about all eligible passages of a
  source rests on the weighted ones.
- **Intervals.** A 95% interval is the 2.5th to 97.5th percentile of the share over 2,000
  resamples of whole companies with replacement, as in the pooled table. The companies
  resampled are those with at least one projected passage of the source: 181 for calls, 372 for
  reports. Every term's share and every change between terms comes from the same resamples.
  A company's passages in a term come from the one call or report drawn for it, so the
  variation between draws of a document is part of the variation between companies and is not
  separated from it. The intervals take the map, the cluster of each passage and the codes as
  given.
- **Readings.** `above` and `below` say that the interval excludes the value it is set against;
  `includes` says that it contains it, which is not evidence that the two are equal.
- **Two benchmarks** (`readings_by_check.csv`). A source's share is set against the share of
  all 2,174 presidential units, as the chapter does, and against the share of the presidential
  text of its own kind: the 1,459 units of speech for calls, the 715 units of written documents
  for reports. The two benchmarks ask different questions, and the table keeps them in separate
  rows.
- **Seven versions of a reading.** With the benchmark fixed: 2,000 resamples; 100,000
  resamples from another seed; sampling weights; the interval widened for 24 comparisons read
  together (Bonferroni: 12 clusters for each of two sources). With the benchmark resampled over
  the 692 presidential documents: allowing for the 67% of eligible presidential documents that
  the sample holds; without that allowance, which overstates the benchmark's uncertainty; and
  with weights, the resampled benchmark and the widening all at once.
- **Changes between terms.** Beside each change the tables give the same change with weights
  and among the companies that have projected passages in both terms. The second compares the
  same set of companies across two terms; it is not an estimate of change within a company,
  since a company's call in one term and its call in the next are two draws from its calls. A
  widened interval for a change allows for the 24 changes of that pair of terms, not for all
  72.
- **Total variation distance.** Half the sum over the 12 clusters of the absolute difference
  between two sources' shares: 0 when they are spread alike, 1 when they share no cluster. It
  describes spreads over these 12 clusters, not likeness of language in general. The distance
  between all company passages and all presidential units is the chapter's 0.142.
- **Environmental share split by cluster.** The weighted share of all passages of a source that
  is environmental, as the chapter's environmental-share table estimates it, split into the
  passages projected into each cluster, the eligible passages that the screening step did not
  project, and the environmental passages not eligible for projection (under 25 words, or only
  naming an item). The parts add up to the committed share, and the total row keeps its
  committed interval because the same document resamples are used.
- **Without the screening step.** Every eligible company passage was given the cluster that the
  vote of its nearest reference units chooses, whether or not the screening step projected it.
  This is a check of the screening, not another placement: the chapter's tables keep the
  screening. The passages that were projected reproduce their saved clusters, and for every
  eligible passage, projected or not, the winning cluster's share of the vote equals the share
  the placement saved.
- **Report files and sampled reports.** The collection holds 2,258 report files. One report
  per company and term was sampled: 1,037 reports of 377 companies. The file-date counts are
  over the 2,258 files; the environmental shares are over the sampled reports.
- **Term of a report.** A report goes to the term that holds 1 July of the year it covers, so
  reports covering 2016, 2020 and 2024 go to the outgoing term. The year covered is the
  reporting year read from the report when it was collected; fiscal years that do not follow
  the calendar are not told apart.
- **File date.** The file date of a report is the creation date in the PDF's metadata. It is
  not a publication date: a file exported again later carries the later date.
- **Sector groups.** `high_exposure` is the flag of that name in the company set
  (`results/corporate_presidential/case3_rebuild/extension/company_set.csv`): Utilities, Energy,
  Industrials and Basic Materials, in Yahoo Finance's sector names. Carbon intensity was not
  measured. The four sectors were fixed when the company sample was drawn, before the map was
  built. `other` is the seven other sectors.

## What the tables show

Each statement names its file; `NUMBERS.md` has the full tables. A share is a share of the
projected passages of a source unless it says otherwise, and "calls" include analysts'
questions as well as management's remarks and answers.

1. **Regulatory language separates the two sources** (`cluster_shares_by_source.csv`).
   The cluster of executive-order and regulatory language holds 19.0% of report passages (17.8
   to 20.2) and 7.0% of call passages (5.5 to 8.7), against 14.0% of presidential units. The
   pooled 17.6% is above the presidential share only because reports are.
2. **The reference units of that cluster are presidential writing, and the reading turns on the
   benchmark** (`reference_units_by_text_type.csv`, `readings_by_check.csv`). Of its 304
   presidential units, 301 are written. It holds 42.1% of the presidents' written units and
   0.2% of their units of speech. Reports are above the share of all presidential units and
   below the share of presidential written documents; calls are below the first and above the
   share of presidential speech. With the share of all presidential units resampled, the
   reports' excess is 5.0 points: 2.0 to 8.0 allowing for the share of documents sampled, -0.1
   to 9.8 without that allowance, and the reading does not hold with weights and widening
   added.
3. **Calls and reports are spread far more alike over the clusters than the presidents' speech
   and writing** (`total_variation_between_sources.csv`). The distance between calls and
   reports is 0.196; between presidential speech and presidential written documents it is
   0.775. Calls sit closest to presidential speech (0.178). Reports sit closer to presidential
   speech (0.267) than to presidential written documents (0.543).
4. **Clean-energy investment in reports is above both benchmarks under every version of the
   comparison**: 22.4% against 16.1% of all presidential units and 10.2% of presidential
   written documents. On calls it is 24.2%: above the share of all presidential units under
   every version, and above the share of presidential speech (19.1%) in four of the seven
   versions.
5. **Climate change as a global problem on calls is above the share of all presidential units
   under every version** (37.4% against 22.9%). Against presidential speech (32.5%) the
   interval excludes the benchmark when it is fixed and includes it when it is resampled. For
   reports (25.4%) the interval excludes the share of all presidential units when that share
   is fixed and includes it when it is resampled (2.6 points, -0.1 to 5.2); against
   presidential written documents (3.2%) reports are above under every version.
6. **How many readings hold under all seven versions.** Against all presidential units: 11 of
   12 for calls and 7 of 12 for reports. Against the presidential text of the same kind: 6 of
   12 for calls and 9 of 12 for reports.
7. **On calls, the global-climate cluster's share rose to Biden's term and fell after it**
   (`cluster_shares_by_term.csv`, `cluster_share_changes_between_terms.csv`). Its share of
   projected call passages was 19.5%, 33.0%, 48.1% and 30.0% over the four terms. From Biden's
   term to the observed part of Trump's second it fell by 18.1 points (9.8 to 27.0); weighted,
   by 18.5 (10.0 to 28.5); among the 67 companies with projected call passages in both terms,
   by 17.7 (7.7 to 27.7). Clean-energy investment stayed between 20.7% and 26.4%.
8. **In reports, the regulatory cluster's share rose in every term**: 12.3%, 15.0%, 19.6%,
   24.1%. From Biden's term to Trump's second it rose by 4.5 points (2.0 to 7.0); weighted, by
   5.0 (2.6 to 7.5); among the 254 companies with projected report passages in both terms, by
   5.1 (2.6 to 7.5).
9. **Shares of all passages tie the subjects to the amount**
   (`environmental_share_by_cluster_and_term.csv`). From Biden's term to the observed part of
   Trump's second, the environmental share of all call passages fell from 3.67% to 1.87%, by
   1.79 points. Passages in the global-climate cluster account for 0.92 points of the fall,
   passages in the clean-energy cluster for 0.33, and environmental passages that were not
   projected for 0.38. Unscripted talk was nearly unchanged as a share of all call passages
   across that step (0.31% and 0.30%) while its share of projected passages rose from 11.5% to
   23.6%: a share of environmental passages can move because another share moves. With every
   eligible passage counted in the cluster its vote chooses
   (`environmental_share_by_cluster_and_term_without_screening.csv`), the global-climate
   cluster accounts for 1.04 points of the fall, the clean-energy cluster for 0.39, and
   passages not eligible for projection for 0.11. In reports the environmental share of all
   passages rose by 1.99 points over the same step, and passages in the regulatory cluster
   account for 1.62 points of the rise (1.58 without the screening step). These are parts of
   an estimated change, not causes of it.
10. **The pattern on calls holds within each part of a call, and without the screening step**
    (`cluster_shares_by_call_part_and_term.csv`,
    `cluster_shares_by_term_without_screening.csv`). The global-climate share is highest in
    Biden's term in prepared remarks (47.0%), in management's answers (47.3%) and in analysts'
    questions (56.2%). Among all eligible call passages, projected or not, it is 18.6%, 30.9%,
    45.8% and 30.1% over the four terms. Among all eligible report passages the regulatory
    cluster holds 15.1%, 18.6%, 23.3% and 26.3%.
11. **Reports cover one year, and most files were made the next**
    (`report_dates_summary.json`). Of 2,236 files with a file date, 1,860 have a creation date
    in the year after the year they cover. Of the dated files covering 2024, 251 of 277 were
    made on or after 20 January 2025.
12. **The order of the terms is the same under a file-date rule; the estimates differ a
    little** (`reports_environmental_share_by_term_rule.csv`). By the year covered the
    environmental share of reports is 43.6%, 43.4%, 47.9% and 49.9%; by the term of the file
    date it is 43.1%, 42.9%, 46.8% and 50.2%. The last step is 2.0 points under the first rule
    and 3.4 under the second. The cluster shares of reports by term follow the same course
    under both rules (`cluster_shares_of_reports_by_term_of_file_date.csv`).
13. **The refit comparison holds for each source** (`refit_summary_by_source.csv`). The largest
    change of a cluster's share between the reported map and a refit map is 1.54 points for
    calls and 1.79 for reports.
14. **Both sector groups follow the same course on calls**
    (`environmental_share_by_sector_group_and_term.csv`). The environmental share of all call
    passages was 8.0% in Biden's term and 4.1% in Trump's second for utilities, energy,
    industrials and materials, and 1.7% and 0.7% for the other sectors, so a shift between the
    two groups does not by itself produce the rise and fall.

## Cautions for the text

- **A larger share is a larger share of projected passages.** It says where screened passages
  land on this map. It does not say that companies invested more, or gave a subject more
  attention overall.
- **Kind of text.** At least 99% of the presidential units in clusters 3, 5, 6 and 10 are
  written documents, and at least 88% of those in clusters 1, 2, 7, 8, 9 and 11 are speech
  (`reference_units_by_text_type.csv`). A difference between calls and reports in these clusters
  can reflect the kind of text as well as the subject. Matching by kind does not make the texts
  alike either: a sustainability report is not an executive order, and an analyst's question is
  not a presidential speech.
- **Readings against all presidential units that do not hold under all seven versions**
  (`readings_by_check.csv`). Calls: unscripted talk. Reports: regulatory language, global
  climate, landscapes in monument proclamations, wildlife trade and the Flint cluster.
- **Changes between terms.** Of the 72 changes between consecutive terms, 19 have an interval
  that excludes zero; 9 of those still do when widened for the 24 changes of their pair of
  terms, and 14 keep their reading both with weights and among the companies present in both
  terms. The changes named in points 7 and 8 hold in all of these. A reading whose interval
  ends within a few tenths of a point of zero can differ between resampling draws, so these
  counts can move by one or two; `NUMBERS.md` lists each change with its three intervals.
- **The last term is part of a term.** Calls run to 11 May 2026 and reports cover 2025 only.
- **Weights.** Trump's second term holds 2,764 of the 9,853 projected report passages (28.1%)
  and 12.6% of their weighted total; for calls it holds 250 of 1,365 (18.3%) and 6.3%.
  Weighting moves no share by source by more than 1.3 points, and no share within a term by
  more than 2.9 points on calls or 1.9 in reports. Neither version describes a typical company.
- **Screening.** The share of eligible passages that pass the screening differs by cluster: in
  reports, 64% of those voted into the regulatory cluster against 85% of those voted into the
  clean-energy cluster. Without the screening step the regulatory cluster holds 22.3% of
  eligible report passages, not 19.0%.
- **Few passages.** Seven clusters hold fewer than 30 call passages each (clusters 3 and 6 to
  11). A cell with no passage has an interval of zero width, which is a limit of resampling,
  not precision; `NUMBERS.md` prints such a cell as "none observed".
- **Sector contrast.** The difference between the sector groups in a cluster's share is among
  projected passages and pooled over terms.
  `environmental_share_by_cluster_sector_group_and_term.csv` gives each cluster's share of all
  passages by group and term.
- **File dates.** 28 report files carry a file date three or more years after the year they
  cover, and 7 a date before it. The fourth rule in
  `reports_environmental_share_by_term_rule.csv` leaves such files out; the shares change by
  less than a tenth of a point.
- The cluster of a passage comes from the nearest-neighbour vote on the reported map and is an
  input here. These tables do not test it.
