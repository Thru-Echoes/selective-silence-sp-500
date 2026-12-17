# Where each headline number comes from

Each headline result of the study is listed below with every number it rests on, the table that holds the number,
the row and column it is read from, and the script that writes the table. All tables are under `results/`.

| Script | Writes |
|---|---|
| `scripts/get_chapter2_case3_by_source.py` | `results/chapter2_case3_by_source/` |
| `scripts/get_chapter2_case3_vocabulary_check.py` | `results/chapter2_case3_vocabulary_check/` |
| `scripts/get_chapter2_case3_tables.py` | `results/corporate_presidential/case3_rebuild/benchmark/tables/` |
| `scripts/run_env_checks.py` | `results/corporate_presidential/env_coding/floor/estimates/` |

## Selective by record

From Biden’s term to Trump’s second, S&P 500 companies said half as much about the environment on their earnings calls and no less in their sustainability reports.

| Number | Value | Table | Row | Column |
|---|---|---|---|---|
| Environmental share of earnings calls, Biden | 3.7 | `results/chapter2_case3_by_source/environmental_share_by_cluster_and_term.csv` | source = calls, term = biden, measure = environmental | share |
| Environmental share of earnings calls, Trump’s second term | 1.9 | `results/chapter2_case3_by_source/environmental_share_by_cluster_and_term.csv` | source = calls, term = trump_2, measure = environmental | share |
| Environmental share of sustainability reports, Biden | 47.9 | `results/chapter2_case3_by_source/environmental_share_by_cluster_and_term.csv` | source = reports, term = biden, measure = environmental | share |
| Environmental share of sustainability reports, Trump’s second term | 49.9 | `results/chapter2_case3_by_source/environmental_share_by_cluster_and_term.csv` | source = reports, term = trump_2, measure = environmental | share |

## Selective by subject

What went quiet on earnings calls was above all climate change as a global problem, the subject that Obama and Biden shared. It fell to less than a third of its share of all call passages, made up half of the fall, and held in sustainability reports.

| Number | Value | Table | Row | Column |
|---|---|---|---|---|
| Climate change as a global problem, share of all call passages, Biden | 1.29 | `results/chapter2_case3_by_source/environmental_share_by_cluster_and_term.csv` | source = calls, term = biden, measure = cluster_2 | share |
| The same, Trump’s second term | 0.38 | `results/chapter2_case3_by_source/environmental_share_by_cluster_and_term.csv` | source = calls, term = trump_2, measure = cluster_2 | share |
| The same, Obama’s second term | 0.11 | `results/chapter2_case3_by_source/environmental_share_by_cluster_and_term.csv` | source = calls, term = obama, measure = cluster_2 | share |
| The same, Trump’s first term | 0.44 | `results/chapter2_case3_by_source/environmental_share_by_cluster_and_term.csv` | source = calls, term = trump_1, measure = cluster_2 | share |
| Climate change as a global problem, share of all report passages, Biden | 7.76 | `results/chapter2_case3_by_source/environmental_share_by_cluster_and_term.csv` | source = reports, term = biden, measure = cluster_2 | share |
| The same, Trump’s second term | 7.67 | `results/chapter2_case3_by_source/environmental_share_by_cluster_and_term.csv` | source = reports, term = trump_2, measure = cluster_2 | share |
| Passages coded as climate, share of call passages, Biden | 2.34 | `results/corporate_presidential/env_coding/floor/estimates/by_part_term.csv` | part = calls, term = biden, measure = sub_climate | share |
| The same, Trump’s second term | 0.97 | `results/corporate_presidential/env_coding/floor/estimates/by_part_term.csv` | part = calls, term = trump_2, measure = sub_climate | share |
| Clean-energy cluster, share of all call passages, Biden | 0.67 | `results/chapter2_case3_by_source/environmental_share_by_cluster_and_term.csv` | source = calls, term = biden, measure = cluster_0 | share |
| The same, Trump’s second term | 0.34 | `results/chapter2_case3_by_source/environmental_share_by_cluster_and_term.csv` | source = calls, term = trump_2, measure = cluster_0 | share |
| Climate change as a global problem, share of call passages, utilities, energy, industrials, and basic materials, Biden | 2.79 | `results/chapter2_case3_by_source/environmental_share_by_cluster_sector_group_and_term.csv` | source = calls, sector_group = high_exposure, term = biden, measure = cluster_2 | share |
| The same, Trump's second term | 0.77 | `results/chapter2_case3_by_source/environmental_share_by_cluster_sector_group_and_term.csv` | source = calls, sector_group = high_exposure, term = trump_2, measure = cluster_2 | share |
| Climate change as a global problem, share of call passages, other sectors, Biden | 0.62 | `results/chapter2_case3_by_source/environmental_share_by_cluster_sector_group_and_term.csv` | source = calls, sector_group = other, term = biden, measure = cluster_2 | share |
| The same, other sectors, Trump's second term | 0.17 | `results/chapter2_case3_by_source/environmental_share_by_cluster_sector_group_and_term.csv` | source = calls, sector_group = other, term = trump_2, measure = cluster_2 | share |

## A shift of terms in writing: the vocabulary retreated in both records, and the subject in one

Politically loaded terms fell in both records, and the environment as a subject fell only on the calls. The written reports switched code: the political vocabulary changed, and the environmental subject stayed. In the spoken record there was no switch: the subject itself went quiet.

| Number | Value | Table | Row | Column |
|---|---|---|---|---|
| Loaded terms in reports, change among the same companies, points | 8.5 | `results/chapter2_case3_vocabulary_check/outside_lists_change_same_companies.csv` | outside_list = Bochkay: loaded environmental terms, part = reports, from_term = biden, to_term = trump_2 | change |
| Neutral terms in reports, change among the same companies, points | 5.5 | `results/chapter2_case3_vocabulary_check/outside_lists_change_same_companies.csv` | outside_list = Bochkay: neutral environmental terms, part = reports, from_term = biden, to_term = trump_2 | change |
| Loaded terms on calls, change among the same companies, points | 0.80 | `results/chapter2_case3_vocabulary_check/outside_lists_change_same_companies.csv` | outside_list = Bochkay: loaded environmental terms, part = calls, from_term = biden, to_term = trump_2 | change |
| Neutral terms on calls, change among the same companies, points | 0.45 | `results/chapter2_case3_vocabulary_check/outside_lists_change_same_companies.csv` | outside_list = Bochkay: neutral environmental terms, part = calls, from_term = biden, to_term = trump_2 | change |
| The term ESG per 1,000 report passages, Biden | 130.4 | `results/chapter2_case3_vocabulary_check/outside_terms_by_source_and_term.csv` | term = ESG, outside_list = Bochkay: loaded environmental terms, part = reports, presidential_term = biden | per_1000_passages |
| The same, Trump’s second term | 33.2 | `results/chapter2_case3_vocabulary_check/outside_terms_by_source_and_term.csv` | term = ESG, outside_list = Bochkay: loaded environmental terms, part = reports, presidential_term = trump_2 | per_1000_passages |

## The change of terms was itself selective

In sustainability reports the loaded terms did not fall together. Reports used ‘climate change’ and ‘net zero’ a quarter less often and ‘climate action’ half as often, while they used ‘GHG emissions’ as often as before and ‘decarbonization’ more often, and their passages about climate rose. They kept the words for measuring emissions and used fewer words for the problem the emissions cause and the pledge to reach net zero.

| Number | Value | Table | Row | Column |
|---|---|---|---|---|
| ‘climate change’ per 1,000 report passages, Biden | 55.9 | `results/chapter2_case3_vocabulary_check/outside_terms_by_source_and_term.csv` | outside_list = Bochkay: loaded environmental terms, term = climate change, part = reports, presidential_term = biden | per_1000_passages |
| ‘climate change’ per 1,000 report passages, Trump’s second term | 41.6 | `results/chapter2_case3_vocabulary_check/outside_terms_by_source_and_term.csv` | outside_list = Bochkay: loaded environmental terms, term = climate change, part = reports, presidential_term = trump_2 | per_1000_passages |
| ‘net zero’ per 1,000 report passages, Biden | 33.8 | `results/chapter2_case3_vocabulary_check/outside_terms_by_source_and_term.csv` | outside_list = Bochkay: loaded environmental terms, term = net zero, part = reports, presidential_term = biden | per_1000_passages |
| ‘net zero’ per 1,000 report passages, Trump’s second term | 25.1 | `results/chapter2_case3_vocabulary_check/outside_terms_by_source_and_term.csv` | outside_list = Bochkay: loaded environmental terms, term = net zero, part = reports, presidential_term = trump_2 | per_1000_passages |
| ‘climate action’ per 1,000 report passages, Biden | 13.3 | `results/chapter2_case3_vocabulary_check/outside_terms_by_source_and_term.csv` | outside_list = Bochkay: loaded environmental terms, term = climate action, part = reports, presidential_term = biden | per_1000_passages |
| ‘climate action’ per 1,000 report passages, Trump’s second term | 6.6 | `results/chapter2_case3_vocabulary_check/outside_terms_by_source_and_term.csv` | outside_list = Bochkay: loaded environmental terms, term = climate action, part = reports, presidential_term = trump_2 | per_1000_passages |
| ‘GHG emissions’ per 1,000 report passages, Biden | 57.7 | `results/chapter2_case3_vocabulary_check/outside_terms_by_source_and_term.csv` | outside_list = Bochkay: loaded environmental terms, term = GHG emissions, part = reports, presidential_term = biden | per_1000_passages |
| ‘GHG emissions’ per 1,000 report passages, Trump’s second term | 60.2 | `results/chapter2_case3_vocabulary_check/outside_terms_by_source_and_term.csv` | outside_list = Bochkay: loaded environmental terms, term = GHG emissions, part = reports, presidential_term = trump_2 | per_1000_passages |
| ‘greenhouse gas(es)’ per 1,000 report passages, Biden | 41.2 | `results/chapter2_case3_vocabulary_check/outside_terms_by_source_and_term.csv` | outside_list = Bochkay: loaded environmental terms, term = greenhouse gas(es), part = reports, presidential_term = biden | per_1000_passages |
| ‘greenhouse gas(es)’ per 1,000 report passages, Trump’s second term | 40.6 | `results/chapter2_case3_vocabulary_check/outside_terms_by_source_and_term.csv` | outside_list = Bochkay: loaded environmental terms, term = greenhouse gas(es), part = reports, presidential_term = trump_2 | per_1000_passages |
| ‘decarbonization’ per 1,000 report passages, Biden | 15.3 | `results/chapter2_case3_vocabulary_check/outside_terms_by_source_and_term.csv` | outside_list = Bochkay: loaded environmental terms, term = decarbonization, part = reports, presidential_term = biden | per_1000_passages |
| ‘decarbonization’ per 1,000 report passages, Trump’s second term | 23.5 | `results/chapter2_case3_vocabulary_check/outside_terms_by_source_and_term.csv` | outside_list = Bochkay: loaded environmental terms, term = decarbonization, part = reports, presidential_term = trump_2 | per_1000_passages |

## The questions went quiet too

The spoken silence was on both sides of the call, and it was selective on both. The environmental share more than halved in management’s prepared remarks and in analysts’ questions, analysts’ questions about climate fell to about a fifth of their share, and among the environmental questions analysts still asked, the share on climate change as a global problem fell from 56.3% to 21.1%.

| Number | Value | Table | Row | Column |
|---|---|---|---|---|
| Environmental share of analysts’ questions, Biden | 1.48 | `results/corporate_presidential/env_coding/floor/estimates/by_section_term.csv` | section = calls_questions, term = biden, measure = environmental | share |
| The same, Trump’s second term | 0.56 | `results/corporate_presidential/env_coding/floor/estimates/by_section_term.csv` | section = calls_questions, term = trump_2, measure = environmental | share |
| Climate share of analysts’ questions, Biden | 0.96 | `results/corporate_presidential/env_coding/floor/estimates/by_section_term.csv` | section = calls_questions, term = biden, measure = sub_climate | share |
| The same, Trump’s second term | 0.20 | `results/corporate_presidential/env_coding/floor/estimates/by_section_term.csv` | section = calls_questions, term = trump_2, measure = sub_climate | share |
| The same, Obama’s second term | 0.17 | `results/corporate_presidential/env_coding/floor/estimates/by_section_term.csv` | section = calls_questions, term = obama, measure = sub_climate | share |
| Environmental share of prepared remarks, Biden | 9.50 | `results/corporate_presidential/env_coding/floor/estimates/by_section_term.csv` | section = calls_prepared, term = biden, measure = environmental | share |
| The same, Trump’s second term | 4.30 | `results/corporate_presidential/env_coding/floor/estimates/by_section_term.csv` | section = calls_prepared, term = trump_2, measure = environmental | share |
| Environmental share of management’s answers, Biden | 2.76 | `results/corporate_presidential/env_coding/floor/estimates/by_section_term.csv` | section = calls_answers, term = biden, measure = environmental | share |
| The same, Trump’s second term | 1.59 | `results/corporate_presidential/env_coding/floor/estimates/by_section_term.csv` | section = calls_answers, term = trump_2, measure = environmental | share |

## The two transitions to Trump ran in opposite directions on calls

The president said as little about the environment in his first term as in his second, yet environmental language on earnings calls more than doubled into his first term and halved into his second. We argue that the campaign against ESG, which began around 2021 and accelerated after the 2024 election, and what the second administration did help explain the difference.

| Number | Value | Table | Row | Column |
|---|---|---|---|---|
| Environmental share of presidential speech, Obama’s second term | 9.3 | `results/corporate_presidential/env_coding/floor/estimates/by_part_term.csv` | part = pres_speech, term = obama, measure = environmental | share |
| The same, Trump’s first term | 1.7 | `results/corporate_presidential/env_coding/floor/estimates/by_part_term.csv` | part = pres_speech, term = trump_1, measure = environmental | share |
| The same, Biden | 10.8 | `results/corporate_presidential/env_coding/floor/estimates/by_part_term.csv` | part = pres_speech, term = biden, measure = environmental | share |
| The same, Trump’s second term | 1.5 | `results/corporate_presidential/env_coding/floor/estimates/by_part_term.csv` | part = pres_speech, term = trump_2, measure = environmental | share |
| Environmental share of earnings calls, Obama’s second term | 0.9 | `results/chapter2_case3_by_source/environmental_share_by_cluster_and_term.csv` | source = calls, term = obama, measure = environmental | share |
| The same, Trump’s first term | 2.0 | `results/chapter2_case3_by_source/environmental_share_by_cluster_and_term.csv` | source = calls, term = trump_1, measure = environmental | share |

## A reference map that holds when it is rebuilt (REAP)

REAP builds a reference map that is stable across random seeds, projects other sources onto it, and screens for fit. The comparison of companies with presidents held when the map was rebuilt, and REAP’s topics agreed more across random seeds than those of five existing methods on three corpora.

| Number | Value | Table | Row | Column |
|---|---|---|---|---|
| Largest change of a matched cluster’s share on a refit map, earnings calls, points | 1.54 | `results/chapter2_case3_by_source/refit_summary_by_source.csv` | source = calls | largest_absolute_change |
| The same, sustainability reports | 1.79 | `results/chapter2_case3_by_source/refit_summary_by_source.csv` | source = reports | largest_absolute_change |
| Mean adjusted Rand index of REAP on the presidential reference, over the three pairs of seed sets (the column repeats the mean on each row) | 0.980 | `results/corporate_presidential/case3_rebuild/benchmark/tables/benchmark_between_set.csv` | method = reap, pair = A-B | mean_ari |
| The same for Procrustes alignment, the most stable existing method | 0.892 | `results/corporate_presidential/case3_rebuild/benchmark/tables/benchmark_between_set.csv` | method = procrustes, pair = A-B | mean_ari |

## What a study finds depends on whether it counts words or statements

The shift of terms bears on how such language is measured. A published list of environmental keywords stayed flat on calls where environmental statements halved, a count of loaded terms falls in reports where the subject held, and two published lists of climate terms tracked the split. What a study finds depends on whether it counts words or statements, as well as on the record it reads.

| Number | Value | Table | Row | Column |
|---|---|---|---|---|
| Environmental keywords, share of call passages, Biden | 6.48 | `results/chapter2_case3_vocabulary_check/outside_lists_by_source_and_term.csv` | outside_list = Artiga González: environmental keywords, part = calls, term = biden | share_of_all_passages |
| The same, Trump’s second term | 6.48 | `results/chapter2_case3_vocabulary_check/outside_lists_by_source_and_term.csv` | outside_list = Artiga González: environmental keywords, part = calls, term = trump_2 | share_of_all_passages |
| Share of keyword-matching call passages coded environmental, Biden | 17 | `results/chapter2_case3_vocabulary_check/outside_lists_by_source_and_term.csv` | outside_list = Artiga González: environmental keywords, part = calls, term = biden | share_coded_environmental |
| The same, Trump’s second term | 6 | `results/chapter2_case3_vocabulary_check/outside_lists_by_source_and_term.csv` | outside_list = Artiga González: environmental keywords, part = calls, term = trump_2 | share_coded_environmental |
| Climate bigrams of Sautner et al., call passages, same companies, Biden | 1.55 | `results/chapter2_case3_vocabulary_check/outside_lists_change_same_companies.csv` | outside_list = Sautner: top-100 bigrams of climate change exposure, part = calls, from_term = biden, to_term = trump_2 | share_from |
| The same, Trump’s second term | 0.75 | `results/chapter2_case3_vocabulary_check/outside_lists_change_same_companies.csv` | outside_list = Sautner: top-100 bigrams of climate change exposure, part = calls, from_term = biden, to_term = trump_2 | share_to |
| Climate bigrams of Sautner et al., report passages, same companies, Biden | 21.5 | `results/chapter2_case3_vocabulary_check/outside_lists_change_same_companies.csv` | outside_list = Sautner: top-100 bigrams of climate change exposure, part = reports, from_term = biden, to_term = trump_2 | share_from |
| The same, Trump’s second term | 21.3 | `results/chapter2_case3_vocabulary_check/outside_lists_change_same_companies.csv` | outside_list = Sautner: top-100 bigrams of climate change exposure, part = reports, from_term = biden, to_term = trump_2 | share_to |

## The split between speech and writing is a finding about companies

Presidential speech and writing fell together at both transitions to Trump, while the companies’ two records moved apart. Climate change as a global problem was the largest cluster of both company records, yet it lost share on calls and held in reports, so the retreat was specific to the record.

| Number | Value | Table | Row | Column |
|---|---|---|---|---|
| Environmental share of presidential writing, Obama’s second term | 15.2 | `results/corporate_presidential/env_coding/floor/estimates/by_part_term.csv` | part = pres_written, term = obama, measure = environmental | share |
| The same, Trump’s first term | 5.0 | `results/corporate_presidential/env_coding/floor/estimates/by_part_term.csv` | part = pres_written, term = trump_1, measure = environmental | share |
| The same, Biden | 15.4 | `results/corporate_presidential/env_coding/floor/estimates/by_part_term.csv` | part = pres_written, term = biden, measure = environmental | share |
| The same, Trump’s second term | 7.4 | `results/corporate_presidential/env_coding/floor/estimates/by_part_term.csv` | part = pres_written, term = trump_2, measure = environmental | share |

## The gap: nobody had put the two records side by side

To date, no study has compared how companies’ earnings calls and their sustainability reports changed from one US president to the next.

| Number | Value | Table | Row | Column |
|---|---|---|---|---|

## The furthest reach: a change of terms in written language, and a silencing of spoken language

What looked like one corporate retreat from climate was two different things: a change of terms in written language, and a silencing of spoken language. In their written reports, companies switched code: politically loaded terms gave ground to neutral ones, and the subject stayed. On earnings calls the subject itself went quiet: management said less about the environment, and analysts asked less, above all about climate.

| Number | Value | Table | Row | Column |
|---|---|---|---|---|
