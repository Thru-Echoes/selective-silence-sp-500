# The lists that steered the sampling of passages, compared with the terms other studies use

Chapter 2 case study of US presidents and S&P 500 companies. Status of the case's numbers:
`results/corporate_presidential/case3_rebuild/benchmark/STATUS.md`.

The case study estimates how much of each source is environmental from a probability sample of
83,402 passages, each coded by a language model against a written codebook. Word lists decided
only how often a passage was sampled, not how it was coded. This folder asks whether those lists
miss wording that other studies use to identify climate and environmental language, and whether
anything they miss matters for the estimates.

Everything here is text matching and tabulation of saved codes. No model was run, no sample was
drawn and no map was fitted. Rebuild with
`python scripts/get_chapter2_case3_vocabulary_check.py all` (the first step reads the text of the
passages from the local data folder and takes about twenty minutes). Tests:
`tests/test_chapter2_case3_vocabulary_check.py`. A second computation that uses none of the
script's code is in `verification/2026-12-08-chapter2-vocabulary-check/`.

## How the sample was steered

In the sampled documents, every passage that a list found was taken from earnings calls and
presidential documents, a fifth of such passages from sustainability reports, and one in twenty
of the passages that nothing found (`scripts/run_env_coding.py`, tranche `floor`). A passage was
found when one of these matched it:

| Name in the tables | What it is |
|---|---|
| `list_from_knowledge_1`, `list_from_knowledge_2` | Two of the four vocabulary lists of the vocabulary pilot: each written by a language model from what it knew of the period and the sources |
| `list_from_passages_1`, `list_from_passages_2` | The other two: each written by a language model working back from 120 passages drawn from every source and term |
| `first_keyword_list` | The climate and energy keyword list that built the first version of the passage table (`cp-keywords-v1`) |
| `wider_list` | A wider climate and energy list added when the passage table was rebuilt (sustainability, transition, resilience, fuel, utilities, weather and similar words) |
| `other_environment_list` | The list for water, waste, pollution and nature added at the same time |
| next to a keyword match | No list: the passage sits beside a passage that the first keyword list matched, or is the question or the answer to one |

The four vocabulary lists hold 1,386 distinct terms together. The sampling code treats the last
four rows as one flag (the passage table "has a route" for the passage), and the draw recorded
only that flag and the first route.

## The outside terms

`inputs/terms_from_other_studies.csv` holds 329 terms (300 distinct wordings, 297 when upper and
lower case are not told apart) from 11 sources, compiled for the chapter on 8 December 2026
from the sources themselves, each with the page it was taken from. The largest list is the 100
bigrams of Sautner, van Lent, Vilkov and Zhang (2023) for earnings calls; the list of Bochkay,
Sellhorn and Weiß (2026) separates terms that became politically charged ("loaded") from their
business-worded counterparts ("neutral"). Column `kind` separates terms on a word list (277)
from categories given to a model (38), search terms (11) and terms flagged in the press (3).
The compiler marked five terms as taken from a search summary and not checked against the
article. The list covers the sources that were held and read; it is not a census of the field.

An outside term is looked for in the text of every passage of the sampled documents (353,416
passages in 7,772 documents). Upper and lower case are the same, except for an acronym of two to
six capital letters; a term starts and ends on a word boundary; spaces, hyphens and commas
between its words are interchangeable; the last word may take a plural ending; text in
parentheses is optional. One source prints its bigrams in a reduced form ("global warm" for
"global warming") with small words left out. For those, each word may take any ending (a final
"e" may give way to "ing" or "ed", a final "y" to "ies" or "ied") and up to three small words
may sit between the two words. This approximates the reduced form and does not reconstruct it,
so the counts for those 118 terms are approximate.

## Files

| File | What it holds |
|---|---|
| `inputs/terms_from_other_studies.csv` | The outside terms: one row per term of each source, with the list, the kind of entry, the source, the text and period it studied, and the page |
| `outside_terms_and_our_lists.csv` | The comparison, one row per outside term: passages with the term in the sampled documents, how many the sampling rule found and which list matched them, how the codebook coded the sampled ones, and whether the wording as printed is on one of our lists |
| `outside_terms_by_source_and_term.csv` | The same counts for each source and presidential term in which a term occurs |
| `passages_nothing_found.csv` | By source and presidential term: passages that nothing found, the sampled ones, how many the codebook coded environmental, and an upper bound |
| `environmental_passages_nothing_found.csv` | The 46 sampled passages that nothing found and the codebook coded environmental, with the outside terms each contains (ids and codes, no text) |
| `how_passages_were_found.csv` | By source: passages by the way they were found (six exclusive ways), with the sampled and environmental passages of each |
| `outside_lists_by_source_and_term.csv` | By outside list, source and presidential term: share of all passages with a term of the list, with a 95% interval, and the share of those coded environmental |
| `outside_lists_change_same_companies.csv` | By outside list and company source: among the companies with a sampled document in two consecutive presidential terms, the share of passages with a term of the list in each term and the change, with a 95% interval |
| `eligible_company_passages_by_how_found.csv` | The company passages eligible for projection onto the presidential reference map, by the way they were found |
| `presidential_reference_units_by_how_found.csv` | The presidential units of the reference map, by the way they were found |
| `two_readers_on_passages_nothing_found.csv` | The 400 passages that nothing found in the earlier check of the codes, as two readers coded them |
| `term_counts_in_sampled_documents.csv`, `sampled_passages_matched.csv.gz`, `documents_and_outside_lists.csv.gz` | What the text matching wrote: counts by term, flags for each sampled passage, counts for each document. The tables above are built from these three and from the saved sample and codes |
| `record.json` | Code commit, and the SHA-256 of every input and output |

Shares of all passages weight each document by the inverse of its recorded probability of being
sampled; shares of sampled passages weight each passage by the inverse of its inclusion
probability. A 95% interval is the 2.5th to 97.5th percentile over 2,000 resamples of whole
documents (seed at position 99 of `seeds/analysis_seed_manifest_v2.json`); for a change among the
same companies, whole companies are resampled with their documents of both terms. The terms of the
presidency are Obama's second term (2013 to 2016), Trump's first (2017 to 2020), Biden's (2021
to 2024) and Trump's second (from 2025); a report belongs to the term of the year it covers, as
in the chapter.

## What the tables show

1. **The sample was not steered by the four vocabulary lists alone.** The sampled documents hold
   353,416 passages. The rule found 189,215 of them (53.5%) and found nothing in 164,201 (46.5%).
   One of the four vocabulary lists matched 164,300 of the found passages. The other 24,915
   (13.2% of the found passages) were found only by an earlier list or by sitting next to a
   keyword match: 8,978 of 27,660 found passages in calls (32.5%), 6,354 of 13,865 in presidential
   speech (45.8%), 857 of 5,067 in presidential written documents (16.9%) and 8,726 of 142,623 in
   reports (6.1%). In the sample these are 17,931 passages, of which the codebook coded 505
   environmental (`how_passages_were_found.csv`).

2. **The rule missed little environmental text.** Of the 8,137 sampled passages that nothing
   found, the codebook coded 46 environmental: 2 of 3,525 in calls, 28 of 1,625 in reports, 11 of
   2,648 in presidential speech and 5 of 339 in presidential written documents. Weighted by the
   chance of being sampled, passages that nothing found hold 2.5% of the environmental passages
   of calls, 0.6% of reports, 7.4% of presidential speech and 8.0% of presidential written
   documents. Each of these shares rests on the few passages just counted, and each such passage
   stands for at least twenty (`passages_nothing_found.csv`).

3. **On calls, text that nothing found cannot account for the fall after Biden's term.** The
   environmental passages among the sampled call passages that nothing found number 0 of 1,037 in
   Obama's second term, 1 of 963 in Trump's first, 1 of 789 in Biden's and 0 of 736 in Trump's
   second. For Trump's second term the 95% upper bound on the environmental rate of such passages
   is 0.41%. They are 66.9% of all call passages, so they could hide at most 0.27 percentage
   points of environmental share. The saved estimate of the environmental share of all call
   passages is 1.87% (1.36 to 2.51) for that term and 3.67% (2.91 to 4.50) for Biden's
   (`results/corporate_presidential/env_coding/floor/estimates/by_part_term.csv`).

4. **A second reader found more environmental passages in text that nothing found, but none in
   calls.** In the earlier check of the codes, 400 of the 2,000 checked passages were passages
   that nothing found, 100 from each source. The reader that coded the whole sample coded 4 of
   them environmental and a second, stronger reader coded 8: 0 and 0 in calls, 0 and 0 in
   presidential speech, 2 and 5 in reports, 2 and 3 in presidential written documents
   (`two_readers_on_passages_nothing_found.csv`). The counts of statement 2 for reports and
   presidential written documents may therefore be low.

5. **The rule finds the environmental terms of the outside lists.** Of the 329 outside terms,
   323 occur in the sampled documents. For 261 the rule found every passage that contains the
   term, for 62 it missed some, and 6 do not occur (`outside_terms_and_our_lists.csv`).
   - Every passage was found for all 26 loaded environmental terms and all 19 framework terms of
     Bochkay, Sellhorn and Weiß (2026), and for every term of the lists taken from Clapham, Ewald
     and Jakobs (2026), Bloomberg Green, S&P Global Market Intelligence and Grist, and of the
     climate terms of Baz et al. (2026).
   - Of the 34 neutral environmental terms of Bochkay, Sellhorn and Weiß, 33 occur and 31 are
     found in every passage. The other two are "operational excellence" (165 of 1,477 passages
     not found) and "business continuity" (122 of 1,522).
   - Of the 19 environmental keywords of Artiga González, Calluzzo and Gopal (2025), 18 are found
     in every passage. The other is the bare word "environment" (381 of 30,892 passages not
     found).
   - Of the 100 bigrams of Sautner et al. (2023), 99 occur, 77 are found in every passage and 22
     in part. The largest gaps are bigrams with no environmental word: "unite nation" (338 of
     2,678 passages not found), "obama administration" (52 of 70) and "help state" (43 of 99).
   - The terms with the most passages not found are words of government, not of the environment:
     "federal" (3,326 of 8,922), "regulation" (2,255 of 11,147), "Congress" (2,183 of 4,044),
     "regulations" (1,840 of 9,442) and "legislation" (769 of 2,150). Baz et al. use them only
     next to a climate term.

6. **The outside terms would not have found what the rule missed.** 566 of the 8,137 sampled
   passages that nothing found contain an outside term: 77 in calls, 234 in reports, 148 in
   presidential speech and 107 in presidential written documents. The codebook coded 5 of the 566
   environmental, none of them in calls. The outside terms in those 5 are "legislation",
   "federal", "Congress" and "social responsibility". None of the 46 environmental passages that
   nothing found contains an environmental term of any outside list
   (`environmental_passages_nothing_found.csv`).

7. **Most outside wordings are on our lists as printed.** Of the 211 terms that are not printed
   in reduced form, at least one of our seven lists matches 163 as printed and none matches 48.
   Of those 48, 12 are still found in every passage that contains them (for example "1.5°C",
   "SB 253" and "CH4"), 35 are found in part and 1 does not occur. The check keeps capital
   letters for acronyms, so "tcfd" printed in lower case counts as not on a list although our
   lists hold "TCFD".

8. **The tables by source rest on text that a list found.** None of the 1,713 call passages
   eligible for projection onto the presidential reference map came from text that nothing found,
   and 5 of the 13,134 report passages did (3 of the 5 were projected). None of the 3,525 sampled
   call passages that nothing found was eligible, which puts the eligible share of such passages
   below 0.085% (95% upper bound). Of the 2,174 presidential units of the reference map, 2 came
   from text that nothing found (`eligible_company_passages_by_how_found.csv`,
   `presidential_reference_units_by_how_found.csv`).

9. **By-product: reports changed their words, calls used fewer of both kinds.** Bochkay, Sellhorn
   and Weiß separate environmental terms that became politically charged ("loaded", such as
   "ESG", "net zero" and "climate change") from business-worded ones ("neutral", such as
   "sustainability", "energy transition" and "climate resilience"). The share of passages with
   at least one term, over the four presidential terms (`outside_lists_by_source_and_term.csv`):

   | Source | List | Obama's second | Trump's first | Biden's | Trump's second |
   |---|---|---|---|---|---|
   | Reports | loaded | 12.7% (11.4 to 14.1) | 20.8% (18.7 to 23.0) | 29.8% (27.7 to 31.8) | 21.1% (19.6 to 22.4) |
   | Reports | neutral | 25.3% (22.5 to 28.3) | 28.8% (26.2 to 31.6) | 34.5% (32.2 to 36.8) | 40.5% (38.3 to 42.8) |
   | Calls | loaded | 0.04% (0.01 to 0.07) | 0.30% (0.15 to 0.51) | 0.97% (0.74 to 1.23) | 0.17% (0.09 to 0.29) |
   | Calls | neutral | 0.51% (0.38 to 0.66) | 0.88% (0.70 to 1.07) | 1.77% (1.46 to 2.12) | 1.30% (1.00 to 1.68) |

   In reports the loaded terms fell after Biden's term and the neutral terms rose, and the two
   pairs of intervals do not overlap. On calls both fell; for the neutral terms the two intervals
   overlap. The same holds when the same companies are compared
   (`outside_lists_change_same_companies.csv`). Among the 266 companies with a sampled report in
   both terms, the share of passages with a loaded term fell by 8.5 points (6.2 to 10.8) from
   Biden's term to Trump's second and the share with a neutral term rose by 5.5 points (2.9 to
   8.2). Among the 304 companies with a sampled call in both terms, the loaded share fell by 0.80
   points (0.59 to 1.02) and the neutral share by 0.45 points (0.05 to 0.84). Single terms, as
   passages in the sampled documents in Biden's term and then in Trump's
   second (`outside_terms_by_source_and_term.csv`): in reports "ESG" 8,671 then 1,566 (130.4
   then 33.2 per 1,000 passages) and "sustainability" 18,161 then 15,641 (273.1 then 331.9 per
   1,000); on calls "ESG" 106 then 7, "climate change" 16 then 0, "sustainability" 210 then 96,
   "clean energy" 74 then 33 and "energy transition" 46 then 13. On calls the codebook coded 161
   of the 210 passages with "sustainability" environmental in Biden's term and 37 of the 96 in
   Trump's second; the passages with the word that it did not code environmental number 40, 56,
   49 and 59 over the four terms.

## Is an update of the lists needed?

No, not for the estimates in the chapter.

- By design, a term missing from the lists does not bias a weighted estimate. Passages that
  nothing found were sampled at one in twenty, coded like every other passage and weighted up.
  A missing term only lowers the rate at which passages with that term were sampled.
- In practice the rule missed little: 46 of 8,137 sampled passages, 2 of them in calls
  (statement 2). The rule is broad on purpose and leaves the judgment to the codebook: of the
  75,265 sampled passages that it found, the codebook coded 22,091 environmental.
- The outside lists offer no remedy: none of the 46 contains an environmental term of any
  outside list (statement 6).
- Where the rule does not find every passage with an outside environmental term
  ("operational excellence", "business continuity", "environment", and bigrams such as "help
  state"), the sampled passages it missed were not coded environmental: 0 of 12 for the neutral
  terms of Bochkay, Sellhorn and Weiß, 0 of 16 for the keywords of Artiga González, Calluzzo and
  Gopal, 0 of 27 for the 100 bigrams of Sautner et al.

An update would matter only for a new sample, where it would change how many passages are coded,
not what the estimates mean. Drawing and coding a new sample is not warranted by anything here.

## What this means for the chapter

- **The sentence on how a passage was identified needs a correction.** The chapter says a
  passage was identified "when any of four lists found it". The code and the design note
  (`docs/2026-11-22-environmental-language-tranche-design.md`) add the earlier lists and the
  place next to a keyword match, which found 13.2% of the identified passages on their own
  (statement 1). A wording that matches the code: a passage was identified when one of seven
  word lists found it (four written for this sample and three used earlier to build the passage
  table) or when it sat next to a passage that the first keyword list found.
- **No estimate changes.** The environmental shares are weighted and already count the text
  that nothing found. The tables by source and term (`results/chapter2_case3_by_source/`) hold
  no call passage and 5 report passages from such text (statement 8).
- **The fall on calls after Biden's term is not a change of words that the lists or the codebook
  missed.** The rule finds the neutral wording that other studies report companies moved to: it
  found 84.2% to 94.3% of the call passages with a neutral term in each presidential term and
  at least 99.6% of the report passages, and none of the 12 sampled passages with a neutral
  term that it did not find was coded environmental. The codebook counts that wording: sustainability and ESG as umbrella terms,
  and clean energy, the energy transition and climate risk under climate. On calls the neutral
  terms fell as well (statement 9), and text that nothing found could hide at most 0.27 points
  (statement 3).

## Cautions for the text

- The codes come from one reader. The second reader of the earlier check coded twice as many of
  the passages that nothing found as environmental (8 against 4 of 400), all of the difference
  in reports and presidential written documents.
- The upper bounds treat the sampled passages that nothing found as independent draws.
- The 118 terms printed in reduced form are matched approximately.
- Statement 9 counts words. It says where a term occurs, not what the passage says, and a
  passage with terms of both lists counts in both rows. The change among the same companies
  compares one set of companies in two terms; it does not measure the change within each
  company. The statement was not part of the question this folder answers.
- A report belongs to the term of the year it covers; Trump's second term holds the 275 sampled
  reports that cover 2025, from the companies whose report for that year had appeared when the
  reports were collected.
- The outside lists were built for company text. They say little about presidential wording,
  where the share of environmental passages that nothing found is highest (statement 2).
- The outside list covers the 11 sources that were held and read. The same folder of the
  dissertation project names 18 further sources of word lists that were not.
- Intervals take the documents as the unit that varies and the codes as given.
