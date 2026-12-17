# Decision log

First release of the decision log: entries selected by hand from the full TRACE log, which is kept privately. Each entry is a decision in its final form, accepted or revised by the author, on a step of the work as the text describes it. Work that was later reversed or set aside is left out. People who are not authors are named by role. Further entries are added as each part of the log is reviewed.

This release holds 4 entries. Each gives its date, who proposed the decision (the author or an AI model), and the author's resolution.

## The REAP method and package

- 2026-11-20. Proposed by the author, accepted by the author. Standing rule for all REAP work: REAP has no default parameters. Every REAP parameter (UMAP n_components, n_neighbors, min_dist, the K rule, and any other setting a REAP map depends on) must be found by a parameter search on the dataset the map is built from, as in the AI-art and Korean forest case studies. A REAP result produced with out-of-the-box or carried-over settings is not a result and is not to be reported, interpreted, or used to make decisions. This applies to every reference variant, every encoder and every new corpus, every time.

## Collecting presidential documents, earnings calls, and sustainability reports

- 2026-11-19. Proposed by the author, accepted by the author. Corporate sources for the case study: earnings-call transcripts (executives' spoken words) and corporate sustainability/ESG reports (written corporate voice) only; no SEC filings (10-K/20-F, EDGAR corpora). The existing 10-K/20-F files in the corporate set (186 of 278 pre-2025 reports) leave the corporate set, so multi-year coverage must come from new report collection. Revisit SEC filings only if historical sustainability reports fall short of the needed panel.
- 2026-11-19. Proposed by the author, accepted by the author. Study window for corporate language: one full term per presidency, placed by publication date: Obama's second term (20 Jan 2013 to 19 Jan 2017), Trump's first term, Biden, and Trump's second term (from 20 Jan 2025, in progress). The report collection is extended to reporting years 2012 to 2014, since it starts at 2015.

## Passages and the weighted sample

- 2026-11-19. Proposed by the author, accepted by the author. Presidential passages: use spoken remarks and interviews (exchanges with reporters, news conferences), but keep only the president's own words; reporters' questions and other speakers are removed by speaker label before chunking, applied the same way to every period and source.
