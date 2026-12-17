# Call pilot: nested pilot samples (split option: company)

EXPLORATORY. Drawn from call and report metadata only, before any call text
was read, by `scripts/run_call_pilot.py sample --option company --seed 20261119`.
`sample.csv` lists 50 company units; the 10 of the first pilot stage have
`stage` 10.

Rule (`SAMPLE_RULE` in `scripts/call_pilot/registry.py`): explore-side
units with a known sector, at least 4 call events in each of at least three
of the four terms, at least 3 reports in the collection, and a call after
15 May 2025; 5 (then 25) per stratum, high climate exposure (utilities,
energy, basic materials, industrials) or other, in a seeded random order;
at least 3 of the 10 with a call held in Fool and another dataset. The
eligible counts per stratum are in `bundle.json` (`config`).

Earlier draws, all from metadata before any call text was analysed, and why
each was replaced:

1. Rule needing only one call in each of three terms and no reports: 4 of
   its 10 companies had no reports and one had a single call in Trump's
   first term, so it could not exercise the report or over-time measures.
2. Current rule on the first registry: the registry then counted copies of
   other companies' calls as a company's own, which changed call counts and
   so the eligible pool once fixed.
3. Current rule on the second registry: replaced when reused-ticker calls
   were held back (which removed Healthpeak, whose earlier DOC calls are
   another company's) and the order became a salted hash of the company id,
   so that later pool changes no longer reorder the draw.

One call of one company from these draws (Best Buy) was opened to see the
transcript layout, and is in `../access_log.jsonl`.

Sector strata follow the collection's sector names, which are coarse:
"Industrials" includes business services and aerospace, so a high-exposure
company need not talk about climate.

This is a diagnostic sample chosen to exercise every part of the pipeline;
it favours companies with long call and report histories, and nothing from
it is generalized to the S&P 500.

## The 100-company stage

Drawn with `--stage3-per-stratum 50` (seed 20261119): the 50 above plus the
next units of each stratum's order up to 50 per stratum, `stage` 100. The 10
and the 50 are the same companies, in the same order, as in
`../p0_sample_company/`.
