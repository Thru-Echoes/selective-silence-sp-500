# Source updates: more presidential and corporate text

The collection of later presidential documents and of the companies' sustainability reports. Each folder holds counts and a `bundle.json` record file,
never document or passage text; the text itself stays outside the
repository under the folder named by `REAP_SOURCE_DATA`.

## `dcpd_presidential/`: presidential documents after September 2025

The presidential tree behind the pool (American Presidency Project pages,
collected with the green-narrative scraper) ends on 24 September 2025. The
American Presidency Project's robots file now blocks AI agents, so newer
documents were taken from the official source it transcribes: the Daily
Compilation of Presidential Documents, published by the US Government
Publishing Office on GovInfo, whose robots file permits crawling.

- `documents.csv`: one row per document (package id, date, DCPD category and
  the matching pool document type, title, SHA-256 of the raw page, whether
  it falls after the tree's end, the ceremonial rule, reserve side, passages
  and keyword-kept passages under the pool's rules, and, for January to
  September 2025, whether the tree holds the same document and how much of
  the official text its copy contains).
- `summary.json`: totals for the new period and the overlap check.

Where both sources hold a document, the official text and the tree's copy
match almost word for word. The official category "Interviews With the News
Media" is mostly exchanges with reporters, which the tree files as spoken
remarks or news conferences (`label_crosswalk` in `summary.json`): the label
differs between the sources, not the kind of document. Over 20 January to
24 September 2025 the official compilation holds more spoken documents than
the tree (`official_documents_by_type` against `tree_documents_by_type`), so
the tree's spoken record for that period is incomplete. Exchanges with
reporters mix the president's words with reporters' questions, which the
official transcripts mark by speaker. Letters and messages to Congress stay
unmapped, as in the tree.

Raw pages, sitemaps, the fetch log and the parsed documents are in
`$REAP_SOURCE_DATA/govinfo_dcpd/`. New documents get the id
`dcpd-<package id>`, so their reserve side follows the same hash rule as the
pool (`cp-reserve-v1`). The official compilation and the tree hold the same
documents for January to September 2025 under different ids, so the two
sources must never be pooled for the same dates.

Rerun (from the repository root, `reap` environment):

```
python scripts/collect_dcpd.py fetch --years 2026 2025
python scripts/collect_dcpd.py parse
python scripts/collect_dcpd.py fetch-mods
python scripts/collect_dcpd.py parse
python scripts/collect_dcpd.py census --app-tree <green-narrative/notebooks/admin_text>
```

## `corporate_fulltext_census/`: corporate report text already on disk

The pool's corporate passages come from report sections that language
models extracted and that were then verified word for word against the
PDF. Only part of the downloaded reports went through that step. This
census applies the pool's chunking and keyword rules to the full text of
every verified report PDF in the corporate report extractor, one PyMuPDF
text block per paragraph, and records counts only.

- `reports.csv`: one row per report (company, industry, year, whether the
  pool uses it, reserve side, pages, passages, keyword-kept passages).
- `summary.json`: totals overall, in and out of the pool, by reserve side
  and by year, and the number of companies with reports from two or more
  years.

Full text contains tables, footnotes and boilerplate that the extracted
sections do not, so a keyword match is weaker evidence of a relevant
passage here than in the pool. The extracted paragraphs are cached in
`$REAP_SOURCE_DATA/corporate_fulltext/` for a later pool rebuild.

Rerun:

```
python scripts/count_corporate_fulltext.py --extractor-root <corp-sus-report-extractor>
```
