# Source data catalog

All third-party and collected source data for the presidential and corporate
case study lives in **one local folder outside the repository and outside any
synced drive**, so nothing has to be downloaded or extracted twice. The
repository holds only the records that describe it (checksums, links,
counts, verdicts). Point these environment variables at the folder before
running the scripts:

```
export REAP_DATA=<the data folder>
export REAP_SOURCE_DATA=$REAP_DATA/source
export REAP_EXTERNAL_DATA=$REAP_DATA/external_datasets
export REAP_REPORTS_DATA=$REAP_DATA/corporate_reports
```

The folder is not backed up by the repository; back it up separately.

| Folder | What it holds | Made by | Described by (committed) |
|---|---|---|---|
| `source/govinfo_dcpd/` | Official presidential documents (Daily Compilation of Presidential Documents, GovInfo): yearly sitemaps 2009 to 2026, raw text pages, metadata records for undated pages, parsed `documents.jsonl`, fetch log | `scripts/collect_dcpd.py` | `dcpd_presidential/` (census, overlap check) |
| `source/corporate_fulltext/` | Paragraphs extracted once from the full text of the 1,012 report PDFs in the corporate report extractor, one file per report | `scripts/count_corporate_fulltext.py` | `corporate_fulltext_census/` |
| `external_datasets/<owner>__<name>/` | Hugging Face snapshots at pinned revisions (earnings calls with speaker turns, S&P 500 report index, report links, labelled report sentences) | `scripts/fetch_external_datasets.py` | `external_datasets/download_manifest.json` |
| `external_datasets/kaggle__<owner>__<name>/` | Kaggle datasets with file checksums | `scripts/fetch_kaggle_datasets.py` | `external_datasets/kaggle_manifest.json` |
| `corporate_reports/pdf/<ab>/<sha256>.pdf` | Collected sustainability report PDFs, stored once by content hash | `scripts/collect_reports.py fetch` | `report_collection/fetches.jsonl` (link, route, hash) |
| `corporate_reports/text/<ab>/<sha256>.json.gz` | Page text of each collected PDF, extracted once | `scripts/collect_reports.py verify` | `report_collection/verifications.jsonl` |

Paths in the second column are relative to `$REAP_DATA`; record files are
under `results/corporate_presidential/source_updates/`.

**Not in this folder:** the corporate report extractor's own PDFs and
manifest database stay in that project; the presidential tree from the
American Presidency Project stays in the green-narrative project.

**Two downloaded files are deliberately not opened:** the Kaggle Motley Fool
transcripts (`.pkl`) and the 2020 Seeking Alpha set (`.npy`) are Python
pickles, which can run code when loaded; use them only after converting them
in an isolated environment.

**Licensing:** the S&P 500 earnings-call sets on Hugging Face and two Kaggle
transcript sets appear to redistribute licensed transcripts (Capital IQ,
Thomson Reuters StreetEvents). Since 19 November 2026 the study treats every
dataset on hand, these call sets included, as usable for this research (Oliver's
rule); their text is still never committed or redistributed. Report PDFs are
copyrighted by their publishers and are never redistributed.
