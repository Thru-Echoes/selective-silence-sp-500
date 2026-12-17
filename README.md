# selective-silence-sp-500

Code, results, and decision log for *Selective silence: the environmental language of S&P 500 companies from Obama
to Trump*, Chapter 2 of the PhD dissertation *What the Record Leaves Out: Decisions, Silences, and Voices in
AI-Assisted Environmental Science* (Oliver Muellerklein, University of California, Berkeley, 2026).

## The study

The study measures how the environmental language of S&P 500 companies changed from Obama's second term into Trump's
second, in two records: what executives say on quarterly earnings calls and what companies write in sustainability
reports. It places company passages on a reference map of US presidents' environmental language, built with REAP
(Reproducible Embedding via Averaged Projection), a method that gives a map that is stable across random seeds.
It finds that companies' silence in Trump's second term was selective by record, by subject, and by vocabulary.

REAP is a separate package, released at [github.com/Thru-Echoes/REAP](https://github.com/Thru-Echoes/REAP) (version
0.2.0, doi:10.5281/zenodo.21198427). This repository holds the case study and the benchmark that compares REAP with
existing methods on three reference corpora.

## Where to start

| File | What it gives you |
|---|---|
| `TRACEABILITY.md` | Every number behind each headline result, the table it is read from, and the script that writes the table |
| `results/chapter2_case3_by_source/NUMBERS.md` | The chapter's tables, printed as the chapter quotes them |
| `results/corporate_presidential/case3_rebuild/README.md` | The presidential reference map and everything built on it |
| `manuscript/figures/chapter2/README.md` | Each figure of the chapter and the script and files that draw it |
| `log/README.md` | The decision log of the study's workflow |

## Layout

| Path | Contents |
|---|---|
| `scripts/` | Every step of the study: collection, passage selection and sampling, the reference map, placement, environmental coding, the tables, the benchmark, and the figures. It also holds the code of earlier exploratory steps, because later steps import their shared helpers |
| `tests/` | Tests on the committed results |
| `results/` | The results of the study and of the benchmark (its `README.md` describes each folder) |
| `docs/chapter2-case3-significance.*` | Tests of the changes between presidential terms |
| `manuscript/figures/` | The figures and the scripts that draw them |
| `seeds/` | The seed manifests |
| `log/` | The decision log, readable by people and by software |

Every result folder carries `bundle.json` record files that state the code commit, seeds, settings, library
versions, and the SHA-256 of each input and output.

## Reproducing the results

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```
uv sync --extra dev
uv run python -m pytest                                  # 485 pass; tests that need the encoders skip
uv sync --extra dev --extra models --extra collect       # everything, including the encoders
uv run python -m pytest                                  # 510 pass
```

The tests check the committed results, and several rebuild tables and figures from them and compare the output byte
for byte. For that reason the library versions are pinned to the environment the results were produced in. Steps that
read passage text need the local data folder (`REAP_DATA`), which is not shared, and their tests skip without it. The
`models` extra adds the encoders and the projection-head training, and the `collect` extra adds report collection and
the model calls.

## Data

**Sources.** Presidential text comes from the Daily Compilation of Presidential Documents (govinfo), keeping only the
president's own words in spoken documents. Company text comes from the quarterly earnings calls of 430 companies in the
S&P 500 (19,429 calls) and from the sustainability reports of the 377 of those companies that have them (2,258 files).
Passages were encoded with e5-large-v2.

**Use of AI.** Language models helped locate the companies' reports, code passages for environmental content, and
label clusters. The chapter's Methods describe each use and the human check of it.

**Not shared.**
- The text of the earnings calls and sustainability reports, which is third-party. Passages appear by identifier.
- For the Korean forest policy case, the pledge tables and the fitted maps. Its code and benchmark values are here.
- The reference-map versions that were built and set aside before the study's map was chosen.
- Signed access parameters of report download links. The records keep each link's address without them.

## The decision log

`log/` holds the decision log of the study's workflow, recorded as the work was done with
[TRACE](https://github.com/Thru-Echoes/TRACE), an open-source protocol for recording decision provenance. Each entry
records a step or decision, who proposed it (the author or an AI model), and who accepted or revised it. The log is
readable by people and by software, and `log/README.md` describes its form and how entries are selected.

## Citation

Cite the chapter, and this repository as given in `CITATION.cff` (GitHub shows it under "Cite this repository").

## License

Apache-2.0 (`LICENSE`).
