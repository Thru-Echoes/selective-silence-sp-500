"""How many companies say enough about climate on earnings calls in every administration.

Reads ``transcripts_company_years.csv`` (written by
``survey_external_datasets.py``) and sums each company's management
climate-core passages within each administration period, by fiscal year:
Obama 2009 to 2016, Trump first term 2017 to 2020, Biden 2021 to 2024. A
company is usable for a within-company comparison when every period reaches a
threshold (1, 5 or 10 passages). Output ``period_coverage.json`` beside the
input: usable companies overall and by sector, and the mean passages per
company-year.

Side effects: reads the input; writes the output.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DIR = REPO / "results" / "corporate_presidential" / "source_updates" / "external_datasets"
PERIODS = {"obama": range(2009, 2017), "trump_1": range(2017, 2021), "biden": range(2021, 2025)}


def get_period(year: int) -> str | None:
    """Administration period of a fiscal year, or None outside 2009 to 2024. Pure."""
    return next((p for p, ys in PERIODS.items() if year in ys), None)


def main() -> int:
    """Compute and write period coverage. Side effects: reads and writes files."""
    src = DIR / "transcripts_company_years.csv"
    if not src.is_file():
        raise SystemExit(f"missing {src}")
    rows = list(csv.DictReader(src.open(encoding="utf-8")))
    sums: dict[str, dict[str, int]] = defaultdict(lambda: {p: 0 for p in PERIODS})
    years: dict[str, set[int]] = defaultdict(set)
    sector: dict[str, str] = {}
    for r in rows:
        y = int(r["fiscal_year"])
        p = get_period(y)
        sector[r["symbol"]] = r["sector"] or "(none)"
        if p:
            sums[r["symbol"]][p] += int(r["management_climate_core_passages"])
            years[r["symbol"]].add(y)
    full = [s for s in sums if all(any(y in years[s] for y in ys) for ys in PERIODS.values())]
    out: dict[str, object] = {
        "companies_with_calls_in_all_three_periods": len(full),
        "mean_climate_core_passages_per_company_year": round(
            sum(int(r["management_climate_core_passages"]) for r in rows) / len(rows), 2
        ),
    }
    for t in (1, 5, 10):
        usable = [s for s in full if all(v >= t for v in sums[s].values())]
        by_sector: dict[str, int] = defaultdict(int)
        for s in usable:
            by_sector[sector[s]] += 1
        out[f"usable_at_{t}_per_period"] = {
            "companies": len(usable),
            "by_sector": dict(sorted(by_sector.items())),
        }
    totals: dict[str, int] = defaultdict(int)
    for s in full:
        totals[sector[s]] += 1
    out["companies_in_all_periods_by_sector"] = dict(sorted(totals.items()))
    (DIR / "period_coverage.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
