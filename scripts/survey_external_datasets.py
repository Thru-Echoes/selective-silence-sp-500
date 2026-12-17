"""Survey the downloaded external datasets: what they hold and how much climate language.

Reads the datasets fetched by ``fetch_external_datasets.py`` (under
``REAP_EXTERNAL_DATA``) and writes counts only:

- ``transcripts_by_year.csv``: for the S&P 500 speaker-turn transcripts, per
  fiscal year: calls, companies, and the passages spoken by management that
  match the pool's keyword list (any keyword; and the climate-core subset).
- ``transcripts_company_years.csv``: per company and fiscal year, management
  keyword passages (the input to sizing an earnings-call panel).
- ``reports_by_year.csv``: for the S&P 500 sustainability reports, per year:
  reports and companies.
- ``inventory.json``: rows, companies, year ranges and fields of every
  downloaded dataset, panel coverage of the reports, and name overlap with
  the companies in the current corporate set.

Passages use the pool's chunking rule (``cp-chunk-v1``) and keyword list
(``cp-keywords-v1``); management turns are joined per call before chunking.
Output: ``results/corporate_presidential/source_updates/external_datasets/``.

Usage:
    python scripts/survey_external_datasets.py --extractor-root <corp-sus-report-extractor>

Side effects: reads the datasets and the extractor manifest; writes the outputs.
"""

from __future__ import annotations

import argparse
import csv
import glob
import io
import json
import os
import re
import sqlite3
import statistics
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))

from label_discovery.passages import (  # noqa: E402
    ChunkingRule,
    get_keyword_matches,
    get_paragraphs,
    get_passages,
)

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results" / "corporate_presidential" / "source_updates" / "external_datasets"
CLIMATE_CORE = frozenset(
    {
        "climate",
        "climate_hazards",
        "climate_treaties",
        "co2",
        "decarbonization",
        "emissions",
        "global_warming",
        "greenhouse",
        "net_zero",
        "carbon",
        "methane",
    }
)
_SUFFIX = re.compile(
    r"\b(incorporated|inc|corporation|corp|company|co|plc|ltd|limited|holdings|group|the|sa|ag|nv|llc)\b"
)


def get_name_key(name: str) -> str:
    """Company name reduced to letters and digits without legal suffixes. Pure."""
    n = _SUFFIX.sub(" ", name.lower().replace("&", " and "))
    return re.sub(r"[^a-z0-9]+", "", n)


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(buf.getvalue(), encoding="utf-8")
    tmp.replace(path)


def _parquets(root: Path, name: str) -> list[str]:
    return sorted(glob.glob(str(root / name / "**" / "*.parquet"), recursive=True))


def main(argv: list[str] | None = None) -> int:
    """Run the survey. Side effects: reads datasets, writes outputs."""
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--extractor-root", required=True)
    args = ap.parse_args(argv)
    env = os.environ.get("REAP_EXTERNAL_DATA")
    if not env:
        raise SystemExit("set REAP_EXTERNAL_DATA")
    root = Path(env).expanduser()
    rule = ChunkingRule()
    inventory: dict[str, object] = {}

    # Our current corporate companies, by name key.
    db = Path(args.extractor_root).expanduser() / "data" / "manifest.db"
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    ours = {
        get_name_key(n)
        for (n,) in con.execute(
            "SELECT DISTINCT company_name FROM report_records WHERE status = 'verified'"
        )
        if n
    }
    con.close()

    # 1. Speaker-turn transcripts.
    files = _parquets(root, "zcyeee__sp500-earnings-call-turns")
    if not files:
        raise SystemExit("missing zcyeee__sp500-earnings-call-turns")
    by_year: dict[int, dict[str, object]] = defaultdict(
        lambda: {
            "calls": 0,
            "companies": set(),
            "mgmt_words": 0,
            "kept": 0,
            "core": 0,
            "calls_with_core": 0,
        }
    )
    company_year: dict[tuple[str, int], list[int]] = defaultdict(lambda: [0, 0, 0, 0])
    sectors: dict[str, str] = {}
    names: dict[str, str] = {}
    for f in files:
        for batch in pq.ParquetFile(f).iter_batches(
            batch_size=500,
            columns=["symbol", "fiscal_year", "sector", "ticker_company_name", "turns"],
        ):
            for row in batch.to_pylist():
                sym, year = row["symbol"], row["fiscal_year"]
                if year is None or sym is None:
                    continue
                sectors[sym] = row["sector"] or ""
                names[sym] = row["ticker_company_name"] or ""
                mgmt = "\n\n".join(
                    t["text"]
                    for t in (row["turns"] or [])
                    if t["role"] == "management" and t["text"]
                )
                ps = get_passages(get_paragraphs(mgmt), rule) if mgmt else []
                ids = [set(get_keyword_matches(p)) for p in ps]
                kept = sum(1 for k in ids if k)
                core = sum(1 for k in ids if k & CLIMATE_CORE)
                y = by_year[year]
                y["calls"] = int(y["calls"]) + 1  # type: ignore[arg-type]
                y["companies"].add(sym)  # type: ignore[union-attr]
                y["mgmt_words"] = int(y["mgmt_words"]) + len(mgmt.split())  # type: ignore[arg-type]
                y["kept"] = int(y["kept"]) + kept  # type: ignore[arg-type]
                y["core"] = int(y["core"]) + core  # type: ignore[arg-type]
                y["calls_with_core"] = int(y["calls_with_core"]) + (core > 0)  # type: ignore[arg-type]
                cy = company_year[(sym, year)]
                cy[0] += 1
                cy[1] += kept
                cy[2] += core
                cy[3] += len(ps)
    t_rows: list[dict[str, object]] = []
    for year in sorted(by_year):
        y = by_year[year]
        t_rows.append(
            {
                "fiscal_year": year,
                "calls": y["calls"],
                "companies": len(y["companies"]),  # type: ignore[arg-type]
                "management_words": y["mgmt_words"],
                "management_kept_passages": y["kept"],
                "management_climate_core_passages": y["core"],
                "calls_with_climate_core": y["calls_with_core"],
            }
        )
    cy_rows: list[dict[str, object]] = [
        {
            "symbol": s,
            "sector": sectors.get(s, ""),
            "fiscal_year": y,
            "calls": v[0],
            "management_passages": v[3],
            "management_kept_passages": v[1],
            "management_climate_core_passages": v[2],
        }
        for (s, y), v in sorted(company_year.items())
    ]
    core_by_cy = [int(str(r["management_climate_core_passages"])) for r in cy_rows]
    by_sector: dict[str, list[int]] = defaultdict(list)
    for r in cy_rows:
        by_sector[str(r["sector"])].append(int(str(r["management_climate_core_passages"])))
    yrs_per_sym = Counter(s for s, _ in company_year)
    inventory["sp500_earnings_call_turns"] = {
        "calls": sum(int(str(r["calls"])) for r in t_rows),
        "companies": len(names),
        "fiscal_years": [min(by_year), max(by_year)],
        "company_years": len(cy_rows),
        "companies_with_10_or_more_fiscal_years": sum(1 for n in yrs_per_sym.values() if n >= 10),
        "climate_core_passages_per_company_year": {
            "median": statistics.median(core_by_cy),
            "share_zero": round(sum(1 for c in core_by_cy if c == 0) / len(core_by_cy), 3),
            "p75": sorted(core_by_cy)[int(0.75 * len(core_by_cy))],
            "p90": sorted(core_by_cy)[int(0.9 * len(core_by_cy))],
        },
        "climate_core_median_by_sector": {
            k: statistics.median(v) for k, v in sorted(by_sector.items())
        },
        "name_overlap_with_current_corporate_set": len(
            {get_name_key(n) for n in names.values() if n} & ours
        ),
    }

    # 2. S&P 500 sustainability reports.
    rfiles = _parquets(root, "lechasseurgris__SnP500-annual-and-sustainability-reports")
    rep: list[tuple[str, int]] = []
    for f in rfiles:
        tb = pq.read_table(f, columns=["ticker", "year", "report_type"])
        for t, y, k in zip(
            tb["ticker"].to_pylist(), tb["year"].to_pylist(), tb["report_type"].to_pylist()
        ):
            if k == "SUSTAINABILITY" and y and str(y).isdigit():
                rep.append((t, int(y)))
    r_by_year = defaultdict(set)
    for t, y in rep:
        r_by_year[y].add(t)
    r_rows: list[dict[str, object]] = [
        {"year": y, "reports": sum(1 for _, yy in rep if yy == y), "companies": len(r_by_year[y])}
        for y in sorted(r_by_year)
    ]
    per_company: dict[str, set[int]] = defaultdict(set)
    for t, y in rep:
        per_company[t].add(y)
    span = set(range(2015, 2023))
    inventory["sp500_sustainability_reports"] = {
        "reports": len(rep),
        "companies": len(per_company),
        "years": [min(r_by_year), max(r_by_year)],
        "companies_with_all_2015_2022": sum(1 for s in per_company.values() if span <= s),
        "companies_with_6_of_2015_2022": sum(1 for s in per_company.values() if len(span & s) >= 6),
        "text_note": "chunks are PDF layout fragments with layout tokens; needs cleaning",
        "tickers_with_transcripts": len(set(per_company) & set(names)),
        "name_overlap_with_current_corporate_set": len(
            {get_name_key(names[t]) for t in per_company if names.get(t)} & ours
        ),
    }

    # 3. Other datasets: rows and fields.
    for folder in sorted(p.name for p in root.iterdir() if p.is_dir()):
        fs = _parquets(root, folder)
        if folder.startswith(("zcyeee", "lechasseurgris")) or not fs:
            continue
        rows = sum(pq.ParquetFile(f).metadata.num_rows for f in fs)
        inventory[folder] = {
            "parquet_rows": rows,
            "fields": pq.ParquetFile(fs[0]).schema_arrow.names,
        }

    OUT.mkdir(parents=True, exist_ok=True)
    _write_csv(OUT / "transcripts_by_year.csv", t_rows)
    _write_csv(OUT / "transcripts_company_years.csv", cy_rows)
    _write_csv(OUT / "reports_by_year.csv", r_rows)
    (OUT / "inventory.json").write_text(json.dumps(inventory, indent=2) + "\n", encoding="utf-8")
    sha = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True
    ).stdout.strip()
    (OUT / "bundle.json").write_text(
        json.dumps(
            {
                "record_format": "source-census-record/1.0",
                "status": "EXPLORATORY",
                "script": "scripts/survey_external_datasets.py",
                "code": {"commit": sha},
                "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "inputs": "datasets listed in download_manifest.json, at its revisions",
                "rules": {
                    "chunking": "cp-chunk-v1",
                    "keywords": "cp-keywords-v1",
                    "climate_core_ids": sorted(CLIMATE_CORE),
                    "speech": "management turns only",
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps(inventory, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
