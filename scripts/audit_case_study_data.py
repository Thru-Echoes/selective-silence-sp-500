"""Data audit for the presidential and corporate case study: how much text there is, per year.

Reads the passage pool, the presidential tree, the official presidential
documents collected from GovInfo, the corporate full-text census, its cached
text and the corporate report extractor's manifest, and writes tables of
volume and coverage per year and per company. Counts only.

Outputs, under ``results/corporate_presidential/source_updates/data_audit/``:
``presidential_by_year.csv``, ``corporate_by_year.csv``,
``multi_year_companies.csv``, ``report_types.csv``, ``summary.json``,
``bundle.json``.

Usage:
    python scripts/audit_case_study_data.py --app-tree <admin_text> --extractor-root <extractor>

Requires ``REAP_SOURCE_DATA`` (the folder holding ``govinfo_dcpd`` and
``corporate_fulltext``). Side effects: reads the inputs above; writes the
outputs above.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import os
import platform
import re
import sqlite3
import statistics
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from source_data.dcpd import get_package_ids  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
CASE = REPO / "results" / "corporate_presidential"
D0 = CASE / "label_discovery" / "d0_passage_pool"
CENSUS = CASE / "source_updates" / "corporate_fulltext_census" / "reports.csv"
OUT = CASE / "source_updates" / "data_audit"
TREE_END = "2025-09-24"

_SEC = re.compile(r"10[-_ ]?k|20[-_ ]?f|sec[-_]")
_SUSTAIN = re.compile(
    r"sustainab|esg|csr|responsib|impact|environment|citizenship|purpose|climate|tcfd|"
    r"annual|integrated"
)


def get_report_kind(file_name: str) -> str:
    """Classify a report from its file name: 'sec_filing', 'report' or 'unclear'. Pure.

    A heuristic: SEC annual filings (10-K, 20-F) are named for the filing in
    the historical collection; sustainability, ESG, climate and annual
    reports carry one of those words. Anything else is 'unclear'.
    """
    name = file_name.lower()
    if _SEC.search(name):
        return "sec_filing"
    if _SUSTAIN.search(name):
        return "report"
    return "unclear"


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    """Write rows as CSV through a temporary file. Side effect: writes ``path``."""
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(buf.getvalue(), encoding="utf-8")
    tmp.replace(path)


def main(argv: list[str] | None = None) -> int:
    """Run the audit. Side effects: reads inputs, writes outputs."""
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--app-tree", required=True, help="Presidential tree root (admin_text).")
    ap.add_argument("--extractor-root", required=True, help="corp-sus-report-extractor checkout.")
    args = ap.parse_args(argv)
    env = os.environ.get("REAP_SOURCE_DATA")
    if not env:
        raise SystemExit("set REAP_SOURCE_DATA")
    src = Path(env).expanduser()
    tree = Path(args.app_tree).expanduser()
    manifest = Path(args.extractor_root).expanduser() / "data" / "manifest.db"
    needed = [
        D0 / "white_house_sources.jsonl.gz",
        D0 / "pool.jsonl.gz",
        CENSUS,
        manifest,
        src / "govinfo_dcpd" / "documents.jsonl",
        tree,
    ]
    missing = [str(p) for p in needed if not p.exists()]
    if missing:
        raise SystemExit(f"missing inputs: {missing}")

    # Presidential
    with gzip.open(D0 / "white_house_sources.jsonl.gz", "rt", encoding="utf-8") as f:
        wh = [json.loads(x) for x in f if x.strip()]
    with gzip.open(D0 / "pool.jsonl.gz", "rt", encoding="utf-8") as f:
        pool = [json.loads(x) for x in f if x.strip()]
    tree_docs: Counter[str] = Counter()
    tree_words: Counter[str] = Counter()
    for d in wh:
        y = str(d["year"])
        tree_docs[y] += 1
        tree_words[y] += len(
            (tree / d["source_path"]).read_text(encoding="utf-8", errors="replace").split()
        )
    kept = [p for p in pool if p.get("keywords")]
    pres_kept = Counter(str(p["year"]) for p in kept if p["side"] == "presidential")
    corp_kept = Counter(str(p["year"]) for p in kept if p["side"] == "corporate")
    official: dict[str, int] = {}
    for sm in sorted((src / "govinfo_dcpd" / "sitemaps").glob("DCPD_*_sitemap.xml")):
        official[sm.name.split("_")[1]] = len(get_package_ids(sm.read_text(encoding="utf-8")))
    new_docs: Counter[str] = Counter()
    new_words: Counter[str] = Counter()
    for line in (src / "govinfo_dcpd" / "documents.jsonl").read_text(encoding="utf-8").splitlines():
        d = json.loads(line)
        if d["doc_date"] > TREE_END:
            new_docs[d["doc_date"][:4]] += 1
            new_words[d["doc_date"][:4]] += sum(len(p.split()) for p in d["paragraphs"])
    years = [str(y) for y in range(2009, 2027)]
    pres_rows: list[dict[str, object]] = [
        {
            "year": y,
            "tree_documents": tree_docs[y],
            "tree_words": tree_words[y],
            "pool_kept_passages": pres_kept[y],
            "official_documents_all_categories": official.get(y, ""),
            "tree_to_official_ratio": round(tree_docs[y] / official[y], 3)
            if official.get(y)
            else "",
            "new_official_documents_after_tree_end": new_docs[y],
            "new_official_words_after_tree_end": new_words[y],
        }
        for y in years
    ]

    # Corporate
    census = list(csv.DictReader(CENSUS.open(encoding="utf-8")))
    con = sqlite3.connect(f"file:{manifest}?mode=ro", uri=True)
    meta = {
        rid: (name, industry or "", os.path.basename(path or ""), src_name, ry)
        for rid, name, industry, path, src_name, ry in con.execute(
            "SELECT record_id, company_name, industry, local_path, source, reporting_year "
            "FROM report_records"
        )
    }
    con.close()
    by_year: dict[str, list[dict[str, str]]] = defaultdict(list)
    words: Counter[str] = Counter()
    for r in census:
        by_year[r["year"]].append(r)
        cache = src / "corporate_fulltext" / f"{r['record_id']}.json.gz"
        if cache.is_file():
            with gzip.open(cache, "rt", encoding="utf-8") as f:
                words[r["record_id"]] = sum(len(p.split()) for p in json.load(f)["paragraphs"])
    corp_rows: list[dict[str, object]] = []
    for y in years:
        rs = by_year.get(y, [])
        kinds = Counter(get_report_kind(meta[r["record_id"]][2]) for r in rs)
        corp_rows.append(
            {
                "year": y,
                "reports": len(rs),
                "companies": len({r["company_slug"] for r in rs}),
                "full_text_words": sum(words[r["record_id"]] for r in rs),
                "median_pages": statistics.median(int(r["pages"]) for r in rs) if rs else "",
                "pool_kept_passages": corp_kept[y],
                "full_text_kept_passages": sum(int(r["kept"]) for r in rs),
                "sec_filings": kinds["sec_filing"],
                "named_reports": kinds["report"],
                "unclear_names": kinds["unclear"],
            }
        )
    type_counts: dict[str, Counter[str]] = defaultdict(Counter)
    for r in census:
        group = "2025" if r["year"] == "2025" else "before_2025"
        type_counts[get_report_kind(meta[r["record_id"]][2])][group] += 1
    type_rows: list[dict[str, object]] = [
        {"kind": k, "before_2025": c["before_2025"], "in_2025": c["2025"]}
        for k, c in sorted(type_counts.items())
    ]
    company: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in census:
        company[r["company_slug"]].append(r)
    pool_by_company = Counter(p.get("company_slug") for p in kept if p["side"] == "corporate")
    multi_rows: list[dict[str, object]] = []
    for slug, rs in company.items():
        ys = sorted({int(r["year"]) for r in rs})
        if len(ys) < 2:
            continue
        kinds = Counter(get_report_kind(meta[r["record_id"]][2]) for r in rs)
        multi_rows.append(
            {
                "company": meta[rs[0]["record_id"]][0],
                "industry": meta[rs[0]["record_id"]][1],
                "reports": len(rs),
                "first_year": ys[0],
                "last_year": ys[-1],
                "years": len(ys),
                "sec_filings": kinds["sec_filing"],
                "other_reports": len(rs) - kinds["sec_filing"],
                "full_text_kept_passages": sum(int(r["kept"]) for r in rs),
                "pool_kept_passages": pool_by_company[slug],
            }
        )
    multi_rows.sort(key=lambda r: (-int(str(r["years"])), str(r["company"])))
    pages = sorted(int(r["pages"]) for r in census)

    def q(p: float) -> int:
        return pages[min(len(pages) - 1, int(p * len(pages)))]

    summary = {
        "presidential": {
            "tree_documents": sum(tree_docs.values()),
            "tree_words": sum(tree_words.values()),
            "pool_kept_passages": sum(pres_kept.values()),
            "new_official_documents_after_tree_end": sum(new_docs.values()),
            "new_official_words_after_tree_end": sum(new_words.values()),
        },
        "corporate": {
            "reports": len(census),
            "companies": len(company),
            "full_text_words": sum(words.values()),
            "pool_kept_passages": sum(corp_kept.values()),
            "full_text_kept_passages": sum(int(r["kept"]) for r in census),
            "companies_with_two_or_more_years": len(multi_rows),
            "pages_quantiles": {
                "p10": q(0.1),
                "p25": q(0.25),
                "median": q(0.5),
                "p75": q(0.75),
                "p90": q(0.9),
                "max": pages[-1],
            },
            "sources": dict(Counter(meta[r["record_id"]][3] for r in census)),
            "reporting_year_of_2025_reports": dict(
                Counter(str(meta[r["record_id"]][4]) for r in census if r["year"] == "2025")
            ),
        },
    }
    OUT.mkdir(parents=True, exist_ok=True)
    _write_csv(OUT / "presidential_by_year.csv", pres_rows)
    _write_csv(OUT / "corporate_by_year.csv", corp_rows)
    _write_csv(OUT / "multi_year_companies.csv", multi_rows)
    _write_csv(OUT / "report_types.csv", type_rows)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    sha = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True
    ).stdout.strip()
    dirty = bool(
        subprocess.run(
            ["git", "status", "--porcelain", "--", "scripts"],
            cwd=REPO,
            capture_output=True,
            text=True,
        ).stdout.strip()
    )
    bundle = {
        "record_format": "source-census-record/1.0",
        "status": "EXPLORATORY",
        "script": "scripts/audit_case_study_data.py",
        "code": {"repository": "REAP-research", "commit": sha, "scripts_dirty": dirty},
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "inputs": {
            "manifest_db_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
            "census_reports_sha256": hashlib.sha256(CENSUS.read_bytes()).hexdigest(),
            "pool_sha256": hashlib.sha256((D0 / "pool.jsonl.gz").read_bytes()).hexdigest(),
            "official_documents_sha256": hashlib.sha256(
                (src / "govinfo_dcpd" / "documents.jsonl").read_bytes()
            ).hexdigest(),
        },
        "rules": {
            "report_kind": "file-name heuristic, see get_report_kind",
            "words": "whitespace tokens",
            "tree_end": TREE_END,
        },
        "outputs": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(OUT.glob("*"))
            if p.name != "bundle.json"
        },
        "environment": {"python": platform.python_version(), "platform": platform.platform()},
    }
    (OUT / "bundle.json").write_text(json.dumps(bundle, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
