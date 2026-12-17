"""Census of the corporate report text available on disk, under the passage-pool rules.

For every verified report in the corporate report extractor's manifest whose
PDF is on disk, read the full text with PyMuPDF (one paragraph per text
block), chunk it with the pool's chunking rule (``cp-chunk-v1``) and count
the passages that match the pool's keyword list (``cp-keywords-v1``). It
records counts only, never passage text, so reports in the sealed reserve are
counted but not read for content. Each report's reserve side comes from the
committed split (``e0_reserve/split.json``), or from the same hash rule
(``cp-reserve-v1``) for reports outside it.

Outputs, under ``results/corporate_presidential/source_updates/corporate_fulltext_census/``:
``reports.csv`` (one row per report), ``summary.json`` and ``bundle.json``.
The extracted paragraphs are cached outside the repository under
``$REAP_SOURCE_DATA/corporate_fulltext/<record_id>.json.gz`` for a later pool
rebuild.

Usage:
    python scripts/count_corporate_fulltext.py --extractor-root <corp-sus-report-extractor>

Side effects: reads the manifest database and PDFs; writes the files above.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import logging
import os
import platform
import sqlite3
import subprocess
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

sys.path.insert(0, str(Path(__file__).resolve().parent))

from label_discovery.passages import (  # noqa: E402
    CHUNKING_RULE_ID,
    KEYWORD_LIST_ID,
    ChunkingRule,
    get_keyword_matches,
    get_paragraphs,
    get_passages,
)
from label_exploration.passages import (  # noqa: E402
    RESERVE_RULE_ID,
    RESERVE_SALT,
    get_reserve_value,
)

LOG = logging.getLogger("count_corporate_fulltext")
REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results" / "corporate_presidential" / "source_updates" / "corporate_fulltext_census"
SPLIT = (
    REPO / "results" / "corporate_presidential" / "label_exploration" / "e0_reserve" / "split.json"
)
POOL = REPO / "results" / "corporate_presidential" / "label_discovery" / "d0_passage_pool"
OLD_PREFIX = os.environ.get("REAP_OLD_PATH_PREFIX", "/nonexistent/")  # absolute prefix stored in older manifests; set it to rewrite them


class ReportCount(BaseModel):
    """Passage counts for one report under the pool rules."""

    model_config = ConfigDict(frozen=True)

    record_id: str = Field(..., description="Extractor manifest record id.")
    doc_id: str = Field(..., description="Pool document id: 'cs-' plus 10 hex of SHA-1(record id).")
    company_slug: str = Field(..., description="Company id.")
    industry: str = Field(..., description="Industry.")
    year: int = Field(..., description="Report year in the manifest.")
    in_pool: bool = Field(..., description="Whether the current passage pool uses this report.")
    side: str = Field(..., description="'explore' or 'reserve' under cp-reserve-v1.")
    status: str = Field(..., description="'ok', 'missing_pdf' or 'read_error'.")
    pages: int = Field(..., ge=0, description="PDF pages.")
    passages: int = Field(..., ge=0, description="Passages under cp-chunk-v1.")
    kept: int = Field(..., ge=0, description="Passages matching at least one keyword id.")
    kept_two_ids: int = Field(..., ge=0, description="Passages matching two or more keyword ids.")


def get_doc_id(record_id: str) -> str:
    """Pool document id for a manifest record. Pure."""
    return "cs-" + hashlib.sha1(record_id.encode("utf-8")).hexdigest()[:10]


def get_side(doc_id: str, explore: set[str], reserve: set[str]) -> str:
    """Reserve side: the committed split first, else the cp-reserve-v1 hash rule. Pure."""
    if doc_id in reserve:
        return "reserve"
    if doc_id in explore:
        return "explore"
    return "reserve" if get_reserve_value(RESERVE_SALT, doc_id) < 0.5 else "explore"


def _count_one(task: tuple[str, str, str, str, int, str, bool, str, str]) -> dict[str, object]:
    """Read one PDF, cache its paragraphs, count passages. Side effects: reads PDF, writes cache."""
    import pymupdf

    record_id, doc_id, slug, industry, year, pdf, in_pool, side, cache_dir = task
    base = dict(
        record_id=record_id,
        doc_id=doc_id,
        company_slug=slug,
        industry=industry,
        year=year,
        in_pool=in_pool,
        side=side,
    )
    path = Path(pdf)
    if not path.is_file():
        return base | dict(status="missing_pdf", pages=0, passages=0, kept=0, kept_two_ids=0)
    try:
        with pymupdf.open(path) as doc:
            pages = doc.page_count
            blocks = [
                str(b[4])
                for page in doc
                for b in page.get_text("blocks")
                if len(b) > 6 and b[6] == 0
            ]
    except Exception as exc:  # noqa: BLE001 - a corrupt PDF is recorded, not fatal
        LOG.warning("read error %s: %s", record_id, exc)
        return base | dict(status="read_error", pages=0, passages=0, kept=0, kept_two_ids=0)
    paragraphs = get_paragraphs("\n\n".join(blocks))
    cache = Path(cache_dir) / f"{record_id}.json.gz"
    payload = json.dumps({"record_id": record_id, "pages": pages, "paragraphs": paragraphs})
    tmp = cache.with_name(cache.name + ".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        f.write(payload)
    tmp.replace(cache)
    chunks = get_passages(paragraphs, ChunkingRule())
    ids = [get_keyword_matches(c) for c in chunks]
    return base | dict(
        status="ok",
        pages=pages,
        passages=len(chunks),
        kept=sum(1 for k in ids if k),
        kept_two_ids=sum(1 for k in ids if len(k) >= 2),
    )


def _git_commit() -> tuple[str, bool]:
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
    return sha, dirty


def main(argv: list[str] | None = None) -> int:
    """Run the census. Side effects: reads the manifest and PDFs, writes results and cache."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    )
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--extractor-root", required=True, help="corp-sus-report-extractor checkout.")
    ap.add_argument("--workers", type=int, default=8, help="Parallel PDF readers.")
    args = ap.parse_args(argv)
    env = os.environ.get("REAP_SOURCE_DATA")
    if not env:
        raise SystemExit("set REAP_SOURCE_DATA; extracted text never goes into the repository")
    cache_dir = Path(env).expanduser() / "corporate_fulltext"
    cache_dir.mkdir(parents=True, exist_ok=True)
    root = Path(args.extractor_root).expanduser()
    manifest = root / "data" / "manifest.db"
    if not manifest.is_file() or not SPLIT.is_file():
        raise SystemExit(f"missing input: {manifest if not manifest.is_file() else SPLIT}")
    split = json.loads(SPLIT.read_text(encoding="utf-8"))
    explore, reserve = set(split["explore_doc_ids"]), set(split["reserve_doc_ids"])
    with gzip.open(POOL / "pool.jsonl.gz", "rt", encoding="utf-8") as f:
        pool_rows = [json.loads(x) for x in f if x.strip()]
    pool_docs = {r["doc_id"] for r in pool_rows if r.get("side") == "corporate"}
    con = sqlite3.connect(f"file:{manifest}?mode=ro", uri=True)
    rows = con.execute(
        "SELECT record_id, company_slug, COALESCE(industry, ''), year, local_path "
        "FROM report_records WHERE status = 'verified' AND local_path IS NOT NULL "
        "AND local_path != '' ORDER BY record_id"
    ).fetchall()
    con.close()
    tasks = []
    for record_id, slug, industry, year, local in rows:
        pdf = (
            root.parent / local[len(OLD_PREFIX) :]
            if local.startswith(OLD_PREFIX)
            else (Path(local) if Path(local).is_absolute() else root / local)
        )
        doc_id = get_doc_id(record_id)
        tasks.append(
            (
                record_id,
                doc_id,
                slug,
                industry,
                int(year),
                str(pdf),
                doc_id in pool_docs,
                get_side(doc_id, explore, reserve),
                str(cache_dir),
            )
        )
    LOG.info("%d verified reports with a PDF path", len(tasks))
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        results = [ReportCount.model_validate(r) for r in ex.map(_count_one, tasks, chunksize=4)]
    OUT.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(ReportCount.model_fields))
    w.writeheader()
    for r in results:
        w.writerow(r.model_dump())
    (OUT / "reports.csv.tmp").write_text(buf.getvalue(), encoding="utf-8")
    (OUT / "reports.csv.tmp").replace(OUT / "reports.csv")
    ok = [r for r in results if r.status == "ok"]

    def agg(rs: list[ReportCount]) -> dict[str, int]:
        return {
            "reports": len(rs),
            "companies": len({r.company_slug for r in rs}),
            "passages": sum(r.passages for r in rs),
            "kept": sum(r.kept for r in rs),
            "kept_two_ids": sum(r.kept_two_ids for r in rs),
        }

    summary = {
        "status_counts": dict(Counter(r.status for r in results)),
        "all_ok": agg(ok),
        "in_pool": agg([r for r in ok if r.in_pool]),
        "not_in_pool": agg([r for r in ok if not r.in_pool]),
        "by_side": {s: agg([r for r in ok if r.side == s]) for s in ("explore", "reserve")},
        "by_year": {
            str(y): agg([r for r in ok if r.year == y]) for y in sorted({r.year for r in ok})
        },
    }
    summary["companies_with_two_or_more_years"] = sum(
        1
        for n in Counter(slug for slug, _ in {(r.company_slug, r.year) for r in ok}).values()
        if n >= 2
    )
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    sha, dirty = _git_commit()
    import pymupdf

    bundle = {
        "record_format": "source-census-record/1.0",
        "status": "EXPLORATORY",
        "script": "scripts/count_corporate_fulltext.py",
        "code": {"repository": "REAP-research", "commit": sha, "scripts_dirty": dirty},
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "inputs": {
            "manifest_db_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
            "reserve_split": str(SPLIT.relative_to(REPO)),
            "reserve_split_sha256": hashlib.sha256(SPLIT.read_bytes()).hexdigest(),
        },
        "rules": {
            "chunking": CHUNKING_RULE_ID,
            "keywords": KEYWORD_LIST_ID,
            "reserve": RESERVE_RULE_ID,
            "paragraphs": "one PyMuPDF text block per paragraph",
        },
        "outputs": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (OUT / "reports.csv", OUT / "summary.json")
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "pymupdf": pymupdf.__version__,
        },
    }
    (OUT / "bundle.json").write_text(json.dumps(bundle, indent=2) + "\n", encoding="utf-8")
    LOG.info("done: %s", json.dumps(summary["status_counts"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
