"""Collect presidential documents from GovInfo's Daily Compilation of Presidential Documents.

Fetches the GovInfo sitemap for each requested year, then each document's text
page, one request at a time with a fixed delay, and keeps the raw pages under
``<out-root>/html/``. Pages already on disk are never fetched again, so a run
can stop and resume. ``parse`` turns the raw pages into ``documents.jsonl``.

The raw pages are source data and stay outside the repository; the out root
is required (``--out-root`` or the ``REAP_SOURCE_DATA`` environment variable,
which names the parent folder) and the run refuses to start without it.

Usage:
    python scripts/collect_dcpd.py fetch --years 2026 2025
    python scripts/collect_dcpd.py parse
    python scripts/collect_dcpd.py fetch-mods   # dates for pages that print none
    python scripts/collect_dcpd.py parse
    python scripts/collect_dcpd.py census --app-tree <green-narrative/notebooks/admin_text>

``census`` writes counts only (no document text) to
``results/corporate_presidential/source_updates/dcpd_presidential/``: per document,
passages and keyword-kept passages under the pool's rules, the ceremonial rule,
and the reserve side under ``cp-reserve-v1`` (document id ``dcpd-<package id>``);
and, for documents the American Presidency Project tree also holds, how much of
the official text the tree's copy contains (word 6-grams).

Side effects: network requests to www.govinfo.gov; writes files under the out
root (raw pages, sitemaps, fetch_log.jsonl, documents.jsonl, parse_errors.json).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))

from source_data.dcpd import (  # noqa: E402
    get_dcpd_document,
    get_mods_date,
    get_package_ids,
    get_package_url,
    get_title_key,
)

LOG = logging.getLogger("collect_dcpd")
USER_AGENT = "REAP-research document collector (academic research)"
SITEMAP_URL = "https://www.govinfo.gov/sitemap/DCPD_{year}_sitemap.xml"


def get_out_root(arg: str | None) -> Path:
    """Resolve the out root from the flag or REAP_SOURCE_DATA; raise when neither is set."""
    if arg:
        return Path(arg).expanduser()
    env = os.environ.get("REAP_SOURCE_DATA")
    if env:
        return Path(env).expanduser() / "govinfo_dcpd"
    raise SystemExit("set --out-root or REAP_SOURCE_DATA; raw pages never go into the repository")


def _write_atomic(path: Path, data: bytes) -> None:
    """Write bytes through a temporary file and rename. Side effect: writes ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def _get(session: requests.Session, url: str, attempts: int = 4) -> requests.Response:
    """GET with simple backoff on errors and 429/5xx. Side effect: a network request."""
    for i in range(attempts):
        try:
            r = session.get(url, timeout=(10, 60))
            if r.status_code in (429, 500, 502, 503, 504):
                raise requests.HTTPError(f"status {r.status_code}")
            return r
        except requests.RequestException as exc:
            if i == attempts - 1:
                raise
            wait = 5 * (2**i)
            LOG.warning("retry %s in %ss: %s", url, wait, exc)
            time.sleep(wait)
    raise RuntimeError("unreachable")


def run_fetch(args: argparse.Namespace) -> int:
    """Fetch sitemaps and every not-yet-cached document page. Side effects: network, files."""
    out = get_out_root(args.out_root)
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    order: list[str] = []
    for year in args.years:
        r = _get(session, SITEMAP_URL.format(year=year))
        r.raise_for_status()
        _write_atomic(out / "sitemaps" / f"DCPD_{year}_sitemap.xml", r.content)
        ids = get_package_ids(r.text)
        LOG.info("sitemap %s: %d documents", year, len(ids))
        order += sorted(ids, reverse=True)
        time.sleep(args.delay)
    if args.sitemaps_only:
        LOG.info("sitemaps saved; no document pages fetched")
        return 0
    if args.explore_only:
        before = len(order)
        order = [pid for pid in order if get_side(pid) == "explore"]
        LOG.info("explore side only: %d of %d documents", len(order), before)
    if args.limit:
        order = order[: args.limit]
    log_path = out / "fetch_log.jsonl"
    done = 0
    for n, pid in enumerate(order, 1):
        page = out / "html" / f"{pid}.htm"
        if page.exists():
            continue
        url = get_package_url(pid)
        try:
            r = _get(session, url)
            status, body = r.status_code, r.content
        except requests.RequestException as exc:
            status, body = -1, b""
            LOG.warning("failed %s: %s", pid, exc)
        if status == 200 and body:
            _write_atomic(page, body)
        entry = {
            "package_id": pid,
            "url": url,
            "status": status,
            "bytes": len(body),
            "sha256": hashlib.sha256(body).hexdigest() if body else None,
            "retrieved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
        done += 1
        if done % 50 == 0:
            LOG.info("fetched %d new pages (%d of %d in order)", done, n, len(order))
        time.sleep(args.delay)
    LOG.info("fetch finished: %d new pages", done)
    return 0


def get_side(package_id: str) -> str:
    """Side of a DCPD document under cp-reserve-v1 (document id ``dcpd-<package id>``). Pure."""
    from label_exploration.passages import RESERVE_SALT, get_reserve_value

    return "reserve" if get_reserve_value(RESERVE_SALT, f"dcpd-{package_id}") < 0.5 else "explore"


def run_fetch_mods(args: argparse.Namespace) -> int:
    """Fetch metadata records for pages that print no date line. Side effects: network, files."""
    out = get_out_root(args.out_root)
    errors = json.loads((out / "parse_errors.json").read_text(encoding="utf-8"))
    wanted = sorted(pid for pid, msg in errors.items() if "no date line" in msg)
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    for pid in wanted:
        path = out / "mods" / f"{pid}.xml"
        if path.exists():
            continue
        r = _get(session, f"https://www.govinfo.gov/metadata/pkg/{pid}/mods.xml")
        if r.status_code == 200:
            _write_atomic(path, r.content)
        time.sleep(args.delay)
    LOG.info("metadata records for %d pages without a date line", len(wanted))
    return 0


def run_parse(args: argparse.Namespace) -> int:
    """Parse every cached page into documents.jsonl. Side effects: reads and writes files."""
    out = get_out_root(args.out_root)
    pages = sorted((out / "html").glob("DCPD-*.htm"))
    docs, errors = [], {}
    for page in pages:
        try:
            mods = out / "mods" / f"{page.stem}.xml"
            fallback = get_mods_date(mods.read_text(encoding="utf-8")) if mods.is_file() else None
            doc = get_dcpd_document(
                page.read_text(encoding="utf-8", errors="replace"), page.stem, fallback
            )
            row = doc.model_dump(mode="json")
            row["raw_sha256"] = hashlib.sha256(page.read_bytes()).hexdigest()
            docs.append(row)
        except ValueError as exc:
            errors[page.stem] = str(exc)
    lines = "".join(json.dumps(d, ensure_ascii=False) + "\n" for d in docs)
    _write_atomic(out / "documents.jsonl", lines.encode("utf-8"))
    _write_atomic(out / "parse_errors.json", json.dumps(errors, indent=2).encode("utf-8"))
    LOG.info("parsed %d documents, %d errors", len(docs), len(errors))
    return 0


APP_TREE_END = "2025-09-24"
SECOND_TERM_START = "2025-01-20"
REPO = Path(__file__).resolve().parents[1]
CENSUS_OUT = REPO / "results" / "corporate_presidential" / "source_updates" / "dcpd_presidential"


def _get_app_index(app_tree: Path) -> dict[tuple[str, str], tuple[Path, str]]:
    """(ISO date, title key) to (text path, document type) for 2025 tree documents.

    Side effect: reads CSVs.
    """
    import csv

    index: dict[tuple[str, str], tuple[Path, str]] = {}
    for meta in sorted((app_tree / "2025" / "whitehouse").glob("*.csv")):
        with meta.open(encoding="utf-8") as f:
            row = next(csv.DictReader(f), None)
        if not row:
            continue
        try:
            iso = datetime.strptime(row["date_text"], "%B %d, %Y").date().isoformat()
        except ValueError:
            continue
        index[(iso, get_title_key(row["title"]))] = (meta.with_suffix(".txt"), row["doc_type"])
    return index


def run_census(args: argparse.Namespace) -> int:
    """Count passages per document and check the overlap with the APP tree. Side effects: files."""
    import csv
    import io
    import platform
    import subprocess
    from collections import Counter

    from label_discovery.passages import (
        CHUNKING_RULE_ID,
        KEYWORD_LIST_ID,
        ChunkingRule,
        get_keyword_matches,
        get_normalized_words,
        get_passages,
        get_word_ngrams,
    )
    from label_exploration.ceremonial import RULE_ID as CEREMONIAL_RULE
    from label_exploration.ceremonial import get_ceremonial_reason
    from label_exploration.passages import RESERVE_RULE_ID, RESERVE_SALT, get_reserve_value

    out = get_out_root(args.out_root)
    docs_path = out / "documents.jsonl"
    if not docs_path.is_file():
        raise SystemExit(f"missing {docs_path}; run parse first")
    app_tree = Path(args.app_tree).expanduser()
    if not (app_tree / "2025" / "whitehouse").is_dir():
        raise SystemExit(f"missing APP tree folder {app_tree / '2025' / 'whitehouse'}")
    docs = [json.loads(x) for x in docs_path.read_text(encoding="utf-8").splitlines() if x]
    app = _get_app_index(app_tree)
    rule = ChunkingRule()
    rows = []
    for d in docs:
        chunks = get_passages(d["paragraphs"], rule)
        ids = [get_keyword_matches(c) for c in chunks]
        doc_id = f"dcpd-{d['package_id']}"
        in_window = d["doc_date"] > APP_TREE_END
        overlap = SECOND_TERM_START <= d["doc_date"] <= APP_TREE_END
        match = app.get((d["doc_date"], get_title_key(d["title"]))) if overlap else None
        match_path = match[0] if match else None
        contained = None
        if match_path is not None and match_path.is_file():
            grams = get_word_ngrams(get_normalized_words(" ".join(d["paragraphs"])), 6)
            app_grams = get_word_ngrams(
                get_normalized_words(match_path.read_text(encoding="utf-8", errors="replace")), 6
            )
            contained = round(len(grams & app_grams) / len(grams), 4) if grams else None
        rows.append(
            {
                "package_id": d["package_id"],
                "doc_date": d["doc_date"],
                "category_main": d["category_main"],
                "doc_type": d["doc_type"] or "",
                "title": d["title"],
                "raw_sha256": d["raw_sha256"],
                "after_app_tree": in_window,
                "ceremonial": get_ceremonial_reason(d["doc_type"], d["title"]) or "",
                "side": "reserve" if get_reserve_value(RESERVE_SALT, doc_id) < 0.5 else "explore",
                "passages": len(chunks),
                "kept": sum(1 for k in ids if k),
                "kept_two_ids": sum(1 for k in ids if len(k) >= 2),
                "app_match": "" if not overlap else ("yes" if match_path else "no"),
                "app_doc_type": match[1] if match else "",
                "app_contains_share": "" if contained is None else contained,
            }
        )
    CENSUS_OUT.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(sorted(rows, key=lambda r: (r["doc_date"], r["package_id"])))
    _write_atomic(CENSUS_OUT / "documents.csv", buf.getvalue().encode("utf-8"))
    pooled = {
        "executive_orders",
        "interviews",
        "letters",
        "news_conferences",
        "proclamations",
        "spoken_remarks",
        "statements",
    }
    window = [r for r in rows if r["after_app_tree"]]
    usable = [r for r in window if r["doc_type"] in pooled]
    kept_after_ceremonial = [r for r in usable if not r["ceremonial"]]
    overlap_rows = [r for r in rows if r["app_match"]]
    shares = sorted(
        float(r["app_contains_share"]) for r in overlap_rows if r["app_contains_share"] != ""
    )

    def total(rs: list[dict[str, object]], key: str) -> int:
        return sum(int(r[key]) for r in rs)  # type: ignore[arg-type]

    summary = {
        "documents_parsed": len(rows),
        "date_range": [min(r["doc_date"] for r in rows), max(r["doc_date"] for r in rows)],
        "after_app_tree": {
            "documents": len(window),
            "date_range": [min(r["doc_date"] for r in window), max(r["doc_date"] for r in window)]
            if window
            else None,
            "by_category": dict(Counter(r["category_main"] for r in window).most_common()),
            "pooled_types": {
                "documents": len(usable),
                "kept_passages": total(usable, "kept"),
                "kept_two_ids": total(usable, "kept_two_ids"),
                "by_doc_type": dict(Counter(r["doc_type"] for r in usable).most_common()),
            },
            "ceremonial_removed_documents": len(usable) - len(kept_after_ceremonial),
            "after_ceremonial": {
                "documents": len(kept_after_ceremonial),
                "kept_passages": total(kept_after_ceremonial, "kept"),
                "kept_passages_without_interviews": total(
                    [r for r in kept_after_ceremonial if r["doc_type"] != "interviews"], "kept"
                ),
                "by_side": {
                    s: {
                        "documents": len([r for r in kept_after_ceremonial if r["side"] == s]),
                        "kept_passages": total(
                            [r for r in kept_after_ceremonial if r["side"] == s], "kept"
                        ),
                    }
                    for s in ("explore", "reserve")
                },
                "kept_by_month": dict(
                    sorted(
                        Counter(
                            str(r["doc_date"])[:7]
                            for r in kept_after_ceremonial
                            for _ in range(int(r["kept"]))
                        ).items()
                    )
                ),
            },
        },
        "overlap_with_app_tree": {
            "dcpd_documents_in_overlap": len(overlap_rows),
            "matched_by_date_and_title": sum(1 for r in overlap_rows if r["app_match"] == "yes"),
            "matched_by_category": {
                k: [
                    sum(
                        1
                        for r in overlap_rows
                        if r["category_main"] == k and r["app_match"] == "yes"
                    ),
                    n,
                ]
                for k, n in Counter(r["category_main"] for r in overlap_rows).most_common()
            },
            "label_crosswalk": [
                [official, tree, n]
                for (official, tree), n in Counter(
                    (r["doc_type"] or r["category_main"], r["app_doc_type"])
                    for r in overlap_rows
                    if r["app_match"] == "yes"
                ).most_common()
            ],
            "official_documents_by_type": dict(
                Counter(r["doc_type"] or "(unmapped)" for r in overlap_rows).most_common()
            ),
            "tree_documents_by_type": dict(
                Counter(
                    doc_type for (iso, _), (_, doc_type) in app.items() if iso >= SECOND_TERM_START
                ).most_common()
            ),
            "app_contains_share_median": shares[len(shares) // 2] if shares else None,
            "app_contains_share_p10": shares[len(shares) // 10] if shares else None,
            "matched_with_share_at_least_0.9": sum(1 for x in shares if x >= 0.9),
        },
    }
    _write_atomic(
        CENSUS_OUT / "summary.json", (json.dumps(summary, indent=2) + "\n").encode("utf-8")
    )
    log = [
        json.loads(x)
        for x in (out / "fetch_log.jsonl").read_text(encoding="utf-8").splitlines()
        if x
    ]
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
        "script": "scripts/collect_dcpd.py census",
        "code": {"repository": "REAP-research", "commit": sha, "scripts_dirty": dirty},
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": {
            "name": "Daily Compilation of Presidential Documents, GovInfo",
            "sitemaps": sorted(
                f"{p.name} {hashlib.sha256(p.read_bytes()).hexdigest()}"
                for p in (out / "sitemaps").glob("*.xml")
            ),
            "fetch": {
                "requests": len(log),
                "status_counts": dict(Counter(str(e["status"]) for e in log)),
                "first": min(e["retrieved_at"] for e in log),
                "last": max(e["retrieved_at"] for e in log),
                "user_agent": USER_AGENT,
            },
            "raw_pages_kept_outside_repository": "reap-source-data/govinfo_dcpd/html",
            "documents_jsonl_sha256": hashlib.sha256(docs_path.read_bytes()).hexdigest(),
        },
        "rules": {
            "chunking": CHUNKING_RULE_ID,
            "keywords": KEYWORD_LIST_ID,
            "reserve": RESERVE_RULE_ID,
            "ceremonial": CEREMONIAL_RULE,
            "app_tree_end": APP_TREE_END,
            "document_id": "dcpd-<package id>",
        },
        "outputs": {
            n: hashlib.sha256((CENSUS_OUT / n).read_bytes()).hexdigest()
            for n in ("documents.csv", "summary.json")
        },
        "environment": {"python": platform.python_version(), "platform": platform.platform()},
    }
    _write_atomic(CENSUS_OUT / "bundle.json", (json.dumps(bundle, indent=2) + "\n").encode("utf-8"))
    LOG.info("census: %s", json.dumps(summary["after_app_tree"]["pooled_types"]))
    return 0


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    )
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out-root", default=None, help="Folder for raw pages and parsed output.")
    sub = parser.add_subparsers(dest="command", required=True)
    f = sub.add_parser("fetch", help="Fetch sitemaps and document pages.")
    f.add_argument(
        "--years", nargs="+", type=int, required=True, help="Sitemap years, fetched in this order."
    )
    f.add_argument("--delay", type=float, default=1.0, help="Seconds between requests.")
    f.add_argument("--limit", type=int, default=0, help="Stop after this many documents (0: all).")
    f.add_argument(
        "--sitemaps-only", action="store_true", help="Save the sitemaps and stop before pages."
    )
    f.add_argument(
        "--explore-only",
        action="store_true",
        help="Fetch only documents on the explore side of cp-reserve-v1 (reserve pages are never read).",
    )
    f.set_defaults(func=run_fetch)
    m = sub.add_parser("fetch-mods", help="Fetch metadata records for undated pages.")
    m.add_argument("--delay", type=float, default=1.0, help="Seconds between requests.")
    m.set_defaults(func=run_fetch_mods)
    p = sub.add_parser("parse", help="Parse cached pages into documents.jsonl.")
    p.set_defaults(func=run_parse)
    c = sub.add_parser("census", help="Counts and the overlap check (no text written).")
    c.add_argument("--app-tree", required=True, help="American Presidency Project tree root.")
    c.set_defaults(func=run_census)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
