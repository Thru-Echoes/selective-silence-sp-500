"""Pilot: how many past sustainability reports can be found for a company from its latest one.

For a seeded random sample of companies whose 2025 report sits on the
company's own web domain, ask the Internet Archive's capture index (CDX API)
two cheap questions: which PDFs it holds in the same folder as the 2025
report, and whether it holds the same file name with each earlier year
substituted (2014 to 2024). Year tokens in the URLs give the report years
found. Counts only; nothing is downloaded.

Output: ``results/corporate_presidential/source_updates/report_discovery_pilot/``
(``companies.csv``, ``summary.json``, ``bundle.json``).

Usage:
    python scripts/pilot_report_discovery.py --extractor-root <corp-sus-report-extractor> --n 20

Side effects: reads the extractor manifest; network requests to
web.archive.org (one at a time, with a delay); writes the outputs above.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import random
import re
import sqlite3
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results" / "corporate_presidential" / "source_updates" / "report_discovery_pilot"
UA = "REAP-research report survey (academic research)"
YEAR_RE = re.compile(r"(?<!\d)(20[01]\d|202[0-6])(?!\d)")
SEED = 20261160


def get_years(url: str) -> set[int]:
    """Year tokens (2000 to 2026) in a URL. Pure."""
    return {int(y) for y in YEAR_RE.findall(url)}


def get_substituted_urls(url: str, years: range) -> dict[int, str]:
    """The URL with its last year token replaced by each year in ``years``. Pure.

    Returns an empty dict when the URL has no year token.
    """
    matches = list(YEAR_RE.finditer(url))
    if not matches:
        return {}
    m = matches[-1]
    return {y: url[: m.start()] + str(y) + url[m.end() :] for y in years}


def _cdx(params: list[tuple[str, str]], delay: float) -> list[list[str]]:
    """One CDX query; empty list on errors. Side effect: a network request and a sleep."""
    url = "https://web.archive.org/cdx/search/cdx?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=90) as r:
            body = r.read().decode("utf-8", "replace").strip()
        data = json.loads(body) if body else []
        return data[1:] if data else []
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
        return []
    finally:
        time.sleep(delay)


def main(argv: list[str] | None = None) -> int:
    """Run the pilot. Side effects: network, files."""
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--extractor-root", required=True)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--delay", type=float, default=2.0)
    args = ap.parse_args(argv)
    db = Path(args.extractor_root).expanduser() / "data" / "manifest.db"
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    rows = con.execute(
        "SELECT company_slug, company_name, industry, report_url FROM report_records "
        "WHERE source = 'trellis_2025' AND status = 'verified' AND report_url LIKE 'http%' "
        "ORDER BY company_slug"
    ).fetchall()
    con.close()
    own = []
    for slug, name, industry, url in rows:
        host = urllib.parse.urlparse(url).netloc.lower()
        token = slug.split("_")[0][:6]
        if len(token) >= 3 and token in host.replace("-", "").replace(".", "") and get_years(url):
            own.append((slug, name, industry or "", url))
    sample = random.Random(SEED).sample(own, min(args.n, len(own)))
    out_rows = []
    for slug, name, industry, url in sample:
        folder = url.rsplit("/", 1)[0] + "/"
        found: dict[int, str] = {}
        for _, original, *_ in _cdx(
            [
                ("url", folder),
                ("matchType", "prefix"),
                ("filter", "mimetype:application/pdf"),
                ("collapse", "urlkey"),
                ("fl", "timestamp,original,statuscode"),
                ("output", "json"),
                ("limit", "500"),
            ],
            args.delay,
        ):
            for y in get_years(original):
                found.setdefault(y, "folder")
        for y, candidate in get_substituted_urls(url, range(2014, 2025)).items():
            if y in found:
                continue
            hits = _cdx(
                [
                    ("url", candidate),
                    ("fl", "timestamp,original,statuscode"),
                    ("output", "json"),
                    ("limit", "1"),
                ],
                args.delay,
            )
            if hits:
                found[y] = "same_name"
        past = sorted(y for y in found if y <= 2024)
        out_rows.append(
            {
                "company": name,
                "industry": industry,
                "host": urllib.parse.urlparse(url).netloc,
                "years_found": len(past),
                "first_year": past[0] if past else "",
                "years": " ".join(map(str, past)),
                "by_folder": sum(1 for y in past if found[y] == "folder"),
                "by_same_name": sum(1 for y in past if found[y] == "same_name"),
            }
        )
        print(f"{name[:30]:30s} {len(past):2d} years {past}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(out_rows[0]))
    w.writeheader()
    w.writerows(out_rows)
    (OUT / "companies.csv").write_text(buf.getvalue(), encoding="utf-8")
    counts = [int(r["years_found"]) for r in out_rows]
    summary = {
        "companies_eligible": len(own),
        "companies_sampled": len(out_rows),
        "seed": SEED,
        "with_at_least": {str(k): sum(1 for c in counts if c >= k) for k in (1, 3, 5, 8, 10)},
        "median_years_found": sorted(counts)[len(counts) // 2],
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    sha = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True
    ).stdout.strip()
    (OUT / "bundle.json").write_text(
        json.dumps(
            {
                "record_format": "source-census-record/1.0",
                "status": "EXPLORATORY",
                "script": "scripts/pilot_report_discovery.py",
                "code": {"commit": sha},
                "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "settings": {
                    "n": args.n,
                    "seed": SEED,
                    "delay_seconds": args.delay,
                    "years_tried": "2014-2024",
                },
                "note": "Years with an archived PDF in the same folder or under the same file "
                "name; candidates, not verified reports.",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
