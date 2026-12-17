"""Review of a finished sustainability-report collection, from its committed records.

Exploratory data review, not a paper result: it describes what the collection
holds and where it falls short, so the next collection or extraction step can
be planned from records rather than from memory. It reads the records under
``results/corporate_presidential/source_updates/report_collection/`` and, when
present, the earnings-call datasets under ``REAP_EXTERNAL_DATA``. It writes,
under ``report_collection/review/``:

- ``review_<sample>.json``: coverage by presidential term (by reporting year
  and by publication year), publication-year evidence, agreement between the
  verdict year and the year in the link, why verdicts were rejected, download
  failures by site, missing company-years whose leads were not downloaded
  (blocked by the site's robots rules, or refused by the site), report-name
  consistency, possible non-environmental impact reports, detectable effect
  sizes, and the call datasets compared with the reports;
- ``unfetched_leads_<sample>.csv``: those leads, one row per link with why it
  was not downloaded, for a person to download by hand in a browser;
- ``name_families_<sample>.csv``: per company, the report names (from the
  link's file name) used in each reporting year;
- ``calls_vs_reports_<sample>.csv``: per company and calendar year, accepted
  reports by publication year and earnings calls by call date, per dataset.

Study window, one term per presidency: Obama's second term (from
2013-01-20), Trump's first term (from 2017-01-20), Biden (from 2021-01-20) and
Trump's second term (from 2025-01-20, in progress). Earlier dates are
``before_window``. Calls carry exact dates;
reports carry years only, so a report is placed by its year (a January
report before inauguration day is placed in the new term).

Exports: ``get_term_of_year``, ``get_term_of_date``, ``get_link_year``,
``get_upload_month``, ``get_name_family``, ``get_rejection_reason``,
``get_publication_year``, ``get_ticker``, ``main``.
Side effects of ``main``: reads records and datasets, writes the files above.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from panel_power import get_min_d  # noqa: E402
from report_collection.discover import is_mirror  # noqa: E402
from report_collection.schemas import ACCEPTED_TYPES  # noqa: E402
from report_collection.store import RECORDS, read_jsonl  # noqa: E402
from report_collection.verify import get_host_matches  # noqa: E402

FIRST_YEAR, LAST_YEAR = 2015, 2025
TERMS = ("obama", "trump1", "biden", "trump2")
INAUGURATIONS = (date(2013, 1, 20), date(2017, 1, 20), date(2021, 1, 20), date(2025, 1, 20))
NOT_ENVIRONMENTAL = re.compile(
    r"economic impact|community (?:impact |report)|foundation|philanthrop|giving|"
    r"social impact|diversity|inclusion",
    re.I,
)
# Download outcomes a person in a browser may get past (robots rules bind
# automated collectors; refusals are often bot screens).
UNFETCHED = ("blocked_by_robots", "http_error", "not_pdf", "network_error")
CALL_DATASETS = {
    "sp500_call_turns": ("zcyeee__sp500-earnings-call-turns", "symbol", "date"),
    "sp500_transcripts": ("glopardo__sp500-earnings-transcripts", "ticker", "earnings_date"),
    "fool_transcripts": ("Rogersurf__earnings-call-transcripts", "ticker", "call_date"),
}
_NAME_STOP = re.compile(
    r"\d+|fy\d*|v\d+|final|web|digital|online|full|interactive|print|en|us|updated|"
    r"revised|copy|compressed|spreads|single|pages"
)


def get_term_of_year(year: int) -> str:
    """Presidential term a calendar year is placed in (by its year). Pure."""
    return (
        "before_window"
        if year <= 2012
        else "obama"
        if year <= 2016
        else "trump1"
        if year <= 2020
        else "biden"
        if year <= 2024
        else "trump2"
    )


def get_term_of_date(d: date) -> str:
    """Presidential term in office on a date, or ``before_window``. Pure."""
    n = sum(d >= x for x in INAUGURATIONS)
    return TERMS[n - 1] if n else "before_window"


def get_link_year(url: str) -> int | None:
    """The last plausible year (2010 to 2026) in a link, archive prefix removed. Pure."""
    tail = url.split("id_/")[-1]
    years = [int(y) for y in re.findall(r"(?<!\d)(20[12]\d)(?!\d)", tail) if 2010 <= int(y) <= 2026]
    return years[-1] if years else None


def get_upload_month(url: str) -> str | None:
    """Year and month of a dated upload folder in a link (``.../2023/05/...``), else None. Pure."""
    m = re.search(r"/(20[12]\d)/(0[1-9]|1[0-2])/", url.split("id_/")[-1])
    return f"{m.group(1)}-{m.group(2)}" if m else None


def get_name_family(url: str) -> str:
    """Report name from a link's file name, without years, versions and file words. Pure."""
    stem = unquote(Path(urlparse(url.split("id_/")[-1]).path).stem).lower()
    words = re.sub(r"[^a-z0-9]+", " ", stem).split()
    return " ".join(w for w in words if len(w) > 1 and not _NAME_STOP.fullmatch(w))


def get_rejection_reason(v: dict[str, Any]) -> str:
    """The first acceptance check a rejected verdict fails (order of the acceptance rule). Pure."""
    if v["reason"] == "unreadable PDF" or v["pages"] == 0:
        return "unreadable PDF"
    if v["pages"] < 4 or v["text_chars"] < 2000:
        return "too short or little text"
    if v["company_relation"] is None:
        return "no model reading"
    if v["company_relation"] == "other_company":
        return "another company's document"
    if v["company_relation"] == "unclear" and not (v["host_matches"] or v["name_hits"] >= 3):
        return "company unclear"
    if not v["is_main_report"]:
        return "not the main report"
    if v["document_type"] not in ACCEPTED_TYPES:
        return f"type {v['document_type']}"
    if not v["reporting_year"]:
        return "no reporting year"
    if (v["confidence"] or 0) < 0.6:
        return "low confidence"
    return "other"


def get_publication_year(v: dict[str, Any]) -> tuple[int, str]:
    """Publication year of a report, and whether it is stated or reporting year + 1. Pure."""
    if v["publication_year"]:
        return int(v["publication_year"]), "stated"
    return int(v["reporting_year"]) + 1, "assumed"


def get_ticker(raw: object) -> str:
    """Ticker in the collection's form (upper case, class shares with a dot). Pure."""
    return re.sub(r"[-/]", ".", str(raw).strip().upper())


def _latest(records: Path, ids: set[str]) -> dict[tuple[str, str], dict[str, Any]]:
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for v in read_jsonl(records / "verifications.jsonl"):
        if v["company_id"] in ids:
            out[(v["sha256"], v["company_id"])] = v
    return out


def _panels(per_company: dict[str, set[str]]) -> dict[str, int]:
    sets = {
        "obama": {"obama"},
        "trump1": {"trump1"},
        "biden": {"biden"},
        "trump2": {"trump2"},
        "all_four_terms": set(TERMS),
        "trump1_biden_trump2": {"trump1", "biden", "trump2"},
        "biden_trump2": {"biden", "trump2"},
        "trump1_biden": {"trump1", "biden"},
    }
    return {k: sum(1 for s in per_company.values() if need <= s) for k, need in sets.items()}


def _calls(external: Path, ids: set[str]) -> pd.DataFrame:
    """Calls of sample companies, one row per dataset, ticker and call date. Side effect: reads."""
    import pyarrow.parquet as pq

    frames = []
    for label, (folder, tcol, dcol) in CALL_DATASETS.items():
        files = sorted((external / folder).rglob("*.parquet"))
        if not files:
            raise SystemExit(f"missing call dataset {folder} under {external}")
        t = pd.concat([pq.read_table(f, columns=[tcol, dcol]).to_pandas() for f in files])
        t = t.rename(columns={tcol: "ticker", dcol: "date"})
        t["ticker"] = t["ticker"].map(get_ticker)
        t["date"] = pd.to_datetime(t["date"], errors="coerce").dt.date
        t = t.loc[t["ticker"].isin(sorted(ids)) & t["date"].notna()]
        t = t.drop_duplicates(subset=["ticker", "date"])
        t["dataset"] = label
        frames.append(t)
    return pd.concat(frames, ignore_index=True)


def main(argv: list[str] | None = None) -> int:
    """Compute the review and write its files. Side effects: reads records, writes files."""
    ap = argparse.ArgumentParser(description="Review a finished report collection.")
    ap.add_argument("--sample", required=True)
    ap.add_argument("--records", default=str(RECORDS))
    ap.add_argument("--no-calls", action="store_true", help="skip the call datasets")
    args = ap.parse_args(argv)
    records = Path(args.records)
    sample = list(csv.DictReader((records / f"sample_{args.sample}.csv").open(encoding="utf-8")))
    ids = {r["company_id"] for r in sample}
    frame = {
        r["company_id"]: r for r in csv.DictReader((records / "frame.csv").open(encoding="utf-8"))
    }
    latest = _latest(records, ids)
    acc = [
        v
        for v in latest.values()
        if v["accepted"] and v["reporting_year"] and FIRST_YEAR <= v["reporting_year"] <= LAST_YEAR
    ]
    rejected = [v for v in latest.values() if not v["accepted"]]
    if not acc:
        raise SystemExit("no accepted reports for this sample")

    by_reporting: dict[str, set[str]] = defaultdict(set)
    by_publication: dict[str, set[str]] = defaultdict(set)
    basis: Counter[str] = Counter()
    lag: Counter[int] = Counter()
    for v in acc:
        by_reporting[v["company_id"]].add(get_term_of_year(v["reporting_year"]))
        py, b = get_publication_year(v)
        basis[b] += 1
        if b == "stated":
            lag[py - v["reporting_year"]] += 1
        by_publication[v["company_id"]].add(get_term_of_year(py))
    pub_panels = _panels(by_publication)

    link_diff: Counter[str] = Counter()
    upload = 0
    for v in acc:
        ly = get_link_year(v["source_url"])
        link_diff["no year in link" if ly is None else str(v["reporting_year"] - ly)] += 1
        upload += get_upload_month(v["source_url"]) is not None

    # missing company-years with leads that were blocked or refused
    covered: dict[str, set[int]] = defaultdict(set)
    for v in acc:
        covered[v["company_id"]].add(int(v["reporting_year"]))
    fetch = {r["url"]: r for r in read_jsonl(records / "fetches.jsonl")}
    blocked_rows, seen = [], set()
    fetch_status: Counter[str] = Counter()
    failed_hosts: dict[str, Counter[str]] = defaultdict(Counter)
    for c in read_jsonl(records / "candidates.jsonl"):
        if c["kind"] != "pdf" or c["company_id"] not in ids:
            continue
        f = fetch.get(c["url"])
        if f and f["status"] != "ok":
            fetch_status[f["status"]] += 1
            failed_hosts[f["status"]][urlparse(c["url"]).netloc] += 1
        y = c["claimed_year"]
        if not (f and f["status"] in UNFETCHED and y and FIRST_YEAR <= y <= LAST_YEAR):
            continue
        if y in covered[c["company_id"]] or (c["company_id"], c["url"]) in seen:
            continue
        seen.add((c["company_id"], c["url"]))
        blocked_rows.append(
            {
                "company_id": c["company_id"],
                "name": frame[c["company_id"]]["name"],
                "reporting_year": y,
                "url": c["url"],
                "host": urlparse(c["url"]).netloc,
                "status": f["status"],
                "site_named_for_company": get_host_matches(
                    frame[c["company_id"]]["name"], c["url"]
                ),
                "third_party_copy": is_mirror(c["url"]),
                "found_by": c["found_by"],
            }
        )
    blocked_cy = {(r["company_id"], r["reporting_year"]) for r in blocked_rows}

    # report names per company and year
    fam_rows = []
    families: dict[str, set[str]] = defaultdict(set)
    for v in sorted(acc, key=lambda v: (v["company_id"], v["reporting_year"])):
        fam = get_name_family(v["source_url"])
        families[v["company_id"]].add(fam)
        fam_rows.append(
            {
                "company_id": v["company_id"],
                "reporting_year": v["reporting_year"],
                "document_type": v["document_type"],
                "name_family": fam,
                "source_url": v["source_url"],
            }
        )
    multi = {c: s for c, s in families.items() if len(covered[c]) >= 3}
    flagged = [
        v
        for v in acc
        if v["document_type"] == "impact_report"
        and NOT_ENVIRONMENTAL.search(v["reason"] + " " + v["source_url"])
    ]
    cy_reports: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for v in acc:
        cy_reports[(v["company_id"], int(v["reporting_year"]))].append(v)
    flagged_only = sum(1 for vs in cy_reports.values() if all(x in flagged for x in vs))
    zero = sorted(ids - set(covered))

    review: dict[str, Any] = {
        "status": "exploratory data review; not a paper result",
        "sample": args.sample,
        "companies": len(ids),
        "accepted_reports_in_range": len(acc),
        "company_years_covered": sum(len(s) for s in covered.values()),
        "terms_note": "report placed by calendar year; calls by exact date",
        "companies_by_term_reporting_year": _panels(by_reporting),
        "companies_by_term_publication_year": pub_panels,
        "publication_year_basis": dict(basis),
        "publication_minus_reporting_year_when_stated": {str(k): n for k, n in sorted(lag.items())},
        "reporting_year_minus_link_year": dict(sorted(link_diff.items())),
        "reports_with_dated_upload_folder_in_link": upload,
        "rejected_verdicts_by_first_failed_check": dict(
            Counter(get_rejection_reason(v) for v in rejected).most_common()
        ),
        "failed_candidate_links_by_status": dict(fetch_status.most_common()),
        "failed_candidate_link_top_sites": {
            s: dict(h.most_common(10)) for s, h in sorted(failed_hosts.items())
        },
        "missing_company_years_with_unfetched_lead": {
            status: {
                "company_years": len(cys),
                "companies": len({c for c, _ in cys}),
                "links": sum(1 for r in blocked_rows if r["status"] == status),
                "top_sites": dict(
                    Counter(r["host"] for r in blocked_rows if r["status"] == status).most_common(8)
                ),
            }
            for status, cys in [
                (
                    st,
                    {
                        (r["company_id"], r["reporting_year"])
                        for r in blocked_rows
                        if r["status"] == st
                    },
                )
                for st in UNFETCHED
            ]
        }
        | {
            "any_reason": {
                "company_years": len(blocked_cy),
                "companies": len({c for c, _ in blocked_cy}),
                "links": len(blocked_rows),
            }
        },
        "companies_with_no_report": {
            "companies": len(zero),
            "by_frame": dict(Counter(frame[c]["frame"] for c in zero)),
        },
        "report_name_families": {
            "companies_with_3_or_more_years": len(multi),
            "distinct_names_per_company": dict(
                sorted(Counter(min(len(s), 6) for s in multi.values()).items())
            ),
            "distinct_names_note": "6 means 6 or more; names come from link file names",
        },
        "impact_reports_flagged_possibly_not_environmental": {
            "reports": len(flagged),
            "company_years_resting_only_on_them": flagged_only,
            "note": "word match on the verdict reason and link; an upper bound",
        },
        "min_detectable_d_80_power": {
            k: {
                "companies": pub_panels[k],
                "alpha_0.05": round(get_min_d(pub_panels[k], 0.05, 0.8), 3),
                "alpha_0.05/3": round(get_min_d(pub_panels[k], 0.05 / 3, 0.8), 3),
            }
            for k in ("all_four_terms", "trump1_biden_trump2", "biden_trump2")
            if pub_panels[k] >= 3
        },
    }

    out = records / "review"
    out.mkdir(exist_ok=True)
    pd.DataFrame(blocked_rows).to_csv(out / f"unfetched_leads_{args.sample}.csv", index=False)
    pd.DataFrame(fam_rows).to_csv(out / f"name_families_{args.sample}.csv", index=False)

    if not args.no_calls:
        ext = os.environ.get("REAP_EXTERNAL_DATA")
        if not ext:
            raise SystemExit("set REAP_EXTERNAL_DATA, or pass --no-calls")
        calls = _calls(Path(ext), ids)
        calls["year"] = calls["date"].map(lambda d: d.year)
        calls["term"] = calls["date"].map(get_term_of_date)
        rep = pd.DataFrame(
            [{"company_id": v["company_id"], "year": get_publication_year(v)[0]} for v in acc]
        )
        table = calls.groupby(["ticker", "year", "dataset"]).size().unstack("dataset", fill_value=0)
        table.index = table.index.set_names(["company_id", "year"])
        reports = pd.Series(rep.groupby(["company_id", "year"]).size(), name="reports_published")
        both = pd.concat([reports, table], axis=1).fillna(0).astype(int).reset_index()
        both = both[(both["year"] >= FIRST_YEAR) & (both["year"] <= LAST_YEAR + 1)]
        both.to_csv(out / f"calls_vs_reports_{args.sample}.csv", index=False)
        per_ds: dict[str, Any] = {}
        for label in CALL_DATASETS:
            d = calls.loc[calls["dataset"] == label]
            per_ds[label] = {
                "calls": len(d),
                "companies": int(d["ticker"].nunique()),
                "first_date": str(d["date"].min()) if len(d) else None,
                "last_date": str(d["date"].max()) if len(d) else None,
                "calls_by_year": {str(k): int(n) for k, n in d.groupby("year").size().items()},
                "companies_by_term": {
                    t: int(d.loc[d["term"] == t, "ticker"].nunique()) for t in TERMS
                },
            }
        union = calls.drop_duplicates(subset=["ticker", "date"])
        call_terms = union.groupby("ticker")["term"].agg(set).to_dict()
        review["earnings_calls"] = {
            "datasets": per_ds,
            "any_dataset_distinct_calls": len(union),
            "any_dataset_companies": len(set(union["ticker"])),
            "any_dataset_companies_by_term": {
                t: int(union.loc[union["term"] == t, "ticker"].nunique()) for t in TERMS
            },
            "companies_with_reports_and_calls_in_trump1_biden_trump2": sum(
                1
                for c, s in by_publication.items()
                if {"trump1", "biden", "trump2"} <= s
                and {"trump1", "biden", "trump2"} <= call_terms.get(c, set())
            ),
            "per_company_year": f"calls_vs_reports_{args.sample}.csv",
            "by_year": {
                str(y): {
                    "companies_with_a_published_report": int(
                        (both.loc[both["year"] == y, "reports_published"] > 0).sum()
                    ),
                    "reports_published": int(
                        both.loc[both["year"] == y, "reports_published"].sum()
                    ),
                    "companies_with_calls": int(union.loc[union["year"] == y, "ticker"].nunique()),
                    "calls_any_dataset": int((union["year"] == y).sum()),
                }
                for y in range(FIRST_YEAR, LAST_YEAR + 2)
            },
        }

    (out / f"review_{args.sample}.json").write_text(
        json.dumps(review, indent=1) + "\n", encoding="utf-8"
    )
    print(json.dumps({k: review[k] for k in list(review)[:8]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
