"""Collect corporate sustainability reports: discover, fetch, verify and summarise.

Every step appends to JSON-lines records under
``results/corporate_presidential/source_updates/report_collection/`` and skips
work already recorded, so a run can stop and resume and nothing is fetched or
extracted twice. PDFs and their text live under ``$REAP_REPORTS_DATA``
(content-addressed; see ``report_collection/store.py``).

Subcommands:
    frame          companies: the S&P 500 report index plus the 2025 report set
    sample         a seeded, sector-stratified sample of the frame
    discover-gpt   one GPT web search per company (OpenAI Responses API)
    add-candidates import candidate links found by Claude inline searches
    harvest        report PDF links from archive pages among the candidates
    probe          next-edition guesses from known report links (live check)
    fetch          download candidate PDFs (robots rules, then Wayback copy)
    verify         fixed checks plus a GPT reading of each PDF's first pages
    summary        coverage per company and year, method yields, time and cost

Side effects: network requests (company sites, web.archive.org, OpenAI);
writes records in the repository and files under the data root.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import random
import shutil
import sqlite3
import subprocess
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent))

from report_collection.discover import (  # noqa: E402
    DISCOVERY_SCHEMA,
    get_candidates_from_discovery,
    get_clean_url,
    get_discovery_prompt,
    get_missing_years,
    get_next_year_urls,
    get_pdf_links,
    get_retry_prompt,
)
from report_collection.fetch import (  # noqa: E402
    RobotsCache,
    fetch_pdf,
    get_archived,
    get_live_pdf,
    get_session,
)
from report_collection.guards import PRICE_NOTE, RunGuard, get_cost_usd  # noqa: E402
from report_collection.manual import get_list_match, get_overrides  # noqa: E402
from report_collection.probe import (  # noqa: E402
    get_probe_base,
    get_probe_guesses,
    run_probe_guesses,
)
from report_collection.schemas import (  # noqa: E402
    VERIFY_RULE,
    Candidate,
    Company,
    FetchRecord,
    FoundBy,
    ManualAction,
    ManualImport,
)
from report_collection.store import (  # noqa: E402
    RECORDS,
    append_jsonl,
    get_data_root,
    get_pdf_path,
    read_jsonl,
    write_atomic,
)
from report_collection.verify import (  # noqa: E402
    VERIFY_SCHEMA,
    extract_pages,
    get_excerpt,
    get_pages_text,
    get_verification,
    get_verify_prompt,
)

REPO = Path(__file__).resolve().parents[1]
CANDIDATES = RECORDS / "candidates.jsonl"
FETCHES = RECORDS / "fetches.jsonl"
VERIFICATIONS = RECORDS / "verifications.jsonl"
MODEL_CALLS = RECORDS / "model_calls.jsonl"
HARVESTS = RECORDS / "harvests.jsonl"
MANUAL_IMPORTS = RECORDS / "manual_imports.jsonl"
MANUAL_ACTIONS: dict[str, ManualAction] = {"import": "imported", "hold": "held_out", "skip": "skipped"}
FRAME = RECORDS / "frame.csv"
GUARD_STOP = 3  # exit code when a guard stops a step


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _client() -> Any:
    from run_label_exploration import get_openai_client

    return get_openai_client(REPO)


def _frame() -> dict[str, Company]:
    if not FRAME.is_file():
        raise SystemExit("run the frame step first")
    out = {}
    for r in csv.DictReader(FRAME.open(encoding="utf-8")):
        out[r["company_id"]] = Company(
            company_id=r["company_id"],
            name=r["name"],
            sector=r["sector"],
            frame=r["frame"],
            indexed_years=[int(y) for y in r["indexed_years"].split()]
            if r["indexed_years"]
            else [],
            last_call_year=int(r["last_call_year"]) if r.get("last_call_year") else None,
        )
    return out


def run_frame(args: argparse.Namespace) -> int:
    """Build the company frame. Side effects: reads datasets and the manifest; writes frame.csv."""
    import pyarrow.parquet as pq

    ext = Path(os.environ.get("REAP_EXTERNAL_DATA", "")).expanduser()
    idx = sorted(
        (ext / "lechasseurgris__SnP500-annual-and-sustainability-reports").rglob("*.parquet")
    )
    calls = sorted((ext / "zcyeee__sp500-earnings-call-turns").rglob("*.parquet"))
    if not idx or not calls:
        raise SystemExit("set REAP_EXTERNAL_DATA to the folder with the downloaded datasets")
    years: dict[str, set[int]] = defaultdict(set)
    for f in idx:
        t = pq.read_table(f, columns=["ticker", "year", "report_type"])
        for tic, y, k in zip(
            t["ticker"].to_pylist(), t["year"].to_pylist(), t["report_type"].to_pylist()
        ):
            if k == "SUSTAINABILITY" and y and str(y).isdigit():
                years[tic].add(int(y))
    names: dict[str, tuple[str, str]] = {}
    last_call: dict[str, int] = {}
    for f in calls:
        cols = ["symbol", "ticker_company_name", "cik_name", "sector", "fiscal_year"]
        t = pq.read_table(f, columns=cols)
        for s_, n, cn, sec, fy in zip(*(t[c].to_pylist() for c in cols)):
            if not s_:
                continue
            if fy:
                last_call[s_] = max(last_call.get(s_, 0), int(fy))
            name = n or (cn.title() if cn else None)
            if name and (s_ not in names or (n and names[s_][0] != n)):
                names[s_] = (name, sec or names.get(s_, ("", ""))[1])
    rows: list[dict[str, object]] = []
    for tic in sorted(set(years) | set(names)):
        name, sector = names.get(tic, (tic, ""))
        rows.append(
            {
                "company_id": tic,
                "name": name,
                "sector": sector,
                "frame": "sp500_report_index" if tic in years else "sp500_calls",
                "indexed_years": " ".join(map(str, sorted(years.get(tic, set())))),
                "last_call_year": last_call.get(tic, ""),
            }
        )
    db = Path(args.extractor_root).expanduser() / "data" / "manifest.db"
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    seen = {str(r["name"]).lower() for r in rows}
    for slug, name, industry in con.execute(
        "SELECT DISTINCT company_slug, company_name, industry FROM report_records "
        "WHERE source = 'trellis_2025' AND status = 'verified'"
    ):
        if name and name.lower() not in seen:
            rows.append(
                {
                    "company_id": slug,
                    "name": name,
                    "sector": industry or "",
                    "frame": "trellis_2025",
                    "indexed_years": "",
                    "last_call_year": "",
                }
            )
    con.close()
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
    write_atomic(FRAME, buf.getvalue().encode("utf-8"))
    print(f"frame: {len(rows)} companies ({Counter(str(r['frame']) for r in rows)})")
    return 0


def run_sample(args: argparse.Namespace) -> int:
    """A seeded, sector-stratified sample, or (mode sp500_all) every relevant S&P 500 company."""
    frame = _frame()
    if args.mode == "sp500_all":
        # Every named S&P 500 company in the report index, plus every past member
        # with earnings calls in 2015 or later (no survivorship filter).
        pool = [
            c
            for c in frame.values()
            if c.name != c.company_id
            and (
                c.frame == "sp500_report_index"
                or (c.frame == "sp500_calls" and (c.last_call_year or 0) >= 2015)
            )
        ]
        args.size = len(pool)
    else:
        pool = [
            c
            for c in frame.values()
            if c.frame == "sp500_report_index"
            and c.name != c.company_id
            and len(set(c.indexed_years) & set(range(2015, 2023))) >= 6
        ]
    by_sector: dict[str, list[Company]] = defaultdict(list)
    for c in sorted(pool, key=lambda c: c.company_id):
        by_sector[c.sector or "(none)"].append(c)
    rng = random.Random(args.seed)
    for v in by_sector.values():
        rng.shuffle(v)
    picked: list[Company] = []
    while len(picked) < args.size and any(by_sector.values()):
        for sector in sorted(by_sector):
            if by_sector[sector] and len(picked) < args.size:
                picked.append(by_sector[sector].pop())
    out = RECORDS / f"sample_{args.name}.csv"
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["company_id", "name", "sector"])
    for c in picked:
        w.writerow([c.company_id, c.name, c.sector])
    write_atomic(out, buf.getvalue().encode("utf-8"))
    print(
        f"sample {args.name}: {len(picked)} of {len(pool)} eligible; "
        f"{Counter(c.sector for c in picked)}"
    )
    return 0


def _sample_ids(name: str) -> list[str]:
    path = RECORDS / f"sample_{name}.csv"
    if not path.is_file():
        raise SystemExit(f"missing {path}")
    return [r["company_id"] for r in csv.DictReader(path.open(encoding="utf-8"))]


def _search_one(client: Any, model: str, company_id: str, prompt: str) -> dict[str, Any]:
    """One web-search call for one company; failures are returned, not raised."""
    start = time.time()
    try:
        r = client.responses.create(
            model=model,
            tools=[{"type": "web_search"}],
            input=prompt,
            text={
                "format": {
                    "type": "json_schema",
                    "name": "reports",
                    "schema": DISCOVERY_SCHEMA,
                    "strict": True,
                }
            },
        )
        answer = json.loads(r.output_text)
        usage = {
            "input_tokens": r.usage.input_tokens,
            "output_tokens": r.usage.output_tokens,
            "web_search_calls": sum(1 for o in r.output if o.type == "web_search_call"),
        }
        error = ""
    except Exception as exc:  # noqa: BLE001 - one failed company is recorded, not fatal
        answer, usage, error = (
            {"archive_pages": [], "reports": []},
            {},
            f"{type(exc).__name__}: {exc}"[:300],
        )
    return {
        "company_id": company_id,
        "model": model,
        "answer": answer,
        "usage": usage,
        "seconds": round(time.time() - start, 1),
        "error": error,
        "at": _now(),
    }


def _run_searches(
    step: str,
    found_by: FoundBy,
    folder: str,
    jobs: list[tuple[str, str]],
    model: str,
    workers: int,
    max_usd: float,
    max_searches: int | None = None,
) -> int:
    """Web searches (company id, prompt) in guarded chunks. Side effects: OpenAI; files."""
    guard = RunGuard(model, max_usd, max_searches=max_searches)
    client = _client()
    t0 = time.time()
    chunk = max(1, workers * 2)
    for k in range(0, len(jobs), chunk):
        stop = guard.stop_reason()
        if stop:
            print(f"{step}: stopped after {guard.calls} calls: {stop}", flush=True)
            return GUARD_STOP
        with ThreadPoolExecutor(max_workers=workers) as ex:
            results = list(
                ex.map(lambda j: _search_one(client, model, j[0], j[1]), jobs[k : k + chunk])
            )
        for res in results:
            guard.record(
                res["usage"].get("input_tokens", 0),
                res["usage"].get("output_tokens", 0),
                bool(res["error"]),
                res["usage"].get("web_search_calls", 0),
            )
            write_atomic(
                RECORDS / folder / f"{res['company_id']}.json",
                json.dumps(res, indent=1, ensure_ascii=False).encode("utf-8"),
            )
            cands = get_candidates_from_discovery(
                res["company_id"], res["answer"], found_by, res["at"]
            )  # type: ignore[arg-type]
            append_jsonl(CANDIDATES, [c.model_dump() for c in cands])
            append_jsonl(
                MODEL_CALLS,
                [
                    {
                        "step": step,
                        "company_id": res["company_id"],
                        "model": model,
                        **res["usage"],
                        "seconds": res["seconds"],
                        "error": res["error"],
                        "at": res["at"],
                    }
                ],
            )
            print(
                f"{res['company_id']:8s} {len(cands):3d} candidates "
                f"{res['seconds']:6.1f}s {res['error'][:60]}",
                flush=True,
            )
    stop = guard.stop_reason()
    print(
        f"{step}: {guard.calls} calls, {guard.errors} failed, {guard.spent_usd:.2f} USD, "
        f"{time.time() - t0:.0f}s" + (f"; stopped: {stop}" if stop else "")
    )
    return GUARD_STOP if stop and "in a row" in stop else 0


def run_discover_gpt(args: argparse.Namespace) -> int:
    """First GPT web search per company. Side effects: OpenAI calls; writes records."""
    frame = _frame()
    done = {
        r["company_id"]
        for r in read_jsonl(MODEL_CALLS)
        if r.get("step") == "discover" and not r.get("error")
    }
    jobs = [
        (cid, get_discovery_prompt(frame[cid].name, cid, args.first_year, args.last_year))
        for cid in _sample_ids(args.sample)
        if cid not in done
    ]
    return _run_searches(
        "discover", "gpt_search", "gpt_discovery", jobs, args.model, args.workers, args.max_usd
    )


def _coverage() -> dict[str, dict[int, list[dict[str, Any]]]]:
    """Accepted reports per company and reporting year, with the link each came from."""
    out: dict[str, dict[int, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for (_, cid), v in _latest_verifications().items():
        if v["accepted"] and v["reporting_year"]:
            out[cid][int(v["reporting_year"])].append(v)
    return out


def run_retry_gpt(args: argparse.Namespace) -> int:
    """A targeted second GPT search for each company's missing years. Side effects: OpenAI."""
    frame = _frame()
    cov = _coverage()
    done = {
        r["company_id"]
        for r in read_jsonl(MODEL_CALLS)
        if r.get("step") == "retry" and not r.get("error")
    }
    pages: dict[str, list[str]] = defaultdict(list)
    for c in read_jsonl(CANDIDATES):
        if c["kind"] == "page" and c["url"] not in pages[c["company_id"]]:
            pages[c["company_id"]].append(c["url"])
    jobs = []
    for cid in _sample_ids(args.sample):
        missing = get_missing_years(set(cov.get(cid, {})), args.first_year, args.last_year)
        if len(missing) < args.min_missing or cid in done:
            continue
        known = [v["source_url"] for y in sorted(cov.get(cid, {})) for v in cov[cid][y][:1]]
        jobs.append((cid, get_retry_prompt(frame[cid].name, cid, missing, known + pages[cid][:5])))
    print(f"retry: {len(jobs)} companies with missing years", flush=True)
    return _run_searches(
        "retry", "gpt_retry", "gpt_retry", jobs, args.model, args.workers, args.max_usd
    )


def run_add_candidates(args: argparse.Namespace) -> int:
    """Import candidate links (JSON lines: company_id, url, claimed_year, title, kind)."""
    rows = [
        json.loads(x) for x in Path(args.file).read_text(encoding="utf-8").splitlines() if x.strip()
    ]
    frame = _frame()
    out = []
    for r in rows:
        if r["company_id"] not in frame:
            raise SystemExit(f"{r['company_id']} is not in the frame")
        url = get_clean_url(r["url"])
        out.append(
            Candidate(
                company_id=r["company_id"],
                url=url,
                claimed_year=r.get("claimed_year"),
                title=r.get("title", ""),
                kind=r.get("kind")
                or ("pdf" if url.lower().split("?")[0].endswith(".pdf") else "page"),
                found_by=args.found_by,
                found_at=_now(),
            ).model_dump()
        )
    append_jsonl(CANDIDATES, out)
    print(f"added {len(out)} candidates found by {args.found_by}")
    return 0


def _by_host(urls: list[str]) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = defaultdict(list)
    for u in urls:
        groups[urlparse(u).netloc].append(u)
    return groups


def run_harvest(args: argparse.Namespace) -> int:
    """Report PDF links from candidate pages. Side effects: network; writes records."""
    done = {r["url"] for r in read_jsonl(HARVESTS)}
    pages: dict[str, str] = {}
    for c in read_jsonl(CANDIDATES):
        if c["kind"] == "page" and c["url"] not in done:
            pages.setdefault(c["url"], c["company_id"])
    session = get_session()
    robots = RobotsCache(session)

    def work(urls: list[str]) -> list[tuple[str, int, list[tuple[str, str]], str]]:
        out = []
        for u in urls:
            if not robots.allowed(u):
                out.append((u, 0, [], "blocked_by_robots"))
                continue
            try:
                r = session.get(u, timeout=(15, 60))
                links = get_pdf_links(r.text, r.url) if r.status_code == 200 else []
                out.append((u, r.status_code, links, ""))
            except Exception as exc:  # noqa: BLE001
                out.append((u, 0, [], type(exc).__name__))
            time.sleep(args.delay)
        return out

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for results in ex.map(work, _by_host(list(pages)).values()):
            for u, status, links, err in results:
                cid = pages[u]
                cands = [
                    Candidate(
                        company_id=cid,
                        url=link,
                        claimed_year=None,
                        title=text[:200],
                        kind="pdf",
                        found_by="page_harvest",
                        found_at=_now(),
                    ).model_dump()
                    for link, text in links
                ]
                append_jsonl(CANDIDATES, cands)
                append_jsonl(
                    HARVESTS,
                    [
                        {
                            "url": u,
                            "company_id": cid,
                            "status": status,
                            "links": len(links),
                            "error": err,
                            "at": _now(),
                        }
                    ],
                )
    print(f"harvest: {len(pages)} pages")
    return 0


def run_probe(args: argparse.Namespace) -> int:
    """Next-edition guesses from known report links, kept when the live site serves a PDF."""
    known: dict[str, str] = {}
    for v in _latest_verifications().values():
        if v["accepted"]:
            known.setdefault(v["sha256"], v["company_id"])
    urls: dict[str, str] = {}
    for f in read_jsonl(FETCHES):
        if f.get("sha256") in known and f["via"] == "live":
            for u in get_next_year_urls(f["url"], args.steps):
                urls.setdefault(u, known[f["sha256"]])
    if args.extractor_root:
        db = Path(args.extractor_root).expanduser() / "data" / "manifest.db"
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        for slug, url in con.execute(
            "SELECT company_slug, report_url FROM report_records WHERE source = 'trellis_2025' "
            "AND status = 'verified' AND report_url LIKE 'http%'"
        ):
            for u in get_next_year_urls(get_clean_url(url), args.steps):
                urls.setdefault(u, slug)
        con.close()
    frame = _frame()
    tried = {c["url"] for c in read_jsonl(CANDIDATES)} | {
        r["url"] for r in read_jsonl(RECORDS / "probes.jsonl")
    }
    todo = {u: cid for u, cid in urls.items() if u not in tried and cid in frame}
    session = get_session()
    robots = RobotsCache(session)

    def work(group: list[str]) -> list[tuple[str, int]]:
        out = []
        for u in group:
            status = 0
            if robots.allowed(u):
                try:
                    r = session.head(u, timeout=(10, 30), allow_redirects=True)
                    ctype = r.headers.get("content-type", "")
                    status = (
                        r.status_code
                        if "pdf" in ctype or u.lower().endswith(".pdf")
                        else -r.status_code
                    )
                except Exception:  # noqa: BLE001
                    status = 0
            out.append((u, status))
            time.sleep(args.delay)
        return out

    hits = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for results in ex.map(work, _by_host(list(todo)).values()):
            rows = []
            for u, status in results:
                rows.append({"url": u, "company_id": todo[u], "status": status, "at": _now()})
                if status == 200:
                    hits += 1
                    append_jsonl(
                        CANDIDATES,
                        [
                            Candidate(
                                company_id=todo[u],
                                url=u,
                                claimed_year=None,
                                title="",
                                kind="pdf",
                                found_by="year_probe",
                                found_at=_now(),
                            ).model_dump()
                        ],
                    )
            append_jsonl(RECORDS / "probes.jsonl", rows)
    print(f"probe: {len(todo)} guesses, {hits} live PDFs")
    return 0


def run_probe_missing(args: argparse.Namespace) -> int:
    """Year-shifted guesses at missing years from each company's own verified links.

    Side effects: network requests to company sites and the archive index; records.
    """
    cov = _coverage()
    tried = {r["url"] for r in read_jsonl(RECORDS / "probes.jsonl")} | {
        c["url"] for c in read_jsonl(CANDIDATES)
    }
    session = get_session()
    robots = RobotsCache(session)
    jobs: list[tuple[str, list[tuple[str, int, str]]]] = []
    for cid in _sample_ids(args.sample):
        years = cov.get(cid, {})
        missing = get_missing_years(set(years), args.first_year, args.last_year)
        known = [
            (v["source_url"], y)
            for y in sorted(years)
            for v in years[y]
            if get_probe_base(v["source_url"])
        ]
        guesses = get_probe_guesses(cid, known, missing, tried, per_year=args.per_year)
        if guesses:
            jobs.append((cid, guesses))

    def work(job: tuple[str, list[tuple[str, int, str]]]) -> list[dict[str, Any]]:
        cid, guesses = job

        def slow(fn: Any) -> Any:
            def inner(u: str) -> bool:
                time.sleep(args.delay)
                return fn(u)

            return inner

        res = run_probe_guesses(
            cid,
            guesses,
            robots.allowed,
            slow(lambda u: get_live_pdf(session, u)),
            slow(lambda u: get_archived(session, u)),
        )
        return [r.model_dump() | {"at": _now()} for r in res]

    found = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for rows in ex.map(work, jobs):
            append_jsonl(RECORDS / "probes.jsonl", rows)
            hits = [r for r in rows if r["outcome"] in ("live", "archived")]
            found += len(hits)
            append_jsonl(
                CANDIDATES,
                [
                    Candidate(
                        company_id=r["company_id"],
                        url=r["url"],
                        claimed_year=r["target_year"],
                        title="",
                        kind="pdf",
                        found_by="year_probe",
                        found_at=r["at"],
                    ).model_dump()
                    for r in hits
                ],
            )
    print(
        f"probe-missing: {sum(len(g) for _, g in jobs)} guesses for {len(jobs)} companies, "
        f"{found} found"
    )
    return 0


def run_fetch(args: argparse.Namespace) -> int:
    """Download candidate PDFs not yet fetched. Side effects: network; files; records."""
    root = get_data_root()
    root.mkdir(parents=True, exist_ok=True)
    done = {r["url"] for r in read_jsonl(FETCHES)}
    urls = sorted(
        {c["url"] for c in read_jsonl(CANDIDATES) if c["kind"] == "pdf" and c["url"] not in done}
    )
    session = get_session()
    robots = RobotsCache(session)
    t0 = time.time()

    def work(group: list[str]) -> list[dict[str, Any]]:
        return [fetch_pdf(session, robots, u, root, args.delay).model_dump() for u in group]

    n = 0
    groups = list(_by_host(urls).values())
    chunk = max(1, args.workers * 4)
    for k in range(0, len(groups), chunk):
        free_gb = shutil.disk_usage(root).free / 1e9
        if free_gb < args.min_free_gb:
            print(
                f"fetch: stopped, {free_gb:.0f} GB free is below {args.min_free_gb} GB", flush=True
            )
            return GUARD_STOP
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            for rows in ex.map(work, groups[k : k + chunk]):
                append_jsonl(FETCHES, rows)
                n += len(rows)
    print(
        f"fetch: {n} links in {time.time() - t0:.0f}s; "
        f"{Counter(r['status'] for r in read_jsonl(FETCHES))}"
    )
    return 0


def _latest_verifications() -> dict[tuple[str, str], dict[str, Any]]:
    """Latest current-rule verification per (PDF, company); earlier rows stay in the log."""
    latest: dict[tuple[str, str], dict[str, Any]] = {}
    for v in read_jsonl(VERIFICATIONS):
        if v.get("rule_version") == VERIFY_RULE:
            latest[(v["sha256"], v["company_id"])] = v
    return latest


def _extract_worker(args: tuple[str, str]) -> tuple[str, bool, str]:
    """Extract one PDF's text into the cache, in a child process. Side effects: files."""
    root_s, sha = args
    root = Path(root_s)
    ok, err = extract_pages(get_pdf_path(root, sha), root, sha)
    return sha, ok, err


def _verify_one(
    client: Any, model: str, root: Path, sha: str, company: Company, url: str
) -> dict[str, Any]:
    pages = get_pages_text(get_pdf_path(root, sha), root, sha)
    v = get_verification(sha, company.company_id, company.name, url, pages, model, None, "")
    if not pages:
        v = v.model_copy(update={"reason": "unreadable PDF"})
        return {"verification": v.model_dump(), "usage": {}, "seconds": 0.0}
    if v.pages < 4 or v.text_chars < 2000:
        v = v.model_copy(
            update={"reason": "fixed checks failed: under 4 pages or 2,000 characters"}
        )
        return {"verification": v.model_dump(), "usage": {}, "seconds": 0.0}
    start = time.time()
    prompt = get_verify_prompt(
        company.name, company.company_id, url, v.name_hits, get_excerpt(pages)
    )
    try:
        r = client.chat.completions.create(
            model=model,
            reasoning_effort="low",
            messages=[{"role": "user", "content": prompt}],
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "verify", "schema": VERIFY_SCHEMA, "strict": True},
            },
        )
        answer = json.loads(r.choices[0].message.content or "{}")
        usage = {"input_tokens": r.usage.prompt_tokens, "output_tokens": r.usage.completion_tokens}
        v = get_verification(sha, company.company_id, company.name, url, pages, model, answer)
    except Exception as exc:  # noqa: BLE001 - a failed call is recorded, not fatal
        usage = {}
        v = v.model_copy(update={"reason": f"model call failed: {type(exc).__name__}"})
    return {
        "verification": v.model_dump(),
        "usage": usage,
        "seconds": round(time.time() - start, 1),
    }


def run_verify(args: argparse.Namespace) -> int:
    """Verify fetched PDFs not yet verified under the current rule. Side effects: OpenAI; files.

    Text is extracted first in separate processes (the PDF library is not
    thread-safe); model reads then run in threads on the cached text.
    """
    root = get_data_root()
    frame = _frame()
    latest = _latest_verifications()
    done = {k for k, v in latest.items() if not v["reason"].startswith("model call failed")}
    url_company: dict[str, set[str]] = defaultdict(set)
    for c in read_jsonl(CANDIDATES):
        url_company[c["url"]].add(c["company_id"])
    todo: dict[tuple[str, str], tuple[Company, str]] = {}
    for f in read_jsonl(FETCHES):
        if f["status"] != "ok":
            continue
        for cid in sorted(url_company.get(f["url"], set())):
            if (f["sha256"], cid) not in done and cid in frame:
                todo.setdefault((f["sha256"], cid), (frame[cid], f["url"]))
    shas = sorted({sha for sha, _ in todo})
    t0 = time.time()
    unreadable = 0
    with ProcessPoolExecutor(max_workers=args.extract_workers) as ex:
        for _, ok, _ in ex.map(_extract_worker, [(str(root), sha) for sha in shas], chunksize=4):
            unreadable += not ok
    print(
        f"extract: {len(shas)} PDFs in {time.time() - t0:.0f}s ({unreadable} unreadable)",
        flush=True,
    )
    client = _client()
    items = list(todo.items())
    guard = RunGuard(args.model, args.max_usd)
    chunk = max(1, args.workers * 4)
    for k in range(0, len(items), chunk):
        stop = guard.stop_reason()
        if stop:
            print(f"verify: stopped after {guard.calls} model calls: {stop}", flush=True)
            return GUARD_STOP
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            results = list(
                ex.map(
                    lambda kv: _verify_one(client, args.model, root, kv[0][0], *kv[1]),
                    items[k : k + chunk],
                )
            )
        for res in results:
            append_jsonl(VERIFICATIONS, [res["verification"]])
            called = bool(res["usage"]) or res["verification"]["reason"].startswith(
                "model call failed"
            )
            if called:
                guard.record(
                    res["usage"].get("input_tokens", 0),
                    res["usage"].get("output_tokens", 0),
                    res["verification"]["reason"].startswith("model call failed"),
                )
            if res["usage"]:
                append_jsonl(
                    MODEL_CALLS,
                    [
                        {
                            "step": "verify",
                            "rule": VERIFY_RULE,
                            "company_id": res["verification"]["company_id"],
                            "model": args.model,
                            **res["usage"],
                            "seconds": res["seconds"],
                            "error": "",
                            "at": _now(),
                        }
                    ],
                )
    stop = guard.stop_reason()
    if stop and "in a row" in stop:
        print(f"verify: stopped: {stop}", flush=True)
        return GUARD_STOP
    print(f"verify: {len(items)} company-PDF pairs in {time.time() - t0:.0f}s")
    return 0


def run_summary(args: argparse.Namespace) -> int:
    """Coverage per company and year, method yields, time and cost. Side effect: writes files.

    ``reports_index_<sample>.csv`` lists every accepted report (several per
    company-year are kept); one per company-year is marked preferred (most
    pages), the others stay available.
    """
    frame = _frame()
    ids = (
        _sample_ids(args.sample)
        if args.sample
        else sorted({c["company_id"] for c in read_jsonl(CANDIDATES)})
    )
    in_sample = set(ids)
    cands = [c for c in read_jsonl(CANDIDATES) if c["company_id"] in in_sample]
    sample_urls = {c["url"] for c in cands}
    fetches = {f["url"]: f for f in read_jsonl(FETCHES) if f["url"] in sample_urls}
    accepted = {
        k: v for k, v in _latest_verifications().items() if v["accepted"] and k[1] in in_sample
    }
    years = range(args.first_year, args.last_year + 1)
    by_cy: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for (_, cid), v in accepted.items():
        if v["reporting_year"] and args.first_year <= int(v["reporting_year"]) <= args.last_year:
            by_cy[(cid, int(v["reporting_year"]))].append(v)
    method: dict[str, dict[str, int]] = defaultdict(
        lambda: {"pdf_links": 0, "fetched": 0, "accepted": 0}
    )
    reached: dict[str, set[tuple[str, int]]] = defaultdict(set)
    for c in cands:
        if c["kind"] != "pdf":
            continue
        m = method[c["found_by"]]
        m["pdf_links"] += 1
        f = fetches.get(c["url"])
        if f and f["status"] == "ok":
            m["fetched"] += 1
            v = accepted.get((f["sha256"], c["company_id"]))
            if v:
                m["accepted"] += 1
                if (
                    v["reporting_year"]
                    and args.first_year <= int(v["reporting_year"]) <= args.last_year
                ):
                    reached[c["found_by"]].add((c["company_id"], int(v["reporting_year"])))
    only = {
        mth: len(cy - set().union(*(o for k, o in reached.items() if k != mth)))
        for mth, cy in reached.items()
    }
    calls = [r for r in read_jsonl(MODEL_CALLS) if r["company_id"] in in_sample]
    steps = sorted({r["step"] for r in calls})
    rows = [
        {
            "company_id": i,
            "name": frame[i].name if i in frame else i,
            "sector": frame[i].sector if i in frame else "",
            "years_covered": sum(1 for y in years if (i, y) in by_cy),
            **{str(y): len(by_cy.get((i, y), [])) for y in years},
        }
        for i in ids
    ]
    index_rows = []
    for (cid, y), vs in sorted(by_cy.items()):
        best = max(vs, key=lambda v: v["pages"])
        for v in sorted(vs, key=lambda v: -v["pages"]):
            index_rows.append(
                {
                    "company_id": cid,
                    "reporting_year": y,
                    "preferred": int(v is best),
                    "sha256": v["sha256"],
                    "pages": v["pages"],
                    "document_type": v["document_type"],
                    "source_url": v["source_url"],
                }
            )
    summary = {
        "companies": len(ids),
        "companies_with_at_least": {
            str(k): sum(1 for r in rows if int(str(r["years_covered"])) >= k)
            for k in (1, 3, 6, 8, 10)
        },
        "company_years_covered": len(by_cy),
        "accepted_reports_in_range": sum(len(v) for v in by_cy.values()),
        "by_reporting_year": {str(y): sum(1 for i in ids if (i, y) in by_cy) for y in years},
        "by_method": dict(method),
        "company_years_by_method": {mth: len(cy) for mth, cy in sorted(reached.items())},
        "company_years_only_this_method": dict(sorted(only.items())),
        "model_calls": {
            st: {
                "calls": sum(1 for r in calls if r["step"] == st),
                "failed": sum(1 for r in calls if r["step"] == st and r.get("error")),
                "input_tokens": sum(r.get("input_tokens", 0) for r in calls if r["step"] == st),
                "output_tokens": sum(r.get("output_tokens", 0) for r in calls if r["step"] == st),
                "web_search_calls": sum(
                    r.get("web_search_calls", 0) for r in calls if r["step"] == st
                ),
                "seconds": round(sum(r.get("seconds", 0) for r in calls if r["step"] == st), 1),
                "token_cost_usd": round(get_cost_usd(r for r in calls if r["step"] == st), 2),
            }
            for st in steps
        },
        "estimated_token_cost_usd": round(get_cost_usd(calls), 2),
        "price_note": PRICE_NOTE,
        "fetch_status": dict(Counter(f["status"] for f in fetches.values())),
        "fetch_via": dict(Counter(f["via"] for f in fetches.values() if f["status"] == "ok")),
    }
    tag = args.sample or "all"
    for name, table in ((f"coverage_{tag}.csv", rows), (f"reports_index_{tag}.csv", index_rows)):
        if table:
            buf = io.StringIO()
            w = csv.DictWriter(buf, fieldnames=list(table[0]))
            w.writeheader()
            w.writerows(table)
            write_atomic(RECORDS / name, buf.getvalue().encode("utf-8"))
    write_atomic(
        RECORDS / f"summary_{tag}.json", (json.dumps(summary, indent=2) + "\n").encode("utf-8")
    )
    print(json.dumps(summary, indent=1))
    return 0


RR_HOST = "responsibilityreports.com"


def run_rr_list(args: argparse.Namespace) -> int:
    """List missing company-years whose only lead is on ResponsibilityReports.com.

    The site forbids automated PDF downloads, so these are for a person to
    download in a browser. Side effect: writes manual_downloads_<sample>.csv.
    """
    cov = _coverage()
    frame = _frame()
    rows = []
    seen = set()
    for c in read_jsonl(CANDIDATES):
        cid, y = c["company_id"], c["claimed_year"]
        if RR_HOST not in c["url"] or cid not in set(_sample_ids(args.sample)) or not y:
            continue
        if (
            args.first_year <= y <= args.last_year
            and y not in cov.get(cid, {})
            and (cid, y) not in seen
        ):
            seen.add((cid, y))
            rows.append(
                {
                    "company_id": cid,
                    "name": frame[cid].name,
                    "reporting_year": y,
                    "url": c["url"],
                    "save_as": c["url"].rsplit("/", 1)[-1],
                }
            )
    rows.sort(key=lambda r: (r["company_id"], r["reporting_year"]))
    out = RECORDS / f"manual_downloads_{args.sample}.csv"
    if rows:
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
        write_atomic(out, buf.getvalue().encode("utf-8"))
    print(f"rr-list: {len(rows)} company-years for manual download -> {out.name}")
    return 0


def run_import_local(args: argparse.Namespace) -> int:
    """Import PDFs a person downloaded, matched to the manual-download list by file name.

    A name may carry a ``_<Month>_<Year>`` publication suffix (see
    ``report_collection/manual.py``); copies of one file under two names are
    imported once. An optional overrides table re-points, holds out or skips
    files. Every file found gets a ``ManualImport`` record; only imported
    files add a candidate and a fetch. Files already imported (same SHA-256
    and link) are not added again.

    Side effects: copies PDFs into the content store; appends candidates,
    fetches and manual-import records.
    """
    root = get_data_root()
    listing = {r["save_as"]: r for r in csv.DictReader(Path(args.list).open(encoding="utf-8"))}
    overrides = get_overrides(Path(args.overrides) if args.overrides else None)
    done = {(f["sha256"], f["url"]) for f in read_jsonl(FETCHES) if f["via"] == "manual"}
    files: dict[str, tuple[Path, str | None]] = {}
    for pdf in sorted(Path(args.folder).expanduser().glob("*.pdf")):
        body = pdf.read_bytes()
        if body[:5] != b"%PDF-":
            print(f"skipped {pdf.name}: not a PDF")
            continue
        match = get_list_match(pdf.name, set(listing))
        if match is None and pdf.name not in overrides:
            print(f"skipped {pdf.name}: not on the list")
            continue
        sha = hashlib.sha256(body).hexdigest()
        stated = match[1] if match else None
        if sha in files:
            prev, prev_stated = files[sha]
            print(f"{pdf.name}: same file as {prev.name}")
            if stated and not prev_stated:
                files[sha] = (pdf, stated)  # keep the name that carries the date
            continue
        files[sha] = (pdf, stated)
    counts: Counter[str] = Counter()
    for sha, (pdf, stated) in files.items():
        o = overrides.get(pdf.name)
        match = get_list_match(pdf.name, set(listing))
        save_as = (o.list_save_as if o and o.list_save_as else None) or (match[0] if match else "")
        if save_as not in listing:
            raise SystemExit(f"{pdf.name}: override names list row {save_as!r}, not on the list")
        row = listing[save_as]
        year = o.reporting_year if o and o.reporting_year else int(row["reporting_year"])
        action = MANUAL_ACTIONS[o.action if o else "import"]
        if action == "imported" and (sha, row["url"]) in done:
            action = "already_imported"
        at = _now()
        if action in ("imported", "held_out"):
            body = pdf.read_bytes()
            if not get_pdf_path(root, sha).exists():
                write_atomic(get_pdf_path(root, sha), body)
        if action == "imported":
            append_jsonl(
                CANDIDATES,
                [
                    Candidate(
                        company_id=row["company_id"],
                        url=row["url"],
                        claimed_year=year,
                        title=pdf.name,
                        kind="pdf",
                        found_by="manual_download",
                        found_at=at,
                    ).model_dump()
                ],
            )
            append_jsonl(
                FETCHES,
                [
                    FetchRecord(
                        url=row["url"],
                        status="ok",
                        via="manual",
                        final_url=row["url"],
                        http_status=None,
                        sha256=sha,
                        bytes=pdf.stat().st_size,
                        fetched_at=at,
                    ).model_dump()
                ],
            )
        append_jsonl(
            MANUAL_IMPORTS,
            [
                ManualImport(
                    file_name=pdf.name,
                    sha256=sha,
                    company_id=row["company_id"],
                    list_save_as=save_as,
                    url=row["url"],
                    reporting_year=year,
                    stated_publication=stated,
                    document_type=o.document_type if o else "sustainability_report",
                    action=action,
                    note=o.note if o else "",
                    imported_at=at,
                ).model_dump()
            ],
        )
        counts[action] += 1
    print(f"import-local: {dict(sorted(counts.items()))}")
    return 0


def run_preflight(args: argparse.Namespace) -> int:
    """Check everything a long run needs before it starts. Side effects: a few small requests."""
    problems: list[str] = []
    for var in ("REAP_REPORTS_DATA", "REAP_EXTERNAL_DATA"):
        if not os.environ.get(var):
            problems.append(f"{var} is not set")
    root = Path(os.environ.get("REAP_REPORTS_DATA", ".")).expanduser()
    if root.exists():
        free = shutil.disk_usage(root).free / 1e9
        if free < args.min_free_gb:
            problems.append(f"only {free:.0f} GB free")
        probe_file = root / ".write_test"
        try:
            probe_file.write_text("ok")
            probe_file.unlink()
        except OSError as exc:
            problems.append(f"cannot write to the data folder: {exc}")
    client = _client()
    for model in args.models:
        guard = RunGuard(model, 1.0)  # refuses unpriced models
        try:
            r = client.responses.create(
                model=model,
                input="Return an empty list of archive pages and reports.",
                text={
                    "format": {
                        "type": "json_schema",
                        "name": "reports",
                        "schema": DISCOVERY_SCHEMA,
                        "strict": True,
                    }
                },
            )
            json.loads(r.output_text)
            guard.record(r.usage.input_tokens, r.usage.output_tokens, False)
            r2 = client.chat.completions.create(
                model=model,
                reasoning_effort="low",
                messages=[
                    {
                        "role": "user",
                        "content": "A two-page note by Acme Co. about lunch. Classify it.",
                    }
                ],
                response_format={
                    "type": "json_schema",
                    "json_schema": {"name": "verify", "schema": VERIFY_SCHEMA, "strict": True},
                },
            )
            json.loads(r2.choices[0].message.content or "")
            print(f"preflight: {model} accepts both schemas")
        except Exception as exc:  # noqa: BLE001
            problems.append(f"{model}: {type(exc).__name__}: {str(exc)[:200]}")
    session = get_session()
    if not RobotsCache(session).allowed("https://www.example.com/report.pdf"):
        problems.append("robots check failed for a permissive site")
    try:
        r = session.get(CDX_PING, timeout=(10, 60))
        if r.status_code != 200:
            problems.append(f"archive index answered {r.status_code}")
    except Exception as exc:  # noqa: BLE001
        problems.append(f"archive index unreachable: {type(exc).__name__}")
    for pr in problems:
        print(f"preflight problem: {pr}")
    print("preflight: ok" if not problems else f"preflight: {len(problems)} problems")
    return 0 if not problems else 1


CDX_PING = "https://web.archive.org/cdx/search/cdx?url=example.com&limit=1&output=json"


def _spent_since(start: str) -> float:
    return get_cost_usd(r for r in read_jsonl(MODEL_CALLS) if r["at"] >= start)


def _searches_since(start: str) -> int:
    return sum(r.get("web_search_calls", 0) for r in read_jsonl(MODEL_CALLS) if r["at"] >= start)


def _step(argv: list[str], log: Path) -> int:
    """Run one step as a child process (a crash cannot take the run down). Side effects: log."""
    t0 = time.time()
    with log.open("a", encoding="utf-8") as f:
        f.write(f"START {' '.join(argv)} {_now()}\n")
    r = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), *argv], env=os.environ.copy()
    )
    with log.open("a", encoding="utf-8") as f:
        f.write(f"END {' '.join(argv)} exit {r.returncode} {time.time() - t0:.0f}s\n")
    return r.returncode


def get_canary_ids(ids: list[str], calls: list[dict[str, Any]], n: int) -> list[str]:
    """First ``n`` sample companies not yet searched, so the canary is a real test. Pure."""
    searched = {
        r["company_id"] for r in calls if r.get("step") == "discover" and not r.get("error")
    }
    return [cid for cid in ids if cid not in searched][:n]


def get_canary_ok(summary: dict[str, Any], max_failed_share: float = 0.1) -> tuple[bool, str]:
    """Whether a canary batch shows working model calls and reports found. Pure."""
    calls = summary["model_calls"]
    failed = sum(v["failed"] for v in calls.values())
    total = sum(v["calls"] for v in calls.values())
    found = summary["companies_with_at_least"]["1"]
    ok = (
        total > 0
        and failed / total <= max_failed_share
        and found >= max(1, int(0.5 * summary["companies"]))
    )
    return (
        ok,
        f"{found} of {summary['companies']} companies with a report, {failed}/{total} calls failed",
    )


def get_overnight_plan(
    batch: str, model: str, retry_model: str, workers: int, fetch_workers: int, verify_workers: int
) -> list[list[str]]:
    """The ordered steps for one batch; '--max-usd' values are filled in at run time. Pure."""
    fw, vw, w = str(fetch_workers), str(verify_workers), str(workers)
    verify = ["verify", "--model", model, "--workers", vw, "--max-usd", "0"]
    return [
        [
            "discover-gpt",
            "--sample",
            batch,
            "--model",
            model,
            "--workers",
            w,
            "--max-usd",
            "0",
            "--max-searches",
            "0",
        ],
        ["harvest", "--workers", fw],
        ["fetch", "--workers", fw],
        list(verify),
        ["probe-missing", "--sample", batch, "--workers", fw],
        ["fetch", "--workers", fw],
        list(verify),
        [
            "retry-gpt",
            "--sample",
            batch,
            "--model",
            retry_model,
            "--workers",
            w,
            "--max-usd",
            "0",
            "--max-searches",
            "0",
        ],
        ["harvest", "--workers", fw],
        ["fetch", "--workers", fw],
        list(verify),
        ["summary", "--sample", batch],
    ]


def run_overnight(args: argparse.Namespace) -> int:
    """Whole collection for a sample: preflight, a canary batch with checks, then the rest.

    Steps per batch: discover, harvest, fetch, verify, probe-missing, fetch,
    verify, a targeted retry search, harvest, fetch, verify, summary. A step
    that a guard stops ends the run. The canary must show working model calls
    and reports found before the full sample starts; when every company has
    already been searched (a resumed run), there is no canary. Steps skip
    recorded work, so a resumed run picks up where the last one stopped.
    Side effects: everything the steps do; a run log.
    """
    log = RECORDS / f"run_{args.sample}_timing.log"
    start = _now()
    models = sorted({args.model, args.retry_model})
    if _step(["preflight", "--models", *models], log) != 0:
        print("overnight: preflight failed; nothing run")
        return 1
    ids = _sample_ids(args.sample)
    batches = []
    canary_ids = get_canary_ids(ids, read_jsonl(MODEL_CALLS), args.canary) if args.canary else []
    if args.canary and not canary_ids:
        print("overnight: every company already searched; no canary needed", flush=True)
    if canary_ids:
        canary = f"{args.sample}_canary"
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["company_id", "name", "sector"])
        frame = _frame()
        for cid in canary_ids:
            w.writerow([cid, frame[cid].name, frame[cid].sector])
        write_atomic(RECORDS / f"sample_{canary}.csv", buf.getvalue().encode("utf-8"))
        batches.append(canary)
    batches.append(args.sample)
    for batch in batches:

        def budget() -> str:
            return f"{max(0.0, args.max_usd - _spent_since(start)):.2f}"

        plan = get_overnight_plan(
            batch,
            args.model,
            args.retry_model,
            args.workers,
            args.fetch_workers,
            args.verify_workers,
        )
        for argv in plan:
            if "--max-searches" in argv:
                left = max(0, args.max_searches - _searches_since(start))
                argv[argv.index("--max-searches") + 1] = str(left)
                if left <= 0:
                    print("overnight: web-search cap used up; stopping")
                    return GUARD_STOP
            if "--max-usd" in argv:
                argv[argv.index("--max-usd") + 1] = budget()
                if float(argv[argv.index("--max-usd") + 1]) <= 0:
                    print("overnight: budget used up; stopping")
                    return GUARD_STOP
            code = _step(argv, log)
            if code != 0:
                print(f"overnight: step {argv[0]} ended with {code}; stopping")
                return code
        if batch.endswith("_canary"):
            summ = json.loads((RECORDS / f"summary_{batch}.json").read_text(encoding="utf-8"))
            ok, msg = get_canary_ok(summ)
            print(f"canary: {msg}", flush=True)
            if not ok:
                print("overnight: canary failed its checks; full run not started")
                return 2
    print(f"overnight: done; {_spent_since(start):.2f} USD in tokens")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="command", required=True)
    f = sub.add_parser("frame")
    f.add_argument("--extractor-root", required=True)
    f.set_defaults(func=run_frame)
    s = sub.add_parser("sample")
    s.add_argument("--name", required=True)
    s.add_argument("--size", type=int, default=0)
    s.add_argument("--seed", type=int, required=True)
    s.add_argument("--mode", choices=["stratified", "sp500_all"], default="stratified")
    s.set_defaults(func=run_sample)
    d = sub.add_parser("discover-gpt")
    d.add_argument("--sample", required=True)
    d.add_argument("--model", default="gpt-6.1-terra")
    d.add_argument("--workers", type=int, default=4)
    d.add_argument("--first-year", type=int, default=2015)
    d.add_argument("--last-year", type=int, default=2025)
    d.add_argument("--max-usd", type=float, required=True)
    d.add_argument("--max-searches", type=int, default=None)
    d.set_defaults(func=run_discover_gpt)
    a = sub.add_parser("add-candidates")
    a.add_argument("--file", required=True)
    a.add_argument("--found-by", required=True, choices=["claude_search", "dataset_link", "known"])
    a.set_defaults(func=run_add_candidates)
    h = sub.add_parser("harvest")
    h.add_argument("--workers", type=int, default=6)
    h.add_argument("--delay", type=float, default=1.0)
    h.set_defaults(func=run_harvest)
    p = sub.add_parser("probe")
    p.add_argument("--extractor-root", default=None)
    p.add_argument("--steps", type=int, default=1)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--delay", type=float, default=1.0)
    p.set_defaults(func=run_probe)
    g = sub.add_parser("fetch")
    g.add_argument("--workers", type=int, default=8)
    g.add_argument("--delay", type=float, default=1.0)
    g.add_argument("--min-free-gb", type=float, default=25.0)
    g.set_defaults(func=run_fetch)
    v = sub.add_parser("verify")
    v.add_argument("--model", default="gpt-6.1-terra")
    v.add_argument("--workers", type=int, default=8)
    v.add_argument("--extract-workers", type=int, default=6)
    v.add_argument("--max-usd", type=float, required=True)
    v.set_defaults(func=run_verify)
    r = sub.add_parser("retry-gpt")
    r.add_argument("--sample", required=True)
    r.add_argument("--model", default="gpt-6.1-terra")
    r.add_argument("--min-missing", type=int, default=2)
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--max-usd", type=float, required=True)
    r.add_argument("--max-searches", type=int, default=None)
    r.add_argument("--first-year", type=int, default=2015)
    r.add_argument("--last-year", type=int, default=2025)
    r.set_defaults(func=run_retry_gpt)
    pm = sub.add_parser("probe-missing")
    pm.add_argument("--sample", required=True)
    pm.add_argument("--workers", type=int, default=8)
    pm.add_argument("--delay", type=float, default=1.0)
    pm.add_argument("--per-year", type=int, default=3)
    pm.add_argument("--first-year", type=int, default=2015)
    pm.add_argument("--last-year", type=int, default=2025)
    pm.set_defaults(func=run_probe_missing)
    rr = sub.add_parser("rr-list")
    rr.add_argument("--sample", required=True)
    rr.add_argument("--first-year", type=int, default=2015)
    rr.add_argument("--last-year", type=int, default=2025)
    rr.set_defaults(func=run_rr_list)
    il = sub.add_parser("import-local")
    il.add_argument("--folder", required=True)
    il.add_argument("--list", required=True)
    il.add_argument("--overrides", default=None)
    il.set_defaults(func=run_import_local)
    pf = sub.add_parser("preflight")
    pf.add_argument("--models", nargs="+", default=["gpt-6.1-terra", "gpt-6.2-sol"])
    pf.add_argument("--min-free-gb", type=float, default=40.0)
    pf.set_defaults(func=run_preflight)
    on = sub.add_parser("overnight")
    on.add_argument("--sample", required=True)
    on.add_argument("--canary", type=int, default=10)
    on.add_argument("--max-usd", type=float, required=True)
    on.add_argument("--max-searches", type=int, required=True)
    on.add_argument("--model", default="gpt-6.1-terra")
    on.add_argument("--retry-model", default="gpt-6.1-terra")
    on.add_argument("--workers", type=int, default=8)
    on.add_argument("--fetch-workers", type=int, default=16)
    on.add_argument("--verify-workers", type=int, default=16)
    on.set_defaults(func=run_overnight)
    m = sub.add_parser("summary")
    m.add_argument("--sample", default=None)
    m.add_argument("--first-year", type=int, default=2015)
    m.add_argument("--last-year", type=int, default=2025)
    m.set_defaults(func=run_summary)
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
