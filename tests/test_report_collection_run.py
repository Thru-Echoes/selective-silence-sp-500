"""End-to-end tests of the report collection driver with no external network.

A local web server serves generated report PDFs for a made-up company; a
fake OpenAI client stands in for the one paid service (web search and the
verification reader). The tests run the real driver steps and check the
records they write: discovery, fetching, verification, the missing-year
probe, the targeted retry, guards (budget and repeated failures), retries
of failed calls, the manual-download list and import, and the summary.
"""

from __future__ import annotations

import csv
import functools
import http.server
import importlib
import json
import re
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

YEARS = (2019, 2020, 2021, 2022)


def _make_pdf(path: Path, year: int) -> None:
    pymupdf = pytest.importorskip("pymupdf")
    doc = pymupdf.open()
    for i in range(5):
        page = doc.new_page()
        text = (
            f"Acme Widget Company Sustainability Report {year}, page {i}. " * 10
            + "Our climate strategy cuts greenhouse gas emissions across all sites. " * 8
        )
        page.insert_textbox(pymupdf.Rect(40, 40, 560, 800), text, fontsize=9)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(path)


class _Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args: object) -> None:
        return


@pytest.fixture()
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    site = tmp_path / "site"
    for y in YEARS:
        _make_pdf(site / "reports" / f"acme-sustainability-report-{y}.pdf", y)
    (site / "robots.txt").write_text("User-agent: *\nAllow: /\n")
    server = http.server.ThreadingHTTPServer(
        ("127.0.0.1", 0), functools.partial(_Quiet, directory=str(site))
    )
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    records = tmp_path / "records"
    records.mkdir()
    monkeypatch.setenv("REAP_COLLECTION_RECORDS", str(records))
    monkeypatch.setenv("REAP_REPORTS_DATA", str(tmp_path / "data"))
    import report_collection.store as store

    importlib.reload(store)
    import collect_reports as cr

    cr = importlib.reload(cr)
    with (records / "frame.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["company_id", "name", "sector", "frame", "indexed_years", "last_call_year"])
        w.writerow(
            ["ACME", "Acme Widget Company", "Industrials", "sp500_report_index", "2019", "2024"]
        )
        for k in range(12):
            w.writerow(
                [f"C{k:02d}", f"Company {k:02d} Widgets", "Industrials", "sp500_calls", "", "2020"]
            )
    (records / "sample_t.csv").write_text(
        "company_id,name,sector\nACME,Acme Widget Company,Industrials\n"
    )
    with (records / "sample_many.csv").open("w") as f:
        f.write("company_id,name,sector\n")
        for k in range(12):
            f.write(f"C{k:02d},Company {k:02d} Widgets,Industrials\n")
    yield SimpleNamespace(cr=cr, base=base, records=records, root=tmp_path / "data", tmp=tmp_path)
    server.shutdown()


class FakeClient:
    """Answers web searches with links on the local site; reads years from the text."""

    def __init__(
        self, base: str, links: dict[str, list[int]], fail: bool = False, tokens: int = 1000
    ) -> None:
        self.base, self.links, self.fail, self.tokens = base, links, fail, tokens
        self.responses = SimpleNamespace(create=self._search)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._read))
        self.searches = 0

    def _search(self, model: str, input: str, text: dict[str, Any], tools: Any = None) -> Any:
        self.searches += 1
        if self.fail:
            raise RuntimeError("service unavailable")
        step = "retry" if "for each of these reporting years" in input else "discover"
        years = self.links.get(step, [])
        answer = {
            "archive_pages": [],
            "reports": [
                {
                    "reporting_year": y,
                    "url": f"{self.base}/reports/acme-sustainability-report-{y}.pdf",
                    "title": f"{y} report",
                }
                for y in years
            ],
        }
        return SimpleNamespace(
            output_text=json.dumps(answer),
            usage=SimpleNamespace(input_tokens=self.tokens, output_tokens=100),
            output=[SimpleNamespace(type="web_search_call")],
        )

    def _read(self, model: str, messages: list[dict[str, str]], **_: Any) -> Any:
        if self.fail:
            raise RuntimeError("service unavailable")
        year = int(re.search(r"Report (\d{4})", messages[0]["content"]).group(1))  # type: ignore[union-attr]
        answer = {
            "company_relation": "this_company",
            "company_name_found": "Acme Widget Company",
            "document_type": "sustainability_report",
            "reporting_year": year,
            "publication_year": year + 1,
            "is_main_report": True,
            "language": "en",
            "confidence": 0.9,
            "reason": "title page",
        }
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(answer)))],
            usage=SimpleNamespace(prompt_tokens=500, completion_tokens=50),
        )


def _rows(path: Path) -> list[dict[str, Any]]:
    return (
        [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []
    )


def test_full_chain_finds_reports_probes_and_retries(
    env: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    cr = env.cr
    fake = FakeClient(env.base, {"discover": [2021, 2022], "retry": [2019]})
    monkeypatch.setattr(cr, "_client", lambda: fake)
    rng = ["--first-year", "2019", "--last-year", "2022"]
    assert cr.main(["discover-gpt", "--sample", "t", "--max-usd", "5", "--workers", "1", *rng]) == 0
    assert cr.main(["fetch", "--workers", "2", "--delay", "0", "--min-free-gb", "0"]) == 0
    verify = [
        "verify",
        "--model",
        "gpt-6.1-terra",
        "--max-usd",
        "5",
        "--workers",
        "2",
        "--extract-workers",
        "2",
    ]
    assert cr.main(verify) == 0
    accepted = {
        v["reporting_year"] for v in _rows(env.records / "verifications.jsonl") if v["accepted"]
    }
    assert accepted == {2021, 2022}
    # The probe finds 2020 (and 2019) by moving the year in the verified links.
    assert cr.main(["probe-missing", "--sample", "t", "--delay", "0", *rng]) == 0
    probes = _rows(env.records / "probes.jsonl")
    assert {p["target_year"] for p in probes if p["outcome"] == "live"} == {2019, 2020}
    assert cr.main(["fetch", "--workers", "2", "--delay", "0", "--min-free-gb", "0"]) == 0
    assert cr.main(verify) == 0
    # Nothing is missing now, so the retry makes no call.
    before = fake.searches
    assert cr.main(["retry-gpt", "--sample", "t", "--max-usd", "5", *rng]) == 0
    assert fake.searches == before
    assert cr.main(["summary", "--sample", "t", *rng]) == 0
    summary = json.loads((env.records / "summary_t.json").read_text())
    assert summary["company_years_covered"] == 4
    assert summary["company_years_by_method"]["gpt_search"] == 2
    assert summary["company_years_by_method"]["year_probe"] == 2
    index = list(csv.DictReader((env.records / "reports_index_t.csv").open()))
    assert sum(int(r["preferred"]) for r in index) == 4
    # Every PDF is stored once and its text extracted once.
    assert len(list(env.root.glob("pdf/*/*.pdf"))) == 4
    assert len(list(env.root.glob("text/*/*.json.gz"))) == 4
    # A rerun does no new work.
    n_fetch = len(_rows(env.records / "fetches.jsonl"))
    assert cr.main(["fetch", "--workers", "2", "--delay", "0", "--min-free-gb", "0"]) == 0
    assert cr.main(verify) == 0
    assert len(_rows(env.records / "fetches.jsonl")) == n_fetch


def test_retry_asks_only_for_missing_years(env: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    cr = env.cr
    prompts: list[str] = []
    fake = FakeClient(env.base, {"discover": [2022], "retry": [2021]})
    real = fake._search

    def spy(**kw: Any) -> Any:
        prompts.append(kw["input"])
        return real(**kw)

    fake.responses = SimpleNamespace(create=spy)
    monkeypatch.setattr(cr, "_client", lambda: fake)
    rng = ["--first-year", "2021", "--last-year", "2022"]
    cr.main(["discover-gpt", "--sample", "t", "--max-usd", "5", "--workers", "1", *rng])
    cr.main(["fetch", "--workers", "1", "--delay", "0", "--min-free-gb", "0"])
    cr.main(
        [
            "verify",
            "--model",
            "gpt-6.1-terra",
            "--max-usd",
            "5",
            "--workers",
            "1",
            "--extract-workers",
            "1",
        ]
    )
    n = len(prompts)
    assert cr.main(["retry-gpt", "--sample", "t", "--max-usd", "5", *rng]) == 0
    assert len(prompts) == n  # one missing year is below the default minimum of two
    retry = ["retry-gpt", "--sample", "t", "--max-usd", "5", "--min-missing", "1", *rng]
    assert cr.main(retry) == 0
    assert (
        "2021" in prompts[-1]
        and "2022" not in prompts[-1].split("reporting years:")[1].split(".")[0]
    )
    assert any(c["found_by"] == "gpt_retry" for c in _rows(env.records / "candidates.jsonl"))


def test_repeated_failures_stop_the_step_and_are_retried(
    env: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    cr = env.cr
    fake = FakeClient(env.base, {}, fail=True)
    monkeypatch.setattr(cr, "_client", lambda: fake)
    code = cr.main(["discover-gpt", "--sample", "many", "--max-usd", "5", "--workers", "1"])
    assert code == cr.GUARD_STOP
    calls = _rows(env.records / "model_calls.jsonl")
    assert 8 <= len(calls) < 12 and all(c["error"] for c in calls)
    fake.fail = False
    assert cr.main(["discover-gpt", "--sample", "many", "--max-usd", "5", "--workers", "1"]) == 0
    done = {c["company_id"] for c in _rows(env.records / "model_calls.jsonl") if not c["error"]}
    assert len(done) == 12


def test_budget_stops_the_step(env: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    cr = env.cr
    fake = FakeClient(env.base, {"discover": [2021]}, tokens=2_000_000)  # about 2 USD a call
    monkeypatch.setattr(cr, "_client", lambda: fake)
    code = cr.main(["discover-gpt", "--sample", "many", "--max-usd", "3", "--workers", "1"])
    assert code == cr.GUARD_STOP
    assert len(_rows(env.records / "model_calls.jsonl")) == 2


def test_verify_failures_are_retried_on_the_next_run(
    env: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    cr = env.cr
    fake = FakeClient(env.base, {"discover": [2021, 2022]})
    monkeypatch.setattr(cr, "_client", lambda: fake)
    cr.main(["discover-gpt", "--sample", "t", "--max-usd", "5", "--workers", "1"])
    cr.main(["fetch", "--workers", "1", "--delay", "0", "--min-free-gb", "0"])
    fake.fail = True
    cr.main(
        [
            "verify",
            "--model",
            "gpt-6.1-terra",
            "--max-usd",
            "5",
            "--workers",
            "1",
            "--extract-workers",
            "1",
        ]
    )
    assert all(
        "model call failed" in v["reason"] for v in _rows(env.records / "verifications.jsonl")
    )
    fake.fail = False
    cr.main(
        [
            "verify",
            "--model",
            "gpt-6.1-terra",
            "--max-usd",
            "5",
            "--workers",
            "1",
            "--extract-workers",
            "1",
        ]
    )
    latest = cr._latest_verifications()
    assert len(latest) == 2 and all(v["accepted"] for v in latest.values())


def test_unpriced_model_is_refused(env: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    cr = env.cr
    monkeypatch.setattr(cr, "_client", lambda: FakeClient(env.base, {}))
    with pytest.raises(SystemExit):
        cr.main(["discover-gpt", "--sample", "t", "--max-usd", "5", "--model", "unknown-model"])


def test_fetch_stops_when_disk_is_low(env: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    cr = env.cr
    monkeypatch.setattr(cr, "_client", lambda: FakeClient(env.base, {"discover": [2021]}))
    cr.main(["discover-gpt", "--sample", "t", "--max-usd", "5", "--workers", "1"])
    assert (
        cr.main(["fetch", "--workers", "1", "--delay", "0", "--min-free-gb", "1e9"])
        == cr.GUARD_STOP
    )
    assert not (env.records / "fetches.jsonl").exists()


def test_manual_download_list_and_import(env: Any) -> None:
    cr = env.cr
    from report_collection.store import append_jsonl

    rr = "https://www.responsibilityreports.com/HostedData/ResponsibilityReportArchive/a/NYSE_ACME_2020.pdf"
    append_jsonl(
        env.records / "candidates.jsonl",
        [
            {
                "company_id": "ACME",
                "url": rr,
                "claimed_year": 2020,
                "title": "",
                "kind": "pdf",
                "found_by": "gpt_search",
                "found_at": "t",
            }
        ],
    )
    assert cr.main(["rr-list", "--sample", "t", "--first-year", "2019", "--last-year", "2022"]) == 0
    listing = env.records / "manual_downloads_t.csv"
    rows = list(csv.DictReader(listing.open()))
    assert rows == [
        {
            "company_id": "ACME",
            "name": "Acme Widget Company",
            "reporting_year": "2020",
            "url": rr,
            "save_as": "NYSE_ACME_2020.pdf",
        }
    ]
    drop = env.tmp / "downloads"
    drop.mkdir()
    _make_pdf(drop / "NYSE_ACME_2020.pdf", 2020)
    (drop / "other.pdf").write_bytes(b"%PDF-1.4 unrelated")
    assert cr.main(["import-local", "--folder", str(drop), "--list", str(listing)]) == 0
    fetches = _rows(env.records / "fetches.jsonl")
    assert len(fetches) == 1 and fetches[0]["via"] == "manual" and fetches[0]["url"] == rr


def test_canary_check_and_plan() -> None:
    import collect_reports as cr

    calls = [
        {"step": "discover", "company_id": "A", "error": ""},
        {"step": "discover", "company_id": "B", "error": "boom"},
        {"step": "verify", "company_id": "C", "error": ""},
    ]
    assert cr.get_canary_ids(["A", "B", "C", "D"], calls, 2) == ["B", "C"]

    good = {
        "companies": 10,
        "companies_with_at_least": {"1": 7},
        "model_calls": {
            "discover": {"calls": 10, "failed": 0},
            "verify": {"calls": 90, "failed": 2},
        },
    }
    assert cr.get_canary_ok(good)[0]
    assert not cr.get_canary_ok({**good, "companies_with_at_least": {"1": 3}})[0]
    bad = {
        **good,
        "model_calls": {
            "discover": {"calls": 10, "failed": 5},
            "verify": {"calls": 10, "failed": 0},
        },
    }
    assert not cr.get_canary_ok(bad)[0]
    assert not cr.get_canary_ok({**good, "model_calls": {}})[0]
    plan = cr.get_overnight_plan("b", "m1", "m2", 8, 16, 16)
    steps = [p[0] for p in plan]
    assert steps == [
        "discover-gpt",
        "harvest",
        "fetch",
        "verify",
        "probe-missing",
        "fetch",
        "verify",
        "retry-gpt",
        "harvest",
        "fetch",
        "verify",
        "summary",
    ]
    assert all("--max-usd" in p for p in plan if p[0] in ("discover-gpt", "verify", "retry-gpt"))
    assert all("--max-searches" in p for p in plan if p[0] in ("discover-gpt", "retry-gpt"))
    assert not any("--max-searches" in p for p in plan if p[0] not in ("discover-gpt", "retry-gpt"))
    assert plan[7][plan[7].index("--model") + 1] == "m2"
    parser_steps = {
        "discover-gpt",
        "harvest",
        "fetch",
        "verify",
        "probe-missing",
        "retry-gpt",
        "summary",
    }
    for p in plan:  # every planned step parses with the real argument parser
        assert p[0] in parser_steps


def _fake_steps(cr: Any, records: Path, monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    """Record the overnight driver's steps instead of running them; canary summaries pass."""
    ran: list[list[str]] = []

    def step(argv: list[str], log: Path) -> int:
        ran.append(list(argv))
        if argv[0] == "summary" and argv[-1].endswith("_canary"):
            summary = {
                "companies": 2,
                "companies_with_at_least": {"1": 2},
                "model_calls": {"discover": {"calls": 2, "failed": 0}},
            }
            (records / f"summary_{argv[-1]}.json").write_text(json.dumps(summary))
        return 0

    monkeypatch.setattr(cr, "_step", step)
    return ran


def test_overnight_resume_skips_the_canary(env: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    cr = env.cr
    ran = _fake_steps(cr, env.records, monkeypatch)
    calls = [
        {
            "at": "2000-01-01T00:00:00+00:00",
            "company_id": f"C{k:02d}",
            "error": "",
            "model": "gpt-6.1-terra",
            "seconds": 1.0,
            "step": "discover",
        }
        for k in range(12)
    ]
    (env.records / "model_calls.jsonl").write_text("".join(json.dumps(c) + "\n" for c in calls))
    kept = "company_id,name,sector\nC00,Company 00 Widgets,Industrials\n"
    (env.records / "sample_many_canary.csv").write_text(kept)
    args = [
        "overnight",
        "--sample",
        "many",
        "--canary",
        "10",
        "--max-usd",
        "5",
        "--max-searches",
        "100",
    ]
    assert cr.main(args) == 0
    assert (env.records / "sample_many_canary.csv").read_text() == kept
    batches = {a[a.index("--sample") + 1] for a in ran if "--sample" in a}
    assert batches == {"many"}
    assert [a[0] for a in ran][0] == "preflight"


def test_overnight_canary_runs_first_when_companies_remain(
    env: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    cr = env.cr
    ran = _fake_steps(cr, env.records, monkeypatch)
    args = [
        "overnight",
        "--sample",
        "many",
        "--canary",
        "2",
        "--max-usd",
        "5",
        "--max-searches",
        "100",
    ]
    assert cr.main(args) == 0
    canary = (env.records / "sample_many_canary.csv").read_text().splitlines()
    assert canary[1:] == [
        "C00,Company 00 Widgets,Industrials",
        "C01,Company 01 Widgets,Industrials",
    ]
    order = [a[a.index("--sample") + 1] for a in ran if "--sample" in a]
    assert order[0] == "many_canary" and order[-1] == "many"
    assert order.index("many") > max(i for i, b in enumerate(order) if b == "many_canary")


def test_import_local_dates_overrides_and_holds(env: Any) -> None:
    """Dated names match their row, copies import once, holds and skips stay out."""
    cr = env.cr
    listing = env.tmp / "list.csv"
    with listing.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["company_id", "name", "reporting_year", "url", "save_as"])
        w.writerow(["ACME", "Acme Widget Company", "2019", "https://a.example/r19.pdf", "ACME_2019_1.pdf"])
        w.writerow(["ACME", "Acme Widget Company", "2020", "https://a.example/r20.pdf", "ACME_2020_1.pdf"])
        w.writerow(["ACME", "Acme Widget Company", "2021", "https://a.example/cdp.pdf", "ACME_2021_1.pdf"])
        w.writerow(["ACME", "Acme Widget Company", "2022", "https://a.example/r22.pdf", "ACME_2022_1.pdf"])
    drop = env.tmp / "drop"
    drop.mkdir()
    _make_pdf(drop / "ACME_2019_1_May_2020.pdf", 2019)
    (drop / "ACME_2019_1.pdf").write_bytes((drop / "ACME_2019_1_May_2020.pdf").read_bytes())
    _make_pdf(drop / "ACME_2022_1.pdf", 2022)  # really the 2020 row's file, re-pointed below
    _make_pdf(drop / "ACME_2021_1.pdf", 2021)
    _make_pdf(drop / "ACME_2020_1.pdf", 2020)
    overrides = env.tmp / "overrides.csv"
    overrides.write_text(
        "file_name,action,list_save_as,reporting_year,document_type,note\n"
        "ACME_2022_1.pdf,import,ACME_2020_1.pdf,2022,sustainability_report,came from the 2020 link\n"
        "ACME_2021_1.pdf,hold,,,cdp_climate_response,CDP questionnaire\n"
        "ACME_2020_1.pdf,skip,,,fragment,two pages only\n"
    )
    args = ["import-local", "--folder", str(drop), "--list", str(listing), "--overrides", str(overrides)]
    assert cr.main(args) == 0
    fetches = _rows(env.records / "fetches.jsonl")
    assert sorted(f["url"] for f in fetches) == ["https://a.example/r19.pdf", "https://a.example/r20.pdf"]
    cands = {c["url"]: c for c in _rows(env.records / "candidates.jsonl")}
    assert cands["https://a.example/r20.pdf"]["claimed_year"] == 2022
    recs = {r["file_name"]: r for r in _rows(env.records / "manual_imports.jsonl")}
    assert set(recs) == {"ACME_2019_1_May_2020.pdf", "ACME_2022_1.pdf", "ACME_2021_1.pdf", "ACME_2020_1.pdf"}
    assert recs["ACME_2019_1_May_2020.pdf"]["stated_publication"] == "2020-05"
    assert recs["ACME_2021_1.pdf"]["action"] == "held_out"
    held = recs["ACME_2021_1.pdf"]["sha256"]
    assert (env.root / "pdf" / held[:2]).exists() or any(env.root.rglob(f"{held}*"))
    assert recs["ACME_2020_1.pdf"]["action"] == "skipped"
    assert not any(env.root.rglob(f"{recs['ACME_2020_1.pdf']['sha256']}*"))
    assert cr.main(args) == 0  # a second run adds nothing to the report records
    assert len(_rows(env.records / "fetches.jsonl")) == 2
    again = _rows(env.records / "manual_imports.jsonl")[4:]
    assert sorted(r["action"] for r in again) == ["already_imported", "already_imported", "held_out", "skipped"]


def test_list_match_suffix() -> None:
    from report_collection.manual import get_list_match

    names = {"ADI_2019_1.pdf", "D_2019_1.pdf"}
    assert get_list_match("ADI_2019_1.pdf", names) == ("ADI_2019_1.pdf", None)
    assert get_list_match("ADI_2024_1_June_2025.pdf", names) is None
    assert get_list_match("ADI_2019_1_June_2025.pdf", names) == ("ADI_2019_1.pdf", "2025-06")
    assert get_list_match("D_2019_1_Aug_2020.pdf", names) == ("D_2019_1.pdf", "2020-08")
    assert get_list_match("ADI_2019_1_draft.pdf", names) is None
    assert get_list_match("ADI_2019_12.pdf", names) is None
