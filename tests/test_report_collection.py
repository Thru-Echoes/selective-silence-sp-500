"""Tests for the report collection: discovery parsing, harvesting, robots rules,
acceptance, and an end-to-end fetch and verification against a local web server
serving a generated PDF (no external network). Company names are made up.
"""

from __future__ import annotations

import functools
import http.server
import sys
import threading
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from report_collection.discover import (  # noqa: E402
    get_candidates_from_discovery,
    get_clean_url,
    get_next_year_urls,
    get_pdf_links,
)
from report_collection.fetch import (  # noqa: E402
    RobotsCache,
    fetch_pdf,
    get_robots_rules,
    get_session,
)
from report_collection.schemas import get_accepted  # noqa: E402
from report_collection.store import get_pdf_path, get_text_path  # noqa: E402
from report_collection.verify import (  # noqa: E402
    extract_pages,
    get_excerpt,
    get_host_matches,
    get_name_hits,
    get_name_tokens,
    get_pages_text,
    get_verification,
)


def test_discovery_answer_becomes_clean_candidates() -> None:
    answer = {
        "archive_pages": ["https://acme.example/esg/?utm_source=openai"],
        "reports": [
            {
                "reporting_year": 2021,
                "url": "https://acme.example/r/2021-esg.pdf?utm_source=openai",
                "title": "2021 ESG Report ([acme.example](https://acme.example/r/2021-esg.pdf))",
            },
            {"reporting_year": None, "url": "not a link", "title": "x"},
        ],
    }
    cands = get_candidates_from_discovery("ACME", answer, "gpt_search", "t")
    by_kind = {c.kind: c for c in cands}
    assert len(cands) == 2
    assert by_kind["page"].url == "https://acme.example/esg/"
    assert by_kind["pdf"].url == "https://acme.example/r/2021-esg.pdf"
    assert by_kind["pdf"].title == "2021 ESG Report" and by_kind["pdf"].claimed_year == 2021
    assert (
        get_clean_url("https://a.example/x.pdf?id=3&utm_medium=y#p2")
        == "https://a.example/x.pdf?id=3"
    )


def test_harvest_keeps_report_pdfs_only() -> None:
    html = (
        '<a href="/files/2019-sustainability-report.pdf">2019 report</a>'
        '<a href="menu.pdf">Lunch menu</a>'
        '<a href="https://cdn.example/docs/esg_data.pdf">ESG data</a>'
        '<a href="/about">About</a>'
    )
    links = dict(get_pdf_links(html, "https://acme.example/esg/"))
    assert set(links) == {
        "https://acme.example/files/2019-sustainability-report.pdf",
        "https://cdn.example/docs/esg_data.pdf",
    }


def test_next_year_guess_moves_every_year_forward() -> None:
    assert get_next_year_urls("https://a.example/2025/04/2024-Report.pdf") == [
        "https://a.example/2026/04/2025-Report.pdf"
    ]
    assert get_next_year_urls("https://a.example/report.pdf") == []


def test_robots_rules_follow_rfc_9309() -> None:
    text = (
        "User-agent: *\nDisallow: /HostedData/*.pdf\nAllow: /HostedData/open/\n\n"
        "User-agent: OtherBot\nDisallow: /\n"
    )
    rules = get_robots_rules(200, text)
    assert not rules.can_fetch("https://r.example/HostedData/Archive/x/ACME_2017.pdf")
    assert rules.can_fetch("https://r.example/Company/acme")
    assert rules.can_fetch("https://r.example/HostedData/open/file.html")
    assert get_robots_rules(404, "").can_fetch("https://r.example/anything.pdf")
    assert not get_robots_rules(503, "").can_fetch("https://r.example/anything.pdf")
    assert not get_robots_rules(None, "").can_fetch("https://r.example/")
    named = get_robots_rules(
        200, "User-agent: REAP-research\nDisallow: /private\n\nUser-agent: *\nDisallow: /\n"
    )
    assert named.can_fetch("https://r.example/public") and not named.can_fetch(
        "https://r.example/private/x"
    )


def test_acceptance_rule() -> None:
    ok = dict(
        pages=40,
        text_chars=9000,
        company_relation="this_company",
        host_matches=False,
        name_hits=0,
        document_type="esg_report",
        reporting_year=2022,
        is_main_report=True,
        confidence=0.9,
    )
    assert get_accepted(**ok)
    assert not get_accepted(**{**ok, "document_type": "sec_filing"})
    assert not get_accepted(**{**ok, "is_main_report": False})
    assert not get_accepted(**{**ok, "reporting_year": None})
    assert not get_accepted(**{**ok, "confidence": 0.4})
    assert not get_accepted(**{**ok, "pages": 2})
    assert not get_accepted(**{**ok, "text_chars": 500})
    assert not get_accepted(**{**ok, "company_relation": "other_company", "host_matches": True})
    unclear = {**ok, "company_relation": "unclear"}
    assert not get_accepted(**unclear)
    assert get_accepted(**{**unclear, "host_matches": True})
    assert get_accepted(**{**unclear, "name_hits": 3})
    assert get_name_tokens("The Acme Widget Company, Inc.") == ["acme", "widget"]
    assert get_host_matches("Acme Widget Company", "https://www.acmewidget.com/r.pdf")
    assert not get_host_matches("Acme Widget Company", "https://cdn.example/r.pdf")
    hits = get_name_hits("Acme Widget Company", ["acme widget news", "widget only", "ACME WIDGET"])
    assert hits == 2
    assert get_excerpt(["", "short", "x" * 50, "y" * 50], max_pages=1) == "x" * 50


def _make_pdf(path: Path, pages: int) -> None:
    pymupdf = pytest.importorskip("pymupdf")
    doc = pymupdf.open()
    for i in range(pages):
        page = doc.new_page()
        text = (
            f"Acme Widget Company 2022 Sustainability Report page {i}. " * 12
            + "Our climate strategy cuts greenhouse gas emissions across our sites. " * 6
        )
        page.insert_textbox(pymupdf.Rect(40, 40, 560, 800), text, fontsize=9)
    doc.save(path)


def test_fetch_and_verify_end_to_end(tmp_path: Path) -> None:
    site = tmp_path / "site"
    (site / "reports").mkdir(parents=True)
    (site / "blocked").mkdir()
    _make_pdf(site / "reports" / "2022-sustainability.pdf", 6)
    _make_pdf(site / "blocked" / "2021.pdf", 6)
    (site / "robots.txt").write_text("User-agent: *\nDisallow: /blocked/*.pdf\n")
    (site / "reports" / "moved.pdf").write_text("<html>not a pdf</html>")
    archive = tmp_path / "archive"
    archive.mkdir()
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(tmp_path))

    class Quiet(handler.func):  # type: ignore[misc, name-defined]
        def log_message(self, *args: object) -> None:
            return

    server = http.server.ThreadingHTTPServer(
        ("127.0.0.1", 0), functools.partial(Quiet, directory=str(tmp_path))
    )
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        session = get_session()
        robots = RobotsCache(session)
        root = tmp_path / "data"
        # robots.txt sits at the server root, which serves tmp_path; copy it there.
        (tmp_path / "robots.txt").write_text(
            (site / "robots.txt").read_text().replace("/blocked/", "/site/blocked/")
        )
        ok = fetch_pdf(
            session, robots, f"{base}/site/reports/2022-sustainability.pdf", root, delay=0
        )
        assert ok.status == "ok" and ok.via == "live" and ok.sha256
        assert get_pdf_path(root, ok.sha256).is_file()
        again = fetch_pdf(
            session, robots, f"{base}/site/reports/2022-sustainability.pdf", root, delay=0
        )
        assert again.sha256 == ok.sha256
        blocked = fetch_pdf(session, robots, f"{base}/site/blocked/2021.pdf", root, delay=0)
        assert blocked.status == "blocked_by_robots" and blocked.sha256 is None
        # An HTML page where a PDF was expected falls back to the archive copy.
        _make_pdf(archive / "copy.pdf", 5)
        fallback = fetch_pdf(
            session,
            robots,
            f"{base}/site/reports/moved.pdf",
            root,
            delay=0,
            wayback_prefix=f"{base}/archive/copy.pdf?u=",
        )
        assert fallback.status == "ok" and fallback.via == "wayback"
        pages = get_pages_text(get_pdf_path(root, ok.sha256), root, ok.sha256)
        assert len(pages) == 6 and get_text_path(root, ok.sha256).is_file()
        answer = {
            "company_relation": "unclear",
            "company_name_found": "",
            "document_type": "sustainability_report",
            "reporting_year": 2022,
            "publication_year": 2023,
            "is_main_report": True,
            "language": "en",
            "confidence": 0.95,
            "reason": "cover page",
        }
        url = f"{base}/site/reports/2022-sustainability.pdf"
        name = "Acme Widget Company"
        v = get_verification(ok.sha256, "ACME", name, url, pages, "test-model", answer)
        assert v.accepted and v.name_hits == 6 and v.reporting_year == 2022 and v.rule_version
        skipped = get_verification(ok.sha256, "ACME", name, url, pages[:2], "test-model", None, "x")
        assert not skipped.accepted and skipped.model == ""
        bad = root / "pdf" / "zz" / "zzbad.pdf"
        bad.parent.mkdir(parents=True, exist_ok=True)
        bad.write_bytes(b"%PDF-1.4 not really a pdf")
        good, err = extract_pages(bad, root, "zzbad")
        assert not good and err
    finally:
        server.shutdown()


def _strict_schema_problems(schema: dict[str, object], where: str = "") -> list[str]:
    """Objects whose 'required' list differs from their properties (OpenAI strict mode)."""
    problems: list[str] = []
    if schema.get("type") == "object":
        props = set(schema.get("properties", {}))  # type: ignore[arg-type]
        required = set(schema.get("required", []))  # type: ignore[arg-type]
        if props != required:
            problems.append(f"{where or 'root'}: {sorted(props ^ required)}")
        for key, sub in schema.get("properties", {}).items():  # type: ignore[union-attr]
            problems += _strict_schema_problems(sub, f"{where}.{key}")
    if schema.get("type") == "array" and isinstance(schema.get("items"), dict):
        problems += _strict_schema_problems(schema["items"], f"{where}[]")  # type: ignore[arg-type]
    return problems


def test_strict_schemas_require_every_property() -> None:
    from report_collection.discover import DISCOVERY_SCHEMA
    from report_collection.verify import VERIFY_SCHEMA

    assert _strict_schema_problems(DISCOVERY_SCHEMA) == []
    assert _strict_schema_problems(VERIFY_SCHEMA) == []


def test_mirrors_dropped_and_archive_links_made_raw() -> None:
    from report_collection.discover import get_wayback_raw, is_mirror

    assert is_mirror("https://www.sustainabilityreports.com/acme/2016/report")
    assert is_mirror("https://studylib.net/doc/1/acme-2015-csr-report")
    assert not is_mirror("https://www.acme.example/reports/2016.pdf")
    raw = "https://web.archive.org/web/20190101000000id_/https://acme.example/r/2018-esg.pdf"
    assert (
        get_wayback_raw(
            "https://web.archive.org/web/20190101000000/https://acme.example/r/2018-esg.pdf"
        )
        == raw
    )
    assert (
        get_wayback_raw(
            "https://web.archive.org/web/20190101000000im_/https://acme.example/r/2018-esg.pdf"
        )
        == raw
    )
    assert get_wayback_raw(raw) == raw
    assert (
        get_wayback_raw("https://acme.example/r/2018-esg.pdf")
        == "https://acme.example/r/2018-esg.pdf"
    )
    answer = {
        "archive_pages": ["https://www.sustainabilityreports.com/acme"],
        "reports": [
            {"reporting_year": 2016, "url": "https://paperzz.com/doc/1/acme-report", "title": "x"},
            {
                "reporting_year": 2017,
                "url": "https://web.archive.org/web/20180301000000/https://acme.example/2017-csr.pdf",
                "title": "y",
            },
        ],
    }
    cands = get_candidates_from_discovery("ACME", answer, "gpt_retry", "t")
    assert [c.url for c in cands] == [
        "https://web.archive.org/web/20180301000000id_/https://acme.example/2017-csr.pdf"
    ]
    html = (
        '<a href="https://web.archive.org/web/20170101000000/https://acme.example/2016-sustainability-report.pdf">2016</a>'
        '<a href="https://www.scribd.com/document/1/acme-2016-sustainability-report.pdf">copy</a>'
    )
    links = [
        u
        for u, _ in get_pdf_links(
            html, "https://web.archive.org/web/2017/https://acme.example/esg/"
        )
    ]
    assert links == [
        "https://web.archive.org/web/20170101000000id_/https://acme.example/2016-sustainability-report.pdf"
    ]


def test_search_cap_stops_a_step() -> None:
    from report_collection.guards import RunGuard

    g = RunGuard("gpt-6.1-terra", 100.0, max_searches=10)
    g.record(1000, 100, False, searches=6)
    assert g.stop_reason() is None
    g.record(1000, 100, False, searches=5)
    assert "web-search cap" in (g.stop_reason() or "")
    budget = RunGuard("gpt-6.1-terra", 0.001)  # one call costs 0.0015 USD
    budget.record(1000, 100, False)
    assert "budget" in (budget.stop_reason() or "")
    failing = RunGuard("gpt-6.1-terra", 100.0, max_consecutive_errors=3)
    for err in (True, True, False, True, True):
        failing.record(0, 0, err)
    assert failing.stop_reason() is None
    failing.record(0, 0, True)
    assert "in a row" in (failing.stop_reason() or "")
