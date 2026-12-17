"""Tests of the report collection review: its rules, and a run on the committed records.

The end-to-end test copies the committed S&P 500 records to a temporary
folder, runs the review there without the call datasets, and checks its
counts against the collection's own summary, which is computed by different
code.
"""

from __future__ import annotations

import json
import shutil
import sys
from datetime import date
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import review_report_collection as rr  # noqa: E402

RECORDS = (
    Path(__file__).resolve().parents[1]
    / "results"
    / "corporate_presidential"
    / "source_updates"
    / "report_collection"
)


def test_terms() -> None:
    assert [rr.get_term_of_year(y) for y in (2016, 2017, 2020, 2021, 2024, 2025)] == [
        "obama",
        "trump1",
        "trump1",
        "biden",
        "biden",
        "trump2",
    ]
    assert rr.get_term_of_year(2012) == "before_window"
    assert rr.get_term_of_date(date(2013, 1, 19)) == "before_window"
    assert rr.get_term_of_date(date(2013, 1, 20)) == "obama"
    assert rr.get_term_of_date(date(2017, 1, 19)) == "obama"
    assert rr.get_term_of_date(date(2017, 1, 20)) == "trump1"
    assert rr.get_term_of_date(date(2025, 1, 20)) == "trump2"


def test_link_year_and_upload_month() -> None:
    raw = "https://web.archive.org/web/2019id_/https://x.com/uploads/2018/05/report-2017.pdf"
    assert rr.get_link_year(raw) == 2017
    assert rr.get_upload_month(raw) == "2018-05"
    assert rr.get_link_year("https://x.com/report.pdf") is None
    assert rr.get_upload_month("https://x.com/2018/report.pdf") is None


def test_name_family() -> None:
    a = rr.get_name_family("https://x.com/Apple_Environmental_Progress_Report_2023.pdf")
    b = rr.get_name_family("https://x.com/apple-environmental-progress-report-2019-final.pdf")
    assert a == b == "apple environmental progress report"
    assert rr.get_name_family("https://x.com/FY19-ESG-Report_v2.pdf") == "esg report"


def _verdict(**kw: object) -> dict[str, object]:
    base: dict[str, object] = {
        "reason": "",
        "pages": 40,
        "text_chars": 9000,
        "company_relation": "this_company",
        "host_matches": True,
        "name_hits": 9,
        "is_main_report": True,
        "document_type": "sustainability_report",
        "reporting_year": 2020,
        "confidence": 0.9,
        "publication_year": None,
    }
    return {**base, **kw}


def test_rejection_reason_follows_the_acceptance_rule() -> None:
    assert rr.get_rejection_reason(_verdict(reason="unreadable PDF", pages=0)) == "unreadable PDF"
    assert rr.get_rejection_reason(_verdict(pages=3)) == "too short or little text"
    assert rr.get_rejection_reason(_verdict(company_relation="other_company")) == (
        "another company's document"
    )
    assert (
        rr.get_rejection_reason(
            _verdict(company_relation="unclear", host_matches=False, name_hits=1)
        )
        == "company unclear"
    )
    assert rr.get_rejection_reason(_verdict(is_main_report=False)) == "not the main report"
    assert rr.get_rejection_reason(_verdict(document_type="sec_filing")) == "type sec_filing"
    assert rr.get_rejection_reason(_verdict(reporting_year=None)) == "no reporting year"
    assert rr.get_rejection_reason(_verdict(confidence=0.5)) == "low confidence"


def test_publication_year_and_ticker() -> None:
    assert rr.get_publication_year(_verdict()) == (2021, "assumed")
    assert rr.get_publication_year(_verdict(publication_year=2020)) == (2020, "stated")
    assert rr.get_ticker("brk-b") == "BRK.B" and rr.get_ticker(" bf/b ") == "BF.B"


def test_review_on_committed_records(tmp_path: Path) -> None:
    if not (RECORDS / "summary_sp500.json").is_file():
        pytest.skip("committed S&P 500 records not present")
    for name in (
        "sample_sp500.csv",
        "frame.csv",
        "verifications.jsonl",
        "fetches.jsonl",
        "candidates.jsonl",
    ):
        shutil.copy(RECORDS / name, tmp_path / name)
    assert rr.main(["--sample", "sp500", "--records", str(tmp_path), "--no-calls"]) == 0
    review = json.loads((tmp_path / "review" / "review_sp500.json").read_text())
    summary = json.loads((RECORDS / "summary_sp500.json").read_text())
    assert review["companies"] == summary["companies"]
    assert review["company_years_covered"] == summary["company_years_covered"]
    assert review["accepted_reports_in_range"] == summary["accepted_reports_in_range"]
    by_term = review["companies_by_term_publication_year"]
    assert by_term["trump1_biden_trump2"] <= min(
        by_term["trump1"], by_term["biden"], by_term["trump2"]
    )
    assert sum(review["publication_year_basis"].values()) == review["accepted_reports_in_range"]
    assert (
        sum(review["reporting_year_minus_link_year"].values())
        == (review["accepted_reports_in_range"])
    )
    leads = (tmp_path / "review" / "unfetched_leads_sp500.csv").read_text().splitlines()
    unfetched = review["missing_company_years_with_unfetched_lead"]
    assert len(leads) - 1 == unfetched["any_reason"]["links"]
    assert unfetched["any_reason"]["company_years"] <= sum(
        v["company_years"] for k, v in unfetched.items() if k != "any_reason"
    )
    assert "earnings_calls" not in review


def test_report_name_matching() -> None:
    import review_report_terms as rt

    assert rt.get_variants("Environmental Report / Environment Report (older)") == [
        "Environmental Report",
        "Environment Report",
    ]
    prompt = rt.get_discovery_prompt("NAME", "TICKER", 2015, 2025)
    assert rt.get_prompt_coverage("Corporate Responsibility Report", prompt) == "all"
    assert rt.get_prompt_coverage("Environmental Sustainability Report", prompt) == "some"
    assert rt.get_prompt_coverage("Stewardship Report", prompt) == "none"
    words = rt.get_link_words("https://x.com/Apple_EnvironmentalProgressReport_2023.pdf")
    assert rt.get_term_in_link("Environmental Progress Report", words)
    assert not rt.get_term_in_link("Environmental Report and Data", words)


def test_term_review_on_committed_records() -> None:
    path = RECORDS / "term_review" / "term_coverage_sp500.json"
    if not path.is_file():
        pytest.skip("term review not present")
    summary = json.loads(path.read_text())
    assert summary["name_groups"] == len(
        json.loads((RECORDS / "term_review" / "gpt_report_terms.json").read_text())["answer"][
            "terms"
        ]
    )
    groups = (
        summary["groups_named_in_a_search"]
        + len(summary["groups_not_named_but_found_in_collected_links"])
        + len(summary["groups_not_named_and_not_found"])
    )
    assert groups == summary["name_groups"]
    assert (
        summary["accepted_reports_whose_link_has_no_searched_word"] <= summary["accepted_reports"]
    )
