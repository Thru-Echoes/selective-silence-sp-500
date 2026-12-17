"""Tests for the source-data collectors: the DCPD page parser and the corporate census.

The DCPD parser is checked on a synthetic page with the same structure as a
GovInfo text page (made-up names). The census is checked end to end on a PDF
generated in the test, so the real PyMuPDF reading path runs.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import sys
from datetime import date
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from source_data.dcpd import (  # noqa: E402
    get_dcpd_document,
    get_doc_type,
    get_package_ids,
    get_package_url,
)

PAGE = """<html><body>
<p class="s1">Administration of Alex Example, 2026</p>
<h1>Remarks on Clean Energy Investment in Springfield</h1>
<p class="s1">March 3, 2026</p>
<p>Thank you all. Today we are announcing new solar capacity and a plan to cut</p>
<p>emissions across the region.</p>
<p>The grid will be stronger. Thank you.</p>
<p>N OTE : The President spoke at 2 p.m. at the Springfield plant.</p>
<p>Categories: Addresses and Remarks : Springfield, clean energy investment .</p>
<p>Locations: Springfield.</p>
<p>Subjects: Energy, alternative and renewable sources; Electricity grid .</p>
<p>DCPD Number: DCPD202600001.</p>
</body></html>"""


def test_dcpd_page_parses_fields_and_rejoins_page_breaks() -> None:
    doc = get_dcpd_document(PAGE, "DCPD-202600001")
    assert doc.title == "Remarks on Clean Energy Investment in Springfield"
    assert doc.doc_date == date(2026, 3, 3)
    assert doc.administration == "Administration of Alex Example, 2026"
    assert doc.category_main == "Addresses and Remarks" and doc.doc_type == "spoken_remarks"
    assert doc.subjects == ["Energy, alternative and renewable sources", "Electricity grid"]
    # The first two body paragraphs were split by a page break and are rejoined.
    assert len(doc.paragraphs) == 2 and doc.paragraphs[0].endswith(
        "cut emissions across the region."
    )
    assert doc.note.startswith("The President spoke")
    assert doc.url == get_package_url("DCPD-202600001")


def test_dcpd_page_without_category_fails_closed() -> None:
    broken = PAGE.replace("Categories:", "Kategorien:")
    with pytest.raises(ValueError):
        get_dcpd_document(broken, "DCPD-202600001")
    with pytest.raises(ValueError):
        get_dcpd_document(PAGE.replace("March 3, 2026", "sometime"), "DCPD-202600001")


def test_sitemap_ids_and_doc_types() -> None:
    xml = (
        "<urlset><url><loc>https://www.govinfo.gov/app/details/DCPD-202600002</loc></url>"
        "<url><loc>https://www.govinfo.gov/app/details/DCPD-202600001</loc></url>"
        "<url><loc>https://www.govinfo.gov/app/details/DCPD-202600002</loc></url></urlset>"
    )
    assert get_package_ids(xml) == ["DCPD-202600001", "DCPD-202600002"]
    assert get_doc_type("Proclamations") == "proclamations"
    assert get_doc_type("Appointments and Nominations") is None


def test_census_ids_sides_and_counts_on_a_generated_pdf(tmp_path: Path) -> None:
    pymupdf = pytest.importorskip("pymupdf")
    from count_corporate_fulltext import ReportCount, _count_one, get_doc_id, get_side

    record_id = "acme-2025-report"
    doc_id = get_doc_id(record_id)
    assert doc_id == "cs-" + hashlib.sha1(record_id.encode()).hexdigest()[:10]
    assert get_side(doc_id, {doc_id}, set()) == "explore"
    assert get_side(doc_id, set(), {doc_id}) == "reserve"
    assert get_side(doc_id, set(), set()) in {"explore", "reserve"}

    climate = (
        "Our climate strategy sets a target to cut greenhouse gas emissions by half "
        "across operations, using renewable electricity and efficiency upgrades at every "
        "site, and we report progress each year against a science-based pathway."
    )
    other = (
        "Our people strategy invests in training, mentoring and fair pay for every "
        "employee, and we report progress each year on hiring, promotion and retention "
        "across all of our offices and stores."
    )
    # Each paragraph is over half the 250-word cap, so the chunking rule keeps
    # them as two passages: one climate passage, one with no keyword.
    climate, other = " ".join([climate] * 4), " ".join([other] * 4)
    pdf = pymupdf.open()
    for text in (climate, other):
        page = pdf.new_page()
        page.insert_textbox(pymupdf.Rect(50, 50, 550, 780), text, fontsize=10)
    path = tmp_path / "report.pdf"
    pdf.save(path)
    cache = tmp_path / "cache"
    cache.mkdir()
    row = _count_one(
        (record_id, doc_id, "acme", "Retail", 2025, str(path), False, "explore", str(cache))
    )
    result = ReportCount.model_validate(row)
    assert result.status == "ok" and result.pages == 2
    assert result.passages == 2 and result.kept == 1 and result.kept_two_ids == 1
    with gzip.open(cache / f"{record_id}.json.gz", "rt", encoding="utf-8") as f:
        assert len(json.load(f)["paragraphs"]) == 2
    missing = _count_one(
        (
            record_id,
            doc_id,
            "acme",
            "Retail",
            2025,
            str(tmp_path / "no.pdf"),
            False,
            "explore",
            str(cache),
        )
    )
    assert missing["status"] == "missing_pdf"


def test_dcpd_index_lines_inside_a_note_and_metadata_date() -> None:
    from source_data.dcpd import get_mods_date

    undated = (
        "<html><body><p>Administration of Alex Example, 2025</p>"
        "<h1>Joint Statement on Grid Cooperation</h1>"
        "<p>The two governments will build new transmission lines and storage.</p>"
        "<p>[Filed with the Office of the Federal Register, 9 a.m.] NOTE: Released in Springfield. "
        "Categories: Joint Statements : grid cooperation. Names: Example, Alex.</p>"
        "<p>Subjects: Electricity grid.</p><p>DCPD Number: DCPD202500002.</p></body></html>"
    )
    with pytest.raises(ValueError):
        get_dcpd_document(undated, "DCPD-202500002")
    mods = '<mods><dateIssued encoding="w3cdtf">2025-10-25</dateIssued></mods>'
    doc = get_dcpd_document(undated, "DCPD-202500002", get_mods_date(mods))
    assert doc.doc_date == date(2025, 10, 25)
    assert doc.category_main == "Joint Statements" and doc.doc_type is None
    assert doc.paragraphs == ["The two governments will build new transmission lines and storage."]
    assert doc.subjects == ["Electricity grid"]
    assert get_mods_date("<mods></mods>") is None


def test_report_kind_from_file_name() -> None:
    from audit_case_study_data import get_report_kind

    assert get_report_kind("2019-acme-sec-10k.pdf") == "sec_filing"
    assert get_report_kind("2018-acme-sec-20f.pdf") == "sec_filing"
    assert get_report_kind("Acme_Sustainability_Report_2021.pdf") == "report"
    assert get_report_kind("acme-2023-tcfd-report.pdf") == "report"
    assert get_report_kind("acme_2025.pdf") == "unclear"
