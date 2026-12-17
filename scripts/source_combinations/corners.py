"""Four explore-side corner pools: owner (presidential, corporate) x mode (spoken, written).

EXPLORATORY. Corners:

- PS, presidential spoken: the cp-clean-v3 call-pilot pool's presidential
  passages (the president's own turns), kept when the v3 relevance label is
  climate, energy or both. Dates come from the Presidency Project file names.
- PW, presidential written: executive orders, proclamations, statements and
  letters from the Presidency Project tree (2013 to 2025) plus executive
  orders, proclamations, statements, memoranda, letters and notices from the
  GovInfo DCPD set after 2025-09-24. Explore side under cp-reserve-v1,
  ceremonial documents removed by cp-ceremonial-v1, passages cut by
  cp-chunk-v1 and kept when they match cp-keywords-v1.
- CS, calls: the same pool's call passages (100 explore-side companies),
  relevance climate, energy or both.
- CW, reports: read-allowed reports (company option) of the call companies,
  rough paragraphs from PDF page text, cp-chunk-v1, cp-keywords-v1.

Exports: ``CornerPassage``, ``get_term``, ``get_page_paragraphs``,
``get_spoken_rows``, ``get_app_written_rows``, ``get_dcpd_written_rows``,
``get_report_rows``.
"""

from __future__ import annotations

import gzip
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from label_discovery.passages import (
    ChunkingRule,
    get_keyword_matches,
    get_paragraphs,
    get_passages,
)
from label_discovery.sources import get_white_house_documents
from label_exploration.ceremonial import get_ceremonial_reason
from label_exploration.passages import RESERVE_SALT, get_reserve_value

CORNERS = ("PS", "PW", "CS", "CW")
RELEVANT = frozenset({"climate", "energy", "both"})
APP_WRITTEN_TYPES = frozenset({"executive_orders", "proclamations", "statements", "letters"})
DCPD_WRITTEN = {
    "Executive Orders": "executive_orders",
    "Proclamations": "proclamations",
    "Statements by the President": "statements",
    "Communications to Federal Agencies": "memoranda",
    "Letters and Messages": "letters",
    "Communications to Congress": "letters",
    "Notices": "notices",
}
DCPD_AFTER = "2025-09-24"  # the Presidency Project tree ends here (dcpd_presidential census)
RULE = ChunkingRule()
_LIGATURES = (("ﬁ ", "fi"), ("ﬂ ", "fl"), ("ﬁ", "fi"), ("ﬂ", "fl"))
_SENTENCE_END = re.compile(r"[.!?]['\")”]?$")


class CornerPassage(BaseModel):
    """One passage of one corner, with the metadata the probes and samples use."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    corner: str = Field(..., description="PS, PW, CS or CW.")
    id: str = Field(..., description="Stable passage id; the document key precedes the last '|' parts.")
    owner: str = Field(..., description="'president' or the company unit.")
    genre: str = Field(..., description="Document type (spoken_remarks, executive_orders, earnings_call, ...).")
    stratum: str = Field(..., description="Turn type for calls, administration for presidential, 'report'.")
    date: str = Field(..., description="ISO date, or '' for reports (report year only).")
    year: int = Field(..., description="Calendar year, or report year for reports.")
    term: str = Field(..., description="Presidential term label, or report_year_<y> for reports.")
    relevance: str = Field(..., description="v3 relevance label for spoken corners, 'keyword' for written.")
    keywords: str = Field(..., description="Matched cp-keywords-v1 ids joined by ';'.")
    title: str = Field(..., description="Document title for presidential written passages, else ''.")
    text: str = Field(..., description="Passage text (never committed).")


def get_term(iso_date: str) -> str:
    """Presidential term label of an ISO date; before 2013-01-20 is 'before_window'. Pure."""
    if iso_date < "2013-01-20":
        return "before_window"
    if iso_date < "2017-01-20":
        return "obama"
    if iso_date < "2021-01-20":
        return "trump_1"
    if iso_date < "2025-01-20":
        return "biden"
    return "trump_2"


def get_page_paragraphs(page: str) -> list[str]:
    """Rough paragraphs from PDF page text. Pure.

    Lines are grouped until a blank line, or until a line that ends a sentence
    and is shorter than 70% of the page's longest line (a paragraph's last
    line). Ligatures are repaired and ``get_paragraphs`` then joins hyphens
    and collapses whitespace.
    """
    for bad, good in _LIGATURES:
        page = page.replace(bad, good)
    lines = [ln.strip() for ln in page.split("\n")]
    width = max((len(ln) for ln in lines), default=0)
    blocks: list[str] = []
    current: list[str] = []
    for ln in lines:
        if not ln:
            if current:
                blocks.append("\n".join(current))
                current = []
            continue
        current.append(ln)
        if _SENTENCE_END.search(ln) and len(ln) < 0.7 * width:
            blocks.append("\n".join(current))
            current = []
    if current:
        blocks.append("\n".join(current))
    return get_paragraphs("\n\n".join(blocks))


def get_spoken_rows(pool_path: Path, relevance_path: Path, white_house_root: Path) -> list[CornerPassage]:
    """PS and CS passages from the cp-clean-v3 pool and its relevance labels. Reads files.

    Raises KeyError when a presidential passage's document has no date in the tree.
    """
    pool = pd.read_json(pool_path, lines=True, convert_dates=False, dtype={"date": str})
    rel = pd.read_csv(relevance_path).rename(columns={"gpt-6.1-terra": "relevance"})
    pool = pool.merge(rel, on="passage_id", how="inner")
    pool = pd.DataFrame(pool.loc[pool["relevance"].isin(sorted(RELEVANT))])
    wh_dates = {
        d.doc_id: d.doc_date.isoformat() for d in get_white_house_documents(white_house_root, 2009, 2025)
    }
    rows = []
    for r in pool.to_dict(orient="records"):
        spoken_by_president = r["source"] == "presidential"
        corner = "PS" if spoken_by_president else "CS"
        date = wh_dates[r["passage_id"].split("|")[1]] if spoken_by_president else str(r["date"])[:10]
        rows.append(
            CornerPassage(
                corner=corner,
                id=r["passage_id"],
                owner="president" if spoken_by_president else r["company_unit"],
                genre=r["doc_type"],
                stratum=r["stratum"],
                date=date,
                year=int(r["year"]),
                term=r["term"],
                relevance=r["relevance"],
                keywords=r["keywords"],
                title="",
                text=r["text"],
            )
        )
    return rows


def _get_written(doc_id: str, genre: str, stratum: str, date: str, title: str, paragraphs: list[str]) -> list[CornerPassage]:
    """Keyword-matched PW passages of one document. Pure."""
    out = []
    for i, text in enumerate(get_passages(paragraphs, RULE)):
        kws = get_keyword_matches(text)
        if kws:
            out.append(
                CornerPassage(
                    corner="PW",
                    id=f"{doc_id}|p{i}",
                    owner="president",
                    genre=genre,
                    stratum=stratum,
                    date=date,
                    year=int(date[:4]),
                    term=get_term(date),
                    relevance="keyword",
                    keywords=";".join(kws),
                    title=title,
                    text=text,
                )
            )
    return out


def get_app_written_rows(white_house_root: Path, split_path: Path) -> list[CornerPassage]:
    """PW passages from the Presidency Project tree, 2013 to 2025, explore side only. Reads files.

    A document is skipped when it is in the reserve list, or when it is not a
    forced-explore document and its cp-reserve-v1 value is below 0.5.
    """
    split = json.loads(split_path.read_text())
    reserve, forced = set(split["reserve_doc_ids"]), set(split["forced_explore_doc_ids"])
    rows: list[CornerPassage] = []
    skipped: Counter[str] = Counter()
    for doc in get_white_house_documents(white_house_root, 2013, 2025, skipped):
        if doc.doc_type not in APP_WRITTEN_TYPES or doc.doc_id in reserve:
            continue
        if doc.doc_id not in forced and get_reserve_value(RESERVE_SALT, doc.doc_id) < 0.5:
            continue
        if get_ceremonial_reason(doc.doc_type, doc.title):
            continue
        rows += _get_written(doc.doc_id, doc.doc_type, doc.admin, doc.doc_date.isoformat(), doc.title, doc.paragraphs)
    return rows


def get_dcpd_written_rows(documents_path: Path) -> list[CornerPassage]:
    """PW passages from DCPD documents after DCPD_AFTER, explore side only. Reads a file."""
    rows: list[CornerPassage] = []
    with open(documents_path, encoding="utf-8") as handle:
        for line in handle:
            d: dict[str, Any] = json.loads(line)
            date = d.get("doc_date") or ""
            genre = DCPD_WRITTEN.get(d.get("category_main") or "")
            if not genre or date <= DCPD_AFTER:
                continue
            doc_id = f"dcpd-{d['package_id']}"
            if get_reserve_value(RESERVE_SALT, doc_id) < 0.5:
                continue
            if get_ceremonial_reason(genre, d.get("title")):
                continue
            rows += _get_written(doc_id, genre, "trump_2", date, d.get("title") or "", d["paragraphs"])
    return rows


def get_report_rows(reports_csv: Path, text_root: Path, call_units: set[str]) -> list[CornerPassage]:
    """CW passages from read-allowed reports of the call companies. Reads files.

    Raises FileNotFoundError when a listed report has no extracted page text.
    """
    rep = pd.read_csv(reports_csv)
    rep = pd.DataFrame(rep.loc[rep["read_allowed_company_option"] & rep["company_unit"].isin(sorted(call_units))])
    # The registry lists some PDFs twice for merged company units; read each file once per unit and year.
    rep = rep.drop_duplicates(["company_unit", "reporting_year", "sha256"])
    rows = []
    for r in rep.to_dict(orient="records"):
        sha = r["sha256"]
        with gzip.open(text_root / sha[:2] / f"{sha}.json.gz") as handle:
            pages = json.load(handle)["pages"]
        for pno, page in enumerate(pages):
            paras = [p for p in get_page_paragraphs(page) if len(p.split()) >= 12]
            for i, text in enumerate(get_passages(paras, RULE)):
                kws = get_keyword_matches(text)
                if kws:
                    rows.append(
                        CornerPassage(
                            corner="CW",
                            id=f"rep-{sha[:10]}|pg{pno}|p{i}",
                            owner=r["company_unit"],
                            genre=r["document_type"],
                            stratum="report",
                            date="",
                            year=int(r["reporting_year"]),
                            term=f"report_year_{r['reporting_year']}",
                            relevance="keyword",
                            keywords=";".join(kws),
                            title="",
                            text=text,
                        )
                    )
    return rows
