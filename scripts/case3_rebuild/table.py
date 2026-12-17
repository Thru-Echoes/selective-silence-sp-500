"""The rebuilt passage table: every eligible passage, with context and question-answer links.

EXPLORATORY. One row per passage of the three sources, cut by rule
``c3-chunk-v2`` (one to three paragraphs, at most 250 words, no minimum
length). Nothing about the subject decides whether a passage is in the table;
keyword matches are recorded as columns. Differences from the first build:

- no minimum length (a short answer or question is a passage);
- passages never cross a speaker's turn, in calls and in presidential remarks;
- each passage carries the end of what came just before it (``context``): the
  previous passage of the same turn or document, or, for the first passage of
  an answer, the question it answers. Context is shown to a reader or a model
  but is never a row of its own and is never labelled;
- calls: prepared remarks, answers and analyst questions are separate groups;
  each question block (the turns between two operator turns, or until the
  questioner changes) has a number, and an answer names the question turn it
  follows; roles repaired by ``speakers`` (rule ``c3-call-roles-v1``); calls
  dated before the presidential window opens (2013-01-20) are out of scope;
- presidential remarks: speaker repair ``c3-pres-speakers-v2``;
- reports: the year a report covers and the date its file was made are kept
  apart; pages not in English are flagged;
- held-back documents: rule ``c3-holdout-v1`` (``get_is_held_out``) replaces
  the blanket half of ``cp-reserve-v1`` for presidential documents.

Exports: ``CHUNK_RULE``, ``CHUNK_RULE_ID``, ``HOLDOUT_RULE_ID``, ``HOLDOUT_SHARE``, ``WINDOW_START``,
``CONTEXT_WORDS``, ``Passage``, ``get_is_held_out``, ``get_tail``, ``get_language_flag``,
``get_president_rows``, ``get_call_rows``, ``get_report_rows``,
``get_pdf_date``, ``get_printed_year``.
"""

from __future__ import annotations

import datetime as dt
import re
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from case3_rebuild import speakers as sp
from case3_rebuild.candidates import get_wide_matches
from label_discovery.passages import ChunkingRule, get_keyword_matches, get_paragraphs, get_passages
from label_exploration.ceremonial import get_ceremonial_reason
from label_exploration.passages import RESERVE_SALT, get_reserve_value
from source_combinations import presidential as pres
from source_combinations.corners import get_page_paragraphs, get_term

CHUNK_RULE_ID = "c3-chunk-v2"
CHUNK_RULE = ChunkingRule(rule_id=CHUNK_RULE_ID, min_words=1)
HOLDOUT_RULE_ID = "c3-holdout-v1"
HOLDOUT_SHARE = 0.4  # of the weeks, among documents never read: about a fifth of all documents
WINDOW_START = pres.WINDOW_START
CONTEXT_WORDS = 60
REPORT_MIN_PARAGRAPH_WORDS = 12  # shorter page fragments are captions, table cells and page furniture
CALL_GROUPS = {
    ("management", "prepared"): "calls_prepared",
    ("management", "qa"): "calls_answers",
    ("analyst", "qa"): "calls_questions",
}
_ENGLISH = frozenset(
    "the of and to in a is that for we our with as on are by this be from at or an have has it will not which "
    "their more was were can its these than been also".split()
)
_OTHER = frozenset(
    "de la el en y que los las del para con una por un se al es su les des le et du der die und das den von mit "
    "da do em os as uma não ao".split()
)
_YEAR_RE = re.compile(r"\b(20[0-3]\d)\b")


class Passage(BaseModel):
    """One eligible passage."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(..., description="Passage id: parent, unit and position.")
    group: str = Field(
        ..., description="pres_speech, pres_written, calls_prepared, calls_answers, calls_questions, calls_other or reports."
    )
    parent: str = Field(..., description="Document, call event or report file.")
    owner: str = Field(..., description="'president' or the company unit.")
    stratum: str = Field(..., description="Document genre, call dataset, or report type.")
    date: str = Field(..., description="ISO date of the document or call; for a report, the date its file was made ('' if unknown).")
    year: int = Field(..., description="Calendar year; for a report, the year it covers.")
    term: str = Field(..., description="Presidential term of the date; for a report, of the year it covers.")
    term_published: str = Field(..., description="For a report, the term of the date its file was made ('' if unknown); else as term.")
    unit: str = Field(..., description="The turn, document or page the passage was cut from; context never crosses it except to a question.")
    seq: int = Field(..., ge=0, description="Position of the passage within its parent.")
    speaker: str = Field(..., description="Speaker name on calls, else ''.")
    block: int = Field(..., description="Question block within a call's questions and answers; -1 elsewhere.")
    answers_to: str = Field(..., description="For an answer, the unit of the question turn it follows; else ''.")
    n_words: int = Field(..., ge=0, description="Whitespace-separated words.")
    keywords: str = Field(..., description="Matched cp-keywords-v1 ids joined by ';'.")
    wide: str = Field(..., description="Matched ids of the wider list (candidates.WIDE_PATTERNS) joined by ';'.")
    flags: str = Field(..., description="';'-joined notes: non_english, roles_<reason>, split_turn.")
    context: str = Field(..., description="The end of what came just before the passage (never committed).")
    text: str = Field(..., description="Passage text (never committed).")


def get_is_held_out(doc_id: str, iso_date: str, week_salt: str) -> bool:
    """Whether a presidential document is held back under ``c3-holdout-v1``. Pure.

    A document is held back when it was on the unread side of the earlier rule (``cp-reserve-v1``,
    so nobody has read it) and its calendar week falls in the held-back share of weeks
    (SHA-256 of ``week_salt`` and the ISO year and week, below ``HOLDOUT_SHARE``). Whole weeks are
    held back so that documents of one event (remarks, a statement and an order of the same days)
    stay on one side among the documents not yet read.
    """
    if get_reserve_value(RESERVE_SALT, doc_id) >= 0.5:
        return False
    year, week, _ = dt.date.fromisoformat(iso_date).isocalendar()
    return get_reserve_value(week_salt, f"{year}-W{week:02d}") < HOLDOUT_SHARE


def get_tail(text: str, n_words: int = CONTEXT_WORDS) -> str:
    """The last ``n_words`` words of ``text``, with a leading ellipsis when cut. Pure."""
    words = text.split()
    return " ".join(words) if len(words) <= n_words else "... " + " ".join(words[-n_words:])


def get_language_flag(text: str) -> str:
    """'non_english' when a passage of 20 words or more reads as another language, else ''. Pure.

    Compares the share of common English function words with that of common Spanish, French,
    German and Portuguese ones.
    """
    words = [w.strip(".,;:()\"'").lower() for w in text.split()]
    if len(words) < 20:
        return ""
    english = sum(w in _ENGLISH for w in words) / len(words)
    other = sum(w in _OTHER for w in words) / len(words)
    return "non_english" if other >= 0.15 and other > english else ""


def _row(pid: str, text: str, context: str, **kw: Any) -> Passage:
    return Passage(
        id=pid, n_words=len(text.split()), keywords=";".join(get_keyword_matches(text)),
        wide=";".join(get_wide_matches(text)), context=context, text=text, **kw,
    )


def get_president_rows(doc: dict[str, Any], week_salt: str) -> tuple[list[Passage], str, dict[str, int]]:
    """Every passage of one DCPD document, the reason it gave none, and speaker-repair counts. Pure.

    Document rules as in the first build (dated, inside the window, not a joint statement, a
    spoken or written category, not ceremonial, the president's own turns), except that the
    held-back rule is ``c3-holdout-v1``. The reason is '' when passages came back.
    """
    date = doc.get("doc_date") or ""
    none: dict[str, int] = {}
    if not date:
        return [], "undated", none
    if date < WINDOW_START:
        return [], "before_window", none
    if doc.get("category_main") in pres.EXCLUDED_CATEGORIES:
        return [], "excluded_category", none
    kind = pres.get_document_kind(doc)
    if kind is None:
        return [], "out_of_scope", none
    mode, genre = kind
    doc_id = f"dcpd-{doc['package_id']}"
    if get_is_held_out(doc_id, date, week_salt):
        return [], "held_out", none
    if get_ceremonial_reason(genre, doc.get("title") or ""):
        return [], "ceremonial", none
    term = get_term(date)
    base = {"parent": doc_id, "owner": "president", "stratum": genre, "date": date, "year": int(date[:4]), "term": term,
            "term_published": term, "speaker": "", "block": -1, "answers_to": "", "flags": ""}
    out: list[Passage] = []
    if mode == "spoken":
        turns, counts = sp.get_president_turns(doc, term)
        if not turns:
            return [], "no_president_turns", counts
        for t, (lead, paras) in enumerate(turns):
            previous = lead
            for text in get_passages([p for x in paras for p in get_paragraphs(x)], CHUNK_RULE):
                out.append(_row(f"{doc_id}|u{t}|s{len(out)}", text, get_tail(previous), group="pres_speech",
                                unit=f"{doc_id}|u{t}", seq=len(out), **base))
                previous = text
        return out, ("" if out else "no_passages"), counts
    previous = ""
    for text in get_passages([p for p, h in zip(doc["paragraphs"], doc["headings"]) if not h], CHUNK_RULE):
        out.append(_row(f"{doc_id}|s{len(out)}", text, get_tail(previous), group="pres_written", unit=doc_id,
                        seq=len(out), **base))
        previous = text
    return out, ("" if out else "no_passages"), none


def get_call_rows(call: dict[str, Any], clean_text: Callable[[str], str]) -> tuple[list[Passage], dict[str, int], str]:
    """Every passage of one call's management and analyst turns, repair counts, and the role check. Pure.

    ``call`` is one row of the chosen-turns file. Operator turns are left out. When the role check
    fails (``speakers.get_role_check``), every passage goes to the group ``calls_other`` with the
    reason in ``flags``; turns that are neither management nor analyst, analyst turns in the
    prepared remarks and closing turns also go there.
    """
    date = str(call["call_date"])[:10]
    turns, counts = sp.get_repaired_turns(str(call["dataset"]), call["turns"])
    check = sp.get_role_check(turns)
    term = get_term(date)
    base = {"parent": str(call["group_id"]), "owner": str(call["company_unit"]), "stratum": str(call["dataset"]),
            "date": date, "year": int(date[:4]), "term": term, "term_published": term}
    out: list[Passage] = []
    block, asker, question_unit, question_text = -1, "", "", ""
    for t in turns:
        role, section = str(t.get("role")), str(t.get("section"))
        if role == "operator":
            if section == "qa":
                block, asker, question_unit, question_text = block + 1, "", "", ""
            continue
        if role not in ("management", "analyst", "unknown"):
            continue
        unit = f"{call['dataset']}|{call['native_key']}|t{t['i']}" + (f".{t['part']}" if t.get("part") else "")
        group = CALL_GROUPS.get((role, section), "calls_other") if check == "ok" else "calls_other"
        speaker = str(t.get("speaker") or "")
        cleaned = clean_text(t.get("text") or "").replace("\n", "\n\n")
        passages = get_passages(get_paragraphs(cleaned), CHUNK_RULE)
        if section == "qa" and role == "analyst":
            if speaker != asker or block < 0:
                if asker or block < 0:
                    block += 1
                asker = speaker
            question_unit, question_text = unit, " ".join(passages)
        flags = ";".join(x for x in (f"roles_{check}" if check != "ok" else "", "split_turn" if t.get("split") else "") if x)
        is_answer = section == "qa" and role == "management" and bool(question_unit)
        previous = question_text if is_answer else ""
        for text in passages:
            out.append(_row(f"{unit}|s{len(out)}", text, get_tail(previous), group=group, unit=unit, seq=len(out),
                            speaker=speaker, block=block if section == "qa" else -1,
                            answers_to=question_unit if is_answer else "", flags=flags, **base))
            previous = text
    return out, counts, check


def get_pdf_date(raw: str) -> str:
    """ISO date from a PDF date string ("D:20240315120000Z"), or '' when it cannot be read. Pure."""
    m = re.search(r"(\d{4})(\d{2})(\d{2})", raw or "")
    if not m:
        return ""
    try:
        return dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3))).isoformat()
    except ValueError:
        return ""


def get_printed_year(pages: list[str]) -> int:
    """The latest year from 2000 to 2039 printed on a report's first two pages, or 0. Pure."""
    years = [int(y) for page in pages[:2] for y in _YEAR_RE.findall(page)]
    return max(years, default=0)


def get_report_rows(
    sha: str, owner: str, year: int, genre: str, term: str, published: str, pages: list[str]
) -> list[Passage]:
    """Every passage of one report's page text. Pure.

    ``year`` is the year the report covers and ``term`` its term; ``published`` the ISO date the
    file was made ('' if unknown). Page fragments under ``REPORT_MIN_PARAGRAPH_WORDS`` words are
    left out, as in the first build.
    """
    parent = f"rep-{sha[:10]}"
    base = {"group": "reports", "parent": parent, "owner": owner, "stratum": genre, "date": published, "year": year,
            "term": term, "term_published": get_term(published) if published else "", "speaker": "", "block": -1,
            "answers_to": ""}
    out: list[Passage] = []
    for pno, page in enumerate(pages):
        paras = [p for p in get_page_paragraphs(page) if len(p.split()) >= REPORT_MIN_PARAGRAPH_WORDS]
        previous = ""
        for text in get_passages(paras, CHUNK_RULE):
            out.append(_row(f"{parent}|pg{pno}|s{len(out)}", text, get_tail(previous), unit=f"{parent}|pg{pno}",
                            seq=len(out), flags=get_language_flag(text), **base))
            previous = text
    return out
