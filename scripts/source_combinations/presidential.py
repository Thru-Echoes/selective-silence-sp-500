"""Presidential reference corpus from GovInfo's Daily Compilation of Presidential Documents.

EXPLORATORY. One official source for all four terms (Obama's second term to
Trump's second term). Each document is classed by its DCPD category as
spoken (addresses, remarks, interviews and exchanges with reporters) or
written (executive orders, proclamations, statements, memoranda to agencies,
notices, letters and messages, joint statements, bill signings). Rules:

- explore side only (cp-reserve-v1, document id ``dcpd-<package id>``);
- dated from 2013-01-20 (start of Obama's second term);
- ceremonial documents removed (cp-ceremonial-v1 on the title);
- joint statements left out (co-authored with foreign governments, not the
  president's own words); bill-signing documents titled "Remarks ..." are
  spoken signing ceremonies and are speaker-filtered like other speech;
- spoken documents keep only the sitting president's own turns, found from
  the speaker labels GovInfo marks in its HTML (rule ``sc-dcpd-speakers-v1``,
  see ``get_president_paragraphs``), cleaned of transcription notes by
  cp-clean-v3; written documents keep their non-heading paragraphs. The
  text-only cp-clean-v3 speaker rule is not used on GovInfo text: it reads
  roll-call acknowledgments ("Senator ... . John, thank you") as other
  speakers and drops the president's speech after them;
- passages cut by cp-chunk-v1 and kept when they match cp-keywords-v1.

Exports: ``SPOKEN_CATEGORIES``, ``WRITTEN_CATEGORIES``, ``EXCLUDED_CATEGORIES``, ``OWN_LABELS``,
``get_kind``, ``get_document_kind``,
``get_president_paragraphs``,
``get_document_passages``, ``get_presidential_passages``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterator

from call_pilot.clean import get_clean_president_text_v3
from label_discovery.passages import get_keyword_matches, get_paragraphs, get_passages
from label_exploration.ceremonial import get_ceremonial_reason
from label_exploration.passages import RESERVE_SALT, get_reserve_value
from source_combinations.corners import RULE, CornerPassage, get_term

WINDOW_START = "2013-01-20"  # Obama's second inauguration
SPOKEN_CATEGORIES = {
    "Addresses and Remarks": "spoken_remarks",
    "Addresses to the Nation": "addresses_to_the_nation",
    "Interviews With the News Media": "interviews",
}
WRITTEN_CATEGORIES = {
    "Executive Orders": "executive_orders",
    "Proclamations": "proclamations",
    "Statements by the President": "statements",
    "Communications to Federal Agencies": "memoranda",
    "Notices": "notices",
    "Letters and Messages": "letters",
    "Communications to Congress": "letters",
    "Bill Signings and Vetoes": "bill_signings",
}
# Joint statements are co-authored with foreign governments, so they are not the president's own
# words (the scope rule applied to spoken text too); they are left out.
EXCLUDED_CATEGORIES = frozenset({"Joint Statements"})


def get_kind(category_main: str | None) -> tuple[str, str] | None:
    """('spoken' or 'written', genre) for a DCPD main category, or None when out of scope. Pure."""
    if not category_main:
        return None
    if category_main in SPOKEN_CATEGORIES:
        return "spoken", SPOKEN_CATEGORIES[category_main]
    if category_main in WRITTEN_CATEGORIES:
        return "written", WRITTEN_CATEGORIES[category_main]
    return None


def get_document_kind(doc: dict[str, Any]) -> tuple[str, str] | None:
    """``get_kind`` with one refinement: a bill-signing document titled "Remarks ..." is the
    spoken signing ceremony, so it is spoken (and speaker-filtered); signing statements, veto
    messages and memoranda stay written. Pure."""
    kind = get_kind(doc.get("category_main"))
    if kind == ("written", "bill_signings") and (doc.get("title") or "").startswith("Remarks"):
        return "spoken", "signing_remarks"
    return kind


OWN_LABELS = {
    "obama": {"THE PRESIDENT", "PRESIDENT OBAMA"},
    "trump_1": {"THE PRESIDENT", "PRESIDENT TRUMP"},
    "biden": {"THE PRESIDENT", "PRESIDENT BIDEN"},
    "trump_2": {"THE PRESIDENT", "PRESIDENT TRUMP"},
}


def get_president_paragraphs(doc: dict[str, Any], term: str) -> list[str]:
    """The sitting president's own paragraphs in a spoken DCPD document, from GovInfo's markup. Pure.

    Uses the per-paragraph ``speakers`` and ``headings`` the parser records
    (rule ``sc-dcpd-speakers-v1``): a marked label opens a turn that runs to the
    next label; headings are dropped; the label text is cut from the paragraph;
    each kept paragraph is cleaned of transcription notes by cp-clean-v3's
    ``get_clean_president_text_v3``. Text before the first label is kept when
    the document has no label or its first label is a reporter's Q (an opening
    statement). Raises KeyError when the document was parsed without markup cues.
    """
    paragraphs, speakers, headings = doc["paragraphs"], doc["speakers"], doc["headings"]
    if len(speakers) != len(paragraphs) or len(headings) != len(paragraphs):
        raise ValueError(f"{doc['package_id']}: cue lists do not match the paragraphs")
    own = OWN_LABELS[term]
    labels = [s for s in speakers if s]
    current = "" if not labels or labels[0].upper().startswith("Q") else "OTHER-LEAD"
    out = []
    for para, label, heading in zip(paragraphs, speakers, headings):
        if heading:
            continue
        text = para
        if label:
            current = label.upper()
            text = para[len(label):].lstrip(" .")
        if current == "" or current in own:
            cleaned = get_clean_president_text_v3(text)
            if cleaned.strip():
                out.append(cleaned.strip())
    return out


def get_document_passages(doc: dict[str, Any]) -> tuple[list[CornerPassage], str]:
    """Keyword-matched passages of one DCPD document and the reason it gave none. Pure.

    The reason is '' when passages came back, else one of: undated, before_window,
    out_of_scope, reserve, ceremonial, no_president_turns, no_keyword_match.
    """
    date = doc.get("doc_date") or ""
    if not date:
        return [], "undated"
    if date < WINDOW_START:
        return [], "before_window"
    if doc.get("category_main") in EXCLUDED_CATEGORIES:
        return [], "excluded_category"
    kind = get_document_kind(doc)
    if kind is None:
        return [], "out_of_scope"
    mode, genre = kind
    doc_id = f"dcpd-{doc['package_id']}"
    if get_reserve_value(RESERVE_SALT, doc_id) < 0.5:
        return [], "reserve"
    title = doc.get("title") or ""
    ceremonial_type = "proclamations" if genre == "proclamations" else genre
    if get_ceremonial_reason(ceremonial_type, title):
        return [], "ceremonial"
    term = get_term(date)
    if mode == "spoken":
        paragraphs = [p for t in get_president_paragraphs(doc, term) for p in get_paragraphs(t)]
        if not paragraphs:
            return [], "no_president_turns"
    else:
        paragraphs = [p for p, h in zip(doc["paragraphs"], doc["headings"]) if not h]
    out = []
    for i, text in enumerate(get_passages(paragraphs, RULE)):
        kws = get_keyword_matches(text)
        if kws:
            out.append(
                CornerPassage(
                    corner="PS" if mode == "spoken" else "PW",
                    id=f"{doc_id}|p{i}",
                    owner="president",
                    genre=genre,
                    stratum=term,
                    date=date,
                    year=int(date[:4]),
                    term=term,
                    relevance="keyword",
                    keywords=";".join(kws),
                    title=title,
                    text=text,
                )
            )
    return out, ("" if out else "no_keyword_match")


def get_presidential_passages(documents_path: Path) -> Iterator[tuple[list[CornerPassage], str, str]]:
    """(passages, reason, date) per document of a DCPD documents.jsonl. Reads the file."""
    with open(documents_path, encoding="utf-8") as handle:
        for line in handle:
            doc = json.loads(line)
            passages, reason = get_document_passages(doc)
            yield passages, reason, doc.get("doc_date") or ""
