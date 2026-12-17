"""How much text each selection step of the case-3 data keeps. EXPLORATORY.

The case-3 passages pass a keyword list (cp-keywords-v1) and then a model's
relevance label. Earlier steps recorded only the passages that survived the
keyword list. This module cuts every eligible passage again with the same
rules and the keyword list switched off, so the passages that never reached
the relevance label can be counted and sampled.

Sources and their eligible text (the same rules as the builds they mirror):

- presidential documents (GovInfo DCPD): ``presidential.get_document_passages``
  without the keyword test;
- earnings calls: management and analyst turns of each chosen call, cleaned by
  cp-clean-v3, as in ``call_pilot.relevance.get_call_pool_passages``;
- sustainability reports: page paragraphs of at least 12 words, as in
  ``corners.get_report_rows``.

Exports: ``FunnelPassage``, ``FunnelCounts``, ``get_president_funnel``,
``get_call_funnel``, ``get_report_funnel``, ``get_counts``, ``set_sample``,
``get_sample_rows``.
"""

from __future__ import annotations

import heapq
from collections.abc import Callable, Iterable, Iterator
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from label_discovery.passages import ChunkingRule, get_keyword_matches, get_paragraphs, get_passages
from label_exploration.ceremonial import get_ceremonial_reason
from label_exploration.passages import RESERVE_SALT, get_reserve_value
from source_combinations import presidential as pres
from source_combinations.corners import get_page_paragraphs, get_term

RULE = ChunkingRule()
CALL_GROUPS = {
    ("management", "prepared"): "calls_management",
    ("management", "qa"): "calls_management",
    ("analyst", "qa"): "calls_questions",
}
CALL_ROLES = {
    ("management", "prepared"): "management_prepared",
    ("management", "qa"): "management_answer",
    ("analyst", "qa"): "analyst_question",
}


class FunnelPassage(BaseModel):
    """One eligible passage, whether or not it matches the keyword list."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(..., description="Passage id, in the scheme of the build this source mirrors.")
    group: str = Field(..., description="pres_written, pres_speech, calls_management, calls_questions or reports.")
    parent: str = Field(..., description="Document, call event or report file the passage comes from.")
    owner: str = Field(..., description="'president' or the company unit.")
    stratum: str = Field(..., description="Document genre, call role, or report type.")
    term: str = Field(..., description="Presidential term of the date (reports: by report year).")
    year: int = Field(..., description="Calendar year, or report year.")
    n_words: int = Field(..., description="Whitespace-separated words.")
    keywords: str = Field(..., description="Matched cp-keywords-v1 ids joined by ';', or ''.")
    text: str = Field(..., description="Passage text (never committed).")


class FunnelCounts(BaseModel):
    """Counts of what the keyword list and the relevance label keep, per source group."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = Field(..., description="Version of this record.")
    keyword_list: str = Field(..., description="Id of the keyword list tested.")
    chunking_rule: str = Field(..., description="Id of the chunking rule.")
    scope: str = Field(..., description="Which documents count as in scope for the case-3 window.")
    presidential_documents_by_reason: dict[str, int] = Field(
        ..., description="DCPD documents by the reason they gave no passage ('kept' when they gave some)."
    )
    by_group: dict[str, dict[str, int]] = Field(
        ..., description="Per source group, in scope: passages, keyword matches, words, documents."
    )
    by_group_term: dict[str, dict[str, int]] = Field(..., description="The same per 'group|term'.")
    by_group_stratum: dict[str, dict[str, int]] = Field(..., description="The same per 'group|genre or role'.")
    out_of_scope: dict[str, dict[str, int]] = Field(
        ..., description="The same for passages outside the window (calls before 2013)."
    )
    keyword_hits: dict[str, dict[str, int]] = Field(
        ..., description="Per group, in scope: matched passages per keyword id, and 'single_keyword' passages."
    )
    relevance: dict[str, dict[str, int]] = Field(
        ..., description="Per group, in scope: keyword-matched passages by relevance label; 'not_labelled' "
        "when the passage never went to the model."
    )
    report_candidates_relevance: dict[str, int] = Field(
        ..., description="Relevance labels of the report passages that went to the model when the written "
        "reference was built (a hash-ordered draw of keyword-matched report passages)."
    )
    inputs: dict[str, str] = Field(..., description="SHA-256 of the source files read.")
    sample_salt_position: int = Field(..., description="Seed-manifest position of the sample salt.")
    sample_per_bucket: int = Field(..., description="Passages kept per group and keyword outcome in the local sample.")
    built_at_utc: str = Field(..., description="When the counts were made.")
    code_commit: str = Field(..., description="Commit of the code that made them.")


def get_president_funnel(doc: dict[str, Any]) -> tuple[list[FunnelPassage], str]:
    """Every passage of one DCPD document and the reason the document gave none. Pure.

    Applies the document rules of ``presidential.get_document_passages`` (date, window, category,
    explore side, ceremonial titles, the president's own turns in spoken documents) and leaves the
    keyword test out. The reason is '' when passages came back.
    """
    date = doc.get("doc_date") or ""
    if not date:
        return [], "undated"
    if date < pres.WINDOW_START:
        return [], "before_window"
    if doc.get("category_main") in pres.EXCLUDED_CATEGORIES:
        return [], "excluded_category"
    kind = pres.get_document_kind(doc)
    if kind is None:
        return [], "out_of_scope"
    mode, genre = kind
    doc_id = f"dcpd-{doc['package_id']}"
    if get_reserve_value(RESERVE_SALT, doc_id) < 0.5:
        return [], "reserve"
    if get_ceremonial_reason(genre, doc.get("title") or ""):
        return [], "ceremonial"
    term = get_term(date)
    if mode == "spoken":
        paragraphs = [p for t in pres.get_president_paragraphs(doc, term) for p in get_paragraphs(t)]
        if not paragraphs:
            return [], "no_president_turns"
    else:
        paragraphs = [p for p, h in zip(doc["paragraphs"], doc["headings"]) if not h]
    out = [
        FunnelPassage(
            id=f"{doc_id}|p{i}", group="pres_speech" if mode == "spoken" else "pres_written", parent=doc_id,
            owner="president", stratum=genre, term=term, year=int(date[:4]), n_words=len(text.split()),
            keywords=";".join(get_keyword_matches(text)), text=text,
        )
        for i, text in enumerate(get_passages(paragraphs, RULE))
    ]
    return out, ("" if out else "no_passages")


def get_call_funnel(call: dict[str, Any], clean_text: Callable[[str], str]) -> list[FunnelPassage]:
    """Every passage of one call's cleaned management and analyst turns. Pure.

    ``call`` is one row of the chosen-turns file (dataset, native_key, group_id, company_unit,
    call_date, turns). Operator turns and analyst turns in the prepared remarks are left out.
    """
    date = str(call["call_date"])[:10]
    out = []
    for t in call["turns"]:
        key = (str(t.get("role")), str(t.get("section")))
        if key not in CALL_GROUPS:
            continue
        cleaned = clean_text(t.get("text") or "").replace("\n", "\n\n")
        for k, text in enumerate(get_passages(get_paragraphs(cleaned), RULE)):
            out.append(
                FunnelPassage(
                    id=f"{call['dataset']}|{call['native_key']}|t{t['i']}|p{k}", group=CALL_GROUPS[key],
                    parent=str(call["group_id"]), owner=str(call["company_unit"]), stratum=CALL_ROLES[key],
                    term=get_term(date), year=int(date[:4]), n_words=len(text.split()),
                    keywords=";".join(get_keyword_matches(text)), text=text,
                )
            )
    return out


def get_report_funnel(sha: str, owner: str, year: int, genre: str, term: str, pages: list[str]) -> list[FunnelPassage]:
    """Every passage of one report's page text. Pure."""
    out = []
    for pno, page in enumerate(pages):
        paras = [p for p in get_page_paragraphs(page) if len(p.split()) >= 12]
        for i, text in enumerate(get_passages(paras, RULE)):
            out.append(
                FunnelPassage(
                    id=f"rep-{sha[:10]}|pg{pno}|p{i}", group="reports", parent=f"rep-{sha[:10]}", owner=owner,
                    stratum=genre, term=term, year=year, n_words=len(text.split()),
                    keywords=";".join(get_keyword_matches(text)), text=text,
                )
            )
    return out


def get_counts(rows: Iterable[tuple[str, str, bool, int]]) -> dict[str, dict[str, int]]:
    """Passages, keyword matches and words per key. Pure.

    ``rows`` holds (key, parent, matched, n_words). Output per key: passages, matched, words,
    matched_words, parents (documents with any passage) and parents_matched (with any match).
    """
    out: dict[str, dict[str, int]] = {}
    parents: dict[str, set[str]] = {}
    parents_hit: dict[str, set[str]] = {}
    for key, parent, matched, n_words in rows:
        c = out.setdefault(key, {"passages": 0, "matched": 0, "words": 0, "matched_words": 0})
        c["passages"] += 1
        c["words"] += n_words
        parents.setdefault(key, set()).add(parent)
        if matched:
            c["matched"] += 1
            c["matched_words"] += n_words
            parents_hit.setdefault(key, set()).add(parent)
    for key, c in out.items():
        c["parents"] = len(parents[key])
        c["parents_matched"] = len(parents_hit.get(key, set()))
    return dict(sorted(out.items()))


def set_sample(
    heaps: dict[str, list[tuple[float, str, dict[str, Any]]]], bucket: str, value: float, row: FunnelPassage, n: int
) -> None:
    """Keep ``row`` in ``heaps[bucket]`` when its ``value`` is among the ``n`` smallest seen. Mutates ``heaps``."""
    heap = heaps.setdefault(bucket, [])
    item = (-value, row.id, row.model_dump())
    if len(heap) < n:
        heapq.heappush(heap, item)
    elif item > heap[0]:
        heapq.heappushpop(heap, item)


def get_sample_rows(heaps: dict[str, list[tuple[float, str, dict[str, Any]]]]) -> Iterator[dict[str, Any]]:
    """The kept rows of every bucket, in hash order within a bucket. Pure."""
    for bucket in sorted(heaps):
        for neg, _, row in sorted(heaps[bucket], reverse=True):
            yield row | {"bucket": bucket, "h": -neg}
