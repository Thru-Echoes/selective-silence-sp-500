"""One record of how often climate and energy come up, by who speaks, how, and when. EXPLORATORY.

The counts step answers "how much, over everything". This module lays the same labels out as
rows that can be compared directly: one row per source (who speaks and whether in speech or in
writing) and period (a year, a presidential term, or the whole window). A row holds documents,
passages, and estimated passages by subject (climate; energy without climate; other
environment), by how much of the passage the statement takes up (direct: a sentence or more;
tangential: a passing mention) and by kind of statement. Two further tables sit beside the rows:
who brings climate up on a call, and how often a set of marker phrases occurs.

Estimates use the labelling design's sampling rates (``counts.get_estimates``). Counts of
documents with a statement are lower bounds: unlabelled passages can only add documents.

Exports: ``SOURCES``, ``METRIC_FLAGS``, ``PHRASES``, ``Estimate``, ``TopicRow``, ``CallRow``,
``PhraseRow``, ``QuarterRow``, ``SectorRow``, ``PanelRow``, ``ChangeRow``, ``TopicMetrics``,
``get_metric_flags``, ``get_topic_row``, ``get_call_rows``, ``get_phrase_rows``, ``get_quarter_rows``,
``get_sector_rows``, ``get_panel_rows``, ``get_change_rows``.
"""

from __future__ import annotations

import re
from typing import Any, Literal, cast

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from case3_rebuild.counts import get_estimates

# source -> (who is speaking, spoken or written)
SOURCES: dict[str, tuple[str, str]] = {
    "pres_speech": ("president", "spoken"), "pres_written": ("president", "written"),
    "calls_prepared": ("company", "spoken"), "calls_answers": ("company", "spoken"),
    "calls_questions": ("analyst", "spoken"), "reports": ("company", "written"),
}
METRIC_FLAGS = (
    "in_scope", "climate", "energy_only", "other_environment", "climate_direct", "climate_tangential", "energy_direct",
    "energy_tangential", "commitment", "action", "claim", "question", "climate_commitment", "climate_action", "climate_claim",
    "climate_question", "boilerplate_on_subject",
)
# Marker phrases counted in the text itself, with no label involved. Case is ignored except for ESG.
PHRASES: dict[str, str] = {
    "climate change": r"(?i)\bclimate change\b", "global warming": r"(?i)\bglobal warming\b", "net zero": r"(?i)\bnet[- ]zero\b",
    "carbon neutral": r"(?i)\bcarbon[- ]neutral", "ESG": r"\bESG\b", "sustainability": r"(?i)\bsustainab", "energy transition": r"(?i)\benergy transition\b",
    "clean energy": r"(?i)\bclean energy\b", "renewable": r"(?i)\brenewable", "fossil fuel": r"(?i)\bfossil fuels?\b",
    "energy independence": r"(?i)\benergy independen", "energy dominance": r"(?i)\benergy dominan", "energy security": r"(?i)\benergy security\b",
    "drilling": r"(?i)\bdrill", "carbon capture": r"(?i)\bcarbon capture\b", "hydrogen": r"(?i)\bhydrogen\b",
    "electric vehicle": r"(?i)\belectric vehicles?\b|\bEVs?\b", "data center": r"(?i)\bdata cent(?:er|re)s?\b",
    "Inflation Reduction Act": r"(?i)\binflation reduction act\b", "Paris agreement": r"(?i)\bparis (?:climate )?(?:agreement|accord)\b",
    "Green New Deal": r"(?i)\bgreen new (?:deal|scam)\b", "tariff": r"(?i)\btariffs?\b",
}


class Estimate(BaseModel):
    """Estimated passages with a property, over all eligible passages of a source and period."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    total: int = Field(..., ge=0, description="Estimated passages, from the labelled passages and the design's sampling rates.")
    se: int = Field(..., ge=0, description="Standard error of the total; 0 when every passage of the strata involved was labelled.")
    found: int = Field(..., ge=0, description="Labelled passages with the property (a lower bound on the total).")


class TopicRow(BaseModel):
    """One source in one period."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source: Literal["pres_speech", "pres_written", "calls_prepared", "calls_answers", "calls_questions", "reports"] = Field(
        ..., description="The source group.")
    author: Literal["president", "company", "analyst"] = Field(..., description="Who is speaking or writing.")
    mode: Literal["spoken", "written"] = Field(..., description="Speech or written text.")
    period_kind: Literal["year", "term", "all"] = Field(..., description="What the period is.")
    period: str = Field(..., description="The year, the presidential term (obama, trump_1, biden, trump_2), or 'all'.")
    documents: int = Field(..., ge=0, description="Documents, calls or report files with a passage of this source in the period.")
    documents_with_statement: int = Field(..., ge=0, description="Of those, with a labelled climate or energy statement (a lower bound).")
    documents_with_climate: int = Field(..., ge=0, description="Of those, with a labelled climate statement (a lower bound).")
    passages: int = Field(..., ge=0, description="Eligible passages of this source in the period.")
    labelled: int = Field(..., ge=0, description="Passages labelled.")
    on_subject: Estimate = Field(..., description="A statement about climate or energy, of any length.")
    climate: Estimate = Field(..., description="A statement about climate change or the response to it.")
    energy_only: Estimate = Field(..., description="A statement about energy with nothing about climate.")
    other_environment: Estimate = Field(..., description="A statement about other environmental matters (tangential to the subject).")
    climate_direct: Estimate = Field(..., description="Climate, and the statement takes a sentence or more of the passage.")
    climate_tangential: Estimate = Field(..., description="Climate, as a passing mention (a clause or a list item).")
    energy_direct: Estimate = Field(..., description="Energy without climate, a sentence or more.")
    energy_tangential: Estimate = Field(..., description="Energy without climate, as a passing mention.")
    commitment: Estimate = Field(..., description="On subject, and the main statement is a target, pledge or plan.")
    action: Estimate = Field(..., description="On subject, a decision made or an action taken.")
    claim: Estimate = Field(..., description="On subject, a description, opinion, forecast or argument.")
    question: Estimate = Field(..., description="On subject, a question.")
    climate_commitment: Estimate = Field(..., description="About climate, a commitment.")
    climate_action: Estimate = Field(..., description="About climate, an action.")
    climate_claim: Estimate = Field(..., description="About climate, a claim.")
    climate_question: Estimate = Field(..., description="About climate, a question.")
    boilerplate_on_subject: Estimate = Field(..., description="On subject but standard legal or procedural text.")
    share_on_subject: float | None = Field(..., description="on_subject.total / passages.")
    share_climate: float | None = Field(..., description="climate.total / passages.")
    share_climate_of_on_subject: float | None = Field(..., description="climate.total / on_subject.total.")
    share_tangential_of_climate: float | None = Field(..., description="climate_tangential.total / climate.total.")
    share_commitment_of_climate: float | None = Field(..., description="climate_commitment.total / climate.total.")
    share_documents_with_climate: float | None = Field(..., description="documents_with_climate / documents.")
    share_documents_with_statement: float | None = Field(..., description="documents_with_statement / documents.")


class CallRow(BaseModel):
    """Who brings climate up on earnings calls, in one period. All counts are lower bounds."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    period_kind: Literal["year", "term", "all"] = Field(..., description="What the period is.")
    period: str = Field(..., description="The year, the presidential term, or 'all'.")
    calls: int = Field(..., ge=0, description="Calls in the period.")
    climate_anywhere: int = Field(..., ge=0, description="Calls with a climate statement in any part.")
    climate_in_prepared: int = Field(..., ge=0, description="Calls where management's prepared remarks carry a climate statement.")
    climate_in_questions: int = Field(..., ge=0, description="Calls where an analyst's question carries a climate statement.")
    climate_in_answers: int = Field(..., ge=0, description="Calls where a management answer carries a climate statement.")
    climate_only_after_prepared: int = Field(..., ge=0, description="Calls with a climate statement in questions or answers but none in the prepared remarks.")
    energy_or_climate_anywhere: int = Field(..., ge=0, description="Calls with a climate or energy statement in any part.")


class PhraseRow(BaseModel):
    """How many documents of one kind use a marker phrase in one period. Counted in the text, no label involved."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    phrase: str = Field(..., description="The marker phrase (a key of PHRASES).")
    kind: Literal["pres_speech", "pres_written", "calls", "reports"] = Field(..., description="Presidential spoken or written documents, whole calls, or report files.")
    period_kind: Literal["year", "term"] = Field(..., description="What the period is.")
    period: str = Field(..., description="The year or the presidential term.")
    documents: int = Field(..., ge=0, description="Documents of this kind in the period.")
    documents_with_phrase: int = Field(..., ge=0, description="Of those, with the phrase in at least one passage.")


class QuarterRow(BaseModel):
    """Documents of one kind in one calendar quarter. Counts with a statement are lower bounds."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["calls", "pres_speech", "pres_written"] = Field(..., description="Whole calls, or presidential spoken or written documents.")
    quarter: str = Field(..., description="Calendar quarter of the call or document, as 2021Q1.")
    documents: int = Field(..., ge=0, description="Documents in the quarter.")
    with_statement: int = Field(..., ge=0, description="Of those, with a climate or energy statement.")
    with_climate: int = Field(..., ge=0, description="Of those, with a climate statement.")


class SectorRow(BaseModel):
    """Calls of one company sector in one presidential term (or overall)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    sector: str = Field(..., description="The company's sector in the registry.")
    period_kind: Literal["term", "all"] = Field(..., description="What the period is.")
    period: str = Field(..., description="The presidential term, or 'all'.")
    companies: int = Field(..., ge=0, description="Companies of the sector with a call in the period.")
    calls: int = Field(..., ge=0, description="Their calls in the period.")
    with_statement: int = Field(..., ge=0, description="Calls with a climate or energy statement (a lower bound).")
    with_climate: int = Field(..., ge=0, description="Calls with a climate statement (a lower bound).")


class PanelRow(BaseModel):
    """The same companies followed over time: a fixed set of companies in one period."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    panel: Literal["calls in all four terms", "calls in every year 2013 to 2024"] = Field(..., description="Which companies are followed.")
    companies: int = Field(..., ge=0, description="Companies in the panel.")
    period_kind: Literal["term", "year"] = Field(..., description="What the period is.")
    period: str = Field(..., description="The presidential term or the year.")
    calls: int = Field(..., ge=0, description="Calls of the panel's companies in the period.")
    with_climate: int = Field(..., ge=0, description="Of those, with a climate statement (a lower bound).")
    companies_with_climate: int = Field(..., ge=0, description="Panel companies with at least one such call in the period.")
    mean_company_share: float | None = Field(..., description="Mean over the panel's companies of each company's share of calls with a climate statement.")


class ChangeRow(BaseModel):
    """How each company's share of calls with a climate statement moved between two consecutive terms."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    from_term: str = Field(..., description="The earlier presidential term.")
    to_term: str = Field(..., description="The later presidential term.")
    companies: int = Field(..., ge=0, description="Companies with calls in both terms.")
    rose: int = Field(..., ge=0, description="Companies whose share of calls with a climate statement rose.")
    fell: int = Field(..., ge=0, description="Companies whose share fell.")
    unchanged: int = Field(..., ge=0, description="Companies whose share stayed the same (mostly zero in both terms).")
    mean_share_from: float = Field(..., description="Mean company share in the earlier term.")
    mean_share_to: float = Field(..., description="Mean company share in the later term.")
    median_change: float = Field(..., description="Median over companies of the change in share (later minus earlier).")


class TopicMetrics(BaseModel):
    """The whole record."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = Field(..., description="Version of this record.")
    status: str = Field(..., description="EXPLORATORY, and what the numbers cover.")
    rule: str = Field(..., description="Id of the label rule the labels follow.")
    definitions: dict[str, str] = Field(..., description="What the terms of the rows mean.")
    rows: list[TopicRow] = Field(..., description="One row per source and period.")
    calls: list[CallRow] = Field(..., description="Who brings climate up on calls, per period.")
    phrases: list[PhraseRow] = Field(..., description="Marker phrases per kind of document and period.")
    phrase_patterns: dict[str, str] = Field(..., description="The regular expression behind each marker phrase.")
    quarters: list[QuarterRow] = Field(..., description="Calls and presidential documents by calendar quarter.")
    sectors: list[SectorRow] = Field(..., description="Calls by company sector and presidential term.")
    panel: list[PanelRow] = Field(..., description="The same companies followed over terms and years.")
    changes: list[ChangeRow] = Field(..., description="Company-by-company change between consecutive terms.")
    inputs: dict[str, str] = Field(..., description="When the table and the counts it rests on were built.")
    built_at_utc: str = Field(..., description="When this record was built.")
    code_commit: str = Field(..., description="Commit of the code that built it.")


def get_metric_flags(flags: pd.DataFrame) -> pd.DataFrame:
    """Add the indicator columns ``METRIC_FLAGS`` to a frame that has the ``counts.FLAGS`` columns. Pure."""
    out = flags.copy()
    direct = out["central"] | out["part"]
    out["climate_direct"], out["climate_tangential"] = out["climate"] & direct, out["climate"] & out["passing"]
    out["energy_direct"], out["energy_tangential"] = out["energy_only"] & direct, out["energy_only"] & out["passing"]
    for kind in ("commitment", "action", "claim", "question"):
        out[f"climate_{kind}"] = out["climate"] & out[kind]
    out["boilerplate_on_subject"] = out["in_scope"] & out["boilerplate"]
    return out


def _share(a: float, b: float) -> float | None:
    return round(a / b, 4) if b else None


def _count(values: Any) -> int:
    """How many entries of a column of flags are true."""
    return int(np.asarray(values).sum())


def get_topic_row(source: str, period_kind: str, period: str, table: pd.DataFrame, labelled: pd.DataFrame, rates: dict[str, float]) -> TopicRow:
    """The row of one source and period. Pure.

    ``table`` holds the eligible passages of the source in the period (parent, stratum);
    ``labelled`` the labelled ones (parent, stratum and ``METRIC_FLAGS``); ``rates`` the share of
    each stratum labelled by design.
    """
    sizes = {str(k): int(len(v)) for k, v in table.groupby("stratum")}
    est = get_estimates(labelled, sizes, rates, flags=METRIC_FLAGS)
    scope = labelled.loc[labelled["in_scope"]]
    docs = len(set(table["parent"]))
    with_statement, with_climate = len(set(scope["parent"])), len(set(scope.loc[scope["climate"], "parent"]))
    author, mode = SOURCES[source]
    values: dict[str, Any] = {f: Estimate(**est[f]) for f in METRIC_FLAGS if f != "in_scope"}
    climate, on_subject = est["climate"]["total"], est["in_scope"]["total"]
    return TopicRow.model_validate({
        "source": source, "author": author, "mode": mode, "period_kind": period_kind, "period": period, "documents": docs,
        "documents_with_statement": with_statement, "documents_with_climate": with_climate, "passages": est["eligible"],
        "labelled": est["labelled"], "on_subject": Estimate(**est["in_scope"]), **values,
        "share_on_subject": _share(on_subject, est["eligible"]), "share_climate": _share(climate, est["eligible"]),
        "share_climate_of_on_subject": _share(climate, on_subject),
        "share_tangential_of_climate": _share(est["climate_tangential"]["total"], climate),
        "share_commitment_of_climate": _share(est["climate_commitment"]["total"], climate),
        "share_documents_with_climate": _share(with_climate, docs), "share_documents_with_statement": _share(with_statement, docs)})


def get_call_rows(table: pd.DataFrame, labelled: pd.DataFrame) -> list[CallRow]:
    """Who brings climate up on calls, by year, by term and overall. Pure.

    ``table`` holds the passages of the three parts of calls (parent, group, term, year);
    ``labelled`` the labelled ones with ``in_scope`` and ``climate``.
    """
    calls = table.drop_duplicates("parent")[["parent", "term", "year"]].reset_index(drop=True)
    climate = labelled.loc[labelled["climate"]]
    part = {g: set(climate.loc[climate["group"] == g, "parent"]) for g in ("calls_prepared", "calls_answers", "calls_questions")}
    scope = set(labelled.loc[labelled["in_scope"], "parent"])
    flags = pd.DataFrame({
        "prepared": [p in part["calls_prepared"] for p in calls["parent"]], "answers": [p in part["calls_answers"] for p in calls["parent"]],
        "questions": [p in part["calls_questions"] for p in calls["parent"]], "scope": [p in scope for p in calls["parent"]]})
    calls = pd.concat([calls, flags], axis=1)
    out: list[CallRow] = []
    for kind, column in (("year", "year"), ("term", "term"), ("all", None)):
        groups = [("all", calls)] if column is None else [(str(k), v) for k, v in calls.groupby(column)]
        for period, sub in groups:
            anywhere = sub["prepared"] | sub["answers"] | sub["questions"]
            out.append(CallRow.model_validate({
                "period_kind": kind, "period": period, "calls": int(len(sub)), "climate_anywhere": _count(anywhere),
                "climate_in_prepared": _count(sub["prepared"]), "climate_in_questions": _count(sub["questions"]),
                "climate_in_answers": _count(sub["answers"]), "climate_only_after_prepared": _count(anywhere & ~sub["prepared"]),
                "energy_or_climate_anywhere": _count(sub["scope"])}))
    return out


def get_phrase_rows(passages: pd.DataFrame, phrases: dict[str, str]) -> list[PhraseRow]:
    """Documents that use each marker phrase, by kind of document, year and term. Pure.

    ``passages`` holds every passage with ``kind`` (pres_speech, pres_written, calls, reports),
    ``parent``, ``term``, ``year`` and ``text``.
    """
    docs = passages.drop_duplicates(["kind", "parent"])[["kind", "parent", "term", "year"]]
    out: list[PhraseRow] = []
    for phrase, pattern in phrases.items():
        hit = passages.loc[passages["text"].str.contains(re.compile(pattern), regex=True), ["kind", "parent"]].drop_duplicates()
        marked = docs.merge(hit.assign(hit=True), on=["kind", "parent"], how="left")
        marked["hit"] = marked["hit"].eq(True)
        for period_kind, column in (("year", "year"), ("term", "term")):
            for key, sub in marked.groupby(["kind", column]):
                kind, period = cast(tuple[Any, Any], key)
                out.append(PhraseRow.model_validate({"phrase": phrase, "kind": kind, "period_kind": period_kind, "period": str(period),
                                                     "documents": int(len(sub)), "documents_with_phrase": _count(sub["hit"])}))
    return out


TERM_ORDER = ("obama", "trump_1", "biden", "trump_2")
PANEL_YEARS = tuple(range(2013, 2025))  # the full years of the window; later years are partial


def get_quarter_rows(docs: pd.DataFrame) -> list[QuarterRow]:
    """Calls and presidential documents by calendar quarter. Pure.

    ``docs`` holds one row per document (``counts.get_parent_flags``) with ``kind``, ``date``
    (YYYY-MM-DD), ``in_scope`` and ``climate``. Reports and documents without a full date are left out.
    """
    keep = docs.loc[docs["kind"].isin(["calls", "pres_speech", "pres_written"]) & docs["date"].astype(str).str.match(r"^\d{4}-\d{2}-\d{2}")].copy()
    dates = keep["date"].astype(str)
    keep["quarter"] = dates.str[:4] + "Q" + ((dates.str[5:7].astype(int) - 1) // 3 + 1).astype(str)
    out = []
    for key, sub in keep.groupby(["kind", "quarter"]):
        kind, quarter = cast(tuple[Any, Any], key)
        out.append(QuarterRow.model_validate({"kind": kind, "quarter": quarter, "documents": int(len(sub)),
                                              "with_statement": _count(sub["in_scope"]), "with_climate": _count(sub["climate"])}))
    return out


def get_sector_rows(calls: pd.DataFrame) -> list[SectorRow]:
    """Calls by company sector and presidential term, and overall. Pure.

    ``calls`` holds one row per call with ``owner``, ``sector``, ``term``, ``in_scope`` and ``climate``.
    """
    out = []
    for sector, by_sector in calls.groupby("sector"):
        groups = [("all", "all", by_sector)] + [("term", str(t), sub) for t, sub in by_sector.groupby("term")]
        for kind, period, sub in groups:
            out.append(SectorRow.model_validate({"sector": str(sector), "period_kind": kind, "period": period, "companies": len(set(sub["owner"])),
                                                 "calls": int(len(sub)), "with_statement": _count(sub["in_scope"]), "with_climate": _count(sub["climate"])}))
    return out


def _panel(calls: pd.DataFrame, owners: set[str], name: str, kind: str, column: str) -> list[PanelRow]:
    sub = calls.loc[calls["owner"].isin(sorted(owners))]
    out = []
    for period, part in sub.groupby(column):
        per_company = part.groupby("owner")["climate"].mean()
        out.append(PanelRow.model_validate({
            "panel": name, "companies": len(owners), "period_kind": kind, "period": str(period), "calls": int(len(part)),
            "with_climate": _count(part["climate"]), "companies_with_climate": _count(per_company > 0),
            "mean_company_share": round(float(per_company.mean()), 4) if len(per_company) else None}))
    return out


def get_panel_rows(calls: pd.DataFrame) -> list[PanelRow]:
    """The same companies followed over time. Pure.

    Two fixed sets: companies with a call in each of the four presidential terms, followed by
    term; and companies with a call in every year of ``PANEL_YEARS``, followed by year.
    ``calls`` holds one row per call with ``owner``, ``term``, ``year`` and ``climate``.
    """
    terms = calls.groupby("owner")["term"].agg(lambda s: set(s))
    all_terms = {str(o) for o, v in terms.items() if set(TERM_ORDER) <= v}
    years = calls.groupby("owner")["year"].agg(lambda s: set(int(x) for x in s))
    all_years = {str(o) for o, v in years.items() if set(PANEL_YEARS) <= v}
    return (_panel(calls, all_terms, "calls in all four terms", "term", "term")
            + _panel(calls, all_years, "calls in every year 2013 to 2024", "year", "year"))


def get_change_rows(calls: pd.DataFrame) -> list[ChangeRow]:
    """How each company's share of calls with a climate statement moved between consecutive terms. Pure."""
    share = pd.DataFrame(calls.assign(climate=calls["climate"].astype(float)).pivot_table(index="owner", columns="term", values="climate",
                                                                                          aggfunc="mean"))
    out = []
    for a, b in zip(TERM_ORDER, TERM_ORDER[1:]):
        if a not in share.columns or b not in share.columns:
            continue
        both = pd.DataFrame(share[[a, b]]).dropna()
        first, second = np.asarray(both[a], dtype=float), np.asarray(both[b], dtype=float)
        change = second - first
        out.append(ChangeRow.model_validate({
            "from_term": a, "to_term": b, "companies": int(len(both)), "rose": int((change > 0).sum()), "fell": int((change < 0).sum()),
            "unchanged": int((change == 0).sum()), "mean_share_from": round(float(first.mean()), 4),
            "mean_share_to": round(float(second.mean()), 4), "median_change": round(float(np.median(change)), 4)}))
    return out
