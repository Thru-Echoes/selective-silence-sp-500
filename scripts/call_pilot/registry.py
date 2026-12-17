"""Step P0 of the call pilot: isolation from call metadata only, before any call text is read.

Builds company units (tickers that file the same call), a registry of every
sample call in the three call datasets, candidate duplicate groups across
datasets, the reserve split under the two options the pilot plan offers (by
company, or by call event), and a per-company eligibility table for the
pilot sample. Nothing here reads call text: the metadata reader asks for
named small columns and refuses the text columns.

Exports: ``TERMS``, ``INAUGURATIONS``, ``TEXT_COLUMNS``, ``HIGH_EXPOSURE_SECTORS``,
``CallSource``, ``CALL_SOURCES``, ``SplitRule``, ``SPLIT_RULES``,
``get_term_of_date``, ``read_call_metadata``, ``get_company_units``,
``get_registry``, ``get_candidate_groups``, ``get_identity_quarantine``,
``get_event_table``,
``get_report_units``, ``get_sides``, ``get_eligibility``,
``get_calendar_year_overlap``, ``SampleRule``, ``SAMPLE_RULE``,
``get_sample_eligible``, ``get_pilot_sample``, ``check_registry``,
``check_groups_whole``.
"""

from __future__ import annotations

import re
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from label_exploration.passages import get_reserve_value
from pydantic import BaseModel, ConfigDict, Field

TERMS = ("obama", "trump1", "biden", "trump2")
INAUGURATIONS = (date(2013, 1, 20), date(2017, 1, 20), date(2021, 1, 20), date(2025, 1, 20))
# Columns that hold call text in any of the three datasets; never read in P0.
TEXT_COLUMNS = frozenset(
    {
        "content",
        "turns",
        "transcript",
        "transcript_clean",
        "article_intro",
        "takeaways",
        "summary",
        "glossary",
        "title",
    }
)
# Sector names as the collection records them (Yahoo Finance's eleven sectors).
HIGH_EXPOSURE_SECTORS = ("Utilities", "Energy", "Basic Materials", "Industrials")
EXCLUDED_CHECKS = ("not_this_company",)
EXCLUDED_FLAGS = ("tiny_content",)


class CallSource(BaseModel):
    """One call dataset and the metadata columns P0 reads from it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    label: str = Field(..., description="Short dataset name used in every pilot record.")
    folder: str = Field(..., description="Folder under the external-datasets root.")
    columns: dict[str, str] = Field(
        ...,
        description="Registry field -> source column. Fields: ticker, date, period_year, "
        "period_quarter, and optionally cik, sector, company_check, flags, native_id.",
    )
    key_fields: tuple[str, ...] = Field(
        ..., description="Registry fields that together identify a row within the dataset."
    )


CALL_SOURCES = (
    CallSource(
        label="sp500_call_turns",
        folder="zcyeee__sp500-earnings-call-turns",
        columns={
            "ticker": "symbol",
            "date": "date",
            "period_year": "fiscal_year",
            "period_quarter": "fiscal_quarter",
            "cik": "cik",
            "sector": "sector",
            "company_check": "company_check",
            "flags": "flags",
        },
        key_fields=("raw_ticker", "period_year", "period_quarter"),
    ),
    CallSource(
        label="sp500_transcripts",
        folder="glopardo__sp500-earnings-transcripts",
        columns={
            "ticker": "ticker",
            "date": "earnings_date",
            "period_year": "year",
            "period_quarter": "quarter",
            "cik": "cik",
            "sector": "sector",
        },
        key_fields=("raw_ticker", "period_year", "period_quarter", "date_text"),
    ),
    CallSource(
        label="fool_transcripts",
        folder="Rogersurf__earnings-call-transcripts",
        columns={
            "ticker": "ticker",
            "date": "call_date",
            "period_year": "earnings_year",
            "period_quarter": "quarter",
            "native_id": "id",
        },
        key_fields=("native_id",),
    ),
)


class SplitRule(BaseModel):
    """One reserve split option: a salted SHA-256 hash of a unit id, as the existing reserve."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    option: str = Field(..., description="'company' or 'event'.")
    rule_id: str = Field(..., description="Version id of the rule; also its salt.")
    reserve_fraction: float = Field(..., gt=0, lt=1, description="Share of units held out.")


SPLIT_RULES = {
    "company": SplitRule(
        option="company", rule_id="cp-call-company-reserve-v1", reserve_fraction=0.5
    ),
    "event": SplitRule(option="event", rule_id="cp-call-event-reserve-v1", reserve_fraction=0.5),
}


def get_ticker(raw: object) -> str:
    """Ticker in the collection's form (upper case, class shares with a dot). Pure."""
    return re.sub(r"[-/]", ".", str(raw).strip().upper())


def get_term_of_date(d: date) -> str:
    """Presidential term in office on a date, or ``before_window``. Pure."""
    n = sum(d >= x for x in INAUGURATIONS)
    return TERMS[n - 1] if n else "before_window"


def _get_quarter(raw: object) -> float:
    """Quarter number from 1, 1.0, 'Q1' or similar; NaN when absent. Pure."""
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return float("nan")
    m = re.search(r"([1-4])", str(raw))
    return float(m.group(1)) if m else float("nan")


def read_call_metadata(external: Path, source: CallSource) -> pd.DataFrame:
    """Read one dataset's call metadata, one row per source row, never its text.

    Inputs: the external-datasets root and the dataset description.
    Output: columns dataset, source_file, source_row, raw_ticker, ticker,
    call_date (a ``date`` or None), date_text, period_year, period_quarter,
    cik, sector, company_check, flags, native_id, native_key.
    Side effects: reads Parquet files (named columns only).

    Raises
    ------
    ValueError : If a requested column is a text column.
    FileNotFoundError : If the dataset has no Parquet files.
    """
    import pyarrow.parquet as pq

    wanted = list(source.columns.values())
    if TEXT_COLUMNS & set(wanted):
        raise ValueError(f"P0 must not read text columns: {sorted(TEXT_COLUMNS & set(wanted))}")
    files = sorted((external / source.folder).rglob("*.parquet"))
    files = [f for f in files if ".cache" not in f.parts]
    if not files:
        raise FileNotFoundError(f"no Parquet files for {source.label} under {external}")
    frames = []
    for f in files:
        t = pq.read_table(f, columns=wanted).to_pandas()
        t = t.rename(columns={v: k for k, v in source.columns.items()})
        t.insert(0, "source_row", np.arange(len(t)))
        t.insert(0, "source_file", f"{source.folder}/{f.relative_to(external / source.folder)}")
        frames.append(t)
    df = pd.concat(frames, ignore_index=True)
    for field in ("cik", "sector", "company_check", "flags", "native_id"):
        if field not in df:
            df[field] = None
    df["dataset"] = source.label
    df["raw_ticker"] = df["ticker"].astype(str)
    df["ticker"] = df["ticker"].map(get_ticker)
    df["date_text"] = df["date"].astype(str)
    parsed = pd.to_datetime(df["date"], errors="coerce")
    df["call_date"] = [d.date() if not pd.isna(d) else None for d in parsed]
    df["period_year"] = pd.to_numeric(df["period_year"], errors="coerce")
    df["period_quarter"] = df["period_quarter"].map(_get_quarter)
    df["flags"] = df["flags"].map(
        lambda v: ";".join(sorted(str(x) for x in v)) if isinstance(v, (list, np.ndarray)) else ""
    )
    df["cik"] = pd.to_numeric(df["cik"], errors="coerce")
    key = df[source.key_fields[0]].map(str)
    for field in source.key_fields[1:]:
        key = key + "|" + df[field].map(str)
    df["native_key"] = key
    keep = [
        "dataset",
        "source_file",
        "source_row",
        "raw_ticker",
        "ticker",
        "call_date",
        "date_text",
        "period_year",
        "period_quarter",
        "cik",
        "sector",
        "company_check",
        "flags",
        "native_id",
        "native_key",
    ]
    return pd.DataFrame(df[keep])


class _UnionFind:
    """Disjoint sets over hashable items (internal helper for grouping)."""

    def __init__(self) -> None:
        self.parent: dict[object, object] = {}

    def find(self, x: object) -> object:
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: object, b: object) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            lo, hi = sorted((ra, rb), key=str)
            self.parent[hi] = lo


def get_company_units(
    turns_meta: pd.DataFrame, companies: pd.DataFrame, reports_index: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Merge sample tickers that file the same call or list the same report into one unit.

    Rule: two sample tickers are one company unit for the reserve split when
    their calls in the turn-level dataset share an SEC filer id (CIK) on the
    same date (unless the dataset marks the call as another company's), or
    when the collection lists the same report PDF (same SHA-256) under both.
    The second case covers predecessor and successor companies that the
    collection gave one report; merging them keeps that file on one side of
    the split, which is the cautious direction. Pure.

    Inputs: turn-level metadata (``read_call_metadata``), the sample (columns
    company_id, name) and the report index (company_id, sha256, preferred).
    Output: (units with columns company_id, company_unit; pairs with columns
    ticker_a, ticker_b, shared_calls, shared_reports, same_name).
    """
    ids = set(companies["company_id"])
    t = turns_meta.loc[
        turns_meta["ticker"].isin(sorted(ids))
        & turns_meta["cik"].notna()
        & turns_meta["call_date"].notna()
        & ~turns_meta["company_check"].isin(EXCLUDED_CHECKS)
    ]
    calls: dict[tuple[str, str], int] = {}
    for tickers in t.groupby(["cik", "call_date"])["ticker"].agg(lambda s: tuple(sorted(set(s)))):
        for i, a in enumerate(tickers):
            for b in tickers[i + 1 :]:
                calls[(a, b)] = calls.get((a, b), 0) + 1
    rep = reports_index.loc[
        (reports_index["preferred"].astype(int) == 1)
        & reports_index["company_id"].isin(sorted(ids))
    ]
    reps: dict[tuple[str, str], int] = {}
    for tickers in rep.groupby("sha256")["company_id"].agg(lambda s: tuple(sorted(set(s)))):
        for i, a in enumerate(tickers):
            for b in tickers[i + 1 :]:
                reps[(a, b)] = reps.get((a, b), 0) + 1
    uf = _UnionFind()
    for c in sorted(ids):
        uf.find(c)
    for a, b in list(calls) + list(reps):
        uf.union(a, b)
    members: dict[object, list[str]] = {}
    for c in sorted(ids):
        members.setdefault(uf.find(c), []).append(c)
    unit_of = {c: "+".join(sorted(m)) for m in members.values() for c in m}
    names = dict(zip(companies["company_id"], companies["name"].fillna("").str.lower()))

    def _base(n: str) -> str:
        return re.sub(r"\b(class [a-c]|series [a-c])\b", "", n).strip(" ,.")

    units = pd.DataFrame(
        {"company_id": sorted(ids), "company_unit": [unit_of[c] for c in sorted(ids)]}
    )
    pair_rows = [
        {
            "ticker_a": a,
            "ticker_b": b,
            "shared_calls": calls.get((a, b), 0),
            "shared_reports": reps.get((a, b), 0),
            "same_name": _base(names.get(a, "")) == _base(names.get(b, "")),
        }
        for (a, b) in sorted(set(calls) | set(reps))
    ]
    cols = pd.Index(["ticker_a", "ticker_b", "shared_calls", "shared_reports", "same_name"])
    return units, pd.DataFrame(pair_rows, columns=cols)


def get_registry(meta: pd.DataFrame, units: pd.DataFrame) -> pd.DataFrame:
    """One row per sample call per dataset, with the reason a row is left out (if any).

    Rows of tickers outside the sample are dropped (counted by the caller).
    Row-level reasons, in order: ``no_date``; ``same_date_copy`` (a second row
    of the same company unit, dataset and date, such as one call filed under
    two share classes; a row the dataset accepts as the company's own is kept
    before one it marks as another company's, then the first by ticker and
    key); ``not_this_company`` (the turn-level dataset says the call is
    another company's); ``tiny_content`` (flagged as nearly empty). Group-level
    reasons are added by ``get_candidate_groups``. Pure.
    """
    unit_of = dict(zip(units["company_id"], units["company_unit"]))
    r = meta.loc[meta["ticker"].isin(unit_of)].copy()
    r["company_unit"] = r["ticker"].map(unit_of)
    r["_other"] = r["company_check"].isin(EXCLUDED_CHECKS)
    r = r.sort_values(
        ["company_unit", "dataset", "call_date", "_other", "ticker", "native_key"],
        na_position="last",
    )
    reason = pd.Series("", index=r.index, dtype=object)
    reason[r["call_date"].isna()] = "no_date"
    dated = reason == ""
    dup = r.loc[dated].duplicated(subset=["company_unit", "dataset", "call_date"], keep="first")
    reason[dup[dup].index] = "same_date_copy"
    reason[(reason == "") & r["_other"]] = "not_this_company"
    flagged = r["flags"].map(lambda f: any(x in f.split(";") for x in EXCLUDED_FLAGS))
    reason[(reason == "") & flagged] = "tiny_content"
    r["excluded_reason"] = reason
    return r.drop(columns=["_other"]).reset_index(drop=True)


_GROUPED = ("", "not_this_company", "tiny_content")


def get_candidate_groups(registry: pd.DataFrame, window_days: int = 3) -> pd.DataFrame:
    """Attach candidate duplicate groups and apply group-level exclusions.

    Calls of one company unit in different datasets within ``window_days`` of
    each other are linked, and linked calls form one group. Rows the
    turn-level dataset marks as another company's call, and nearly empty
    rows, are grouped too, so their copies in other datasets are found:

    - a group whose turn-level rows are all another company's call is that
      company's call, and its other rows are excluded as
      ``other_company_call``;
    - a group that also holds a turn-level row of the company's own call is
      kept when every "another company" row has the same SEC filer id as an
      own row (it is a copy of the same call, recorded as ``same_call_copy``),
      and otherwise set aside as ``mixed_company_group``.

    A candidate group is not proof of identity; the texts are compared later on
    the explore side. A group with two kept rows from the same dataset is
    flagged as ambiguous and kept whole. Pure.

    Output: the registry with group_id (on every grouped row), and
    group_size, group_datasets and group_ambiguous counted over kept rows.
    """
    r = registry.copy()
    grouped = r.loc[r["excluded_reason"].isin(_GROUPED)]
    uf = _UnionFind()
    for _, g in grouped.groupby("company_unit", sort=True):
        g = g.sort_values("call_date")
        idx = list(g.index)
        dates = list(g["call_date"])
        ds = list(g["dataset"])
        for i in range(len(idx)):
            uf.find(idx[i])
            j = i + 1
            while j < len(idx) and (dates[j] - dates[i]).days <= window_days:
                if ds[j] != ds[i]:
                    uf.union(idx[i], idx[j])
                j += 1
    r["group_root"] = pd.Series({i: uf.find(i) for i in grouped.index})
    for _, g in r.loc[grouped.index].groupby("group_root"):
        turns = g.loc[g["dataset"] == "sp500_call_turns"]
        other = turns.loc[turns["excluded_reason"] == "not_this_company"]
        if other.empty:
            continue
        own = turns.loc[turns["excluded_reason"] != "not_this_company"]
        if own.empty:
            rest = g.index[g["excluded_reason"] == ""]
            r.loc[rest, "excluded_reason"] = "other_company_call"
        elif set(other["cik"].dropna()) <= set(own["cik"].dropna()) and other["cik"].notna().all():
            r.loc[other.index, "excluded_reason"] = "same_call_copy"
        else:
            rest = g.index[g["excluded_reason"] == ""]
            r.loc[rest, "excluded_reason"] = "mixed_company_group"
    info = (
        r.loc[grouped.index]
        .groupby("group_root")
        .agg(unit=("company_unit", "first"), first_date=("call_date", "min"))
        .sort_values(["unit", "first_date"])
    )
    info["k"] = info.groupby(["unit", "first_date"]).cumcount()
    info["group_id"] = [
        f"{u}|{d.isoformat()}|{k}" for u, d, k in zip(info["unit"], info["first_date"], info["k"])
    ]
    r["group_id"] = ""
    r.loc[grouped.index, "group_id"] = r.loc[grouped.index, "group_root"].map(info["group_id"])
    r = get_identity_quarantine(r)
    live = r.loc[r["excluded_reason"] == ""]
    stats = live.groupby("group_id").agg(
        size=("dataset", "size"),
        datasets=("dataset", lambda s: ";".join(sorted(set(s)))),
        n_distinct=("dataset", "nunique"),
    )
    r.loc[live.index, "group_size"] = live["group_id"].map(stats["size"])
    r.loc[live.index, "group_datasets"] = live["group_id"].map(stats["datasets"])
    r.loc[live.index, "group_ambiguous"] = live["group_id"].map(stats["size"] > stats["n_distinct"])
    return r.drop(columns=["group_root"])


def get_identity_quarantine(registry: pd.DataFrame) -> pd.DataFrame:
    """Hold back calls whose company cannot be confirmed from metadata (reused tickers).

    For a company unit whose turn-level rows include another company's calls
    dated before the unit's first own turn-level call, the ticker most likely
    belonged to another company then. Kept rows of the other datasets dated
    before that first own call get ``identity_unverified``, since those
    datasets carry no company check (for example DOC, Physicians Realty
    Trust's ticker until Healthpeak took it in 2024). A unit with other
    companies' turn-level calls and no own turn-level call has all its other
    rows held back. Pure.
    """
    r = registry.copy()
    turns = r.loc[(r["dataset"] == "sp500_call_turns") & r["call_date"].notna()]
    own = turns.loc[~turns["excluded_reason"].isin(["not_this_company", "same_date_copy"])]
    other = turns.loc[turns["excluded_reason"] == "not_this_company"]
    first_own = own.groupby("company_unit")["call_date"].min()
    first_other = other.groupby("company_unit")["call_date"].min()
    for unit, d_other in first_other.items():
        cut = first_own.get(unit)
        if cut is not None and d_other >= cut:
            continue
        rows = (
            (r["company_unit"] == unit)
            & (r["dataset"] != "sp500_call_turns")
            & (r["excluded_reason"] == "")
        )
        if cut is not None:
            rows = rows & r["call_date"].map(lambda d: d is not None and d < cut)
        r.loc[rows, "excluded_reason"] = "identity_unverified"
    return r


def get_event_table(registry: pd.DataFrame) -> pd.DataFrame:
    """One row per call event (candidate group): unit, date, term and datasets. Pure.

    The event date is the earliest call date in the group.
    """
    live = registry.loc[registry["excluded_reason"] == ""]
    ev = (
        live.groupby("group_id")
        .agg(
            company_unit=("company_unit", "first"),
            event_date=("call_date", "min"),
            datasets=("group_datasets", "first"),
            size=("group_size", "first"),
            ambiguous=("group_ambiguous", "first"),
        )
        .reset_index()
    )
    ev["term"] = ev["event_date"].map(get_term_of_date)
    ev["has_fool"] = ev["datasets"].str.contains("fool_transcripts")
    ev["fool_overlap"] = ev["has_fool"] & (ev["datasets"] != "fool_transcripts")
    ev["after_15_may_2025"] = ev["event_date"] > date(2025, 5, 15)
    return ev


def get_report_units(reports_index: pd.DataFrame, units: pd.DataFrame) -> pd.DataFrame:
    """Preferred reports of the new collection with their company unit and report unit id.

    The report unit id is ``<company unit>|<PDF SHA-256>``, so one file listed
    under two share classes is one unit. Pure.
    """
    unit_of = dict(zip(units["company_id"], units["company_unit"]))
    r = reports_index.loc[reports_index["preferred"].astype(int) == 1].copy()
    missing = sorted(set(r["company_id"]) - set(unit_of))
    if missing:
        raise ValueError(f"reports for companies outside the sample: {missing[:5]}")
    r["company_unit"] = r["company_id"].map(unit_of)
    r["report_unit"] = r["company_unit"] + "|" + r["sha256"]
    return r


def get_sides(
    unit_ids: pd.Series,
    rule: SplitRule,
    forced_explore: set[str],
    forced_reserve: set[str],
) -> pd.DataFrame:
    """Assign each unit to explore or reserve by the salted hash, with forced exceptions.

    A unit read in earlier work is forced to explore; a unit whose document is
    on the reserve side of the existing reserve stays reserve; a unit in both
    sets goes to explore and is reported as a conflict. Pure.

    Output: columns unit, hash_value, side, reason.
    """
    rows = []
    for u in sorted(set(unit_ids)):
        v = get_reserve_value(rule.rule_id, u)
        if u in forced_explore:
            side, why = "explore", "conflict" if u in forced_reserve else "forced_explore"
        elif u in forced_reserve:
            side, why = "reserve", "forced_reserve"
        else:
            side, why = ("reserve" if v < rule.reserve_fraction else "explore"), "hash"
        rows.append({"unit": u, "hash_value": v, "side": side, "reason": why})
    return pd.DataFrame(rows, columns=pd.Index(["unit", "hash_value", "side", "reason"]))


def get_eligibility(
    events: pd.DataFrame,
    reports: pd.DataFrame,
    sectors: pd.Series,
    company_sides: pd.DataFrame,
    event_sides: pd.DataFrame,
    min_terms: int,
) -> pd.DataFrame:
    """Per company unit: sector, call events per term and dataset, provider overlap,
    reports, sides under both split options, and eligibility for the pilot sample. Pure.

    Inputs: the event table, report units, sector per company unit, and the
    side tables of the company and event options (``get_sides``). A company is
    eligible when its sector is known and it has call events in at least
    ``min_terms`` of the four terms (all events under the company option;
    explore-side events under the event option).
    """
    es = pd.DataFrame({"group_id": event_sides["unit"], "event_side": event_sides["side"]})
    ev = events.merge(es, on="group_id", how="left")
    if bool(ev["event_side"].isna().any()):
        raise ValueError("an event has no side under the event option")
    units = sorted(set(sectors.index))
    rows = []
    cside = dict(zip(company_sides["unit"], company_sides["side"]))
    creason = dict(zip(company_sides["unit"], company_sides["reason"]))
    for u in units:
        e = ev.loc[ev["company_unit"] == u]
        ex = e.loc[e["event_side"] == "explore"]
        rep = reports.loc[reports["company_unit"] == u]
        row: dict[str, object] = {
            "company_unit": u,
            "sector": sectors[u],
            "high_exposure": sectors[u] in HIGH_EXPOSURE_SECTORS,
            "events": len(e),
            "events_ambiguous": int(e["ambiguous"].astype(bool).sum()),
            "events_fool_overlap": int(e["fool_overlap"].sum()),
            "events_after_15_may_2025": int(e["after_15_may_2025"].sum()),
            "reports": len(rep),
            "report_years": ";".join(str(y) for y in sorted(set(rep["reporting_year"]))),
            "side_company_option": cside.get(u, ""),
            "reason_company_option": creason.get(u, ""),
            "explore_events_event_option": len(ex),
            "explore_fool_overlap_event_option": int(ex["fool_overlap"].sum()),
        }
        per_term = {t: int((e["term"] == t).sum()) for t in TERMS}
        explore_per_term = {t: int((ex["term"] == t).sum()) for t in TERMS}
        for t in TERMS:
            row[f"events_{t}"] = per_term[t]
            row[f"explore_events_{t}_event_option"] = explore_per_term[t]
        for ds in ("sp500_call_turns", "sp500_transcripts", "fool_transcripts"):
            row[f"events_with_{ds}"] = int(e["datasets"].str.contains(ds).sum())
        terms_with_calls = sum(n > 0 for n in per_term.values())
        explore_terms = sum(n > 0 for n in explore_per_term.values())
        row["terms_with_calls"] = terms_with_calls
        row["explore_terms_event_option"] = explore_terms
        known = sectors[u] != "unknown"
        row["eligible_company_option"] = bool(
            known and cside.get(u, "") == "explore" and terms_with_calls >= min_terms
        )
        row["eligible_event_option"] = bool(known and explore_terms >= min_terms)
        rows.append(row)
    return pd.DataFrame(rows)


def get_calendar_year_overlap(calls_vs_reports: pd.DataFrame) -> int:
    """Companies with a report and a call in the same calendar year, in each of Trump's first
    term, Biden's term and Trump's second term (calendar years placed by year). Pure.
    """

    def _term(y: int) -> str:
        return (
            "obama" if y <= 2016 else "trump1" if y <= 2020 else "biden" if y <= 2024 else "trump2"
        )

    calls = calls_vs_reports[["fool_transcripts", "sp500_call_turns", "sp500_transcripts"]].sum(
        axis=1
    )
    both = calls_vs_reports.loc[(calls_vs_reports["reports_published"] > 0) & (calls > 0)]
    terms = both.groupby("company_id")["year"].agg(lambda s: {_term(int(y)) for y in s})
    return int(sum({"trump1", "biden", "trump2"} <= s for s in terms))


class SampleRule(BaseModel):
    """Which company units the pilot sample may draw from, beyond the P0 eligibility."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    min_events_per_term: int = Field(
        ..., ge=1, description="Call events a term needs before it counts as covered."
    )
    min_terms: int = Field(..., ge=1, le=4, description="Covered terms a company needs.")
    min_reports: int = Field(..., ge=0, description="Reports in the collection a company needs.")
    require_call_after_15_may_2025: bool = Field(
        ..., description="Whether a company needs a call in the period only Fool covers."
    )


SAMPLE_RULE = SampleRule(
    min_events_per_term=4, min_terms=3, min_reports=3, require_call_after_15_may_2025=True
)


def get_sample_eligible(eligibility: pd.DataFrame, option: str, rule: SampleRule) -> pd.Series:
    """Company units the pilot sample may draw from under one split option. Pure.

    On top of the P0 eligibility (known sector; explore side under the company
    option), a unit needs ``rule.min_events_per_term`` call events in each of at
    least ``rule.min_terms`` terms (explore-side events under the event option),
    at least ``rule.min_reports`` reports, and, if required, a call after 15 May
    2025. The pilot tests report measures and the Fool-only period on the same
    companies, so a company without them cannot exercise the pipeline.
    """
    prefix = "events_{}" if option == "company" else "explore_events_{}_event_option"
    covered = sum(
        (eligibility[prefix.format(t)] >= rule.min_events_per_term).astype(int) for t in TERMS
    )
    ok = (
        eligibility[f"eligible_{option}_option"].astype(bool)
        & (pd.Series(covered, index=eligibility.index) >= rule.min_terms)
        & (eligibility["reports"] >= rule.min_reports)
    )
    if rule.require_call_after_15_may_2025:
        ok = ok & (eligibility["events_after_15_may_2025"] > 0)
    return pd.Series(ok, index=eligibility.index, name="eligible_sample")


def get_pilot_sample(
    eligibility: pd.DataFrame,
    option: str,
    seed: int,
    n_per_stratum: int = 5,
    n_per_stratum_stage2: int = 25,
    min_fool_overlap_companies: int = 3,
    n_per_stratum_stage3: int | None = None,
) -> pd.DataFrame:
    """Draw the nested pilot samples (10 companies, then 50, optionally 100) under one option.

    Within each stratum (high climate exposure or not), the units marked in
    ``eligible_sample`` (``get_sample_eligible``) are ordered by a salted
    SHA-256 of the unit id (salt ``sample-<seed>``), so removing or adding one
    unit does not reorder the others. The 10 are the first ``n_per_stratum`` of each order. If fewer
    than ``min_fool_overlap_companies`` of them have an explore-side call
    event held in Fool and another dataset, the last-drawn units without one
    are swapped for the next units in the same stratum that have one,
    alternating strata starting with the other stratum. The 50 are the 10
    plus the next units of each order up to ``n_per_stratum_stage2`` per
    stratum; with ``n_per_stratum_stage3``, the 100 are the 50 plus the next
    units up to that number per stratum, so the 10 and the 50 are unchanged.
    Pure.

    Output: columns company_unit, stratum, order, stage (10, 50 or 100).

    Raises
    ------
    ValueError : If a stratum has too few eligible units or the overlap
        requirement cannot be met.
    """
    elig_col = "eligible_sample"
    if elig_col not in eligibility:
        raise ValueError("eligibility needs an eligible_sample column (get_sample_eligible)")
    overlap_col = (
        "events_fool_overlap" if option == "company" else "explore_fool_overlap_event_option"
    )
    orders: dict[str, list[str]] = {}
    for stratum, high in (("high_exposure", True), ("other", False)):
        pool = sorted(
            eligibility.loc[
                eligibility[elig_col] & (eligibility["high_exposure"] == high), "company_unit"
            ]
        )
        need = max(n_per_stratum_stage2, n_per_stratum_stage3 or 0)
        if len(pool) < need:
            raise ValueError(f"stratum {stratum} has {len(pool)} eligible units, needs {need}")
        orders[stratum] = sorted(pool, key=lambda u: get_reserve_value(f"sample-{seed}", u))
    has_overlap = dict(zip(eligibility["company_unit"], eligibility[overlap_col] > 0))
    picked = {s: o[:n_per_stratum] for s, o in orders.items()}

    def _n_overlap() -> int:
        return sum(has_overlap[u] for s in picked for u in picked[s])

    turn = ["other", "high_exposure"]
    k = 0
    while _n_overlap() < min_fool_overlap_companies:
        s = turn[k % 2]
        k += 1
        drop = next((u for u in reversed(picked[s]) if not has_overlap[u]), None)
        add = next((u for u in orders[s] if u not in picked[s] and has_overlap[u]), None)
        if drop is None or add is None:
            if k > 2 * len(eligibility):
                raise ValueError("cannot meet the provider-overlap requirement")
            continue
        picked[s] = [u for u in picked[s] if u != drop] + [add]
    rows = []
    for s, order in orders.items():
        stage2 = (
            list(picked[s])
            + [u for u in order if u not in picked[s]][: n_per_stratum_stage2 - len(picked[s])]
        )
        stage3 = (
            [u for u in order if u not in stage2][: n_per_stratum_stage3 - len(stage2)]
            if n_per_stratum_stage3
            else []
        )
        for u in stage2 + stage3:
            rows.append(
                {
                    "company_unit": u,
                    "stratum": s,
                    "order": order.index(u),
                    "stage": 10 if u in picked[s] else 50 if u in stage2 else 100,
                }
            )
    return pd.DataFrame(rows).sort_values(["stage", "stratum", "order"]).reset_index(drop=True)


def check_registry(registry: pd.DataFrame) -> list[str]:
    """Problems that stop the pilot: rows without provenance, kept rows whose key is not unique
    in their dataset, kept rows without a group. Excluded rows (for example rows with no date)
    may share a key. Pure.
    """
    problems = []
    for col in ("dataset", "source_file", "native_key", "company_unit"):
        if bool(registry[col].isna().any()) or bool((registry[col].astype(str) == "").any()):
            problems.append(f"registry rows without {col}")
    if bool((registry["source_row"] < 0).any()):
        problems.append("negative source_row")
    live = registry["excluded_reason"] == ""
    dup = registry.loc[live].duplicated(subset=["dataset", "native_key"], keep=False)
    if bool(dup.any()):
        problems.append(f"{int(dup.sum())} kept rows share a dataset key")
    if bool((registry.loc[live, "group_id"].astype(str) == "").any()):
        problems.append("live rows without a candidate group")
    return problems


def check_groups_whole(registry: pd.DataFrame, side_of_row: pd.Series) -> int:
    """Number of candidate groups whose rows fall on both sides of a split. Pure."""
    live = registry["excluded_reason"] == ""
    sides = pd.DataFrame({"g": registry.loc[live, "group_id"], "s": side_of_row[live]})
    return int((sides.groupby("g")["s"].nunique() > 1).sum())
