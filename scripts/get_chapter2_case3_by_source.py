"""Tables by source, presidential term and sector group for the Chapter 2 case study of US
presidents and S&P 500 companies.

The chapter's cluster table pools the company passages projected onto the presidential reference
map (``env_pres_unit_core_centred``, 12 clusters): 11,218 passages, 9,853 of them from
sustainability reports and 1,365 from earnings calls. This script reports the two sources apart,
follows the map's clusters over the four presidential terms, splits the companies into two sector
groups, tabulates how reports relate to presidential terms, and repeats the refit comparison by
source. It tabulates saved outputs only: it fits no map, codes no passage and collects no data.

Conventions, as in the pooled cluster table (``get_chapter2_comparison.py where``):
- a share is a count of projected passages divided by the projected passages of that source
  (and term), without sampling weights;
- a 95% interval is the 2.5th to 97.5th percentile of the share over 2,000 resamples of whole
  companies with replacement.
Shares weighted by each passage's recorded inclusion probability are written beside them as a
check, in files whose names end in ``_weighted``.

Subcommands (``all`` runs every one in this order):
- ``clusters``: cluster shares by source, by source and term, and the change between consecutive
  terms; the same weighted, and the changes among the companies present in both terms; the same
  shares for each part of a call, and for reports by the term of the file date; the presidential
  reference units by kind of text, and each reading of the source table against two benchmarks
  under every check; the share of all passages that is environmental, split by cluster.
- ``reports``: file dates of the sustainability reports against the year each report covers, and
  the report row of the environmental-share table under four rules for the term of a report.
- ``sectors``: the two sector groups: companies, cluster shares overall and by term, and the
  environmental share by term, whole and split by cluster.
- ``refit``: the largest change of a cluster's share between the reported map and each refit map,
  for calls and for reports.
- ``coverage``: the last date of each source in 2026 (reads the local passage table).
- ``unscreened``: the nearest-neighbour vote for every eligible company passage, including those
  the screening step did not project; the cluster shares and the split of the environmental
  share without that step (reads the local vectors; computes the vote, fits nothing). A check of
  the screening step: the tables above keep it.
- ``numbers``: ``NUMBERS.md``, every table formatted for the text with its source file.
- ``record``: ``record.json``, with the SHA-256 of every input and output.

Side effects: reads committed result files and, for ``coverage`` and ``unscreened``, local files
under ``$REAP_DATA``; writes ``results/chapter2_case3_by_source/`` (ids, counts and shares; no
text).
Seeds: positions 77 to 98 of ``seeds/analysis_seed_manifest_v2.json`` (``POSITIONS``).

Exports: ``get_projected``, ``get_resampled_counts``, ``get_interval``, ``get_direction``,
``get_cluster_tables``, ``get_common_company_changes``, ``get_reference_by_text_type``,
``get_weighted_shares``, ``get_coded_sample``, ``get_committed_estimates_checked``,
``get_file_date_terms``, ``get_report_date_summary``, ``get_refit_by_source``,
``get_parts_without_screening``, ``get_unscreened_tables``, ``get_support_by_year``, ``main``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import get_chapter2_comparison as cm  # noqa: E402
import run_env_checks as ec  # noqa: E402
from chapter2_additions import agreement as ag  # noqa: E402
from chapter2_additions import reference as rf  # noqa: E402
from source_combinations import records as rc  # noqa: E402
from source_combinations.corners import get_term  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
CP = REPO / "results/corporate_presidential"
C3 = CP / "case3_rebuild"
OUT = REPO / "results/chapter2_case3_by_source"
PLACED = C3 / "placement" / rf.NAME / "placed.csv.gz"
SAMPLE = CP / "env_coding/floor/sample_ids.csv"
CODES = CP / "env_coding/floor/codes.csv"
BY_PART_TERM = CP / "env_coding/floor/estimates/by_part_term.csv"
BY_PART_YEAR = CP / "env_coding/floor/estimates/by_part_year.csv"
REPORT_DATES = C3 / "table/report_dates.csv"
VERIFICATIONS = CP / "source_updates/report_collection/verifications.jsonl"
COMPANY_SET = C3 / "extension/company_set.csv"
OLD_LABELS = C3 / "label_review/chapter_labels.json"
POOLED = REPO / "results/chapter2_comparison/where_words_sit_case3.csv"
REFIT_PLACEMENTS = REPO / "results/chapter2_comparison/case3_placements_by_seed_set.csv.gz"
REFIT_POOLED = REPO / "results/chapter2_comparison/case3_matched_shares_fixed_12.csv"
SEED_AGREEMENT = C3 / "benchmark/seed_agreement" / rf.DATASET
SEED_MANIFEST = REPO / "seeds/analysis_seed_manifest_v2.json"
STATUS = "results/corporate_presidential/case3_rebuild/benchmark/STATUS.md"
SOURCE_TABLE = "cluster_shares_by_source.csv"
VECTOR_CACHE = "case3_rebuild/speech_map/_vectors"  # under $REAP_DATA: saved text vectors
VOTED = "eligible_passages_voted.csv.gz"
ALL_PASSAGES_UNSCREENED = "environmental_share_by_cluster_and_term_without_screening.csv"
# The placement saved each vote share to four decimals, so two shares of the same vote differ by
# at most half a unit of the fourth decimal, plus floating-point error.
VOTE_SHARE_TOLERANCE = 0.00006

K = 12
TERMS = ["obama", "trump_1", "biden", "trump_2"]
TERM_NAMES = {
    "obama": "Obama, second term",
    "trump_1": "Trump, first term",
    "biden": "Biden",
    "trump_2": "Trump, second term",
}
CALLS = ["calls_prepared", "calls_answers", "calls_questions"]
SOURCES = ["calls", "reports"]
SOURCE_NAMES = {"calls": "Earnings calls", "reports": "Sustainability reports", "pooled": "Both"}
GROUPS = ["high_exposure", "other"]
# Counts the chapter prints; the tabulation stops unless the saved placement reproduces them.
EXPECTED_BY_GROUP = {
    "calls_answers": 471,
    "calls_prepared": 738,
    "calls_questions": 156,
    "reports": 9853,
}
EXPECTED_BY_TERM = {"calls": [164, 352, 599, 250], "reports": [1017, 2294, 3778, 2764]}
EXPECTED_BY_CLUSTER = cm.VOTE_COUNTS
RESAMPLES = cm.RESAMPLES  # 2,000, as the pooled table
RESAMPLES_LARGE = 100000  # second draw: checks each reading and gives the widened intervals
FAMILY = 2 * K  # comparisons read together: 12 clusters for each of two sources
LEVEL = 0.95
REPS = 1000  # document bootstrap of the environmental share, as the committed estimates
COMMITTED_ESTIMATE_SEED = 7  # the seed the committed estimates used (run_env_checks.py)
POSITIONS = {
    "pooled": cm.RESAMPLE_POSITION,  # 73: reproduces the pooled table's own draw
    "calls": 77,
    "reports": 78,
    "calls_large": 79,
    "reports_large": 80,
    "calls|high_exposure": 81,
    "calls|other": 82,
    "reports|high_exposure": 83,
    "reports|other": 84,
    "report_row_file_date": 85,
    "report_row_file_date_window": 86,
    "sector_environmental_share": 87,
    "calls_prepared": 88,
    "calls_answers": 89,
    "calls_questions": 90,
    "reports_by_file_date": 91,
    "presidential_documents": 92,
    "sector_share_of_all_passages": 93,
    "calls_common_companies": 94,
    "reports_common_companies": 95,
    "calls_without_screening": 96,
    "reports_without_screening": 97,
    "report_row_year_covered_dated": 98,
}
# The four sectors the collection flags as high exposure (Yahoo Finance's sector names): the
# sectors usually grouped as high in carbon intensity.
HIGH_EXPOSURE_SECTORS = ["Basic Materials", "Energy", "Industrials", "Utilities"]
ALL_OF_GROUP = "all sectors of the group"
INAUGURATIONS = {2016: "2017-01-20", 2020: "2021-01-20", 2024: "2025-01-20"}
WINDOW_YEARS = (0, 2)  # file made in the year covered or one of the two years after it
RULE_YEAR = "year covered (as the chapter)"
RULE_FILE = "file date"
RULE_YEAR_DATED = "year covered, reports with a usable file date"
RULE_FILE_WINDOW = (
    f"file date, files made {WINDOW_YEARS[0]} to {WINDOW_YEARS[1]} years after the year covered"
)
# Labels as Table 2.5 of the chapter prints them (version 24, built on the Google Doc download of
# 7 December 2026). Clusters 1, 7, 8 and 10 were relabelled on 26 November 2026 after the label
# review; the other eight equal label_review/chapter_labels.json.
CLUSTER_LABELS = (
    "Clean-energy investment and jobs: tax credits, electric vehicles, solar",
    "Unscripted talk on the environment, mostly Trump's",
    "Climate change as a global problem: Paris, Glasgow, carbon, other countries",
    "Landscapes described in monument proclamations",
    "Conservation and public lands: parks, forests, stewardship",
    "Executive-order and regulatory language",
    "Management clauses of monument proclamations",
    "Lead pipes, drinking water and the Great Lakes",
    "Climate disasters and disaster aid, with fenceline pollution",
    "Burn pits and the toxic exposure of veterans",
    "International wildlife trade, whaling and fisheries",
    "The Flint water crisis",
)
RELABELLED = (1, 7, 8, 10)
CALL_PART_NAMES = {
    "calls_prepared": "Management, prepared remarks",
    "calls_answers": "Management, answers",
    "calls_questions": "Analysts, questions",
}
DOCUMENTS = CP / "env_coding/floor/documents.csv"
BENCHMARK_ALL = "all presidential units"
BENCHMARK_KIND = "presidential text of the same kind"
TEXT_TYPES = ["all", "speech", "written"]
SAME_KIND = {"calls": "speech", "reports": "written"}  # the presidential text of a source's kind
PARTS = [f"cluster_{c}" for c in range(K)]
NOT_PROJECTED = ["environmental_screened_out", "environmental_not_eligible"]


def _records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """Rows of a frame as dictionaries with string keys."""
    return [{str(k): v for k, v in r.items()} for r in frame.to_dict("records")]


def _text(frame: pd.DataFrame, column: str) -> np.ndarray:
    """One column as an array of strings."""
    return frame[column].to_numpy().astype(str)


def _where(frame: pd.DataFrame, mask: np.ndarray) -> pd.DataFrame:
    """The rows of a frame where ``mask`` holds, as a new frame."""
    return pd.DataFrame(frame.loc[mask]).reset_index(drop=True)


def _count(values: np.ndarray) -> dict[str, int]:
    """How often each value occurs, as a dictionary with string keys in sorted order."""
    names, counts = np.unique(values.astype(str), return_counts=True)
    return {str(a): int(b) for a, b in zip(names.tolist(), counts.tolist())}


def get_projected(repo: Path = REPO) -> pd.DataFrame:
    """The projected company passages, one row each: id, group, source, owner, term, year,
    cluster, weight (inverse inclusion probability), parent, sector and sector_group.

    Reads the saved placement, the sample with its inclusion probabilities and the company set.
    Raises ValueError unless the rows reproduce the chapter's counts: 11,218 passages, the four
    counts by part of source, the 12 cluster totals and the passages per source and term; and
    unless every passage has an inclusion probability and every company a known sector.
    """
    placed = pd.read_csv(repo / PLACED.relative_to(REPO))
    keep = (
        (_text(placed, "kind") == "out_of_sample")
        & (np.char.lower(_text(placed, "passes")) == "true")
        & np.isin(_text(placed, "group"), [*CALLS, "reports"])
    )
    columns = ["id", "group", "owner", "term", "year", "rule_now_cluster"]
    p = pd.DataFrame(_where(placed, keep)[columns]).rename(columns={"rule_now_cluster": "cluster"})
    sample = pd.read_csv(repo / SAMPLE.relative_to(REPO))
    p = p.merge(sample[["id", "parent", "incl_p"]], on="id", how="left", validate="one_to_one")
    incl = p["incl_p"].to_numpy(float)
    if not bool(np.isfinite(incl).all()) or bool((incl <= 0).any()):
        raise ValueError("a projected passage has no recorded inclusion probability")
    companies = pd.read_csv(repo / COMPANY_SET.relative_to(REPO))
    companies = companies.rename(columns={"company_unit": "owner"})
    p = p.merge(
        companies[["owner", "sector", "high_exposure", "status"]],
        on="owner",
        how="left",
        validate="many_to_one",
    )
    if not all(s.startswith("in_use") for s in _text(p, "status").tolist()):
        raise ValueError("a projected passage belongs to a company that is not in use")
    flagged = np.isin(_text(p, "sector"), HIGH_EXPOSURE_SECTORS)
    if not bool(np.array_equal(flagged, p["high_exposure"].to_numpy().astype(bool))):
        raise ValueError("the company set's high_exposure flag is not the four sectors")
    group = _text(p, "group")
    source = np.where(np.isin(group, CALLS), "calls", "reports")
    p = p.assign(
        source=source,
        weight=1.0 / incl,
        sector_group=np.where(flagged, "high_exposure", "other"),
    )
    term = _text(p, "term")
    by_group = _count(group)
    by_cluster = np.bincount(p["cluster"].to_numpy(), minlength=K).tolist()
    by_term = {s: [int(((source == s) & (term == t)).sum()) for t in TERMS] for s in SOURCES}
    if len(p) != 11218 or by_group != EXPECTED_BY_GROUP:
        raise ValueError(f"projected passages by part of source {by_group} differ from the chapter")
    if by_cluster != EXPECTED_BY_CLUSTER:
        raise ValueError(f"projected passages by cluster {by_cluster} differ from the chapter")
    if by_term != EXPECTED_BY_TERM:
        raise ValueError(f"projected passages by source and term {by_term} differ from the chapter")
    return pd.DataFrame(p.drop(columns=["high_exposure", "status", "incl_p"]))


def get_resampled_counts(
    cell: np.ndarray,
    owner: np.ndarray,
    weight: np.ndarray,
    n_cells: int,
    resamples: int,
    seed: int,
) -> np.ndarray:
    """Weighted counts per cell under resampling of whole companies with replacement, one row
    per resample. A resample draws as many companies as there are, as the pooled table's
    ``get_resampled_shares`` does, and is drawn again if it holds no passage. Raises ValueError
    when there is no passage at all. Pure given the seed.
    """
    rng = np.random.default_rng(seed)
    owners, inv = np.unique(owner, return_inverse=True)
    counts = np.zeros((len(owners), n_cells))
    np.add.at(counts, (inv, cell), weight)
    if not counts.sum() > 0:
        raise ValueError("there is no passage to resample")
    out = np.zeros((resamples, n_cells))
    for i in range(resamples):
        total = np.zeros(n_cells)
        while total.sum() == 0:
            total = counts[rng.integers(0, len(owners), len(owners))].sum(axis=0)
        out[i] = total
    return out


def get_interval(draws: np.ndarray, level: float = LEVEL) -> tuple[np.ndarray, np.ndarray]:
    """Lower and upper percentile bounds over the first axis of ``draws``. Raises ValueError when
    a draw is not finite (an empty cell in a resample), so no interval hides a missing value. Pure.
    """
    if not bool(np.isfinite(draws).all()):
        raise ValueError("a resample has an empty cell; its share is undefined")
    tail = (1.0 - level) / 2.0
    return np.quantile(draws, tail, axis=0), np.quantile(draws, 1.0 - tail, axis=0)


def get_direction(low: np.ndarray, high: np.ndarray, reference: np.ndarray | float) -> np.ndarray:
    """'above' where the interval lies above ``reference``, 'below' where it lies below it, and
    'includes' where it contains it. Pure."""
    return np.where(low > reference, "above", np.where(high < reference, "below", "includes"))


def _shares(counts: np.ndarray) -> np.ndarray:
    """Counts over a last axis of clusters, divided by their sum along it."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return counts / counts.sum(axis=-1, keepdims=True)


def _measures(counts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """From counts over (..., term, cluster): shares over all terms, shares within each term, and
    the change of the share from each term to the next."""
    by_term = _shares(counts)
    overall = _shares(counts.sum(axis=-2))
    return overall, by_term, by_term[..., 1:, :] - by_term[..., :-1, :]


def get_cluster_tables(
    passages: pd.DataFrame,
    reference_share: np.ndarray,
    seed: int,
    seed_large: int | None,
    weighted: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Cluster shares of one source's projected passages: over all terms, by term, and the change
    between consecutive terms, each with a 95% interval from one resampling of whole companies.

    ``passages`` has cluster, term, owner and weight. With ``weighted`` each passage counts by its
    weight, otherwise once, and the tables also give the sums of weights beside the counts of
    passages. ``companies`` counts the companies with at least one passage in the cell. With
    ``seed_large`` a second, larger draw adds the reading of the 95% interval under that draw
    and the interval widened for ``FAMILY`` comparisons (Bonferroni).
    Output: three frames without the source column. Pure given the seeds.
    """
    n_terms = len(TERMS)
    term = np.array([TERMS.index(t) for t in _text(passages, "term").tolist()])
    cluster = passages["cluster"].to_numpy()
    owner = passages["owner"].to_numpy()
    w = passages["weight"].to_numpy(float) if weighted else np.ones(len(passages))
    cell = term * K + cluster
    point = np.zeros(n_terms * K)
    np.add.at(point, cell, w)
    n = np.bincount(cell, minlength=n_terms * K).reshape(n_terms, K)
    names, inv = np.unique(owner, return_inverse=True)
    present = np.zeros((len(names), n_terms * K), bool)
    present[inv, cell] = True  # whether a company has a passage in a term and cluster
    present = present.reshape(len(names), n_terms, K)
    overall, by_term, change = _measures(point.reshape(n_terms, K))
    draws = get_resampled_counts(cell, owner, w, n_terms * K, RESAMPLES, seed)
    b_overall, b_term, b_change = _measures(draws.reshape(RESAMPLES, n_terms, K))
    o_low, o_high = get_interval(b_overall)
    t_low, t_high = get_interval(b_term)
    c_low, c_high = get_interval(b_change)
    source_table = pd.DataFrame(
        {
            "cluster": np.arange(K),
            "label": CLUSTER_LABELS,
            "reference_share": reference_share,
            "passages": n.sum(axis=0),
            "passages_of_source": int(n.sum()),
            "companies": present.any(axis=1).sum(axis=0),
            "companies_of_source": len(names),
            "share": overall,
            "share_low": o_low,
            "share_high": o_high,
            "interval_against_presidential_share": get_direction(o_low, o_high, reference_share),
        }
    )
    term_table = pd.DataFrame(
        {
            "term": np.repeat(TERMS, K),
            "cluster": np.tile(np.arange(K), n_terms),
            "label": np.tile(CLUSTER_LABELS, n_terms),
            "passages": n.ravel(),
            "passages_of_source_in_term": np.repeat(n.sum(axis=1), K),
            "companies": present.sum(axis=0).ravel(),
            "companies_of_source_in_term": np.repeat(present.any(axis=2).sum(axis=0), K),
            "share": by_term.ravel(),
            "share_low": t_low.ravel(),
            "share_high": t_high.ravel(),
        }
    )
    change_table = pd.DataFrame(
        {
            "from_term": np.repeat(TERMS[:-1], K),
            "to_term": np.repeat(TERMS[1:], K),
            "cluster": np.tile(np.arange(K), n_terms - 1),
            "label": np.tile(CLUSTER_LABELS, n_terms - 1),
            "share_from": by_term[:-1].ravel(),
            "share_to": by_term[1:].ravel(),
            "change": change.ravel(),
            "change_low": c_low.ravel(),
            "change_high": c_high.ravel(),
            "interval_against_zero": get_direction(c_low, c_high, 0.0).ravel(),
        }
    )
    if weighted:
        by_cell = point.reshape(n_terms, K)
        source_table["weighted_passages"] = by_cell.sum(axis=0)
        source_table["weighted_passages_of_source"] = float(by_cell.sum())
        term_table["weighted_passages"] = by_cell.ravel()
        term_table["weighted_passages_of_source_in_term"] = np.repeat(by_cell.sum(axis=1), K)
    if seed_large is not None:
        big = get_resampled_counts(cell, owner, w, n_terms * K, RESAMPLES_LARGE, seed_large)
        g_overall, _, g_change = _measures(big.reshape(RESAMPLES_LARGE, n_terms, K))
        family_level = 1.0 - (1.0 - LEVEL) / FAMILY
        low2, high2 = get_interval(g_overall)
        f_low, f_high = get_interval(g_overall, family_level)
        source_table["reading_in_larger_draw"] = get_direction(low2, high2, reference_share)
        source_table["share_low_widened"] = f_low
        source_table["share_high_widened"] = f_high
        source_table["widened_interval_against_presidential_share"] = get_direction(
            f_low, f_high, reference_share
        )
        low2, high2 = get_interval(g_change)
        f_low, f_high = get_interval(g_change, family_level)
        change_table["reading_in_larger_draw"] = get_direction(low2, high2, 0.0).ravel()
        change_table["change_low_widened"] = f_low.ravel()
        change_table["change_high_widened"] = f_high.ravel()
        change_table["widened_interval_against_zero"] = get_direction(f_low, f_high, 0.0).ravel()
    return source_table, term_table, change_table


def get_common_company_changes(passages: pd.DataFrame, seed: int) -> pd.DataFrame:
    """The change of each cluster's share between consecutive terms among the companies that have
    a projected passage of the source in both terms, with a 95% interval from resampling those
    companies. It holds the contributing companies fixed, which the full table does not.

    ``passages`` has cluster, term and owner for one source. Pair ``i`` of terms uses seed
    ``seed + i``. Output: one row per pair of terms and cluster. Raises ValueError when no
    company has passages in both terms of a pair. Pure given the seed.
    """
    term, owner = _text(passages, "term"), _text(passages, "owner")
    cluster = passages["cluster"].to_numpy()
    rows = []
    for i, (a, b) in enumerate(zip(TERMS[:-1], TERMS[1:])):
        both = np.intersect1d(owner[term == a], owner[term == b])
        if len(both) == 0:
            raise ValueError(f"no company has passages in both {a} and {b}")
        keep = np.isin(owner, both) & np.isin(term, [a, b])
        cell = (term[keep] == b).astype(int) * K + cluster[keep]
        point = np.bincount(cell, minlength=2 * K).reshape(2, K)
        draws = get_resampled_counts(
            cell, owner[keep], np.ones(int(keep.sum())), 2 * K, RESAMPLES, seed + i
        ).reshape(RESAMPLES, 2, K)
        shares, resampled = _shares(point), _shares(draws)
        low, high = get_interval(resampled[:, 1, :] - resampled[:, 0, :])
        rows.append(
            pd.DataFrame(
                {
                    "from_term": a,
                    "to_term": b,
                    "cluster": np.arange(K),
                    "label": CLUSTER_LABELS,
                    "companies_in_both_terms": len(both),
                    "passages_from": point[0],
                    "passages_to": point[1],
                    "share_from": shares[0],
                    "share_to": shares[1],
                    "change": shares[1] - shares[0],
                    "change_low": low,
                    "change_high": high,
                    "interval_against_zero": get_direction(low, high, 0.0),
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def get_reference_by_text_type(
    reference: pd.DataFrame, resamples: int, seed: int
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """The presidential reference units by cluster, for all units, for speech and for written
    documents: units, share, and a 95% interval of the share from resampling whole presidential
    documents with replacement.

    ``reference`` has group (pres_speech or pres_written), parent (the document) and
    chapter_cluster. Output: the table, and for each kind of text the resampled shares (one row
    per resample), from one set of resamples. Pure given the seed.
    """
    kind = np.where(_text(reference, "group") == "pres_speech", 0, 1)
    cell = kind * K + reference["chapter_cluster"].to_numpy()
    point = np.bincount(cell, minlength=2 * K).reshape(2, K)
    draws = get_resampled_counts(
        cell, reference["parent"].to_numpy(), np.ones(len(reference)), 2 * K, resamples, seed
    ).reshape(resamples, 2, K)
    counts = {
        "all": (point.sum(axis=0), draws.sum(axis=1)),
        "speech": (point[0], draws[:, 0, :]),
        "written": (point[1], draws[:, 1, :]),
    }
    rows, shares = [], {}
    for name in TEXT_TYPES:
        n, resampled = counts[name]
        shares[name] = _shares(resampled)
        low, high = get_interval(shares[name])
        rows.append(
            pd.DataFrame(
                {
                    "text_type": name,
                    "cluster": np.arange(K),
                    "label": CLUSTER_LABELS,
                    "units": n,
                    "units_of_text_type": int(n.sum()),
                    "share": n / n.sum(),
                    "share_low": low,
                    "share_high": high,
                }
            )
        )
    return pd.concat(rows, ignore_index=True), shares


def get_weighted_shares(
    d: pd.DataFrame, by: list[str], measures: list[str], reps: int, seed: int
) -> pd.DataFrame:
    """Weighted share of each 0/1 ``measures`` column within each ``by`` cell, with the 2.5th and
    97.5th percentile over ``reps`` resamples of documents within the cell.

    ``d`` has the measure columns, ``w`` and ``parent``. The draws are those of
    ``run_env_checks.get_estimates`` for the same rows, cells and seed, whatever the measures, so
    a measure both functions hold gets the same interval from both. Pure given the seed.
    """
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    for key, g in d.groupby(by):
        key = key if isinstance(key, tuple) else (key,)
        parents = g["parent"].to_numpy()
        docs = np.asarray(g["parent"].unique())
        idx = {p: np.flatnonzero(parents == p) for p in docs}
        y = {m: g[m].to_numpy(float) for m in measures}
        w = g["w"].to_numpy(float)
        boots: dict[str, list[float]] = {m: [] for m in measures}
        for _ in range(reps):
            pick = np.concatenate([idx[p] for p in rng.choice(docs, size=len(docs), replace=True)])
            for m in measures:  # one measure at a time, the committed estimator's own arithmetic
                boots[m].append(ec.get_weighted_share(y[m][pick], w[pick]))
        for m in measures:
            low, high = np.nanpercentile(boots[m], [2.5, 97.5])
            rows.append(
                {
                    **dict(zip(by, key)),
                    "measure": m,
                    "passages": int(len(g)),
                    "documents": int(len(docs)),
                    "share": round(ec.get_weighted_share(y[m], w), 5),
                    "lo95": round(float(low), 5),
                    "hi95": round(float(high), 5),
                }
            )
    return pd.DataFrame(rows)


def get_coded_sample(repo: Path = REPO) -> pd.DataFrame:
    """The 83,402 sampled passages with their 0/1 codes and weight ``w``, in the row order the
    committed estimates used. Reads two committed files; raises ValueError if a passage has no
    code."""
    sample = pd.read_csv(repo / SAMPLE.relative_to(REPO))
    codes = pd.read_csv(repo / CODES.relative_to(REPO))
    if not set(sample["id"].tolist()) <= set(codes["id"].tolist()):
        raise ValueError("a sampled passage has no code")
    d = sample.merge(ec.get_indicators(codes), on="id")
    return d.assign(w=1.0 / d["incl_p"].to_numpy(float))


def _same(a: pd.DataFrame, b: pd.DataFrame, on: list[str]) -> bool:
    """Whether every row of ``a`` has a row of ``b`` with the same keys, share and interval."""
    m = a.merge(b, on=on, suffixes=("", "_other"))
    return len(m) == len(a) and all(
        bool(np.array_equal(m[c].to_numpy(), m[f"{c}_other"].to_numpy()))
        for c in ("share", "lo95", "hi95")
    )


def get_committed_estimates_checked(coded: pd.DataFrame, repo: Path = REPO) -> pd.DataFrame:
    """The committed estimates by source and term, after checking that the committed estimator
    regenerates every row of them from the committed sample and codes. Raises ValueError on any
    difference, so a table built here never rests on an estimator that has moved."""
    committed = pd.read_csv(repo / BY_PART_TERM.relative_to(REPO))
    again = ec.get_estimates(coded, ["part", "term"], REPS, COMMITTED_ESTIMATE_SEED)
    if len(again) != len(committed) or not _same(committed, again, ["part", "term", "measure"]):
        raise ValueError("the committed estimator no longer regenerates by_part_term.csv")
    return committed


def get_file_date_terms(dates: pd.DataFrame) -> pd.DataFrame:
    """Per report file: parent id, year covered, file date, and the presidential term of each.

    ``dates`` is ``report_dates.csv``. The term of the year covered is the term of 1 July of that
    year, as the passage table assigns it; the term of the file date is ``get_term`` of the PDF's
    creation date, '' when the file has none, as the passage table's ``term_published``. ``gap``
    is the calendar year of the file date minus the year covered (missing without a date).
    Raises ValueError if two files share the first ten characters of their hash. Pure.
    """
    created = [str(c) if isinstance(c, str) else "" for c in dates["pdf_created"].tolist()]
    year = dates["reporting_year"].to_numpy().astype(int)
    made = np.array([float(c[:4]) if c else np.nan for c in created])
    out = pd.DataFrame(
        {
            "parent": ["rep-" + str(s)[:10] for s in dates["sha256"].tolist()],
            "year_covered": year,
            "file_date": created,
            "term_covered": [get_term(f"{y}-07-01") for y in year.tolist()],
            "term_file_date": [get_term(c) if c else "" for c in created],
            "gap": made - year,
        }
    )
    if len(set(out["parent"].tolist())) != len(out):
        raise ValueError("two report files share the first ten characters of their hash")
    return out


def get_report_date_summary(files: pd.DataFrame, publication: pd.DataFrame) -> dict[str, Any]:
    """Counts of report files by how their file date relates to the year covered.

    ``files`` is the output of ``get_file_date_terms``; ``publication`` has one row per file with
    ``reporting_year`` and the ``publication_year`` a model read from the report (missing when the
    report states none). Pure.
    """
    file_date = _text(files, "file_date")
    has_date = file_date != ""
    covered = files["year_covered"].to_numpy().astype(int)
    gap = files["gap"].to_numpy(float)
    in_window = has_date & (gap >= WINDOW_YEARS[0]) & (gap <= WINDOW_YEARS[1])
    by_inauguration = {}
    for year, day in INAUGURATIONS.items():
        of_year = covered == year
        by_inauguration[str(year)] = {
            "files_covering_the_year": int(of_year.sum()),
            "with_a_file_date": int((of_year & has_date).sum()),
            "made_on_or_after_the_next_inauguration": int(
                (of_year & has_date & (file_date >= day)).sum()
            ),
            "next_inauguration": day,
        }
    published = publication["publication_year"].to_numpy(float)
    stated = np.isfinite(published)
    lag = (published - publication["reporting_year"].to_numpy(float))[stated]
    return {
        "files": int(len(files)),
        "with_a_file_date": int(has_date.sum()),
        "without_a_file_date": int((~has_date).sum()),
        "made_in_the_year_after_the_year_covered": int((has_date & (gap == 1)).sum()),
        "made_in_the_year_covered": int((has_date & (gap == 0)).sum()),
        "made_two_years_after": int((has_date & (gap == 2)).sum()),
        "made_three_or_more_years_after": int((has_date & (gap >= 3)).sum()),
        "made_before_the_year_covered": int((has_date & (gap < 0)).sum()),
        "of_those_with_an_impossible_date": int((has_date & (gap < -100)).sum()),
        "within_the_window": int(in_window.sum()),
        "window_years_after_the_year_covered": list(WINDOW_YEARS),
        "by_inauguration": by_inauguration,
        "latest_file_date": max(file_date[has_date].tolist()),
        "publication_year_read_from_the_report": {
            "files_with_a_stated_publication_year": int(stated.sum()),
            "published_in_the_year_after_the_year_covered": int((lag == 1).sum()),
            "published_in_the_year_covered": int((lag == 0).sum()),
            "published_two_years_after": int((lag == 2).sum()),
            "published_before_the_year_covered": int((lag < 0).sum()),
        },
    }


def get_refit_by_source(
    placements: pd.DataFrame,
    chapter: np.ndarray,
    refit_labels: dict[str, np.ndarray],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Each cluster's share of company passages on the reported map and on each refit map, for
    both sources together, calls and reports; and the largest change per source.

    ``placements`` has source, ``chapter_fixed_12`` and one ``<set>_fixed_12`` column per refit
    map; ``chapter`` holds the reference units' clusters on the reported map and ``refit_labels``
    theirs on each refit map. A refit cluster is matched to the reported cluster with which it
    shares the most reference units (``get_chapter2_comparison.get_matched``). Pure.
    """
    k = int(chapter.max()) + 1
    source = _text(placements, "source")
    own_all = placements["chapter_fixed_12"].to_numpy()
    rows, summary = [], []
    for name in ("pooled", *SOURCES):
        sel = np.ones(len(placements), bool) if name == "pooled" else source == name
        own = own_all[sel]
        reported = np.bincount(own, minlength=k) / len(own)
        largest: list[tuple[float, str, int]] = []
        raw: dict[str, np.ndarray] = {}
        for s, labels in refit_labels.items():
            to_chapter = cm.get_matched(chapter, labels)
            raw[s] = placements[f"{s}_fixed_12"].to_numpy()[sel]
            mapped = np.array([to_chapter[int(c)] for c in raw[s]])
            refit = np.bincount(mapped, minlength=k) / len(own)
            for c in range(k):
                rows.append(
                    {
                        "source": name,
                        "seed_set": s,
                        "cluster": c,
                        "passages_of_source": int(len(own)),
                        "share_reported_map": float(reported[c]),
                        "share_refit_map": float(refit[c]),
                        "change": float(refit[c] - reported[c]),
                    }
                )
            moved = np.abs(refit - reported)
            largest.append((float(moved.max()), s, int(moved.argmax())))
        top = max(largest)
        with_reported = [ag.get_ari(own, raw[s]) for s in refit_labels]
        between = [ag.get_ari(raw[a], raw[b]) for a, b in ag.PAIRS if a in raw and b in raw]
        summary.append(
            {
                "source": name,
                "passages_of_source": int(len(own)),
                "largest_absolute_change": top[0],
                "seed_set_of_largest_change": top[1],
                "cluster_of_largest_change": top[2],
                "ari_with_reported_map_low": float(min(with_reported)),
                "ari_with_reported_map_high": float(max(with_reported)),
                "ari_between_refit_maps_low": float(min(between)) if between else float("nan"),
                "ari_between_refit_maps_high": float(max(between)) if between else float("nan"),
            }
        )
    return pd.DataFrame(rows), pd.DataFrame(summary)


def _write(frame: pd.DataFrame, name: str) -> Path:
    """Write one table atomically. Side effect: writes a file under ``OUT``."""
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = OUT / (name + ".tmp")
    packed: Any = {"method": "gzip", "mtime": 0} if name.endswith(".gz") else None
    frame.to_csv(tmp, index=False, compression=packed)
    tmp.replace(OUT / name)
    return OUT / name


def _write_json(payload: dict[str, Any], name: str) -> Path:
    """Write one JSON file atomically. Side effect: writes a file under ``OUT``."""
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = OUT / (name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=1) + "\n")
    tmp.replace(OUT / name)
    return OUT / name


def _ordered(frame: pd.DataFrame, first: list[str]) -> pd.DataFrame:
    """The frame with the columns ``first`` in front."""
    return pd.DataFrame(frame[first + [c for c in frame.columns if c not in first]])


def _reference() -> tuple[np.ndarray, np.ndarray]:
    """The reference units' counts and shares by cluster, checked against the chapter."""
    chapter = rf.get_committed_reference(REPO)["chapter_cluster"].to_numpy()
    n = np.bincount(chapter, minlength=K)
    if n.tolist() != rf.CLUSTER_SIZES or len(chapter) != 2174:
        raise ValueError("the reference units by cluster differ from the chapter")
    return n, n / n.sum()


def run_clusters() -> list[Path]:
    """Cluster shares by source, by term and their changes, unweighted and weighted; two checks
    of the term table; the reference by kind of text and the readings under every check; and
    the environmental share of all passages split by cluster. Side effect: writes 13 tables."""
    seeds = rf.get_research_seeds(REPO)
    p = get_projected()
    ref_n, ref_share = _reference()
    old = json.loads(OLD_LABELS.read_text())["labels"]
    if any(old[str(c)] != CLUSTER_LABELS[c] for c in range(K) if c not in RELABELLED):
        raise ValueError("a label that was not revised differs from chapter_labels.json")
    source = _text(p, "source")
    paths = []
    for weighted in (False, True):
        by_source, by_term, changes = [], [], []
        for s in SOURCES:
            a, b, c = get_cluster_tables(
                _where(p, source == s),
                ref_share,
                seeds[POSITIONS[s]],
                None if weighted else seeds[POSITIONS[f"{s}_large"]],
                weighted,
            )
            by_source.append(a.assign(source=s, reference_units=ref_n))
            by_term.append(b.assign(source=s))
            changes.append(c.assign(source=s))
        if not weighted:
            # Both sources together, by the pooled table's own draw, so that the three columns of
            # the chapter's table come from one file and the pooled one is seen to be reproduced.
            pooled, _, _ = get_cluster_tables(p, ref_share, seeds[POSITIONS["pooled"]], None)
            by_source.append(pooled.assign(source="pooled", reference_units=ref_n))
        tag = "_weighted" if weighted else ""
        t = _ordered(
            pd.concat(by_source, ignore_index=True),
            ["source", "cluster", "label", "reference_units", "reference_share"],
        )
        paths.append(_write(t, f"cluster_shares_by_source{tag}.csv"))
        t = _ordered(pd.concat(by_term, ignore_index=True), ["source", "term", "cluster", "label"])
        paths.append(_write(t, f"cluster_shares_by_term{tag}.csv"))
        t = _ordered(
            pd.concat(changes, ignore_index=True),
            ["source", "from_term", "to_term", "cluster", "label"],
        )
        paths.append(_write(t, f"cluster_share_changes_between_terms{tag}.csv"))
    paths.extend(_run_readings_by_check(p, seeds))
    paths.extend(_run_checks_of_the_term_table(p, ref_share, seeds))
    paths.extend(_run_share_of_all_passages(p))
    return paths


def _get_presidential_sampling_fraction() -> float:
    """The share of eligible presidential documents that the sample holds: the mean recorded
    probability of selecting a presidential document. Reads one committed file; raises ValueError
    unless the probabilities are alike across kinds of text and terms."""
    docs = pd.read_csv(DOCUMENTS)
    chosen = docs["doc_p"].to_numpy(float)[
        np.isin(_text(docs, "part"), ["pres_speech", "pres_written"])
    ]
    if len(chosen) == 0 or float(chosen.max() - chosen.min()) > 0.01:
        raise ValueError("presidential documents were not sampled at one rate")
    return float(chosen.mean())


def _run_readings_by_check(p: pd.DataFrame, seeds: list[int]) -> list[Path]:
    """The presidential reference by kind of text; every reading of the source table against two
    benchmarks, each beside the same reading under six checks; and the total variation distance
    between the spreads of the sources over the clusters (0: spread alike; 1: no shared cluster).

    The benchmarks are the share of all presidential units (the cluster table's) and the share of
    the presidential text of the source's own kind (speech for calls, written documents for
    reports). The checks: the larger draw; sampling weights; the interval widened for 24
    comparisons; the benchmark resampled over presidential documents, with the finite-population
    factor for the share of eligible documents sampled and without it (the interval is of the
    difference); and all at once (weights, benchmark resampled with the factor, widened). Reads
    the source tables this script has just written. Side effect: writes three tables."""
    reference = rf.get_committed_reference(REPO)
    by_type, ref_draws = get_reference_by_text_type(
        reference, RESAMPLES_LARGE, seeds[POSITIONS["presidential_documents"]]
    )
    fraction = _get_presidential_sampling_fraction()
    plain = pd.read_csv(OUT / SOURCE_TABLE)
    weighted = pd.read_csv(OUT / "cluster_shares_by_source_weighted.csv")
    source = _text(p, "source")
    family_level = 1.0 - (1.0 - LEVEL) / FAMILY
    checks = [
        "reading",
        "reading_in_larger_draw",
        "reading_weighted",
        "reading_widened",
        "reading_benchmark_resampled",
        "reading_benchmark_resampled_without_factor",
        "reading_all_at_once",
    ]
    rows = []
    for s in SOURCES:
        sub = _where(p, source == s)
        base = _where(plain, _text(plain, "source") == s)
        with_weights = _where(weighted, _text(weighted, "source") == s)
        share = base["share"].to_numpy(float)
        low, high = base["share_low"].to_numpy(float), base["share_high"].to_numpy(float)
        w_share = with_weights["share"].to_numpy(float)
        w_low = with_weights["share_low"].to_numpy(float)
        w_high = with_weights["share_high"].to_numpy(float)
        draws, w_draws = (  # the larger draw of the source table: same seed, same companies drawn
            _shares(
                get_resampled_counts(
                    sub["cluster"].to_numpy(),
                    sub["owner"].to_numpy(),
                    weight,
                    K,
                    RESAMPLES_LARGE,
                    seeds[POSITIONS[f"{s}_large"]],
                )
            )
            for weight in (np.ones(len(sub)), sub["weight"].to_numpy(float))
        )
        l_low, l_high = get_interval(draws)
        f_low, f_high = get_interval(draws, family_level)
        for benchmark, kind in ((BENCHMARK_ALL, "all"), (BENCHMARK_KIND, SAME_KIND[s])):
            of_kind = _where(by_type, _text(by_type, "text_type") == kind)
            b = of_kind["share"].to_numpy(float)
            b_draws = ref_draws[kind]
            b_factor = b + np.sqrt(1.0 - fraction) * (b_draws - b)
            d_low, d_high = get_interval(draws - b_factor)
            c_low, c_high = get_interval(draws - b_draws)
            a_low, a_high = get_interval(w_draws - b_factor, family_level)
            table = pd.DataFrame(
                {
                    "source": s,
                    "benchmark": benchmark,
                    "benchmark_text_type": kind,
                    "cluster": np.arange(K),
                    "label": CLUSTER_LABELS,
                    "passages": base["passages"].to_numpy(),
                    "share": share,
                    "share_low": low,
                    "share_high": high,
                    "benchmark_units": of_kind["units"].to_numpy(),
                    "benchmark_share": b,
                    "benchmark_share_low": of_kind["share_low"].to_numpy(float),
                    "benchmark_share_high": of_kind["share_high"].to_numpy(float),
                    "difference": share - b,
                    "reading": get_direction(low, high, b),
                    "reading_in_larger_draw": get_direction(l_low, l_high, b),
                    "reading_weighted": get_direction(w_low, w_high, b),
                    "reading_widened": get_direction(f_low, f_high, b),
                    "difference_low": d_low,
                    "difference_high": d_high,
                    "reading_benchmark_resampled": get_direction(d_low, d_high, 0.0),
                    "difference_low_without_factor": c_low,
                    "difference_high_without_factor": c_high,
                    "reading_benchmark_resampled_without_factor": get_direction(c_low, c_high, 0.0),
                    "weighted_difference": w_share - b,
                    "weighted_difference_low_all_at_once": a_low,
                    "weighted_difference_high_all_at_once": a_high,
                    "reading_all_at_once": get_direction(a_low, a_high, 0.0),
                }
            )
            if benchmark == BENCHMARK_ALL:
                for mine, theirs in (
                    ("reading", "interval_against_presidential_share"),
                    ("reading_in_larger_draw", "reading_in_larger_draw"),
                    ("reading_widened", "widened_interval_against_presidential_share"),
                ):
                    if _text(table, mine).tolist() != _text(base, theirs).tolist():
                        raise ValueError(f"{s}: {mine} differs from the source table")
            same = np.array([len(set(r)) == 1 for r in table[checks].to_numpy().tolist()])
            rows.append(
                table.assign(holds_under_every_check=same, presidential_sampling_fraction=fraction)
            )
    names = {
        "calls": "Earnings calls",
        "reports": "Sustainability reports",
        "pooled": "Calls and reports together",
        "all": "Presidential units, all",
        "speech": "Presidential speech",
        "written": "Presidential written documents",
    }
    spread = {
        k: _where(plain, _text(plain, "source") == k)["share"].to_numpy(float)
        for k in ("calls", "reports", "pooled")
    }
    spread.update(
        {
            k: _where(by_type, _text(by_type, "text_type") == k)["share"].to_numpy(float)
            for k in TEXT_TYPES
        }
    )
    keys = list(names)
    distances = [
        {
            "a": names[a],
            "b": names[b],
            "total_variation": float(0.5 * np.abs(spread[a] - spread[b]).sum()),
        }
        for i, a in enumerate(keys)
        for b in keys[i + 1 :]
        if {a, b} not in ({"calls", "pooled"}, {"reports", "pooled"})  # a part against its whole
        and {a, b} not in ({"all", "speech"}, {"all", "written"})
    ]
    return [
        _write(by_type, "reference_units_by_text_type.csv"),
        _write(pd.concat(rows, ignore_index=True), "readings_by_check.csv"),
        _write(pd.DataFrame(distances), "total_variation_between_sources.csv"),
    ]


def _run_checks_of_the_term_table(
    p: pd.DataFrame, ref_share: np.ndarray, seeds: list[int]
) -> list[Path]:
    """Three checks of the cluster shares by term: the same shares within each part of a call
    (prepared remarks, answers, questions); the shares of report passages when each report goes
    to the term of its file date; and the changes between terms among the companies present in
    both. Side effect: writes three tables."""
    group = _text(p, "group")
    by_part = []
    for part in CALLS:
        _, table, _ = get_cluster_tables(
            _where(p, group == part), ref_share, seeds[POSITIONS[part]], None
        )
        by_part.append(table.assign(part_of_call=part))
    files = get_file_date_terms(pd.read_csv(REPORT_DATES, dtype={"pdf_created": str}))
    reports = _where(p, _text(p, "source") == "reports").merge(
        files[["parent", "term_file_date"]], on="parent", how="left", validate="many_to_one"
    )
    dated = _where(reports, np.isin(_text(reports, "term_file_date"), TERMS))
    dated = dated.assign(term=_text(dated, "term_file_date"))
    _, by_file, _ = get_cluster_tables(
        dated, ref_share, seeds[POSITIONS["reports_by_file_date"]], None
    )
    by_file = by_file.assign(
        source="reports", rule=RULE_FILE, passages_left_out=int(len(reports) - len(dated))
    )
    common = [
        get_common_company_changes(
            _where(p, _text(p, "source") == s), seeds[POSITIONS[f"{s}_common_companies"]]
        ).assign(source=s)
        for s in SOURCES
    ]
    return [
        _write(
            _ordered(pd.concat(common, ignore_index=True), ["source", "from_term", "to_term"]),
            "cluster_share_changes_common_companies.csv",
        ),
        _write(
            _ordered(pd.concat(by_part, ignore_index=True), ["part_of_call", "term", "cluster"]),
            "cluster_shares_by_call_part_and_term.csv",
        ),
        _write(
            _ordered(by_file, ["source", "rule", "term", "cluster"]),
            "cluster_shares_of_reports_by_term_of_file_date.csv",
        ),
    ]


def _get_parts_frame(coded: pd.DataFrame, p: pd.DataFrame) -> pd.DataFrame:
    """The coded sample with one 0/1 column per part of the environmental share: a column per
    cluster for the projected passages, one for eligible passages the screening step did not
    project, and one for environmental passages not eligible for projection. Reads the saved
    placement; raises ValueError if a passage's states contradict one another."""
    placed = pd.read_csv(PLACED)
    eligible_ids = _text(_where(placed, _text(placed, "kind") == "out_of_sample"), "id")
    d = coded.merge(p[["id", "cluster"]], on="id", how="left")
    ids = _text(d, "id")  # fixed-width text: membership tests on Python objects are slow
    env = d["environmental"].to_numpy() == 1
    is_eligible = np.isin(ids, eligible_ids)
    is_projected = np.isin(ids, _text(p, "id"))
    cluster = d["cluster"].to_numpy(float)
    if bool((is_eligible & ~env).any()) or bool((is_projected & ~is_eligible).any()):
        raise ValueError("a passage eligible for projection is not coded environmental")
    if bool((is_projected != np.isfinite(cluster)).any()):
        raise ValueError("a projected passage has no cluster")
    cols: dict[str, np.ndarray] = {f"cluster_{c}": (cluster == c).astype(int) for c in range(K)}
    cols["environmental_screened_out"] = (env & is_eligible & ~is_projected).astype(int)
    cols["environmental_not_eligible"] = (env & ~is_eligible).astype(int)
    return d.assign(**cols)


def get_support_by_year(p: pd.DataFrame) -> pd.DataFrame:
    """Projected passages by source and year, with the documents and companies they come from and
    the passages in each of the four largest clusters: the support of the split of the
    environmental share by year. ``p`` is the projected passages. Pure."""
    rows = []
    source, year = _text(p, "source"), p["year"].to_numpy().astype(int)
    for s in SOURCES:
        for y in sorted(set(year[source == s].tolist())):
            sub = _where(p, (source == s) & (year == y))
            n = np.bincount(sub["cluster"].to_numpy(), minlength=K)
            rows.append(
                {
                    "source": s,
                    "year": int(y),
                    "projected_passages": len(sub),
                    "documents": len(set(_text(sub, "parent").tolist())),
                    "companies": len(set(_text(sub, "owner").tolist())),
                    **{f"cluster_{c}": int(n[c]) for c in (0, 1, 2, 5)},
                }
            )
    return pd.DataFrame(rows)


def _run_share_of_all_passages(p: pd.DataFrame) -> list[Path]:
    """The environmental share of each company source's passages, split into the map's clusters
    and the environmental passages that were not projected, by term and by year, with the
    projected passages behind each year. The parts add up to the committed environmental share,
    and the total keeps its committed interval. Side effect: writes three tables."""
    coded = get_coded_sample()
    get_committed_estimates_checked(coded)
    d = _get_parts_frame(coded, p)
    measures = ["environmental", *PARTS, *NOT_PROJECTED]
    paths = []
    for by, name, committed in (
        (["part", "term"], "environmental_share_by_cluster_and_term.csv", BY_PART_TERM),
        (["part", "year"], "environmental_share_by_cluster_and_year.csv", BY_PART_YEAR),
    ):
        t = get_weighted_shares(d, by, measures, REPS, COMMITTED_ESTIMATE_SEED)
        old = pd.read_csv(committed)
        old = _where(old, _text(old, "measure") == "environmental")
        if not _same(old, _where(t, _text(t, "measure") == "environmental"), by):
            raise ValueError(f"the environmental share by {by[1]} differs from {committed.name}")
        company = _where(t, np.isin(_text(t, "part"), SOURCES)).rename(columns={"part": "source"})
        paths.append(_write(company, name))
    paths.append(_write(get_support_by_year(p), "projected_passages_by_year.csv"))
    return paths


def _get_publication(dates: pd.DataFrame) -> pd.DataFrame:
    """Per report file, the year covered and the publication year read by the verification step.
    Reads the collection's verification records; raises ValueError if a file's year covered
    differs from its record."""
    ver = pd.read_json(VERIFICATIONS, lines=True)
    ver = ver.drop_duplicates(["sha256", "company_id"], keep="last")
    pub = dates[["sha256", "reporting_year"]].merge(
        ver[["sha256", "reporting_year", "publication_year", "model", "rule_version"]],
        on="sha256",
        how="left",
        suffixes=("", "_read"),
    )
    pub = pd.DataFrame(pub.drop_duplicates("sha256")).reset_index(drop=True)
    same = np.array_equal(
        pub["reporting_year"].to_numpy(float), pub["reporting_year_read"].to_numpy(float)
    )
    if len(pub) != len(dates) or not same:
        raise ValueError("a report's year covered differs from its verification record")
    return pub


def run_reports() -> list[Path]:
    """Report file dates against the year covered, and the report row of the environmental-share
    table when each report goes to the term of its file date. Side effect: writes five files."""
    seeds = rf.get_research_seeds(REPO)
    dates = pd.read_csv(REPORT_DATES, dtype={"pdf_created": str, "pdf_modified": str})
    files = get_file_date_terms(dates)
    pub = _get_publication(dates)
    summary = get_report_date_summary(files, pub)
    readers = [
        f"{m}, rule {r}" for m, r in zip(pub["model"].tolist(), pub["rule_version"].tolist())
    ]
    summary["year_covered_read_by"] = _count(np.array(readers))
    coded = get_coded_sample()
    committed = get_committed_estimates_checked(coded)
    rep = _where(coded, _text(coded, "part") == "reports")
    rep = rep.merge(files, on="parent", how="left", validate="many_to_one")
    if not bool(np.array_equal(_text(rep, "term"), _text(rep, "term_covered"))):
        raise ValueError("a sampled report's term differs from the term of the year it covers")
    if not bool(np.array_equal(rep["year"].to_numpy(float), rep["year_covered"].to_numpy(float))):
        raise ValueError("a sampled report's year differs from report_dates.csv")
    docs = pd.DataFrame(rep.drop_duplicates("parent")).reset_index(drop=True)
    cross = []
    for scope, frame in (("all report files", files), ("sampled reports", docs)):
        covered, by_file = _text(frame, "term_covered"), _text(frame, "term_file_date")
        for a in TERMS:
            for b in ["before_window", *TERMS, ""]:
                n = int(((covered == a) & (by_file == b)).sum())
                if n:
                    cross.append(
                        {
                            "scope": scope,
                            "term_of_year_covered": a,
                            "term_of_file_date": b or "no_file_date",
                            "files": n,
                        }
                    )
    dated_gap = files["gap"].to_numpy(float)[_text(files, "file_date") != ""]
    values, counts = np.unique(dated_gap.astype(int), return_counts=True)
    gaps = pd.DataFrame({"file_year_minus_year_covered": values, "files": counts})
    gap = rep["gap"].to_numpy(float)
    in_terms = np.isin(_text(rep, "term_file_date"), TERMS)
    in_window = (gap >= WINDOW_YEARS[0]) & (gap <= WINDOW_YEARS[1])
    kept = _where(
        committed,
        (_text(committed, "part") == "reports") & (_text(committed, "measure") == "environmental"),
    )
    rows = [kept.assign(rule=RULE_YEAR).drop(columns=["part", "measure"])]
    n_docs = len(set(docs["parent"].tolist()))
    used = {RULE_YEAR: {"documents": n_docs, "passages": int(len(rep))}}
    for rule, keep, position in (
        (RULE_YEAR_DATED, in_terms, "report_row_year_covered_dated"),
        (RULE_FILE, in_terms, "report_row_file_date"),
        (RULE_FILE_WINDOW, in_terms & in_window, "report_row_file_date_window"),
    ):
        sub = _where(rep, keep)
        if rule != RULE_YEAR_DATED:
            sub = sub.assign(term=_text(sub, "term_file_date"))
        est = ec.get_estimates(sub, ["term"], REPS, seeds[POSITIONS[position]])
        est = _where(est, _text(est, "measure") == "environmental")
        rows.append(est.assign(rule=rule).drop(columns="measure"))
        used[rule] = {"documents": len(set(sub["parent"].tolist())), "passages": int(len(sub))}
    summary["sampled_reports"] = {
        "documents": n_docs,
        "passages": int(len(rep)),
        "without_a_file_date": int((_text(docs, "file_date") == "").sum()),
        "file_date_before_the_window": int(
            (_text(docs, "term_file_date") == "before_window").sum()
        ),
        "used_under_each_rule": used,
    }
    row = pd.concat(rows, ignore_index=True)
    rules = [RULE_YEAR, RULE_YEAR_DATED, RULE_FILE, RULE_FILE_WINDOW]
    row = row.assign(
        _rule=[rules.index(r) for r in row["rule"].tolist()],
        _term=[TERMS.index(t) for t in row["term"].tolist()],
    )
    row = row.sort_values(["_rule", "_term"]).reset_index(drop=True)
    listing = files.drop(columns="parent").assign(sha256=dates["sha256"].to_numpy())
    return [
        _write_json(summary, "report_dates_summary.json"),
        _write(gaps, "report_dates_by_gap.csv"),
        _write(pd.DataFrame(cross), "report_terms_by_rule.csv"),
        _write(
            pd.DataFrame(row[["rule", "term", "passages", "documents", "share", "lo95", "hi95"]]),
            "reports_environmental_share_by_term_rule.csv",
        ),
        _write(_ordered(listing, ["sha256"]), "report_file_terms.csv"),
    ]


def _get_sector_counts(
    companies: pd.DataFrame, comp: pd.DataFrame, p: pd.DataFrame
) -> pd.DataFrame:
    """Companies and projected passages per sector and per sector group. ``companies`` holds the
    companies in use with owner, sector and sector_group; ``comp`` the sampled company passages;
    ``p`` the projected passages. Pure."""
    owner, sector = _text(companies, "owner"), _text(companies, "sector")
    group = _text(companies, "sector_group")
    sampled = {s: set(_text(comp, "owner")[_text(comp, "part") == s].tolist()) for s in SOURCES}
    projected = {s: _text(p, "owner")[_text(p, "source") == s] for s in SOURCES}
    cells = [(g, s) for g in GROUPS for s in sorted(set(sector[group == g].tolist()))]
    rows = []
    for g, name in [*cells, *[(g, ALL_OF_GROUP) for g in GROUPS]]:
        sel = (group == g) if name == ALL_OF_GROUP else (group == g) & (sector == name)
        owners = set(owner[sel].tolist())
        row: dict[str, Any] = {"sector_group": g, "sector": name, "companies_in_use": len(owners)}
        for s in SOURCES:
            row[f"companies_sampled_{s}"] = len(owners & sampled[s])
            row[f"companies_with_projected_{s}_passages"] = len(owners & set(projected[s].tolist()))
            row[f"projected_{s}_passages"] = int(np.isin(projected[s], sorted(owners)).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def run_sectors() -> list[Path]:
    """The two sector groups: companies, cluster shares by source and by term, the environmental
    share by source and term, and that share split by cluster. Side effect: writes six tables."""
    seeds = rf.get_research_seeds(REPO)
    p = get_projected()
    _, ref_share = _reference()
    companies = pd.read_csv(COMPANY_SET).rename(columns={"company_unit": "owner"})
    in_use = np.array([s.startswith("in_use") for s in _text(companies, "status").tolist()])
    companies = _where(companies, in_use)
    if len(companies) != 430:
        raise ValueError("the company set does not hold 430 companies in use")
    flagged = np.isin(_text(companies, "sector"), HIGH_EXPOSURE_SECTORS)
    companies = companies.assign(sector_group=np.where(flagged, "high_exposure", "other"))
    coded = get_coded_sample().merge(
        companies[["owner", "sector", "sector_group"]], on="owner", how="left", validate="m:1"
    )
    comp = _where(coded, np.isin(_text(coded, "part"), SOURCES))
    if bool(comp["sector_group"].isna().to_numpy().any()):
        raise ValueError("a sampled company passage belongs to a company that is not in use")
    shares, terms, boots = [], [], {}
    source, group_col = _text(p, "source"), _text(p, "sector_group")
    for s in SOURCES:
        for group in GROUPS:
            sub = _where(p, (source == s) & (group_col == group))
            cluster = sub["cluster"].to_numpy()
            draws = _shares(
                get_resampled_counts(
                    cluster,
                    sub["owner"].to_numpy(),
                    np.ones(len(sub)),
                    K,
                    RESAMPLES,
                    seeds[POSITIONS[f"{s}|{group}"]],
                )
            )
            low, high = get_interval(draws)
            n = np.bincount(cluster, minlength=K)
            boots[(s, group)] = draws
            _, by_term, _ = get_cluster_tables(  # same seed: the same companies are drawn
                sub, ref_share, seeds[POSITIONS[f"{s}|{group}"]], None
            )
            terms.append(by_term.assign(source=s, sector_group=group))
            shares.append(
                pd.DataFrame(
                    {
                        "source": s,
                        "sector_group": group,
                        "cluster": np.arange(K),
                        "label": CLUSTER_LABELS,
                        "reference_share": ref_share,
                        "passages": n,
                        "passages_of_source_and_group": int(n.sum()),
                        "companies": len(set(sub["owner"].tolist())),
                        "share": n / n.sum(),
                        "share_low": low,
                        "share_high": high,
                        "interval_against_presidential_share": get_direction(low, high, ref_share),
                    }
                )
            )
    diff_rows = []
    for i, s in enumerate(SOURCES):
        a = shares[2 * i]["share"].to_numpy(float)
        b = shares[2 * i + 1]["share"].to_numpy(float)
        low, high = get_interval(boots[(s, "high_exposure")] - boots[(s, "other")])
        against = get_direction(low, high, 0.0)
        for c in range(K):
            diff_rows.append(
                {
                    "source": s,
                    "cluster": c,
                    "label": CLUSTER_LABELS[c],
                    "share_high_exposure": float(a[c]),
                    "share_other": float(b[c]),
                    "difference": float(a[c] - b[c]),
                    "difference_low": float(low[c]),
                    "difference_high": float(high[c]),
                    "interval_against_zero": str(against[c]),
                }
            )
    by = ["source", "sector_group", "term"]
    counts = _get_sector_counts(companies, comp, p)
    comp = comp.rename(columns={"part": "source"})
    est = ec.get_estimates(comp, by, REPS, seeds[POSITIONS["sector_environmental_share"]])
    est = _where(est, _text(est, "measure") == "environmental").drop(columns="measure")
    cells = pd.DataFrame(comp.drop_duplicates([*by, "owner"]))
    n_companies = _count(np.array(["|".join(map(str, r)) for r in cells[by].to_numpy().tolist()]))
    est = est.assign(
        companies=[n_companies["|".join(map(str, r))] for r in est[by].to_numpy().tolist()],
        _source=[SOURCES.index(s) for s in est["source"].tolist()],
        _group=[GROUPS.index(g) for g in est["sector_group"].tolist()],
        _term=[TERMS.index(t) for t in est["term"].tolist()],
    )
    est = est.sort_values(["_source", "_group", "_term"]).reset_index(drop=True)
    columns = [*by, "passages", "documents", "companies", "share", "lo95", "hi95"]
    parts = get_weighted_shares(
        _get_parts_frame(coded, p).rename(columns={"part": "source"}),
        by,
        ["environmental", *PARTS, *NOT_PROJECTED],
        REPS,
        seeds[POSITIONS["sector_share_of_all_passages"]],
    )
    parts = _where(parts, np.isin(_text(parts, "source"), SOURCES))
    parts = parts.assign(
        _source=[SOURCES.index(v) for v in parts["source"].tolist()],
        _group=[GROUPS.index(v) for v in parts["sector_group"].tolist()],
        _term=[TERMS.index(v) for v in parts["term"].tolist()],
    )
    parts = parts.sort_values(["_source", "_group", "_term"], kind="stable")
    parts = pd.DataFrame(parts.drop(columns=["_source", "_group", "_term"])).reset_index(drop=True)
    return [
        _write(
            _ordered(pd.concat(terms, ignore_index=True), ["source", "sector_group", "term"]),
            "cluster_shares_by_sector_group_and_term.csv",
        ),
        _write(parts, "environmental_share_by_cluster_sector_group_and_term.csv"),
        _write(counts, "sector_groups.csv"),
        _write(pd.concat(shares, ignore_index=True), "cluster_shares_by_sector_group.csv"),
        _write(pd.DataFrame(diff_rows), "cluster_share_difference_between_sector_groups.csv"),
        _write(pd.DataFrame(est[columns]), "environmental_share_by_sector_group_and_term.csv"),
    ]


def run_refit() -> list[Path]:
    """The refit comparison by source. Side effect: fits k-means at K 12 on each refit map's
    committed layout, as the pooled comparison did, and writes two tables."""
    p = get_projected()
    chapter = rf.get_committed_reference(REPO)["chapter_cluster"].to_numpy()
    placements = pd.read_csv(REFIT_PLACEMENTS).merge(
        p[["id", "source", "cluster"]], on="id", how="left", validate="one_to_one"
    )
    if len(placements) != len(p) or bool(placements["source"].isna().to_numpy().any()):
        raise ValueError("the refit placements do not hold the projected passages")
    same = np.array_equal(
        placements["chapter_fixed_12"].to_numpy(float), placements["cluster"].to_numpy(float)
    )
    if not same:
        raise ValueError("the refit file's reported-map column differs from the saved placement")
    labels = {
        s: ag.get_fixed_k_labels(
            np.load(SEED_AGREEMENT / "reap" / f"set_{s}" / "consensus_embedding.npy"), K
        )
        for s in "ABC"
    }
    rows, summary = get_refit_by_source(placements, chapter, labels)
    old = pd.read_csv(REFIT_POOLED).rename(columns={"chapter_cluster": "cluster"})
    new = _where(rows, _text(rows, "source") == "pooled")
    m = old.merge(new, on=["seed_set", "cluster"], validate="one_to_one")
    close = np.allclose(m["rebuilt_share"].to_numpy(float), m["share_refit_map"].to_numpy(float))
    if len(m) != len(old) or not close:
        raise ValueError("the pooled refit shares do not reproduce the committed comparison")
    return [
        _write(rows, "refit_shares_by_source.csv"),
        _write(summary, "refit_summary_by_source.csv"),
    ]


def run_coverage() -> list[Path]:
    """The first and last date of each source and its documents in its last year, from the local
    passage table, with a check that the table's ``term_published`` equals the term of the file
    date tabulated here. Side effect: reads ``$REAP_DATA/case3_rebuild/table/passages.parquet``;
    writes one file. Raises SystemExit when ``REAP_DATA`` is not set, so no date is guessed."""
    if "REAP_DATA" not in os.environ:
        raise SystemExit("set REAP_DATA to the local data folder; the passage table is read there")
    table = Path(os.environ["REAP_DATA"]).expanduser() / "case3_rebuild/table/passages.parquet"
    t = pd.read_parquet(table, columns=["group", "parent", "date", "year", "term_published"])
    docs = pd.DataFrame(t.drop_duplicates("parent")).reset_index(drop=True)
    source = np.array(["calls" if g.startswith("calls") else g for g in _text(docs, "group")])
    year = docs["year"].to_numpy().astype(int)
    date = _text(docs, "date")
    out: dict[str, Any] = {"passage_table": "$REAP_DATA/case3_rebuild/table/passages.parquet"}
    for s in sorted(set(source.tolist())):
        sel = source == s
        last_year = int(year[sel].max())
        out[s] = {
            "documents_with_a_passage": int(sel.sum()),
            "first_year": int(year[sel].min()),
            "last_year": last_year,
            "documents_in_last_year": int((sel & (year == last_year)).sum()),
        }
        if s != "reports":  # a report's date is its file date; its year is the year it covers
            out[s]["first_date"] = min(date[sel].tolist())
            out[s]["last_date"] = max(date[sel].tolist())
    files = get_file_date_terms(pd.read_csv(REPORT_DATES, dtype={"pdf_created": str}))
    reports = _where(docs, source == "reports")
    both = reports.merge(files, on="parent", how="outer", validate="one_to_one", indicator=True)
    published = [str(v) if isinstance(v, str) else "" for v in both["term_published"].tolist()]
    matched = all(v == "both" for v in both["_merge"].astype(str).tolist())
    if not matched or published != _text(both, "term_file_date").tolist():
        raise SystemExit("term_published in the passage table differs from report_dates.csv")
    out["reports"]["term_published_equals_the_term_of_the_file_date"] = True
    return [_write_json(out, "coverage.json")]


def get_parts_without_screening(coded: pd.DataFrame, voted: pd.DataFrame) -> pd.DataFrame:
    """The coded sample with one 0/1 column per cluster for every eligible passage, projected or
    not, counted in the cluster its vote chooses, and one column for environmental passages not
    eligible for projection.

    ``coded`` is the coded sample; ``voted`` has id and cluster for every eligible passage. Raises
    ValueError if an eligible passage is missing from the coded sample or is not coded
    environmental. Pure.
    """
    d = coded.merge(voted[["id", "cluster"]], on="id", how="left", validate="1:1")
    cluster = d["cluster"].to_numpy(float)
    is_eligible = np.isfinite(cluster)
    env = d["environmental"].to_numpy() == 1
    if int(is_eligible.sum()) != len(voted):
        raise ValueError("an eligible passage is missing from the coded sample")
    if bool((is_eligible & ~env).any()):
        raise ValueError("a passage eligible for projection is not coded environmental")
    cols: dict[str, np.ndarray] = {f"cluster_{c}": (cluster == c).astype(int) for c in range(K)}
    cols["environmental_not_eligible"] = (env & ~is_eligible).astype(int)
    return d.drop(columns="cluster").assign(**cols)


def get_unscreened_tables(
    voted: pd.DataFrame, reference_share: np.ndarray, seeds: list[int]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cluster shares of every eligible company passage, projected or not, by source and by source
    and term, with the passages that passed the screening step in each cell.

    ``voted`` has source, term, owner, passes and cluster (the vote of the nearest reference
    units, whether or not the passage passed). Intervals as in ``get_cluster_tables``. Pure given
    the seeds.
    """
    by_source, by_term = [], []
    for s in SOURCES:
        sub = _where(voted, _text(voted, "source") == s).assign(weight=1.0)
        a, b, _ = get_cluster_tables(
            sub, reference_share, seeds[POSITIONS[f"{s}_without_screening"]], None
        )
        passed = sub["passes"].to_numpy().astype(bool)
        term = np.array([TERMS.index(t) for t in _text(sub, "term").tolist()])
        cell = term * K + sub["cluster"].to_numpy()
        n_passed = np.bincount(cell[passed], minlength=len(TERMS) * K).reshape(len(TERMS), K)
        a = a.assign(source=s, passed_the_screening=n_passed.sum(axis=0))
        b = b.assign(source=s, passed_the_screening=n_passed.ravel())
        by_source.append(a.assign(pass_rate=a["passed_the_screening"] / a["passages"]))
        with np.errstate(invalid="ignore", divide="ignore"):
            by_term.append(b.assign(pass_rate=b["passed_the_screening"] / b["passages"]))
    return (
        _ordered(pd.concat(by_source, ignore_index=True), ["source", "cluster", "label"]),
        _ordered(pd.concat(by_term, ignore_index=True), ["source", "term", "cluster", "label"]),
    )


def run_unscreened() -> list[Path]:
    """The vote of the nearest reference units for every eligible company passage, including the
    passages the screening step did not project, and the cluster shares without that step.

    Side effects: reads the map's and the placement's local vectors under ``$REAP_DATA``; computes
    the same vote as the saved placement (no map is fitted, no model called); writes four files
    with ids and numbers only. Raises SystemExit when ``REAP_DATA`` is not set, when a text vector
    would have to be computed instead of read from the saved vectors, when the vote of a
    projected passage differs from its saved cluster, or when the share of the vote that the
    winning cluster took differs from the share the placement saved for any eligible passage,
    projected or not."""
    if "REAP_DATA" not in os.environ:
        raise SystemExit("set REAP_DATA to the local data folder; the vectors are read there")
    import run_case3_head as hd
    from source_combinations import placement as pl

    seeds = rf.get_research_seeds(REPO)
    ref = hd.get_reference(rf.NAME)
    cache = Path(os.environ["REAP_DATA"]).expanduser() / VECTOR_CACHE
    before = {f.name: f.stat().st_mtime_ns for f in sorted(cache.glob("*"))}
    placed, x, _ = hd.get_pool(rf.NAME)
    if not before or before != {f.name: f.stat().st_mtime_ns for f in sorted(cache.glob("*"))}:
        raise SystemExit("a text vector was computed, not read from the saved vectors")
    chapter = rf.get_committed_reference(REPO)["chapter_cluster"].to_numpy()
    if len(chapter) != len(ref["x"]):
        raise SystemExit("the local reference vectors and the committed clusters differ in length")
    group = _text(placed, "group")
    eligible = (_text(placed, "kind") == "out_of_sample") & np.isin(group, [*CALLS, "reports"])
    size = pl.get_calibration(ref["x"], ref["parents"], chapter).k  # as cm.get_vote_clusters does
    vote = hd.pj.get_projection(x[eligible], ref["x"], chapter, ref["coords"], size, -np.inf)
    votes, share = vote["cluster"].to_numpy(), vote["vote_share"].to_numpy(float)
    sub = _where(placed, eligible)
    passes = np.char.lower(_text(sub, "passes")) == "true"
    saved = sub["rule_now_cluster"].to_numpy().astype(int)
    saved_share = sub["rule_now_vote_share"].to_numpy(float)
    if len(sub) != 14847 or int(passes.sum()) != 11218 or bool((votes < 0).any()):
        raise SystemExit("the eligible passages differ from the chapter's 14,847 and 11,218")
    if not bool(np.array_equal(votes[passes], saved[passes])):
        raise SystemExit("the vote of a projected passage differs from its saved cluster")
    if float(np.abs(share - saved_share).max()) > VOTE_SHARE_TOLERANCE:
        raise SystemExit("the share of a vote differs from the share the placement saved")
    voted = pd.DataFrame(
        {
            "id": _text(sub, "id"),
            "source": np.where(np.isin(_text(sub, "group"), CALLS), "calls", "reports"),
            "term": _text(sub, "term"),
            "owner": _text(sub, "owner"),
            "passes": passes,
            "cluster": votes.astype(int),
            "vote_share": np.round(share, 4),
        }
    )
    _, ref_share = _reference()
    by_source, by_term = get_unscreened_tables(voted, ref_share, seeds)
    return [
        _write(voted, VOTED),
        _write(by_source, "cluster_shares_by_source_without_screening.csv"),
        _write(by_term, "cluster_shares_by_term_without_screening.csv"),
        _write(_get_share_of_all_passages_without_screening(voted), ALL_PASSAGES_UNSCREENED),
    ]


def _get_share_of_all_passages_without_screening(voted: pd.DataFrame) -> pd.DataFrame:
    """The environmental share of each company source's passages by term, split into the clusters
    with every eligible passage counted in the cluster its vote chooses. Reads the coded sample
    and the committed estimates; raises ValueError unless the total equals the committed share and
    each cluster holds at least the share of its projected passages. No side effect."""
    coded = get_coded_sample()
    measures = ["environmental", *PARTS, "environmental_not_eligible"]
    by = ["part", "term"]
    t = get_weighted_shares(
        get_parts_without_screening(coded, voted), by, measures, REPS, COMMITTED_ESTIMATE_SEED
    )
    old = pd.read_csv(BY_PART_TERM)
    old = _where(old, _text(old, "measure") == "environmental")
    if not _same(old, _where(t, _text(t, "measure") == "environmental"), by):
        raise ValueError(f"the environmental share by term differs from {BY_PART_TERM.name}")
    company = _where(t, np.isin(_text(t, "part"), SOURCES)).rename(columns={"part": "source"})
    screened = pd.read_csv(OUT / "environmental_share_by_cluster_and_term.csv")
    both = company.merge(screened, on=["source", "term", "measure"], suffixes=("", "_screened"))
    in_cluster = np.isin(_text(both, "measure"), PARTS)
    gained = both["share"].to_numpy(float) - both["share_screened"].to_numpy(float)
    if bool((gained[in_cluster] < -1e-12).any()):
        raise ValueError("a cluster holds less without the screening step than with it")
    return company


def _pct(x: float, digits: int = 1) -> str:
    return f"{100 * float(x):.{digits}f}%"


def _range(low: float, high: float, digits: int = 1) -> str:
    return f"{100 * float(low):.{digits}f} to {100 * float(high):.{digits}f}"


def _points(x: float, low: float, high: float) -> str:
    return f"{100 * float(x):+.1f} ({100 * float(low):+.1f} to {100 * float(high):+.1f})"


def _numbers_clusters() -> list[str]:
    src = {(r["source"], r["cluster"]): r for r in _records(pd.read_csv(OUT / SOURCE_TABLE))}
    wsrc = {
        (r["source"], r["cluster"]): r
        for r in _records(pd.read_csv(OUT / "cluster_shares_by_source_weighted.csv"))
    }
    term = {
        (r["source"], r["term"], r["cluster"]): r
        for r in _records(pd.read_csv(OUT / "cluster_shares_by_term.csv"))
    }
    changes = _records(pd.read_csv(OUT / "cluster_share_changes_between_terms.csv"))
    lines = [
        f"## Cluster table by source (`{SOURCE_TABLE}`)",
        "",
        "Presidential reference units: 2,174. Projected passages: 1,365 from earnings calls, 9,853",
        "from sustainability reports. 'above' and 'below' say that the interval excludes the",
        "presidential share; 'includes' that it contains it.",
        "",
        "| Cluster | Presidential units | Calls, n (%) | Calls, 95% interval | Calls against "
        "presidents | Reports, n (%) | Reports, 95% interval | Reports against presidents |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for c in range(K):
        cells = []
        for s in SOURCES:
            r = src[(s, c)]
            cells += [
                f"{int(r['passages']):,} ({_pct(r['share'])})",
                _range(r["share_low"], r["share_high"]),
                str(r["interval_against_presidential_share"]),
            ]
        r = src[("calls", c)]
        lines.append(
            f"| {c}: {CLUSTER_LABELS[c]} | {int(r['reference_units']):,} "
            f"({_pct(r['reference_share'])}) | " + " | ".join(cells) + " |"
        )
    lines += [
        "",
        f"Readings that differ between checks (`{SOURCE_TABLE}`,",
        "`cluster_shares_by_source_weighted.csv`):",
        "",
    ]
    flagged = []
    for s in SOURCES:
        for c in range(K):
            r, w = src[(s, c)], wsrc[(s, c)]
            read = {
                "2,000 resamples": r["interval_against_presidential_share"],
                f"{RESAMPLES_LARGE:,} resamples": r["reading_in_larger_draw"],
                "weighted": w["interval_against_presidential_share"],
                "widened for 24 comparisons": r["widened_interval_against_presidential_share"],
            }
            if len(set(read.values())) > 1:
                flagged.append(
                    f"- {SOURCE_NAMES[s]}, cluster {c}: "
                    + "; ".join(f"{k}: {v}" for k, v in read.items())
                    + f". Unweighted {_pct(r['share'], 2)} "
                    f"({_range(r['share_low'], r['share_high'], 2)}), weighted "
                    f"{_pct(w['share'], 2)} ({_range(w['share_low'], w['share_high'], 2)}), "
                    f"presidents {_pct(r['reference_share'], 2)}."
                )
    lines += flagged or ["- none"]
    lines += [
        "",
        "## Cluster shares by presidential term (`cluster_shares_by_term.csv`)",
        "",
        "Each cell: share of the source's projected passages in that term (95% interval), n.",
        "",
    ]
    for s in SOURCES:
        totals = [int(term[(s, t, 0)]["passages_of_source_in_term"]) for t in TERMS]
        heads = [f"{TERM_NAMES[t]} (n = {n:,})" for t, n in zip(TERMS, totals)]
        lines += [
            f"### {SOURCE_NAMES[s]}",
            "",
            "| Cluster | " + " | ".join(heads) + " |",
            "|---|" + "---|" * len(TERMS),
        ]
        for c in range(K):
            cells = []
            for t in TERMS:
                r = term[(s, t, c)]
                cells.append(_cell(r["share"], r["share_low"], r["share_high"], r["passages"]))
            lines.append(f"| {c}: {CLUSTER_LABELS[c]} | " + " | ".join(cells) + " |")
        lines.append("")
    lines += [
        "## Change between consecutive terms (`cluster_share_changes_between_terms.csv`)",
        "",
        "Change in percentage points of the share of the source's projected passages, with its",
        "95% interval from the same resamples of whole companies. Listed: every change whose",
        "interval excludes zero. Beside it, the same change with sampling weights",
        "(`cluster_share_changes_between_terms_weighted.csv`) and among the companies that have",
        "projected passages in both terms (`cluster_share_changes_common_companies.csv`, with the",
        "number of companies). 'Holds when widened' says whether the interval still excludes zero",
        "when widened for the 24 changes of that pair of terms (Bonferroni, within the pair).",
        "",
        "| Source | Terms | Cluster | From | To | Change (95% interval), points | Weighted | "
        "Companies in both terms | Holds when widened |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    key = ("source", "from_term", "to_term", "cluster")
    weighted_changes = {
        tuple(r[k] for k in key): r
        for r in _records(pd.read_csv(OUT / "cluster_share_changes_between_terms_weighted.csv"))
    }
    common = {
        tuple(r[k] for k in key): r
        for r in _records(pd.read_csv(OUT / "cluster_share_changes_common_companies.csv"))
    }
    for r in changes:
        if r["interval_against_zero"] == "includes":
            continue
        c = int(r["cluster"])
        w, m = weighted_changes[tuple(r[k] for k in key)], common[tuple(r[k] for k in key)]
        holds = "yes" if r["widened_interval_against_zero"] != "includes" else "no"
        lines.append(
            f"| {SOURCE_NAMES[r['source']]} | {TERM_NAMES[r['from_term']]} to "
            f"{TERM_NAMES[r['to_term']]} | {c}: {CLUSTER_LABELS[c]} | {_pct(r['share_from'])} | "
            f"{_pct(r['share_to'])} | "
            f"{_points(r['change'], r['change_low'], r['change_high'])} | "
            f"{_points(w['change'], w['change_low'], w['change_high'])} | "
            f"{_points(m['change'], m['change_low'], m['change_high'])}; "
            f"{int(m['companies_in_both_terms'])} | {holds} |"
        )
    return lines


def _cell(share: float, low: float, high: float, n: float) -> str:
    """One table cell: share, interval and count, or 'none observed' for an empty cell."""
    if int(n) == 0:
        return "none observed"
    return f"{_pct(share)} ({_range(low, high)}), {int(n):,}"


def _numbers_readings() -> list[str]:
    ref = {
        (r["text_type"], r["cluster"]): r
        for r in _records(pd.read_csv(OUT / "reference_units_by_text_type.csv"))
    }
    rows = _records(pd.read_csv(OUT / "readings_by_check.csv"))
    totals = {t: int(ref[(t, 0)]["units_of_text_type"]) for t in TEXT_TYPES}
    fraction = float(rows[0]["presidential_sampling_fraction"])
    lines = [
        "",
        "## Presidential reference units by kind of text (`reference_units_by_text_type.csv`)",
        "",
        f"Units and share of the {totals['all']:,} reference units, of the {totals['speech']:,}",
        f"units of speech and of the {totals['written']:,} units of written documents, each with",
        f"a 95% interval from {RESAMPLES_LARGE:,} resamples of whole presidential documents.",
        "",
        "| Cluster | All units | Speech | Written documents |",
        "|---|---|---|---|",
    ]
    for c in range(K):
        cells = [
            f"{int(ref[(t, c)]['units']):,} ({_pct(ref[(t, c)]['share'])}; "
            f"{_range(ref[(t, c)]['share_low'], ref[(t, c)]['share_high'])})"
            for t in TEXT_TYPES
        ]
        lines.append(f"| {c}: {CLUSTER_LABELS[c]} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "## Each reading against two benchmarks, under every check (`readings_by_check.csv`)",
        "",
        "A source's share is set against two benchmarks, which ask different questions: the share",
        "of all presidential units (as the cluster table does), and the share of the presidential",
        "text of the source's own kind (speech for calls, written documents for reports). For",
        "each, the columns give the reading of the 95% interval with the benchmark fixed (2,000",
        f"resamples); from {RESAMPLES_LARGE:,} resamples; with sampling weights; with the",
        "interval widened for 24 comparisons; with the benchmark resampled over presidential",
        f"documents, allowing for the {fraction:.0%} of eligible documents that the sample holds",
        "(the interval is of the difference, in percentage points); the same without that",
        "allowance; and with weights, the resampled benchmark and the widening all at once.",
        "",
    ]
    for benchmark in (BENCHMARK_ALL, BENCHMARK_KIND):
        lines += [
            f"### Benchmark: {benchmark}",
            "",
            "| Source | Cluster | Share | Benchmark | Fixed | Larger draw | Weighted | Widened | "
            "Benchmark resampled | Without the allowance | All at once | Holds under every "
            "check |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for r in rows:
            if r["benchmark"] != benchmark:
                continue
            c = int(r["cluster"])
            lines.append(
                f"| {SOURCE_NAMES[r['source']]} | {c}: {CLUSTER_LABELS[c]} | {_pct(r['share'])} "
                f"({_range(r['share_low'], r['share_high'])}) | "
                f"{r['benchmark_text_type']}: {_pct(r['benchmark_share'])} | {r['reading']} | "
                f"{r['reading_in_larger_draw']} | {r['reading_weighted']} | "
                f"{r['reading_widened']} | {r['reading_benchmark_resampled']} "
                f"({100 * r['difference_low']:+.1f} to {100 * r['difference_high']:+.1f}) | "
                f"{r['reading_benchmark_resampled_without_factor']} "
                f"({100 * r['difference_low_without_factor']:+.1f} to "
                f"{100 * r['difference_high_without_factor']:+.1f}) | "
                f"{r['reading_all_at_once']} | "
                f"{'yes' if r['holds_under_every_check'] else 'no'} |"
            )
        lines.append("")
    lines += [
        "## How alike the sources are spread over the clusters "
        "(`total_variation_between_sources.csv`)",
        "",
        "Total variation distance between the shares of two sources over the 12 clusters (0:",
        "spread alike; 1: no shared cluster).",
        "",
        "| Between | And | Total variation distance |",
        "|---|---|---|",
    ]
    for r in _records(pd.read_csv(OUT / "total_variation_between_sources.csv")):
        lines.append(f"| {r['a']} | {r['b']} | {float(r['total_variation']):.3f} |")
    return lines


def _numbers_checks() -> list[str]:
    parts = {
        (r["part_of_call"], r["term"], r["cluster"]): r
        for r in _records(pd.read_csv(OUT / "cluster_shares_by_call_part_and_term.csv"))
    }
    by_file = {
        (r["term"], r["cluster"]): r
        for r in _records(pd.read_csv(OUT / "cluster_shares_of_reports_by_term_of_file_date.csv"))
    }
    by_year = {
        (r["term"], r["cluster"]): r
        for r in _records(pd.read_csv(OUT / "cluster_shares_by_term.csv"))
        if r["source"] == "reports"
    }
    lines = [
        "",
        "## Checks of the term table",
        "",
        "### Within each part of a call (`cluster_shares_by_call_part_and_term.csv`)",
        "",
        "Share of the part's projected passages in the term (95% interval), n, for the four",
        "clusters that hold at least 5% of the projected call passages.",
        "",
        "| Part of the call | Cluster | " + " | ".join(TERM_NAMES[t] for t in TERMS) + " |",
        "|---|---|" + "---|" * len(TERMS),
    ]
    for part in CALLS:
        for c in (0, 1, 2, 5):
            cells = [
                _cell(
                    parts[(part, t, c)]["share"],
                    parts[(part, t, c)]["share_low"],
                    parts[(part, t, c)]["share_high"],
                    parts[(part, t, c)]["passages"],
                )
                for t in TERMS
            ]
            lines.append(
                f"| {CALL_PART_NAMES[part]} | {c}: {CLUSTER_LABELS[c]} | "
                + " | ".join(cells)
                + " |"
            )
    left_out = int(by_file[(TERMS[0], 0)]["passages_left_out"])
    lines += [
        "",
        "### Reports by the term of the file date "
        "(`cluster_shares_of_reports_by_term_of_file_date.csv`)",
        "",
        "Share of the projected report passages of the term when each report goes to the term of",
        "its file date (95% interval), n; below it the share by the year covered, as in the term",
        f"table. {left_out} passages of reports without a usable file date are left out.",
        "",
        "| Cluster | Rule | " + " | ".join(TERM_NAMES[t] for t in TERMS) + " |",
        "|---|---|" + "---|" * len(TERMS),
    ]
    for c in range(K):
        for name, table in ((RULE_FILE, by_file), (RULE_YEAR, by_year)):
            cells = [
                _cell(
                    table[(t, c)]["share"],
                    table[(t, c)]["share_low"],
                    table[(t, c)]["share_high"],
                    table[(t, c)]["passages"],
                )
                for t in TERMS
            ]
            lines.append(f"| {c}: {CLUSTER_LABELS[c]} | {name} | " + " | ".join(cells) + " |")
    unscreened = {
        (r["source"], r["term"], r["cluster"]): r
        for r in _records(pd.read_csv(OUT / "cluster_shares_by_term_without_screening.csv"))
    }
    screened = {
        (r["source"], r["term"], r["cluster"]): r
        for r in _records(pd.read_csv(OUT / "cluster_shares_by_term.csv"))
    }
    lines += [
        "",
        "### Without the screening step (`cluster_shares_by_term_without_screening.csv`,",
        "`cluster_shares_by_source_without_screening.csv`)",
        "",
        "Every eligible company passage voted into its nearest cluster, whether or not the",
        "screening step projected it. Each cell: share of all eligible passages of the source in",
        "the term (95% interval), n; then the share among projected passages, as in the term",
        "table; then the share of the cell's passages that passed the screening.",
        "",
        "| Source | Cluster | " + " | ".join(TERM_NAMES[t] for t in TERMS) + " |",
        "|---|---|" + "---|" * len(TERMS),
    ]
    for s in SOURCES:
        for c in (0, 1, 2, 5):
            cells = []
            for t in TERMS:
                u, v = unscreened[(s, t, c)], screened[(s, t, c)]
                cells.append(
                    f"{_cell(u['share'], u['share_low'], u['share_high'], u['passages'])}; "
                    f"projected {_pct(v['share'])}; passed {_pct(u['pass_rate'], 0)}"
                )
            lines.append(
                f"| {SOURCE_NAMES[s]} | {c}: {CLUSTER_LABELS[c]} | " + " | ".join(cells) + " |"
            )
    return lines


def _numbers_reports() -> list[str]:
    s = json.loads((OUT / "report_dates_summary.json").read_text())
    rows = _records(pd.read_csv(OUT / "reports_environmental_share_by_term_rule.csv"))
    pub = s["publication_year_read_from_the_report"]
    lines = [
        "",
        "## Report dates (`report_dates_summary.json`, `report_dates_by_gap.csv`)",
        "",
        f"- Report files: {s['files']:,}; with a file date (the PDF's creation date): "
        f"{s['with_a_file_date']:,}; without: {s['without_a_file_date']}.",
        "- Made in the year after the year covered: "
        f"{s['made_in_the_year_after_the_year_covered']:,} of {s['with_a_file_date']:,}; in the "
        f"year covered: {s['made_in_the_year_covered']}; two years after: "
        f"{s['made_two_years_after']}; three or more years after: "
        f"{s['made_three_or_more_years_after']}; before the year covered: "
        f"{s['made_before_the_year_covered']} "
        f"({s['of_those_with_an_impossible_date']} of them with an impossible date).",
    ]
    for year, v in s["by_inauguration"].items():
        lines.append(
            f"- Covering {year}: {v['made_on_or_after_the_next_inauguration']} of "
            f"{v['with_a_file_date']} dated files were made on or after {v['next_inauguration']} "
            f"({v['files_covering_the_year']} files cover the year)."
        )
    lines += [
        "- Publication year as read from the report itself, stated in "
        f"{pub['files_with_a_stated_publication_year']:,} files: the year after the year covered "
        f"in {pub['published_in_the_year_after_the_year_covered']:,}, the year covered in "
        f"{pub['published_in_the_year_covered']}, two years after in "
        f"{pub['published_two_years_after']}, before it in "
        f"{pub['published_before_the_year_covered']}.",
        "",
        "## Sustainability report row of the environmental-share table, by rule "
        "(`reports_environmental_share_by_term_rule.csv`)",
        "",
        "| Rule | " + " | ".join(TERM_NAMES[t] for t in TERMS) + " |",
        "|---|" + "---|" * len(TERMS),
    ]
    for rule in (RULE_YEAR, RULE_YEAR_DATED, RULE_FILE, RULE_FILE_WINDOW):
        cells = []
        for t in TERMS:
            r = next(x for x in rows if x["rule"] == rule and x["term"] == t)
            cells.append(
                f"{_pct(r['share'])} ({_range(r['lo95'], r['hi95'])}); {int(r['documents'])} "
                f"reports, {int(r['passages']):,} passages"
            )
        lines.append(f"| {rule} | " + " | ".join(cells) + " |")
    return lines


def _numbers_sectors() -> list[str]:
    counts = _records(pd.read_csv(OUT / "sector_groups.csv"))
    shares = {
        (r["source"], r["sector_group"], r["cluster"]): r
        for r in _records(pd.read_csv(OUT / "cluster_shares_by_sector_group.csv"))
    }
    diff = {
        (r["source"], r["cluster"]): r
        for r in _records(pd.read_csv(OUT / "cluster_share_difference_between_sector_groups.csv"))
    }
    env = {
        (r["source"], r["sector_group"], r["term"]): r
        for r in _records(pd.read_csv(OUT / "environmental_share_by_sector_group_and_term.csv"))
    }
    lines = [
        "",
        "## Sector groups (`sector_groups.csv`)",
        "",
        "`high_exposure` is the flag of that name in the company set: Utilities, Energy,",
        "Industrials and Basic Materials, in Yahoo Finance's sector names. `other` is the seven",
        "other sectors.",
        "",
        "| Group | Companies in use | Sampled for calls | With projected call passages | Projected "
        "call passages | Sampled for reports | With projected report passages | Projected report "
        "passages |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in counts:
        if r["sector"] != ALL_OF_GROUP:
            continue
        lines.append(
            f"| {r['sector_group']} | {int(r['companies_in_use'])} | "
            f"{int(r['companies_sampled_calls'])} | "
            f"{int(r['companies_with_projected_calls_passages'])} | "
            f"{int(r['projected_calls_passages']):,} | {int(r['companies_sampled_reports'])} | "
            f"{int(r['companies_with_projected_reports_passages'])} | "
            f"{int(r['projected_reports_passages']):,} |"
        )
    lines += [
        "",
        "### Cluster shares by sector group (`cluster_shares_by_sector_group.csv`,",
        "`cluster_share_difference_between_sector_groups.csv`)",
        "",
        "Each cell: share of the group's projected passages of that source (95% interval), n. The",
        "difference is high exposure minus other, in percentage points.",
        "",
    ]
    for s in SOURCES:
        lines += [
            f"#### {SOURCE_NAMES[s]}",
            "",
            "| Cluster | High exposure | Other | Difference (95% interval), points |",
            "|---|---|---|---|",
        ]
        for c in range(K):
            cells = []
            for g in GROUPS:
                r = shares[(s, g, c)]
                cells.append(_cell(r["share"], r["share_low"], r["share_high"], r["passages"]))
            d = diff[(s, c)]
            cells.append(_points(d["difference"], d["difference_low"], d["difference_high"]))
            lines.append(f"| {c}: {CLUSTER_LABELS[c]} | " + " | ".join(cells) + " |")
        lines.append("")
    lines += [
        "### Environmental share by sector group and term "
        "(`environmental_share_by_sector_group_and_term.csv`)",
        "",
        "Weighted share of the source's passages that are environmental (95% interval from",
        "resampling documents), with the companies and passages in the cell.",
        "",
        "| Source | Group | " + " | ".join(TERM_NAMES[t] for t in TERMS) + " |",
        "|---|---|" + "---|" * len(TERMS),
    ]
    for s in SOURCES:
        digits = 2 if s == "calls" else 1
        for g in GROUPS:
            cells = []
            for t in TERMS:
                r = env[(s, g, t)]
                cells.append(
                    f"{_pct(r['share'], digits)} ({_range(r['lo95'], r['hi95'], digits)}); "
                    f"{int(r['companies'])} companies, {int(r['passages']):,} passages"
                )
            lines.append(f"| {SOURCE_NAMES[s]} | {g} | " + " | ".join(cells) + " |")
    of_all = {
        (r["source"], r["sector_group"], r["term"], r["measure"]): r
        for r in _records(
            pd.read_csv(OUT / "environmental_share_by_cluster_sector_group_and_term.csv")
        )
    }
    by_term = {
        (r["source"], r["sector_group"], r["term"], r["cluster"]): r
        for r in _records(pd.read_csv(OUT / "cluster_shares_by_sector_group_and_term.csv"))
    }
    lines += [
        "",
        "### The two largest clusters by sector group and term",
        "(`environmental_share_by_cluster_sector_group_and_term.csv`,",
        "`cluster_shares_by_sector_group_and_term.csv`)",
        "",
        "Each cell: the cluster's weighted share of all the group's passages of the source in the",
        "term (95% interval from resampling documents); then its share of the group's projected",
        "passages in the term, n.",
        "",
        "| Source | Group | Cluster | " + " | ".join(TERM_NAMES[t] for t in TERMS) + " |",
        "|---|---|---|" + "---|" * len(TERMS),
    ]
    for s in SOURCES:
        for g in GROUPS:
            for c in (0, 2):
                cells = []
                for t in TERMS:
                    a, b = of_all[(s, g, t, f"cluster_{c}")], by_term[(s, g, t, c)]
                    cells.append(
                        f"{_pct(a['share'], 2)} ({_range(a['lo95'], a['hi95'], 2)}); "
                        f"{_pct(b['share'])} of projected, {int(b['passages']):,}"
                    )
                lines.append(
                    f"| {SOURCE_NAMES[s]} | {g} | {c}: {CLUSTER_LABELS[c]} | "
                    + " | ".join(cells)
                    + " |"
                )
    return lines


def _numbers_refit() -> list[str]:
    lines = [
        "",
        "## Refit comparison by source (`refit_summary_by_source.csv`, "
        "`refit_shares_by_source.csv`)",
        "",
        "| Source | Passages | Largest change of a cluster's share, points | Refit map and cluster "
        "| ARI with the reported map | ARI between refit maps |",
        "|---|---|---|---|---|---|",
    ]
    for r in _records(pd.read_csv(OUT / "refit_summary_by_source.csv")):
        lines.append(
            f"| {SOURCE_NAMES[r['source']]} | {int(r['passages_of_source']):,} | "
            f"{100 * r['largest_absolute_change']:.2f} | set {r['seed_set_of_largest_change']}, "
            f"cluster {int(r['cluster_of_largest_change'])} | "
            f"{r['ari_with_reported_map_low']:.3f} to {r['ari_with_reported_map_high']:.3f} | "
            f"{r['ari_between_refit_maps_low']:.3f} to {r['ari_between_refit_maps_high']:.3f} |"
        )
    return lines


def _numbers_parts() -> list[str]:
    t = {
        (r["source"], r["term"], r["measure"]): r
        for r in _records(pd.read_csv(OUT / "environmental_share_by_cluster_and_term.csv"))
    }
    names = {
        "environmental": "Environmental (the committed share)",
        **{f"cluster_{c}": f"{c}: {CLUSTER_LABELS[c]}" for c in range(K)},
        "environmental_screened_out": "Environmental, eligible, not projected by the screening",
        "environmental_not_eligible": "Environmental, not eligible for projection",
    }
    lines = [
        "",
        "## Environmental share of all passages, split by cluster "
        "(`environmental_share_by_cluster_and_term.csv`)",
        "",
        "Weighted share of all the source's passages in the term (95% interval from resampling",
        "documents). The clusters and the two rows of environmental passages that were not",
        "projected add up to the environmental share.",
        "",
    ]
    for s in SOURCES:
        lines += [
            f"### {SOURCE_NAMES[s]}",
            "",
            "| Part | " + " | ".join(TERM_NAMES[x] for x in TERMS) + " |",
            "|---|" + "---|" * len(TERMS),
        ]
        for m, name in names.items():
            cells = [
                f"{_pct(t[(s, x, m)]['share'], 2)} "
                f"({_range(t[(s, x, m)]['lo95'], t[(s, x, m)]['hi95'], 2)})"
                for x in TERMS
            ]
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
        lines.append("")
    support = _records(pd.read_csv(OUT / "projected_passages_by_year.csv"))
    lines += [
        "### Projected passages behind each year (`projected_passages_by_year.csv`)",
        "",
        "The split by year in `environmental_share_by_cluster_and_year.csv` rests on these",
        "projected passages. Each cell: projected passages, from documents of companies.",
        "",
        "| Year | " + " | ".join(SOURCE_NAMES[x] for x in SOURCES) + " |",
        "|---|" + "---|" * len(SOURCES),
    ]
    by_year = {(r["source"], int(r["year"])): r for r in support}
    for y in sorted({k[1] for k in by_year}):
        cells = []
        for x in SOURCES:
            r = by_year.get((x, y))
            cells.append(
                "no report covers the year"
                if r is None
                else f"{int(r['projected_passages']):,} from {int(r['documents']):,} "
                f"documents of {int(r['companies']):,} companies"
            )
        lines.append(f"| {y} | " + " | ".join(cells) + " |")
    lines.append("")
    u = {
        (r["source"], r["term"], r["measure"]): r
        for r in _records(pd.read_csv(OUT / ALL_PASSAGES_UNSCREENED))
    }
    lines += [
        f"### Without the screening step (`{ALL_PASSAGES_UNSCREENED}`)",
        "",
        "The same split with every eligible passage counted in the cluster its vote chooses,",
        "whether or not the screening step projected it. Listed: the total, the four largest",
        "clusters and the environmental passages not eligible for projection; the last column is",
        "the change from Biden's term to Trump's second in percentage points.",
        "",
        "| Source | Part | " + " | ".join(TERM_NAMES[x] for x in TERMS) + " | Change, points |",
        "|---|---|" + "---|" * (len(TERMS) + 1),
    ]
    shown = ["environmental", "cluster_0", "cluster_1", "cluster_2", "cluster_5"]
    for s in SOURCES:
        for m in [*shown, "environmental_not_eligible"]:
            cells = [
                f"{_pct(u[(s, x, m)]['share'], 2)} "
                f"({_range(u[(s, x, m)]['lo95'], u[(s, x, m)]['hi95'], 2)})"
                for x in TERMS
            ]
            change = 100 * (u[(s, "trump_2", m)]["share"] - u[(s, "biden", m)]["share"])
            lines.append(
                f"| {SOURCE_NAMES[s]} | {names[m]} | " + " | ".join(cells) + f" | {change:+.2f} |"
            )
    lines.append("")
    return lines


def run_numbers() -> list[Path]:
    """``NUMBERS.md``: the tables as the text would print them, each with its source file. Reads
    only files this script wrote. Side effect: writes one file."""
    lines = [
        "# Numbers for the text",
        "",
        "Generated by `scripts/get_chapter2_case3_by_source.py numbers` from the tables in this",
        "folder, which hold every value at full precision. Shares are percentages of the projected",
        "passages of the source (and term); intervals are 95% intervals from 2,000 resamples of",
        "whole companies, unless a section says otherwise.",
        "",
        *_numbers_clusters(),
        *_numbers_readings(),
        *_numbers_checks(),
        *_numbers_reports(),
        *_numbers_sectors(),
        *_numbers_refit(),
        *_numbers_parts(),
    ]
    tmp = OUT / "NUMBERS.md.tmp"
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(OUT / "NUMBERS.md")
    return [OUT / "NUMBERS.md"]


def set_record() -> Path:
    """The record file of the folder. Side effect: writes record.json (hashes every input and
    output)."""
    data = Path(os.environ["REAP_DATA"]).expanduser() if "REAP_DATA" in os.environ else None
    commit, dirty = rc.get_code_state(REPO)
    seeds = rf.get_research_seeds(REPO)
    outputs = [
        rc.get_file_ref("table", path, REPO, None)
        for path in sorted(OUT.glob("*"))
        if path.name not in ("record.json", "README.md")
    ]
    committed_inputs = [
        PLACED,
        SAMPLE,
        CODES,
        BY_PART_TERM,
        BY_PART_YEAR,
        REPORT_DATES,
        VERIFICATIONS,
        COMPANY_SET,
        DOCUMENTS,
        OLD_LABELS,
        POOLED,
        REFIT_PLACEMENTS,
        REFIT_POOLED,
        SEED_MANIFEST,
        C3 / "speech_map" / rf.NAME / "sample.csv",
        C3 / "speech_map" / rf.NAME / "clusters_by_rule.csv",
        *[SEED_AGREEMENT / "reap" / f"set_{s}" / "consensus_embedding.npy" for s in "ABC"],
    ]
    inputs = [rc.get_file_ref("input", path, REPO, None) for path in committed_inputs]
    coverage = json.loads((OUT / "coverage.json").read_text())
    if data is not None:
        local = {
            "local passage table": "case3_rebuild/table/passages.parquet",
            "local reference vectors": f"case3_rebuild/speech_map/{rf.NAME}/x.npy",
            "local reference sample": f"case3_rebuild/speech_map/{rf.NAME}/sample.parquet",
            "local averages by kind of text": f"case3_rebuild/speech_map/{rf.NAME}/group_means.npz",
            "local placement passages": f"case3_rebuild/placement/{rf.NAME}/passages.parquet",
            "local text vectors": f"{VECTOR_CACHE}/e5_large_v2.npz",
            "local text vectors by text": f"{VECTOR_CACHE}/e5_large_v2__by_text.npz",
            "local text hashes": f"{VECTOR_CACHE}/e5_large_v2__hashes.json",
        }
        for role, path in local.items():
            if (data / path).exists():
                inputs.append(rc.get_file_ref(role, data / path, REPO, data))
    record = rc.StepRecord(
        step="chapter2_case3_by_source",
        citability=f"final for Chapter 2; see {STATUS}",
        script="scripts/get_chapter2_case3_by_source.py",
        code_commit=commit,
        code_dirty=dirty,
        inputs=inputs,
        outputs=outputs,
        seeds={
            "manifest": "seeds/analysis_seed_manifest_v2.json",
            "positions": POSITIONS,
            "values": {k: seeds[v] for k, v in POSITIONS.items()},
            "committed_estimate_seed": COMMITTED_ESTIMATE_SEED,
        },
        parameters={
            "resamples_of_companies": RESAMPLES,
            "resamples_of_companies_in_the_larger_draw": RESAMPLES_LARGE,
            "comparisons_read_together": FAMILY,
            "interval_level": LEVEL,
            "document_bootstrap_resamples": REPS,
            "high_exposure_sectors": HIGH_EXPOSURE_SECTORS,
            "file_date_window_years_after_year_covered": list(WINDOW_YEARS),
            "inaugurations": {str(k): v for k, v in INAUGURATIONS.items()},
        },
        environment=rc.get_versions(),
        created_at_utc=rc.get_now(),
        notes=[
            "Tabulation of saved outputs: no map was fitted, no passage coded, no data collected.",
            "Shares in the main tables count sampled passages without weights, as the pooled "
            "cluster table did; files ending in _weighted hold the same shares weighted by "
            "inverse inclusion probability.",
            "The environmental share split by cluster uses seed 7, the seed of the committed "
            "estimates, so that its total row keeps the committed interval.",
            f"coverage.json was read from the local passage table ({coverage['passage_table']}), "
            "which holds text and is not committed.",
            f"{VOTED} holds the vote of the nearest reference units for every eligible company "
            "passage, computed from the saved local vectors of the map and of the placement "
            "(the step stops if a vector would have to be computed); the "
            "passages the screening step projected reproduce their saved clusters, and the "
            "winning cluster's share of the vote equals the share the placement saved for every "
            "eligible passage, projected or not.",
            f"Status of the case's numbers: {STATUS}.",
        ],
    )
    return rc.set_record(OUT, record)


def main() -> None:
    """Command line; see the module docstring."""
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    steps = {
        "clusters": run_clusters,
        "reports": run_reports,
        "sectors": run_sectors,
        "refit": run_refit,
        "coverage": run_coverage,
        "unscreened": run_unscreened,
        "numbers": run_numbers,
        "record": lambda: [set_record()],
    }
    ap.add_argument("which", choices=["all", *steps])
    which = ap.parse_args().which
    for name in steps if which == "all" else [which]:
        for path in steps[name]():
            print(path.relative_to(REPO))


if __name__ == "__main__":
    main()
