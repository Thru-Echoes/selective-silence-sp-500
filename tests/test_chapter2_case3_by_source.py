"""Tests of the tables by source, presidential term and sector group for the Chapter 2 case study
of US presidents and S&P 500 companies (scripts/get_chapter2_case3_by_source.py): each function
on a made-up case, and every committed table against the counts the chapter prints, against
earlier committed tabulations, and against a second computation written here."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import get_chapter2_case3_by_source as bs  # noqa: E402
import get_chapter2_comparison as cm  # noqa: E402
import run_env_checks as ec  # noqa: E402

OUT = bs.OUT
CP = REPO / "results/corporate_presidential"
DATA = Path(os.environ.get("REAP_DATA", "/nonexistent"))
needs_local_data = pytest.mark.skipif(
    not (DATA / "case3_rebuild/table/passages.parquet").exists(),
    reason="local data folder not set",
)
REFERENCE = [351, 364, 497, 123, 173, 304, 107, 63, 120, 27, 26, 19]
POOLED = [2539, 1892, 3018, 290, 812, 1970, 132, 182, 229, 34, 47, 73]


def _read(name: str) -> pd.DataFrame:
    return pd.read_csv(OUT / name)


def _rows(frame: pd.DataFrame, **where: object) -> pd.DataFrame:
    keep = np.ones(len(frame), bool)
    for column, value in where.items():
        keep &= frame[column].to_numpy() == value
    return pd.DataFrame(frame.loc[keep]).reset_index(drop=True)


def _col(frame: pd.DataFrame, name: str) -> np.ndarray:
    return frame[name].to_numpy()


def _by_cluster(frame: pd.DataFrame) -> list[int]:
    """Passages per cluster 0 to 11 of a table with one row per cluster and other keys."""
    summed = np.bincount(_col(frame, "cluster"), weights=_col(frame, "passages"), minlength=12)
    return [int(v) for v in summed]


def _projected_by_hand() -> pd.DataFrame:
    """The projected company passages, read here without the script's loader."""
    placed = pd.read_csv(CP / "case3_rebuild/placement/env_pres_unit_core_centred/placed.csv.gz")
    keep = (placed["kind"].to_numpy() == "out_of_sample") & placed["passes"].to_numpy().astype(bool)
    p = pd.DataFrame(placed.loc[keep]).reset_index(drop=True)
    source = np.where(
        np.char.startswith(p["group"].to_numpy().astype(str), "calls"), "calls", "reports"
    )
    return p.assign(source=source)


def _term_of(date: str) -> str:
    """Presidential term of an ISO date, written here without the script's function; '' for no
    date or a date before the window."""
    if not date or date < "2013-01-20":
        return ""
    ends = ("2017-01-20", "2021-01-20", "2025-01-20", "9")
    return next(t for t, end in zip(bs.TERMS, ends) if date < end)


# ---- functions on made-up cases -------------------------------------------------------------


def test_resampling_takes_whole_companies_and_their_weights() -> None:
    owner = np.array(["a"] * 6 + ["b"] * 2)
    cell = np.array([0] * 6 + [1] * 2)
    draws = bs.get_resampled_counts(cell, owner, np.ones(8), 2, 500, seed=1)
    assert {tuple(r) for r in draws.tolist()} == {(12.0, 0.0), (6.0, 2.0), (0.0, 4.0)}
    weighted = bs.get_resampled_counts(cell, owner, np.array([0.5] * 6 + [3.0] * 2), 2, 500, 1)
    assert {tuple(r) for r in weighted.tolist()} == {(6.0, 0.0), (3.0, 6.0), (0.0, 12.0)}


def test_resampling_draws_as_the_pooled_table_did() -> None:
    rng = np.random.default_rng(0)
    owner = rng.integers(0, 40, 600).astype(str)
    cluster = rng.integers(0, 12, 600)
    new = bs.get_resampled_counts(cluster, owner, np.ones(600), 12, 300, seed=5)
    old = cm.get_resampled_shares(cluster, owner, 12, 300, 5)
    assert np.array_equal(new / new.sum(axis=1, keepdims=True), old)


def test_interval_stops_on_an_empty_cell() -> None:
    low, high = bs.get_interval(np.arange(101, dtype=float).reshape(101, 1))
    assert low[0] == pytest.approx(2.5) and high[0] == pytest.approx(97.5)
    with pytest.raises(ValueError, match="empty cell"):
        bs.get_interval(np.array([[0.2], [np.nan]]))


def test_direction_reads_an_interval_against_a_reference() -> None:
    low, high = np.array([0.3, 0.1, 0.1]), np.array([0.4, 0.2, 0.5])
    assert bs.get_direction(low, high, 0.25).tolist() == ["above", "below", "includes"]
    assert bs.get_direction(low, high, np.array([0.3, 0.2, 0.5])).tolist() == ["includes"] * 3


def test_cluster_tables_on_a_small_case() -> None:
    rows = []
    for company in range(30):
        for term in bs.TERMS:
            late = term in ("biden", "trump_2")
            rows += [
                {"owner": f"c{company}", "term": term, "cluster": 1 if late else 0, "weight": 2.0}
            ] * 3
            rows.append({"owner": f"c{company}", "term": term, "cluster": 2, "weight": 1.0})
    frame = pd.DataFrame(rows)
    by_source, by_term, change = bs.get_cluster_tables(frame, np.full(12, 1 / 12), 3, None)
    assert by_source["passages"].tolist()[:3] == [180, 180, 120] and by_source["share"].sum() == 1
    assert by_source["passages_of_source"].tolist() == [480] * 12
    obama = _rows(by_term, term="obama")
    assert obama["share"].tolist()[:3] == [0.75, 0.0, 0.25]
    step = _rows(change, from_term="trump_1", to_term="biden")
    assert step["change"].tolist()[:3] == [-0.75, 0.75, 0.0]
    # every company has the same passages, so no resample can move a share
    assert np.allclose(by_term["share_low"], by_term["share"])
    assert np.allclose(change["change_high"], change["change"])
    assert step["interval_against_zero"].tolist()[:3] == ["below", "above", "includes"]
    weighted, _, _ = bs.get_cluster_tables(frame, np.full(12, 1 / 12), 3, None, weighted=True)
    assert weighted["share"].tolist()[:3] == pytest.approx([3 / 7, 3 / 7, 1 / 7])


def test_larger_draw_adds_a_second_reading_and_a_wider_interval() -> None:
    rng = np.random.default_rng(2)
    frame = pd.DataFrame(
        {
            "owner": rng.integers(0, 50, 2000).astype(str),
            "term": rng.choice(bs.TERMS, 2000),
            "cluster": rng.integers(0, 12, 2000),
            "weight": 1.0,
        }
    )
    by_source, _, change = bs.get_cluster_tables(frame, np.full(12, 1 / 12), 3, 4)
    assert bool((by_source["share_low_widened"] < by_source["share_low"]).all())
    assert bool((by_source["share_high_widened"] > by_source["share_high"]).all())
    assert bool((change["change_low_widened"] < change["change_low"]).all())
    assert set(by_source["reading_in_larger_draw"]) <= {"above", "below", "includes"}


def test_weighted_shares_draw_as_the_committed_estimator_does() -> None:
    coded = bs.get_coded_sample()
    part = _rows(coded, part="pres_written")
    mine = bs.get_weighted_shares(part, ["term"], ["environmental", "energy"], 40, seed=11)
    theirs = ec.get_estimates(part, ["term"], 40, 11)
    for measure in ("environmental", "energy"):
        a, b = _rows(mine, measure=measure), _rows(theirs, measure=measure)
        assert a[["term", "share", "lo95", "hi95"]].equals(b[["term", "share", "lo95", "hi95"]])


def test_reference_by_text_type_resamples_whole_documents() -> None:
    spoken = [("pres_speech", f"s{i}", c) for i in range(40) for c in (0, 0, 1)]
    written = [("pres_written", f"w{i}", c) for i in range(40) for c in (2, 2, 2, 3)]
    reference = pd.DataFrame(spoken + written, columns=["group", "parent", "chapter_cluster"])
    table, draws = bs.get_reference_by_text_type(reference, 300, seed=2)
    speech = _rows(table, text_type="speech")
    assert speech["units"].tolist()[:4] == [80, 40, 0, 0]
    assert set(speech["units_of_text_type"]) == {120}
    # documents of one kind are alike, so no resample moves a share within the kind
    assert np.allclose(draws["speech"][:, :2], [2 / 3, 1 / 3])
    assert np.allclose(draws["written"][:, 2:4], [0.75, 0.25])
    every = _rows(table, text_type="all")
    assert every["units"].tolist()[:4] == [80, 40, 120, 40]
    # the mix of spoken and written documents changes from resample to resample
    assert float(_col(every, "share_low")[2]) < 120 / 280 < float(_col(every, "share_high")[2])
    assert draws["all"].shape == (300, 12) and np.allclose(draws["all"].sum(axis=1), 1.0)
    few = pd.DataFrame(spoken[:6] + written[:4], columns=["group", "parent", "chapter_cluster"])
    with pytest.raises(ValueError, match="empty cell"):  # three documents: a kind can be missing
        bs.get_reference_by_text_type(few, 300, seed=2)


def test_file_date_terms_follow_the_passage_table_rule() -> None:
    dates = pd.DataFrame(
        {
            "sha256": ["a" * 64, "b" * 64, "c" * 64, "d" * 64],
            "reporting_year": [2016, 2020, 2024, 2019],
            "pdf_created": ["2017-01-20", "2021-01-19", np.nan, "0001-01-01"],
        }
    )
    t = bs.get_file_date_terms(dates)
    assert t["term_covered"].tolist() == ["obama", "trump_1", "biden", "trump_1"]
    assert t["term_file_date"].tolist() == ["trump_1", "trump_1", "", "before_window"]
    assert t["gap"].tolist()[:2] == [1.0, 1.0] and np.isnan(t["gap"].iloc[2])
    assert t["parent"].tolist()[0] == "rep-" + "a" * 10
    twice = pd.concat([dates, dates.assign(sha256="a" * 10 + "e" * 54).head(1)])
    with pytest.raises(ValueError, match="first ten characters"):
        bs.get_file_date_terms(twice)


def test_report_date_summary_counts_a_small_case() -> None:
    dates = pd.DataFrame(
        {
            "sha256": [c * 64 for c in "abcdef"],
            "reporting_year": [2016, 2016, 2016, 2024, 2024, 2019],
            "pdf_created": [
                "2017-01-19",
                "2017-01-20",
                "2016-11-01",
                "2025-06-01",
                np.nan,
                "2023-02-15",
            ],
        }
    )
    pub = pd.DataFrame(
        {
            "reporting_year": [2016] * 3 + [2024] * 2 + [2019],
            "publication_year": [2017, 2017, 2016, 2025, np.nan, 2020],
        }
    )
    s = bs.get_report_date_summary(bs.get_file_date_terms(dates), pub)
    assert s["files"] == 6 and s["with_a_file_date"] == 5 and s["without_a_file_date"] == 1
    assert s["made_in_the_year_after_the_year_covered"] == 3 and s["made_in_the_year_covered"] == 1
    assert s["made_three_or_more_years_after"] == 1 and s["within_the_window"] == 4
    assert s["by_inauguration"]["2016"] == {
        "files_covering_the_year": 3,
        "with_a_file_date": 3,
        "made_on_or_after_the_next_inauguration": 1,
        "next_inauguration": "2017-01-20",
    }
    assert s["by_inauguration"]["2024"]["made_on_or_after_the_next_inauguration"] == 1
    read = s["publication_year_read_from_the_report"]
    assert read["files_with_a_stated_publication_year"] == 5
    assert read["published_in_the_year_after_the_year_covered"] == 4


def test_refit_by_source_sees_through_renamed_clusters() -> None:
    chapter = np.repeat(np.arange(3), 20)
    renamed = (chapter + 1) % 3
    placements = pd.DataFrame(
        {
            "source": ["calls"] * 4 + ["reports"] * 6,
            "chapter_fixed_12": [0, 0, 1, 2, 0, 1, 1, 2, 2, 2],
        }
    )
    placements["A_fixed_12"] = (placements["chapter_fixed_12"] + 1) % 3
    moved = placements["A_fixed_12"].to_numpy().copy()
    moved[0] = 2  # one call passage lands in the cluster matched to reported cluster 1
    placements["B_fixed_12"] = moved
    rows, summary = bs.get_refit_by_source(placements, chapter, {"A": renamed, "B": renamed})
    a = _rows(rows, source="calls", seed_set="A")
    assert a["change"].tolist() == [0.0, 0.0, 0.0]
    b = _rows(rows, source="calls", seed_set="B")
    assert b["change"].tolist() == pytest.approx([-0.25, 0.25, 0.0])
    s = summary.set_index("source")
    assert s.loc["calls", "largest_absolute_change"] == pytest.approx(0.25)
    assert s.loc["calls", "seed_set_of_largest_change"] == "B"
    assert s.loc["reports", "largest_absolute_change"] == 0.0
    assert s.loc["reports", "ari_with_reported_map_low"] == 1.0
    assert s.loc["pooled", "largest_absolute_change"] == pytest.approx(0.1)


# ---- the loader and the committed cluster tables ---------------------------------------------


def test_projected_passages_reproduce_the_chapter_counts() -> None:
    p = bs.get_projected()
    assert len(p) == 11218 and p["id"].is_unique
    assert p["source"].value_counts().to_dict() == {"reports": 9853, "calls": 1365}
    assert np.bincount(p["cluster"]).tolist() == POOLED
    assert float(_col(p, "weight").min()) >= 1.0 and p["owner"].nunique() == 391
    assert p.groupby("source")["owner"].nunique().to_dict() == {"calls": 181, "reports": 372}


def test_source_table_holds_the_printed_counts() -> None:
    t = _read("cluster_shares_by_source.csv")
    assert t["source"].tolist() == ["calls"] * 12 + ["reports"] * 12 + ["pooled"] * 12
    for source, total in (("calls", 1365), ("reports", 9853), ("pooled", 11218)):
        s = _rows(t, source=source)
        assert s["reference_units"].tolist() == REFERENCE
        assert int(_col(s, "passages").sum()) == total and set(s["passages_of_source"]) == {total}
        assert np.allclose(s["share"], s["passages"] / total)
        assert np.allclose(s["reference_share"], np.array(REFERENCE) / 2174)
        assert s["label"].tolist() == list(bs.CLUSTER_LABELS)
    calls, reports = _rows(t, source="calls"), _rows(t, source="reports")
    assert _rows(t, source="pooled")["passages"].tolist() == POOLED
    assert (calls["passages"] + reports["passages"]).tolist() == POOLED
    # counts made independently before these tables were built, here reproduced
    assert int(reports["passages"].iloc[5]) == 1874 and int(calls["passages"].iloc[5]) == 96
    assert calls["passages"].tolist()[:3] == [331, 288, 511]
    assert reports["passages"].tolist()[:3] == [2208, 1604, 2507]


def test_source_table_agrees_with_a_count_made_here() -> None:
    p = _projected_by_hand()
    t = _read("cluster_shares_by_source.csv")
    for source in bs.SOURCES:
        mine = np.bincount(_rows(p, source=source)["rule_now_cluster"], minlength=12)
        assert _rows(t, source=source)["passages"].tolist() == mine.tolist()


def test_pooled_rows_are_the_committed_pooled_table() -> None:
    old = pd.read_csv(bs.POOLED)
    new = _rows(_read("cluster_shares_by_source.csv"), source="pooled")
    assert np.array_equal(new["share_low"], old["placed_share_vote_low"])
    assert np.array_equal(new["share_high"], old["placed_share_vote_high"])
    assert np.allclose(new["share"], old["placed_share_vote"])
    calls = _rows(_read("cluster_shares_by_source.csv"), source="calls")
    reports = _rows(_read("cluster_shares_by_source.csv"), source="reports")
    assert np.allclose(calls["share"], old["share_vote_calls"])
    assert np.allclose(reports["share"], old["share_vote_reports"])


def test_intervals_hold_their_shares_and_readings_follow_them() -> None:
    for name in ("cluster_shares_by_source.csv", "cluster_shares_by_source_weighted.csv"):
        t = _read(name)
        assert bool(((t["share_low"] <= t["share"]) & (t["share"] <= t["share_high"])).all())
        expected = bs.get_direction(
            t["share_low"].to_numpy(), t["share_high"].to_numpy(), t["reference_share"].to_numpy()
        )
        assert t["interval_against_presidential_share"].tolist() == expected.tolist()
    t = _read("cluster_shares_by_source.csv")
    two = pd.DataFrame(t[t["source"] != "pooled"])
    assert bool((two["share_low_widened"] <= two["share_low"]).all())
    assert bool((two["share_high_widened"] >= two["share_high"]).all())
    assert bool(_rows(t, source="pooled")["reading_in_larger_draw"].isna().all())


def test_regulatory_language_is_above_the_presidents_in_reports_and_below_on_calls() -> None:
    t = _read("cluster_shares_by_source.csv")
    reading = {
        s: _rows(t, source=s)["interval_against_presidential_share"].tolist() for s in bs.SOURCES
    }
    assert reading["reports"][5] == "above" and reading["calls"][5] == "below"
    assert [reading[s][c] for s in bs.SOURCES for c in (0, 2)] == ["above"] * 4
    assert reading["calls"] == [
        "above", "above", "above", "below", "below", "below",
        "below", "includes", "below", "includes", "below", "includes",
    ]  # fmt: skip
    assert reading["reports"] == [
        "above", "includes", "above", "below", "includes", "above",
        "below", "below", "below", "below", "below", "includes",
    ]  # fmt: skip


def test_reference_units_by_text_type_agree_with_a_count_made_here() -> None:
    d = CP / "case3_rebuild/speech_map/env_pres_unit_core_centred"
    units = pd.read_csv(d / "sample.csv").merge(pd.read_csv(d / "clusters_by_rule.csv"), on="id")
    t = _read("reference_units_by_text_type.csv")
    assert len(units) == 2174 and len(t) == 36 and units["parent"].nunique() == 692
    for text_type, group, total in (
        ("speech", "pres_speech", 1459),
        ("written", "pres_written", 715),
    ):
        mine = np.bincount(_col(_rows(units, group=group), "rule_now"), minlength=12)
        cell = _rows(t, text_type=text_type)
        assert _col(cell, "units").tolist() == mine.tolist() and int(mine.sum()) == total
        assert np.allclose(_col(cell, "share"), mine / total)
    every = _rows(t, text_type="all")
    assert _col(every, "units").tolist() == REFERENCE
    assert bool(((t["share_low"] <= t["share"]) & (t["share"] <= t["share_high"])).all())
    # executive-order and regulatory language is written text; unscripted talk is speech
    assert int(_col(_rows(t, text_type="written"), "units")[5]) == 301
    assert int(_col(_rows(t, text_type="speech"), "units")[1]) == 353


CHECKS = [
    "reading",
    "reading_in_larger_draw",
    "reading_weighted",
    "reading_widened",
    "reading_benchmark_resampled",
    "reading_benchmark_resampled_without_factor",
    "reading_all_at_once",
]


def test_readings_by_check_repeat_the_source_table_against_two_benchmarks() -> None:
    r = _read("readings_by_check.csv")
    plain = _read("cluster_shares_by_source.csv")
    weighted = _read("cluster_shares_by_source_weighted.csv")
    kinds = _read("reference_units_by_text_type.csv")
    assert len(r) == 48 and set(r["benchmark"]) == {bs.BENCHMARK_ALL, bs.BENCHMARK_KIND}
    for source, kind in (("calls", "speech"), ("reports", "written")):
        base = _rows(plain, source=source)
        for benchmark, text_type in ((bs.BENCHMARK_ALL, "all"), (bs.BENCHMARK_KIND, kind)):
            mine = _rows(r, source=source, benchmark=benchmark)
            assert set(mine["benchmark_text_type"]) == {text_type} and len(mine) == 12
            for column in ("passages", "share", "share_low", "share_high"):
                assert np.allclose(_col(mine, column), _col(base, column))
            same = _rows(kinds, text_type=text_type)
            assert np.allclose(_col(mine, "benchmark_share"), _col(same, "share"))
            assert _col(mine, "benchmark_units").tolist() == _col(same, "units").tolist()
            fixed = bs.get_direction(
                _col(mine, "share_low"), _col(mine, "share_high"), _col(same, "share")
            )
            assert mine["reading"].tolist() == fixed.tolist()
            with_weights = _rows(weighted, source=source)
            by_weight = bs.get_direction(
                _col(with_weights, "share_low"),
                _col(with_weights, "share_high"),
                _col(same, "share"),
            )
            assert mine["reading_weighted"].tolist() == by_weight.tolist()
        first = _rows(r, source=source, benchmark=bs.BENCHMARK_ALL)
        assert first["reading"].tolist() == base["interval_against_presidential_share"].tolist()
        assert first["reading_in_larger_draw"].tolist() == base["reading_in_larger_draw"].tolist()
        assert first["reading_widened"].tolist() == (
            base["widened_interval_against_presidential_share"].tolist()
        )


def test_readings_with_the_benchmark_resampled_are_those_of_the_difference() -> None:
    r = _read("readings_by_check.csv")
    assert np.allclose(_col(r, "difference"), _col(r, "share") - _col(r, "benchmark_share"))
    for low, high, reading in (
        ("difference_low", "difference_high", "reading_benchmark_resampled"),
        (
            "difference_low_without_factor",
            "difference_high_without_factor",
            "reading_benchmark_resampled_without_factor",
        ),
        (
            "weighted_difference_low_all_at_once",
            "weighted_difference_high_all_at_once",
            "reading_all_at_once",
        ),
    ):
        expected = bs.get_direction(_col(r, low), _col(r, high), 0.0)
        assert r[reading].tolist() == expected.tolist()
    # allowing for the share of documents sampled can only narrow the interval
    assert bool(
        (_col(r, "difference_low") >= _col(r, "difference_low_without_factor") - 1e-9).all()
    )
    assert bool(
        (_col(r, "difference_high") <= _col(r, "difference_high_without_factor") + 1e-9).all()
    )
    fraction = set(np.round(_col(r, "presidential_sampling_fraction"), 4).tolist())
    docs = pd.read_csv(bs.DOCUMENTS)
    pres = pd.DataFrame(docs[docs["part"].isin(["pres_speech", "pres_written"])])
    assert fraction == {round(float(_col(pres, "doc_p").mean()), 4)} == {0.6705}
    assert float(_col(pres, "doc_p").max() - _col(pres, "doc_p").min()) < 0.001
    # all but two reference units were kept with certainty within their sampled document
    units = pd.read_csv(bs.C3 / "speech_map" / bs.rf.NAME / "sample.csv")[["id"]]
    drawn = units.merge(pd.read_csv(bs.SAMPLE)[["id", "passage_p"]], on="id", validate="1:1")
    assert len(drawn) == 2174 and int((_col(drawn, "passage_p") < 1).sum()) == 2
    every = [len(set(row)) == 1 for row in r[CHECKS].to_numpy().tolist()]
    assert _col(r, "holds_under_every_check").astype(bool).tolist() == every


def test_readings_that_hold_and_that_do_not() -> None:
    r = _read("readings_by_check.csv")

    def failing(source: str, benchmark: str) -> list[int]:
        rows = _rows(r, source=source, benchmark=benchmark)
        return _col(rows, "cluster")[~_col(rows, "holds_under_every_check").astype(bool)].tolist()

    assert failing("calls", bs.BENCHMARK_ALL) == [1]
    assert failing("reports", bs.BENCHMARK_ALL) == [2, 3, 5, 10, 11]
    assert failing("calls", bs.BENCHMARK_KIND) == [0, 2, 3, 6, 7, 9]
    assert failing("reports", bs.BENCHMARK_KIND) == [4, 7, 9]
    # the regulatory cluster reads the other way round against text of the same kind
    for source, against_all, against_kind in (
        ("calls", "below", "above"),
        ("reports", "above", "below"),
    ):
        one = _rows(r, source=source, cluster=5)
        assert one["reading"].tolist() == [against_all, against_kind]
    regulatory = _rows(r, source="reports", cluster=5, benchmark=bs.BENCHMARK_ALL)
    assert regulatory["reading_benchmark_resampled"].iloc[0] == "above"
    assert regulatory["reading_benchmark_resampled_without_factor"].iloc[0] == "includes"
    assert regulatory["reading_all_at_once"].iloc[0] == "includes"
    # clean-energy investment in reports: above both benchmarks under every check
    clean = _rows(r, source="reports", cluster=0)
    assert clean["reading"].tolist() == ["above", "above"]
    assert _col(clean, "holds_under_every_check").astype(bool).tolist() == [True, True]


def test_distances_between_sources_repeat_the_chapter_value_and_a_sum_made_here() -> None:
    t = _read("total_variation_between_sources.csv")
    d = {(a, b): float(v) for a, b, v in zip(t["a"], t["b"], t["total_variation"])}
    assert len(d) == 11
    earlier = pd.read_csv(REPO / "results/chapter2_comparison/three_cases_summary.csv")
    vote = earlier[
        (earlier["case"] == "Presidents and companies") & (earlier["pipeline"] == "vote")
    ]
    both = d[("Calls and reports together", "Presidential units, all")]
    assert both == pytest.approx(float(_col(pd.DataFrame(vote), "total_variation")[0]))
    plain = _read("cluster_shares_by_source.csv")
    calls = _col(_rows(plain, source="calls"), "passages") / 1365
    reports = _col(_rows(plain, source="reports"), "passages") / 9853
    mine = 0.5 * float(np.abs(calls - reports).sum())
    assert d[("Earnings calls", "Sustainability reports")] == pytest.approx(mine)
    kinds = _read("reference_units_by_text_type.csv")
    speech = _col(_rows(kinds, text_type="speech"), "units") / 1459
    written = _col(_rows(kinds, text_type="written"), "units") / 715
    apart = d[("Presidential speech", "Presidential written documents")]
    assert apart == pytest.approx(0.5 * float(np.abs(speech - written).sum()))
    assert d[("Earnings calls", "Presidential speech")] == pytest.approx(
        0.5 * float(np.abs(calls - speech).sum())
    )
    # the two company sources are spread far more alike than the presidents' two kinds of text
    assert mine < 0.25 and apart > 0.75
    assert all(0.0 <= v <= 1.0 for v in d.values())


def test_calls_rows_are_regenerated_from_the_committed_inputs() -> None:
    seeds = json.loads(bs.SEED_MANIFEST.read_text())["seeds"]
    p = bs.get_projected()
    _, share = bs._reference()
    by_source, by_term, change = bs.get_cluster_tables(
        _rows(p, source="calls"),
        share,
        seeds[bs.POSITIONS["calls"]],
        seeds[bs.POSITIONS["calls_large"]],
    )
    for name, new in (
        ("cluster_shares_by_source.csv", by_source),
        ("cluster_shares_by_term.csv", by_term),
        ("cluster_share_changes_between_terms.csv", change),
    ):
        old = _rows(_read(name), source="calls")
        for column in new.columns:
            if new[column].dtype.kind == "f":
                assert np.allclose(new[column], old[column], rtol=0, atol=1e-15), (name, column)
            else:
                assert new[column].tolist() == old[column].tolist(), (name, column)


def test_term_table_holds_the_expected_counts_and_an_earlier_tabulation() -> None:
    t = _read("cluster_shares_by_term.csv")
    earlier = pd.read_csv(
        CP
        / "case3_rebuild/placement/env_pres_unit_core_centred/cluster_term_sector_rule_now.csv.gz"
    )
    earlier = pd.DataFrame(earlier[earlier["group"].isin([*bs.CALLS, "reports"])])
    earlier = earlier.assign(source=np.where(earlier["group"] == "reports", "reports", "calls"))
    for source in bs.SOURCES:
        totals = []
        for term in bs.TERMS:
            cell = _rows(t, source=source, term=term)
            totals.append(int(_col(cell, "passages").sum()))
            assert set(cell["passages_of_source_in_term"]) == {totals[-1]}
            assert np.allclose(cell["share"], cell["passages"] / totals[-1])
            assert bool(
                ((cell["share_low"] <= cell["share"]) & (cell["share"] <= cell["share_high"])).all()
            )
            assert cell["passages"].tolist() == _by_cluster(
                _rows(earlier, source=source, term=term)
            )
        assert totals == bs.EXPECTED_BY_TERM[source]
    calls = _rows(t, source="calls", cluster=2)["share"].round(3).tolist()
    assert calls == [0.195, 0.330, 0.481, 0.300]
    reports = _rows(t, source="reports", cluster=5)["share"].round(3).tolist()
    assert reports == [0.123, 0.150, 0.196, 0.241]


def test_changes_are_differences_of_the_term_shares() -> None:
    t = _read("cluster_shares_by_term.csv")
    c = _read("cluster_share_changes_between_terms.csv")
    assert len(c) == 2 * 3 * 12
    for source in bs.SOURCES:
        for a, b in zip(bs.TERMS[:-1], bs.TERMS[1:]):
            step = _rows(c, source=source, from_term=a, to_term=b)
            assert np.allclose(step["share_from"], _rows(t, source=source, term=a)["share"])
            assert np.allclose(step["share_to"], _rows(t, source=source, term=b)["share"])
            assert np.allclose(step["change"], step["share_to"] - step["share_from"])
    assert bool(((c["change_low"] <= c["change"]) & (c["change"] <= c["change_high"])).all())
    assert bool((c["change_low_widened"] <= c["change_low"]).all())
    last = _rows(c, source="calls", from_term="biden", to_term="trump_2")
    assert last["change"].round(3).iloc[2] == -0.181
    assert last["interval_against_zero"].iloc[2] == "below"
    assert last["widened_interval_against_zero"].iloc[2] == "below"
    reports = _rows(c, source="reports", from_term="biden", to_term="trump_2")
    assert reports["interval_against_zero"].iloc[5] == "above"


def test_parts_of_a_call_add_up_to_the_term_table_and_repeat_its_pattern() -> None:
    t = _read("cluster_shares_by_call_part_and_term.csv")
    calls = _rows(_read("cluster_shares_by_term.csv"), source="calls")
    assert set(t["part_of_call"]) == set(bs.CALLS) and len(t) == 3 * 4 * 12
    for term in bs.TERMS:
        summed = np.zeros(12)
        for part in bs.CALLS:
            cell = _rows(t, part_of_call=part, term=term)
            summed += _col(cell, "passages")
            assert np.allclose(
                _col(cell, "share"), _col(cell, "passages") / _col(cell, "passages").sum()
            )
        assert summed.tolist() == _col(_rows(calls, term=term), "passages").tolist()
    by_part = {part: int(_col(_rows(t, part_of_call=part), "passages").sum()) for part in bs.CALLS}
    assert by_part == {"calls_prepared": 738, "calls_answers": 471, "calls_questions": 156}
    for part in bs.CALLS:  # the largest cluster peaks in Biden's term within each part
        climate = dict(zip(bs.TERMS, _col(_rows(t, part_of_call=part, cluster=2), "share")))
        assert max(climate, key=lambda k: climate[k]) == "biden"
        talk = dict(zip(bs.TERMS, _col(_rows(t, part_of_call=part, cluster=1), "share")))
        assert min(talk, key=lambda k: talk[k]) == "biden"


def test_reports_by_term_of_file_date_agree_with_a_count_made_here() -> None:
    p = _rows(_projected_by_hand(), source="reports")
    sample = pd.read_csv(bs.SAMPLE)[["id", "parent"]]
    dates = pd.read_csv(bs.REPORT_DATES, dtype=str).fillna("")
    dates = dates.assign(parent="rep-" + dates["sha256"].str[:10])
    r = p.merge(sample, on="id", validate="one_to_one").merge(dates, on="parent")
    assert len(r) == 9853
    by_file = np.array([_term_of(x) for x in r["pdf_created"]])
    t = _read("cluster_shares_of_reports_by_term_of_file_date.csv")
    assert set(t["rule"]) == {bs.RULE_FILE} and set(t["passages_left_out"]) == {
        int((by_file == "").sum())
    }
    assert int(_col(t, "passages").sum()) == 9853 - int((by_file == "").sum()) == 9822
    for term in bs.TERMS:
        mine = np.bincount(_col(r, "rule_now_cluster")[by_file == term], minlength=12)
        cell = _rows(t, term=term)
        assert _col(cell, "passages").tolist() == mine.tolist()
        assert np.allclose(_col(cell, "share"), mine / mine.sum())
    by_year = _rows(_read("cluster_shares_by_term.csv"), source="reports", cluster=5)
    moved = np.abs(_col(_rows(t, cluster=5), "share") - _col(by_year, "share"))
    assert (
        float(moved.max()) < 0.015
    )  # regulatory language follows the same course under both rules
    assert np.all(np.diff(_col(_rows(t, cluster=5), "share")) > 0)


def test_common_company_changes_hold_the_contributing_companies_fixed() -> None:
    rows = []
    for company in range(20):
        for term in bs.TERMS:
            cluster = 5 if term == "trump_2" else 2
            rows += [{"owner": f"both{company}", "term": term, "cluster": cluster}] * 2
    rows += [{"owner": "only_biden", "term": "biden", "cluster": 7}] * 50
    table = bs.get_common_company_changes(pd.DataFrame(rows), seed=4)
    last = _rows(table, from_term="biden", to_term="trump_2")
    assert set(last["companies_in_both_terms"]) == {20}
    assert int(_col(last, "passages_from").sum()) == 40  # the company seen in one term is left out
    assert _col(last, "change").tolist()[2] == -1.0 and _col(last, "change").tolist()[5] == 1.0
    assert last["interval_against_zero"].tolist()[2] == "below"
    alone = pd.DataFrame(rows[-50:] + [{"owner": "other", "term": "trump_2", "cluster": 1}])
    with pytest.raises(ValueError, match="no company has passages in both"):
        bs.get_common_company_changes(alone, seed=4)


def test_resampling_stops_when_there_is_nothing_to_resample() -> None:
    with pytest.raises(ValueError, match="no passage to resample"):
        bs.get_resampled_counts(np.array([], int), np.array([], str), np.array([]), 2, 10, seed=1)


def test_committed_common_company_changes_agree_with_a_count_made_here() -> None:
    p = _projected_by_hand()
    c = _read("cluster_share_changes_common_companies.csv")
    assert len(c) == 2 * 3 * 12
    for source, companies in (("calls", 67), ("reports", 254)):
        s = _rows(p, source=source)
        both = set(_rows(s, term="biden")["owner"]) & set(_rows(s, term="trump_2")["owner"])
        assert len(both) == companies
        kept = pd.DataFrame(s[s["owner"].isin(sorted(both))])
        a = np.bincount(_col(_rows(kept, term="biden"), "rule_now_cluster"), minlength=12)
        b = np.bincount(_col(_rows(kept, term="trump_2"), "rule_now_cluster"), minlength=12)
        row = _rows(c, source=source, from_term="biden", to_term="trump_2")
        assert set(row["companies_in_both_terms"]) == {companies}
        assert _col(row, "passages_from").tolist() == a.tolist()
        assert _col(row, "passages_to").tolist() == b.tolist()
        assert np.allclose(_col(row, "change"), b / b.sum() - a / a.sum())
        inside = (_col(row, "change_low") <= _col(row, "change")) & (
            _col(row, "change") <= _col(row, "change_high")
        )
        assert bool(inside.all())
    calls = _rows(c, source="calls", from_term="biden", to_term="trump_2", cluster=2)
    assert calls["interval_against_zero"].iloc[0] == "below"
    reports = _rows(c, source="reports", from_term="biden", to_term="trump_2", cluster=5)
    assert reports["interval_against_zero"].iloc[0] == "above"


def test_tables_count_the_companies_behind_each_cell() -> None:
    p = _projected_by_hand()
    t = _read("cluster_shares_by_term.csv")
    s = _read("cluster_shares_by_source.csv")

    def owners(frame: pd.DataFrame) -> int:
        return len(set(_col(frame, "owner").tolist()))

    for source in bs.SOURCES:
        mine = _rows(p, source=source)
        in_cluster = [owners(_rows(mine, rule_now_cluster=c)) for c in range(12)]
        assert _col(_rows(s, source=source), "companies").tolist() == in_cluster
        of_source = set(_col(_rows(s, source=source), "companies_of_source").tolist())
        assert of_source == {owners(mine)}
        late = _rows(mine, term="trump_2")
        cell = _rows(t, source=source, term="trump_2")
        assert set(_col(cell, "companies_of_source_in_term").tolist()) == {owners(late)}
        assert int(_col(cell, "companies")[2]) == owners(_rows(late, rule_now_cluster=2))


def test_votes_without_screening_repeat_the_saved_placement() -> None:
    voted = pd.read_csv(OUT / bs.VOTED)
    placed = pd.read_csv(CP / "case3_rebuild/placement/env_pres_unit_core_centred/placed.csv.gz")
    eligible = pd.DataFrame(placed[placed["kind"] == "out_of_sample"])
    assert len(voted) == len(eligible) == 14847 and voted["id"].tolist() == eligible["id"].tolist()
    passes = _col(voted, "passes").astype(bool)
    assert (
        int(passes.sum()) == 11218
        and passes.tolist() == _col(eligible, "passes").astype(bool).tolist()
    )
    assert (
        _col(voted, "cluster")[passes].tolist()
        == _col(eligible, "rule_now_cluster")[passes].tolist()
    )
    assert int(_col(voted, "cluster").min()) == 0 and int(_col(voted, "cluster").max()) == 11
    assert voted["source"].value_counts().to_dict() == {"reports": 13134, "calls": 1713}
    # the placement saved the winning cluster's share of the vote for every eligible passage,
    # projected or not: the votes computed here took the same shares
    saved = _col(eligible, "rule_now_vote_share").astype(float)
    assert float(np.abs(_col(voted, "vote_share") - saved).max()) <= bs.VOTE_SHARE_TOLERANCE
    assert int((~passes).sum()) == 3629 and float(saved[~passes].min()) > 0


def test_tables_without_screening_are_regenerated_from_the_saved_votes() -> None:
    seeds = json.loads(bs.SEED_MANIFEST.read_text())["seeds"]
    _, share = bs._reference()
    by_source, by_term = bs.get_unscreened_tables(pd.read_csv(OUT / bs.VOTED), share, seeds)
    for name, new in (
        ("cluster_shares_by_source_without_screening.csv", by_source),
        ("cluster_shares_by_term_without_screening.csv", by_term),
    ):
        old = _read(name)
        assert list(new.columns) == list(old.columns)
        for column in new.columns:
            if new[column].dtype.kind == "f":
                assert np.allclose(new[column], old[column], rtol=0, atol=1e-15, equal_nan=True)
            else:
                assert new[column].tolist() == old[column].tolist(), (name, column)
    with_screening = _read("cluster_shares_by_term.csv")
    for source, cluster in (("calls", 2), ("reports", 5)):  # the course over the terms is the same
        without = _col(_rows(by_term, source=source, cluster=cluster), "share")
        within = _col(_rows(with_screening, source=source, cluster=cluster), "share")
        assert np.argsort(without).tolist() == np.argsort(within).tolist()
        assert float(np.abs(without - within).max()) < 0.04
    calls = _rows(by_term, source="calls", cluster=2)
    assert _col(calls, "passages").tolist() == [40, 137, 337, 96]
    assert _col(calls, "passed_the_screening").tolist() == [32, 116, 288, 75]


def test_parts_without_screening_count_every_eligible_passage_once() -> None:
    coded = pd.DataFrame(
        {
            "id": ["a", "b", "c", "d", "e"],
            "environmental": [1, 1, 1, 0, 1],
        }
    )
    voted = pd.DataFrame({"id": ["a", "b", "c"], "cluster": [2, 2, 5]})
    d = bs.get_parts_without_screening(coded, voted)
    assert _col(d, "cluster_2").tolist() == [1, 1, 0, 0, 0]
    assert _col(d, "cluster_5").tolist() == [0, 0, 1, 0, 0]
    assert _col(d, "environmental_not_eligible").tolist() == [0, 0, 0, 0, 1]
    parts = [f"cluster_{c}" for c in range(12)] + ["environmental_not_eligible"]
    assert d[parts].to_numpy().sum(axis=1).tolist() == _col(d, "environmental").tolist()
    with pytest.raises(ValueError, match="missing from the coded sample"):
        bs.get_parts_without_screening(coded, pd.DataFrame({"id": ["a", "z"], "cluster": [1, 1]}))
    with pytest.raises(ValueError, match="not coded environmental"):
        bs.get_parts_without_screening(coded, pd.DataFrame({"id": ["d"], "cluster": [1]}))


def test_share_of_all_passages_without_screening_adds_up_to_the_committed_share() -> None:
    t = _read(bs.ALL_PASSAGES_UNSCREENED)
    screened = _read("environmental_share_by_cluster_and_term.csv")
    committed = pd.read_csv(bs.BY_PART_TERM)
    assert len(t) == 2 * 4 * 14 and set(t["measure"]) == {
        "environmental",
        "environmental_not_eligible",
        *[f"cluster_{c}" for c in range(12)],
    }
    for source in bs.SOURCES:
        for term in bs.TERMS:
            cell = _rows(t, source=source, term=term)
            total = _rows(cell, measure="environmental")
            old = _rows(committed, part=source, term=term, measure="environmental")
            for column in ("share", "lo95", "hi95", "passages", "documents"):
                assert float(_col(total, column)[0]) == float(_col(old, column)[0])
            rest = pd.DataFrame(cell[cell["measure"] != "environmental"])
            assert abs(float(_col(rest, "share").sum()) - float(_col(total, "share")[0])) < 1e-4
            with_screening = _rows(screened, source=source, term=term)
            for c in range(12):  # a cluster gains the eligible passages the screening left out
                more = float(_col(_rows(cell, measure=f"cluster_{c}"), "share")[0])
                less = float(_col(_rows(with_screening, measure=f"cluster_{c}"), "share")[0])
                assert more >= less
            same = "environmental_not_eligible"
            assert float(_col(_rows(cell, measure=same), "share")[0]) == float(
                _col(_rows(with_screening, measure=same), "share")[0]
            )


def test_share_of_all_passages_without_screening_agrees_with_a_weighted_mean_made_here() -> None:
    voted = pd.read_csv(OUT / bs.VOTED)
    coded = pd.read_csv(bs.SAMPLE).merge(pd.read_csv(bs.CODES)[["id", "environmental"]], on="id")
    m = coded.merge(voted[["id", "cluster"]], on="id", how="left")
    w = 1 / _col(m, "incl_p")
    t = _read(bs.ALL_PASSAGES_UNSCREENED)
    for source, term, cluster in (
        ("calls", "biden", 2),
        ("calls", "trump_2", 2),
        ("reports", "trump_2", 5),
    ):
        cell = (_col(m, "part") == source) & (_col(m, "term") == term)
        share = float((w * (_col(m, "cluster") == cluster))[cell].sum() / w[cell].sum())
        row = _rows(t, source=source, term=term, measure=f"cluster_{cluster}")
        assert round(share, 5) == float(_col(row, "share")[0])


def test_support_by_year_counts_the_projected_passages_of_each_year() -> None:
    made = pd.DataFrame(
        {
            "source": ["calls"] * 4 + ["reports"],
            "year": [2020, 2020, 2021, 2021, 2021],
            "cluster": [2, 2, 0, 7, 5],
            "parent": ["a", "a", "b", "c", "d"],
            "owner": ["x", "x", "x", "y", "z"],
        }
    )
    out = bs.get_support_by_year(made)
    assert out[["source", "year"]].to_numpy().tolist() == [
        ["calls", 2020],
        ["calls", 2021],
        ["reports", 2021],
    ]
    assert _col(out, "projected_passages").tolist() == [2, 2, 1]
    assert _col(out, "documents").tolist() == [1, 2, 1]
    assert _col(out, "companies").tolist() == [1, 2, 1]
    assert _col(out, "cluster_2").tolist() == [2, 0, 0]
    t = _read("projected_passages_by_year.csv")
    p = _projected_by_hand()
    for source, total in (("calls", 1365), ("reports", 9853)):
        mine = _rows(t, source=source)
        assert int(_col(mine, "projected_passages").sum()) == total
        counted = _rows(p, source=source).groupby("year").size()
        assert _col(mine, "projected_passages").tolist() == counted.tolist()
        assert _col(mine, "year").tolist() == counted.index.tolist()
    calls = _rows(t, source="calls")
    assert (
        int(_col(calls, "projected_passages").min()),
        int(_col(calls, "projected_passages").max()),
    ) == (24, 257)
    assert int(_col(calls, "year")[int(_col(calls, "projected_passages").argmax())]) == 2021


def test_sector_tables_by_term_add_up() -> None:
    by_term = _read("cluster_shares_by_sector_group_and_term.csv")
    overall = _read("cluster_shares_by_sector_group.csv")
    assert len(by_term) == 2 * 2 * 4 * 12
    for source in bs.SOURCES:
        for group in bs.GROUPS:
            cells = _rows(by_term, source=source, sector_group=group)
            summed = np.zeros(12)
            for term in bs.TERMS:
                summed += _col(_rows(cells, term=term), "passages")
            whole = _rows(overall, source=source, sector_group=group)
            assert summed.tolist() == _col(whole, "passages").tolist()
    parts = _read("environmental_share_by_cluster_sector_group_and_term.csv")
    total = _rows(parts, measure="environmental")
    committed = _read("environmental_share_by_sector_group_and_term.csv")
    m = committed.merge(total, on=["source", "sector_group", "term"], suffixes=("", "_parts"))
    assert len(m) == 16 and m["share"].tolist() == m["share_parts"].tolist()
    rest = pd.DataFrame(parts[parts["measure"] != "environmental"])
    summed = rest.groupby(["source", "sector_group", "term"])["share"].sum()
    whole = total.set_index(["source", "sector_group", "term"])["share"]
    assert float((summed - whole).abs().max()) < 1e-4
    climate = _rows(parts, source="calls", measure="cluster_2")
    for group in bs.GROUPS:  # the share of all call passages peaks in Biden's term in both groups
        by = dict(
            zip(
                bs.TERMS,
                _col(_rows(climate, sector_group=group).set_index("term").loc[bs.TERMS], "share"),
            )
        )
        assert max(by, key=lambda k: by[k]) == "biden"


def test_inclusion_probability_covers_the_document_and_the_passage_draw() -> None:
    sample = pd.read_csv(bs.SAMPLE)
    product = _col(sample, "doc_p") * _col(sample, "passage_p")
    assert np.allclose(_col(sample, "incl_p"), product, rtol=1e-12, atol=0)
    assert float(_col(sample, "incl_p").min()) > 0


def test_weighted_tables_use_the_recorded_inclusion_probabilities() -> None:
    p = _projected_by_hand()
    sample = pd.read_csv(bs.SAMPLE)[["id", "incl_p"]]
    p = p.merge(sample, on="id", validate="one_to_one")
    w = _read("cluster_shares_by_source_weighted.csv")
    wt = _read("cluster_shares_by_term_weighted.csv")
    assert set(w["source"]) == set(bs.SOURCES)
    for source in bs.SOURCES:
        s = _rows(p, source=source)
        weight = 1 / s["incl_p"].to_numpy()
        mine = np.bincount(s["rule_now_cluster"], weights=weight, minlength=12) / weight.sum()
        assert np.allclose(_rows(w, source=source)["share"], mine)
        late = s["term"].to_numpy() == "trump_2"
        mine = np.bincount(s["rule_now_cluster"][late], weights=weight[late], minlength=12)
        assert np.allclose(_rows(wt, source=source, term="trump_2")["share"], mine / mine.sum())
        total = float(_col(_rows(wt, source=source), "weighted_passages").sum())
        assert total == pytest.approx(float(weight.sum()))
        in_term = _rows(wt, source=source, term="trump_2")["weighted_passages_of_source_in_term"]
        assert float(in_term.iloc[0]) == pytest.approx(float(weight[late].sum()))
    plain = _read("cluster_shares_by_source.csv")
    moved = (_rows(plain, source="reports")["share"] - _rows(w, source="reports")["share"]).abs()
    assert float(moved.max()) < 0.015  # weighting moves no report share by 1.5 points


def test_share_of_all_passages_adds_up_to_the_committed_share() -> None:
    for name, by, committed in (
        ("environmental_share_by_cluster_and_term.csv", "term", bs.BY_PART_TERM),
        ("environmental_share_by_cluster_and_year.csv", "year", bs.BY_PART_YEAR),
    ):
        t = _read(name)
        old = pd.read_csv(committed)
        old = pd.DataFrame(old[(old["measure"] == "environmental") & old["part"].isin(bs.SOURCES)])
        total = _rows(t, measure="environmental")
        m = old.merge(total, left_on=["part", by], right_on=["source", by], suffixes=("", "_new"))
        assert len(m) == len(old) == len(total)
        for column in ("share", "lo95", "hi95", "passages", "documents"):
            assert m[column].tolist() == m[f"{column}_new"].tolist()
        parts = pd.DataFrame(t[t["measure"] != "environmental"])
        summed = parts.groupby(["source", by])["share"].sum()
        whole = total.set_index(["source", by])["share"]
        assert float((summed - whole).abs().max()) < 1e-4  # each of 14 parts is rounded to 1e-5
        assert set(parts["measure"]) == {*bs.PARTS, *bs.NOT_PROJECTED}
    t = _read("environmental_share_by_cluster_and_term.csv")
    calls = _rows(t, source="calls", measure="cluster_2").set_index("term")["share"]
    assert (
        calls.loc["biden"] > 2 * calls.loc["trump_2"]
        and calls.loc["biden"] > 10 * calls.loc["obama"]
    )


def test_share_of_all_passages_agrees_with_a_weighted_mean_made_here() -> None:
    sample = pd.read_csv(bs.SAMPLE)
    p = _projected_by_hand()[["id", "rule_now_cluster"]]
    d = sample.merge(p, on="id", how="left")
    d = pd.DataFrame(d[(d["part"] == "calls") & (d["term"] == "biden")])
    w = 1 / d["incl_p"].to_numpy()
    mine = float((w * (d["rule_now_cluster"].to_numpy() == 2)).sum() / w.sum())
    t = _read("environmental_share_by_cluster_and_term.csv")
    theirs = _rows(t, source="calls", term="biden", measure="cluster_2")
    assert float(theirs["share"].iloc[0]) == round(mine, 5)
    assert int(theirs["passages"].iloc[0]) == len(d) == 7742


# ---- report dates ---------------------------------------------------------------------------


def test_report_dates_reproduce_the_expected_counts() -> None:
    s = json.loads((OUT / "report_dates_summary.json").read_text())
    assert s["files"] == 2258 and s["with_a_file_date"] == 2236 and s["without_a_file_date"] == 22
    assert s["made_in_the_year_after_the_year_covered"] == 1860
    found = {
        year: (v["made_on_or_after_the_next_inauguration"], v["with_a_file_date"])
        for year, v in s["by_inauguration"].items()
    }
    assert found == {"2016": (93, 106), "2020": (199, 227), "2024": (251, 277)}
    assert s["year_covered_read_by"] == {"gpt-6.1-terra, rule verify-v2": 2258}
    gaps = _read("report_dates_by_gap.csv")
    assert int(_col(gaps, "files").sum()) == 2236
    by_gap = dict(zip(gaps["file_year_minus_year_covered"], gaps["files"]))
    assert by_gap[1] == 1860 and by_gap[0] == s["made_in_the_year_covered"]
    assert s["made_before_the_year_covered"] == sum(n for g, n in by_gap.items() if g < 0)
    assert s["within_the_window"] == by_gap[0] + by_gap[1] + by_gap[2]


def test_report_dates_agree_with_a_count_made_here() -> None:
    dates = pd.read_csv(bs.REPORT_DATES, dtype=str).fillna("")
    dated = pd.DataFrame(dates[dates["pdf_created"] != ""])
    year_after = dated["pdf_created"].str[:4].astype(int) - dated["reporting_year"].astype(int) == 1
    assert len(dates) == 2258 and len(dated) == 2236 and int(year_after.sum()) == 1860
    of_2024 = pd.DataFrame(dated[dated["reporting_year"] == "2024"])
    assert len(of_2024) == 277 and int((of_2024["pdf_created"] >= "2025-01-20").sum()) == 251


def test_report_terms_by_rule_count_every_file() -> None:
    t = _read("report_terms_by_rule.csv")
    files = _rows(t, scope="all report files")
    sampled = _rows(t, scope="sampled reports")
    assert int(_col(files, "files").sum()) == 2258 and int(_col(sampled, "files").sum()) == 1037
    moved = _rows(files, term_of_year_covered="obama", term_of_file_date="trump_1")
    assert int(moved["files"].iloc[0]) == 102
    undated = _rows(files, term_of_file_date="no_file_date")
    assert int(_col(undated, "files").sum()) == 22
    listing = _read("report_file_terms.csv")
    assert len(listing) == 2258 and listing["sha256"].is_unique
    assert int((listing["term_covered"] == listing["term_file_date"]).sum()) == 93 + 470 + 811 + 272


def test_report_row_by_year_covered_is_the_committed_row() -> None:
    t = _read("reports_environmental_share_by_term_rule.csv")
    rules = [bs.RULE_YEAR, bs.RULE_YEAR_DATED, bs.RULE_FILE, bs.RULE_FILE_WINDOW]
    assert t["rule"].tolist() == [r for r in rules for _ in range(4)]
    assert t["term"].tolist() == bs.TERMS * 4
    dated = _rows(t, rule=bs.RULE_YEAR_DATED)  # the same reports as the file-date rule
    by_file = _rows(t, rule=bs.RULE_FILE)
    assert int(_col(dated, "documents").sum()) == int(_col(by_file, "documents").sum()) == 1028
    assert int(_col(dated, "passages").sum()) == int(_col(by_file, "passages").sum()) == 30119
    old = pd.read_csv(bs.BY_PART_TERM)
    old = pd.DataFrame(old[(old["part"] == "reports") & (old["measure"] == "environmental")])
    old = old.set_index("term").loc[bs.TERMS]
    first = _rows(t, rule=bs.RULE_YEAR)
    for column in ("passages", "documents", "share", "lo95", "hi95"):
        assert first[column].tolist() == old[column].tolist()
    assert first["share"].tolist() == [0.43609, 0.43405, 0.47926, 0.49917]


def test_report_row_by_file_date_agrees_with_a_weighted_mean_made_here() -> None:
    sample = pd.read_csv(bs.SAMPLE)
    codes = pd.read_csv(bs.CODES)[["id", "environmental"]]
    dates = pd.read_csv(bs.REPORT_DATES, dtype=str).fillna("")
    dates = dates.assign(parent="rep-" + dates["sha256"].str[:10])
    d = sample[sample["part"] == "reports"].merge(codes, on="id").merge(dates, on="parent")
    assert len(d) == 30298

    d = d.assign(by_file=[_term_of(x) for x in d["pdf_created"]], w=1 / d["incl_p"])
    t = _rows(_read("reports_environmental_share_by_term_rule.csv"), rule=bs.RULE_FILE)
    for i, name in enumerate(bs.TERMS):
        cell = pd.DataFrame(d[d["by_file"] == name])
        mine = float((cell["w"] * cell["environmental"]).sum() / cell["w"].sum())
        assert float(t["share"].iloc[i]) == round(mine, 5)
        assert int(t["passages"].iloc[i]) == len(cell)
        assert int(t["documents"].iloc[i]) == cell["parent"].nunique()
        assert float(t["lo95"].iloc[i]) < mine < float(t["hi95"].iloc[i])
    assert int(_col(t, "documents").sum()) == 1028 and int(_col(t, "passages").sum()) == 30119
    s = json.loads((OUT / "report_dates_summary.json").read_text())["sampled_reports"]
    assert s["documents"] == 1037 and s["without_a_file_date"] == 8
    assert s["file_date_before_the_window"] == 1
    assert s["used_under_each_rule"][bs.RULE_FILE] == {"documents": 1028, "passages": 30119}


def test_reports_keep_the_subject_under_every_rule() -> None:
    t = _read("reports_environmental_share_by_term_rule.csv")
    assert float(_col(t, "share").min()) > 0.42 and float(_col(t, "share").max()) < 0.51
    for rule in (bs.RULE_FILE, bs.RULE_FILE_WINDOW):
        moved = (
            _rows(t, rule=rule)["share"].to_numpy()
            - _rows(t, rule=bs.RULE_YEAR)["share"].to_numpy()
        )
        assert float(np.abs(moved).max()) < 0.015


# ---- sector groups --------------------------------------------------------------------------


def test_sector_groups_count_the_companies_and_passages() -> None:
    t = _read("sector_groups.csv")
    groups = _rows(t, sector=bs.ALL_OF_GROUP).set_index("sector_group")
    assert groups["companies_in_use"].to_dict() == {"high_exposure": 127, "other": 303}
    assert int(_col(groups, "projected_calls_passages").sum()) == 1365
    assert int(_col(groups, "projected_reports_passages").sum()) == 9853
    assert groups["projected_calls_passages"].to_dict() == {"high_exposure": 995, "other": 370}
    assert groups["projected_reports_passages"].to_dict() == {"high_exposure": 3914, "other": 5939}
    sectors = pd.DataFrame(t[t["sector"] != bs.ALL_OF_GROUP])
    high = _rows(sectors, sector_group="high_exposure")
    assert high["sector"].tolist() == bs.HIGH_EXPOSURE_SECTORS and len(sectors) == 11
    for column in [c for c in t.columns if c not in ("sector_group", "sector")]:
        for group in bs.GROUPS:
            summed = int(_col(_rows(sectors, sector_group=group), column).sum())
            assert summed == int(groups.loc[group, column])
    companies = pd.read_csv(bs.COMPANY_SET)
    in_use = pd.DataFrame(companies[companies["status"].str.startswith("in_use")])
    assert int(_col(in_use, "high_exposure").sum()) == 127 and len(in_use) == 430


def test_sector_shares_agree_with_an_earlier_tabulation() -> None:
    earlier = pd.read_csv(
        CP
        / "case3_rebuild/placement/env_pres_unit_core_centred/cluster_term_sector_rule_now.csv.gz"
    )
    earlier = pd.DataFrame(earlier[earlier["group"].isin([*bs.CALLS, "reports"])])
    earlier = earlier.assign(
        source=np.where(earlier["group"] == "reports", "reports", "calls"),
        sector_group=np.where(
            earlier["sector"].isin(bs.HIGH_EXPOSURE_SECTORS), "high_exposure", "other"
        ),
    )
    t = _read("cluster_shares_by_sector_group.csv")
    diff = _read("cluster_share_difference_between_sector_groups.csv")
    for source in bs.SOURCES:
        for group in bs.GROUPS:
            cell = _rows(t, source=source, sector_group=group)
            old = _by_cluster(_rows(earlier, source=source, sector_group=group))
            assert cell["passages"].tolist() == old
            assert np.allclose(cell["share"], cell["passages"] / cell["passages"].sum())
            assert bool(
                ((cell["share_low"] <= cell["share"]) & (cell["share"] <= cell["share_high"])).all()
            )
        d = _rows(diff, source=source)
        high = _rows(t, source=source, sector_group="high_exposure")["share"]
        other = _rows(t, source=source, sector_group="other")["share"]
        assert np.allclose(d["difference"], high - other)
        assert bool(
            (
                (d["difference_low"] <= d["difference"]) & (d["difference"] <= d["difference_high"])
            ).all()
        )


def test_sector_environmental_share_agrees_with_a_weighted_mean_made_here() -> None:
    sample = pd.read_csv(bs.SAMPLE)
    codes = pd.read_csv(bs.CODES)[["id", "environmental"]]
    companies = pd.read_csv(bs.COMPANY_SET)[["company_unit", "sector"]]
    d = sample.merge(codes, on="id").merge(companies, left_on="owner", right_on="company_unit")
    d = d.assign(
        group=np.where(d["sector"].isin(bs.HIGH_EXPOSURE_SECTORS), "high_exposure", "other"),
        w=1 / d["incl_p"],
    )
    t = _read("environmental_share_by_sector_group_and_term.csv")
    assert len(t) == 16 and t["term"].tolist() == bs.TERMS * 4
    for r in t.to_dict("records"):
        cell = pd.DataFrame(
            d[
                (d["part"] == r["source"])
                & (d["group"] == r["sector_group"])
                & (d["term"] == r["term"])
            ]
        )
        mine = float((cell["w"] * cell["environmental"]).sum() / cell["w"].sum())
        assert r["share"] == round(mine, 5) and r["passages"] == len(cell)
        assert (
            r["documents"] == cell["parent"].nunique() and r["companies"] == cell["owner"].nunique()
        )
        assert r["lo95"] < mine < r["hi95"]
    calls = _rows(t, source="calls")
    assert int(_col(calls, "passages").sum()) == 31185
    high = _rows(calls, sector_group="high_exposure").set_index("term")["share"]
    other = _rows(calls, sector_group="other").set_index("term")["share"]
    assert bool((high > 4 * other).all())  # the groups differ several times over in every term
    assert (
        high.loc["trump_2"] < 0.6 * high.loc["biden"]
        and other.loc["trump_2"] < 0.6 * other.loc["biden"]
    )


# ---- refit, coverage, the numbers sheet and the record ----------------------------------------


def test_refit_changes_stay_under_two_points_for_each_source() -> None:
    rows = _read("refit_shares_by_source.csv")
    summary = _read("refit_summary_by_source.csv").set_index("source")
    assert len(rows) == 3 * 3 * 12
    for source, total in (("pooled", 11218), ("calls", 1365), ("reports", 9853)):
        s = _rows(rows, source=source)
        assert set(s["passages_of_source"]) == {total}
        for seed_set in "ABC":
            assert _col(_rows(s, seed_set=seed_set), "share_refit_map").sum() == pytest.approx(1.0)
        assert (
            float(np.abs(_col(s, "change")).max()) == summary.loc[source, "largest_absolute_change"]
        )
        assert summary.loc[source, "largest_absolute_change"] < 0.02
    old = pd.read_csv(bs.REFIT_POOLED)
    pooled = _rows(rows, source="pooled")
    assert np.allclose(pooled["share_refit_map"], old["rebuilt_share"])
    assert np.allclose(pooled["share_reported_map"], old["chapter_share"])
    largest = float((old["rebuilt_share"] - old["chapter_share"]).abs().max())
    assert summary.loc["pooled", "largest_absolute_change"] == pytest.approx(largest)
    between = pd.read_csv(REPO / "results/chapter2_comparison/case3_between_sets.csv")
    fixed = pd.DataFrame(between[between["reading"] == "fixed_12"])
    sets = pd.DataFrame(fixed[~fixed["pair"].str.startswith("chapter")])
    own = pd.DataFrame(fixed[fixed["pair"].str.startswith("chapter")])
    assert summary.loc["pooled", "ari_between_refit_maps_low"] == pytest.approx(sets["ari"].min())
    assert summary.loc["pooled", "ari_between_refit_maps_high"] == pytest.approx(sets["ari"].max())
    assert summary.loc["pooled", "ari_with_reported_map_low"] == pytest.approx(own["ari"].min())
    assert summary.loc["pooled", "ari_with_reported_map_high"] == pytest.approx(own["ari"].max())


def test_coverage_is_consistent_with_the_sampled_documents() -> None:
    c = json.loads((OUT / "coverage.json").read_text())
    docs = pd.read_csv(CP / "env_coding/floor/documents.csv")
    calls = pd.DataFrame(docs[docs["part"] == "calls"])
    sampled = sorted(parent.split("|")[1] for parent in calls["parent"])
    assert c["calls"]["first_date"] <= sampled[0] and sampled[-1] <= c["calls"]["last_date"]
    assert c["calls"]["last_year"] == 2026 and c["calls"]["last_date"] == "2026-05-11"
    assert c["pres_speech"]["last_date"] == "2026-10-14"
    assert c["pres_written"]["last_date"] == "2026-10-11"
    assert c["reports"] == {
        "documents_with_a_passage": 2258,
        "first_year": 2015,
        "last_year": 2025,
        "documents_in_last_year": 276,
        "term_published_equals_the_term_of_the_file_date": True,
    }
    assert c["pres_speech"]["documents_with_a_passage"] == 3892
    assert c["pres_written"]["documents_with_a_passage"] == 4279


@needs_local_data
def test_coverage_and_file_date_terms_match_the_local_passage_table() -> None:
    table = DATA / "case3_rebuild/table/passages.parquet"
    t = pd.read_parquet(table, columns=["group", "parent", "date", "term_published"])
    c = json.loads((OUT / "coverage.json").read_text())
    calls = pd.DataFrame(t[t["group"].str.startswith("calls")])
    assert calls["date"].max() == c["calls"]["last_date"]
    speech = pd.DataFrame(t[t["group"] == "pres_speech"])
    assert speech["date"].max() == c["pres_speech"]["last_date"]
    reports = pd.DataFrame(t[t["group"] == "reports"]).drop_duplicates("parent")
    listing = _read("report_file_terms.csv").fillna({"term_file_date": ""})
    listing = listing.assign(parent="rep-" + listing["sha256"].str[:10])
    m = reports.merge(listing, on="parent", validate="one_to_one")
    assert len(m) == 2258 and m["term_published"].tolist() == m["term_file_date"].tolist()


def test_numbers_sheet_is_what_the_tables_give() -> None:
    text = (OUT / "NUMBERS.md").read_text()
    again = "\n".join(
        [
            *text.split("\n")[:7],
            *bs._numbers_clusters(),
            *bs._numbers_readings(),
            *bs._numbers_checks(),
            *bs._numbers_reports(),
            *bs._numbers_sectors(),
            *bs._numbers_refit(),
            *bs._numbers_parts(),
        ]
    )
    assert text == again + "\n"
    assert "| 96 (7.0%) | 5.5 to 8.7 | below | 1,874 (19.0%) | 17.8 to 20.2 | above |" in text
    assert "1,860 of 2,236" in text and "251 of 277" in text


def test_statements_of_the_readme_follow_from_the_tables() -> None:
    weighted_terms = _read("cluster_shares_by_term_weighted.csv")
    plain_terms = _read("cluster_shares_by_term.csv")
    for source, plain_share, weighted_share in (("reports", 28.1, 12.6), ("calls", 18.3, 6.3)):
        cells = _rows(weighted_terms, source=source, cluster=0)
        n = _col(cells, "passages_of_source_in_term")
        w = _col(cells, "weighted_passages_of_source_in_term")
        assert cells["term"].tolist()[3] == "trump_2"
        assert round(100 * n[3] / n.sum(), 1) == plain_share
        assert round(100 * w[3] / w.sum(), 1) == weighted_share
    plain, weighted = (
        _read("cluster_shares_by_source.csv"),
        _read("cluster_shares_by_source_weighted.csv"),
    )
    moved = [
        float(
            np.abs(
                _col(_rows(plain, source=s), "share") - _col(_rows(weighted, source=s), "share")
            ).max()
        )
        for s in bs.SOURCES
    ]
    assert 0.0125 < max(moved) <= 0.013  # "no share by source by more than 1.3 points"
    in_term = [
        float(
            np.abs(
                _col(_rows(plain_terms, source=s), "share")
                - _col(_rows(weighted_terms, source=s), "share")
            ).max()
        )
        for s in bs.SOURCES
    ]
    assert [round(100 * v, 1) for v in in_term] == [2.9, 1.9]
    calls = _rows(plain, source="calls")
    assert _col(calls, "cluster")[_col(calls, "passages") < 30].tolist() == [3, 6, 7, 8, 9, 10, 11]

    key = ["source", "from_term", "to_term", "cluster"]
    changes = _read("cluster_share_changes_between_terms.csv")
    apart = pd.DataFrame(changes[changes["interval_against_zero"] != "includes"])
    assert len(changes) == 72 and len(apart) == 19
    assert int((apart["widened_interval_against_zero"] != "includes").sum()) == 9
    both = apart.merge(
        _read("cluster_share_changes_between_terms_weighted.csv")[[*key, "interval_against_zero"]],
        on=key,
        suffixes=("", "_weighted"),
    ).merge(
        _read("cluster_share_changes_common_companies.csv")[[*key, "interval_against_zero"]],
        on=key,
        suffixes=("", "_common"),
    )
    kept = (_col(both, "interval_against_zero") == _col(both, "interval_against_zero_weighted")) & (
        _col(both, "interval_against_zero") == _col(both, "interval_against_zero_common")
    )
    assert int(kept.sum()) == 14

    def change(name: str, source: str, cluster: int) -> list[float]:
        row = _rows(
            _read(name), source=source, from_term="biden", to_term="trump_2", cluster=cluster
        )
        return [
            round(100 * float(_col(row, c)[0]), 1) for c in ("change", "change_low", "change_high")
        ]

    assert change("cluster_share_changes_between_terms.csv", "calls", 2) == [-18.1, -27.0, -9.8]
    assert change("cluster_share_changes_between_terms_weighted.csv", "calls", 2) == [
        -18.5,
        -28.5,
        -10.0,
    ]
    assert change("cluster_share_changes_common_companies.csv", "calls", 2) == [-17.7, -27.7, -7.7]
    assert change("cluster_share_changes_between_terms.csv", "reports", 5) == [4.5, 2.0, 7.0]
    assert change("cluster_share_changes_between_terms_weighted.csv", "reports", 5) == [
        5.0,
        2.6,
        7.5,
    ]
    assert change("cluster_share_changes_common_companies.csv", "reports", 5) == [5.1, 2.6, 7.5]

    parts = _read("environmental_share_by_cluster_and_term.csv")

    def level(measure: str, term: str) -> float:
        return float(_col(_rows(parts, source="calls", measure=measure, term=term), "share")[0])

    def fall(measures: list[str]) -> float:
        return round(100 * sum(level(m, "biden") - level(m, "trump_2") for m in measures), 2)

    assert (level("environmental", "biden"), level("environmental", "trump_2")) == (
        0.03668,
        0.01874,
    )
    assert (fall(["environmental"]), fall(["cluster_2"]), fall(["cluster_0"])) == (1.79, 0.92, 0.33)
    assert fall(bs.NOT_PROJECTED) == 0.38
    assert (level("cluster_1", "biden"), level("cluster_1", "trump_2")) == (0.0031, 0.00304)
    unscreened_parts = _read(bs.ALL_PASSAGES_UNSCREENED)

    def step(table: pd.DataFrame, source: str, measure: str) -> float:
        cell = _rows(table, source=source, measure=measure)
        by = dict(zip(cell["term"].tolist(), _col(cell, "share").tolist()))
        return round(100 * (by["trump_2"] - by["biden"]), 2)

    assert step(unscreened_parts, "calls", "environmental") == -1.79
    assert step(unscreened_parts, "calls", "cluster_2") == -1.04
    assert step(unscreened_parts, "calls", "cluster_0") == -0.39
    assert step(unscreened_parts, "calls", "environmental_not_eligible") == -0.11
    assert step(parts, "reports", "environmental") == 1.99
    assert step(parts, "reports", "cluster_5") == 1.62
    assert step(unscreened_parts, "reports", "cluster_5") == 1.58

    rules = _read("reports_environmental_share_by_term_rule.csv")
    by_year = _col(_rows(rules, rule=bs.RULE_YEAR), "share")
    by_file = _col(_rows(rules, rule=bs.RULE_FILE), "share")
    in_window = _col(_rows(rules, rule=bs.RULE_FILE_WINDOW), "share")
    assert float(np.abs(by_file - in_window).max()) < 0.001  # "less than a tenth of a point"
    assert [round(100 * (v[3] - v[2]), 1) for v in (by_year, by_file)] == [2.0, 3.4]
    assert np.argsort(by_year).tolist() == np.argsort(by_file).tolist()  # the order of the terms
    summary = json.loads((OUT / "report_dates_summary.json").read_text())
    assert summary["made_three_or_more_years_after"] == 28
    assert summary["made_before_the_year_covered"] == 7
    assert summary["sampled_reports"]["documents"] == 1037
    sampled = pd.read_csv(bs.SAMPLE)
    reports = pd.DataFrame(sampled[sampled["part"] == "reports"])
    assert len(set(_col(reports, "parent").tolist())) == 1037
    assert len(set(_col(reports, "owner").tolist())) == 377
    assert (summary["files"], summary["with_a_file_date"]) == (2258, 2236)
    assert summary["made_in_the_year_after_the_year_covered"] == 1860
    by_source = _read("cluster_shares_by_source.csv")
    resampled = {
        s: int(_col(_rows(by_source, source=s), "companies_of_source")[0]) for s in bs.SOURCES
    }
    assert resampled == {"calls": 181, "reports": 372}
    units = pd.read_csv(bs.C3 / "speech_map" / bs.rf.NAME / "sample.csv")
    assert len(units) == 2174 and len(set(_col(units, "parent").tolist())) == 692
    assert units["group"].value_counts().to_dict() == {"pres_speech": 1459, "pres_written": 715}

    kinds = _read("reference_units_by_text_type.csv")
    speech = _col(_rows(kinds, text_type="speech"), "units")
    written = _col(_rows(kinds, text_type="written"), "units")
    of_writing = written / (speech + written)
    assert float(of_writing[[3, 5, 6, 10]].min()) >= 0.99
    assert float((1 - of_writing)[[1, 2, 7, 8, 9, 11]].min()) >= 0.88
    assert float((1 - of_writing)[[0, 4]].max()) < 0.88  # the two clusters that mix the kinds
    assert (int(written[5]), int(speech[5] + written[5])) == (301, 304)
    assert (round(100 * written[5] / 715, 1), round(100 * speech[5] / 1459, 1)) == (42.1, 0.2)

    readings = _read("readings_by_check.csv")
    holds = {
        (s, b): int(
            _col(_rows(readings, source=s, benchmark=b), "holds_under_every_check")
            .astype(bool)
            .sum()
        )
        for s in bs.SOURCES
        for b in (bs.BENCHMARK_ALL, bs.BENCHMARK_KIND)
    }
    assert list(holds.values()) == [11, 6, 7, 9]

    def points(source: str, benchmark: str, cluster: int, low: str, high: str) -> list[float]:
        row = _rows(readings, source=source, benchmark=benchmark, cluster=cluster)
        return [round(100 * float(_col(row, c)[0]), 1) for c in ("difference", low, high)]

    plain_ends = ("difference_low", "difference_high")
    wide_ends = ("difference_low_without_factor", "difference_high_without_factor")
    assert points("reports", bs.BENCHMARK_ALL, 5, *plain_ends) == [5.0, 2.0, 8.0]
    assert points("reports", bs.BENCHMARK_ALL, 5, *wide_ends) == [5.0, -0.1, 9.8]
    assert points("reports", bs.BENCHMARK_ALL, 2, *plain_ends) == [2.6, -0.1, 5.2]
    speech_rows = _rows(readings, source="calls", benchmark=bs.BENCHMARK_KIND)
    clean = [speech_rows[c].iloc[0] for c in CHECKS]
    assert clean.count("above") == 4 and clean.count("includes") == 3
    climate = [speech_rows[c].iloc[2] for c in CHECKS]
    assert climate[0] == "above" and climate[4] == "includes"

    distances = _read("total_variation_between_sources.csv")
    shown = {(a, b): round(float(v), 3) for a, b, v in distances.to_numpy().tolist()}
    assert shown[("Earnings calls", "Sustainability reports")] == 0.196
    assert shown[("Presidential speech", "Presidential written documents")] == 0.775
    assert shown[("Earnings calls", "Presidential speech")] == 0.178
    assert shown[("Sustainability reports", "Presidential speech")] == 0.267
    assert shown[("Sustainability reports", "Presidential written documents")] == 0.543
    assert shown[("Calls and reports together", "Presidential units, all")] == 0.142

    unscreened = _read("cluster_shares_by_source_without_screening.csv")
    reports = _rows(unscreened, source="reports")
    assert [round(100 * float(_col(reports, "pass_rate")[c])) for c in (5, 0)] == [64, 85]
    assert round(100 * float(_col(reports, "share")[5]), 1) == 22.3
    by_term = _read("cluster_shares_by_term_without_screening.csv")
    climate_calls = _col(_rows(by_term, source="calls", cluster=2), "share")
    assert [round(100 * float(v), 1) for v in climate_calls] == [18.6, 30.9, 45.8, 30.1]
    regulatory = _col(_rows(by_term, source="reports", cluster=5), "share")
    assert [round(100 * float(v), 1) for v in regulatory] == [15.1, 18.6, 23.3, 26.3]


def test_record_lists_every_output_with_its_hash() -> None:
    r = json.loads((OUT / "record.json").read_text())
    assert r["code_dirty"] is False and r["citability"].startswith("final for Chapter 2")
    assert (
        r["seeds"]["positions"] == bs.POSITIONS
        and r["parameters"]["resamples_of_companies"] == 2000
    )
    listed = {Path(o["path"]).name: o["sha256"] for o in r["outputs"]}
    on_disk = {p.name for p in OUT.glob("*") if p.name not in ("record.json", "README.md")}
    assert set(listed) == on_disk and len(on_disk) == 34
    for name, digest in listed.items():
        assert hashlib.sha256((OUT / name).read_bytes()).hexdigest() == digest, name
    for i in r["inputs"]:
        if i["path"].startswith("$REAP_DATA"):
            continue
        assert hashlib.sha256((REPO / i["path"]).read_bytes()).hexdigest() == i["sha256"], i["path"]
    manifest = json.loads(bs.SEED_MANIFEST.read_text())["seeds"]
    assert r["seeds"]["values"] == {k: manifest[v] for k, v in bs.POSITIONS.items()}
