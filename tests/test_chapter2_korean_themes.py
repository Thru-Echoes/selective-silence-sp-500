"""Tests of the Korean pledges-by-theme table (scripts/get_chapter2_korean_themes.py) against the
printed totals of the Korean paper and the chapter."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import get_chapter2_korean_themes as kt  # noqa: E402

OUT = kt.OUT



pytestmark = pytest.mark.skipif(not (Path(__file__).resolve().parents[1] / 'results/korean_forest_pledges').exists(),
                                reason='the Korean pledge tables are not shared')


def test_theme_table_holds_the_printed_totals() -> None:
    t = pd.read_csv(OUT / "themes.csv")
    body, total = t[t.theme != "total"], t[t.theme == "total"].iloc[0]
    assert (total.plan_units, total.pledges_placed, total.pledges_kept, total.pledges_flagged) == (
        905,
        1662,
        1143,
        519,
    )
    assert body.plan_units.tolist() == [17, 66, 47, 277, 304, 60, 38, 96]
    assert body.pledges_placed.tolist() == [2, 33, 288, 269, 724, 218, 118, 10]
    assert body.pledges_kept.tolist() == [2, 26, 138, 233, 560, 161, 14, 9]
    assert (body.pledges_kept + body.pledges_flagged == body.pledges_placed).all()
    assert body.plan_share.sum() == pytest.approx(
        1.0
    ) and body.share_of_kept.sum() == pytest.approx(1.0)


def test_kept_by_administration_matches_the_paper() -> None:
    a = (
        pd.read_csv(OUT / "themes_by_administration.csv")
        .groupby("administration")[["pledges_placed", "pledges_kept"]]
        .sum()
    )
    assert a.loc["Lee"].tolist() == [480, 328] and a.loc["Park"].tolist() == [633, 421]
    assert a.loc["Moon"].tolist() == [549, 394]


def test_theme_table_is_computed_from_rows() -> None:
    plan = pd.DataFrame({"cluster_k": [1, 1, 2]})
    pledges = pd.DataFrame(
        {
            "cluster_k": [1, 2, 2, 2],
            "president": ["Lee"] * 4,
            "keep_E_pooled_p99": [True, True, False, False],
        }
    )
    t = kt.get_theme_table(plan, pledges, {1: "a", 2: "b"})
    assert t.loc[t.theme == 2, ["pledges_kept", "pledges_flagged"]].values.tolist() == [[1, 2]]


@pytest.mark.skipif(not (REPO.parent / "REAP/src/reap").exists(), reason="REAP checkout absent")
def test_theme_of_each_pledge_agrees_with_the_cached_snapshot() -> None:
    from reap.datasets import load_korean_forest_oos

    counts = np.bincount(load_korean_forest_oos().cluster_labels).tolist()
    assert counts == [2, 33, 288, 269, 724, 218, 118, 10]


@pytest.mark.skipif(
    not os.environ.get("KOREAN_FOREST_SOURCE"), reason="Korean source folder not set"
)
def test_theme_names_agree_across_the_three_workbooks() -> None:
    labels = kt.get_theme_labels(kt.get_source())
    assert labels[7] == "Forest Carbon Sinks and Carbon Offset Mechanisms"
