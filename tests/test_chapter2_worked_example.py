"""Tests of the worked-example candidates (scripts/get_chapter2_worked_example.py)."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import get_chapter2_worked_example as we  # noqa: E402

OUT = we.OUT



pytestmark = pytest.mark.skipif(not OUT.exists(),
                                reason='the worked examples sit with the Korean pledge tables, which are not shared')


def test_three_korean_sets_each_with_a_reference_a_kept_and_a_flagged_pledge() -> None:
    c = pd.read_csv(OUT / "candidates.csv")
    c = pd.DataFrame(c[c["set"] != "ai_art"])
    roles = c.groupby("set")["role"].apply(sorted).tolist()
    assert len(c) == 9 and roles == [["flagged", "kept", "reference"]] * 3
    assert c["theme"].nunique() == 3
    for _, g in c.groupby("set"):
        kept = pd.DataFrame(g[g.role == "kept"]).iloc[0]
        flagged = pd.DataFrame(g[g.role == "flagged"]).iloc[0]
        assert kept.score <= kept.threshold_low < kept.threshold_high <= flagged.score
        assert len(set(g["theme"].tolist())) == 1


def test_ai_art_set_shows_both_sides_of_the_comparison() -> None:
    a = pd.read_csv(OUT / "candidates.csv").query("set == 'ai_art'")
    assert sorted(a["role"]) == ["placed", "reference", "reference_without_probes"]
    main = a[a.role == "reference"].iloc[0]
    empty = a[a.role == "reference_without_probes"].iloc[0]
    assert a[a.role == "placed"].iloc[0].theme == main.theme and empty.theme != main.theme
    assert empty.probes_in_topic == 0 and main.probes_in_topic > 0


def test_candidates_hold_no_text() -> None:
    c = pd.read_csv(OUT / "candidates.csv")
    assert not any(c[col].astype(str).str.contains(r"[가-힣]").any() for col in c.columns)
    assert c.drop(columns=["label", "topic_terms"]).map(lambda v: len(str(v))).to_numpy().max() < 80


def test_keep_flag_is_a_threshold_within_each_theme() -> None:
    d = pd.DataFrame(
        {
            "cluster_k": [1] * 4,
            "d_E_pooled": [1.0, 2.0, 3.0, 4.0],
            "keep_E_pooled_p99": [True, True, False, False],
        }
    )
    assert we.get_thresholds(d) == {1: (2.0, 3.0)}
    d.loc[0, "keep_E_pooled_p99"] = False
    d.loc[3, "keep_E_pooled_p99"] = True
    with pytest.raises(ValueError, match="theme 1"):
        we.get_thresholds(d)
