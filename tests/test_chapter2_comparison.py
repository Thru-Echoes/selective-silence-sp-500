"""Tests of the comparison of sources across seed sets and of where the placed source sits
(scripts/get_chapter2_comparison.py): the measures on made-up cases, and the committed tables
against the chapter's printed counts."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import get_chapter2_comparison as cm  # noqa: E402

OUT = cm.OUT


def test_occupancy_and_summary_on_a_small_case() -> None:
    occ = cm.get_occupancy(np.array([0, 0, 1, 1, 2, 2, 3, 3]), np.array([0, 0, 0, 1]), 4)
    assert occ.placed_n.tolist() == [3, 1, 0, 0] and occ.reference_share.tolist() == [0.25] * 4
    s = cm.get_summary(occ)
    assert s["top_two_share"] == 1.0 and s["topics_without_placed"] == 2
    assert s["reference_share_without_placed"] == 0.5 and s["total_variation"] == pytest.approx(0.5)


def test_ai_art_comparison_is_reproduced_for_each_seed_set() -> None:
    t = pd.read_csv(OUT / "ai_art_by_seed_set.csv").query("placed_source == 'artist'")
    t = t.set_index("seed_set").loc[["A", "B", "C"]]
    assert t["k"].tolist() == [20, 19, 18] and bool((t.placed_n == 1259).all())
    assert t["top_two_share"].round(3).tolist() == [0.807, 0.826, 0.771]
    assert t["topics_without_placed"].tolist() == [13, 13, 13]
    assert t["reference_share_without_placed"].round(3).tolist() == [0.494, 0.512, 0.553]


def test_record_says_the_ai_art_rows_are_not_the_paper_values() -> None:
    r = json.loads((OUT / "record.json").read_text())
    assert any("not the paper's values" in n for n in r["notes"]) and r["code_dirty"] is False


def test_matching_recovers_a_renamed_clustering() -> None:
    a = np.repeat(np.arange(4), 25)
    assert cm.get_matched(a, (a + 1) % 4) == {1: 0, 2: 1, 3: 2, 0: 3}


def test_case3_table_starts_from_the_committed_placement() -> None:
    t = pd.read_csv(OUT / "case3_by_seed_set.csv")
    own = t[(t["map"] == "chapter") & (t["reading"] == "fixed_12") & (t["venue"] == "all")].iloc[0]
    assert own["placed_n"] == 11218 and own["k"] == 12
    assert set(t["map"]) == {"chapter", "A", "B", "C"}
    assert set(t["reading"]) == {"rule_k", "fixed_12"}
    assert set(t["venue"]) == {
        "all",
        "calls_prepared",
        "calls_answers",
        "calls_questions",
        "reports",
    }


def test_case3_placement_file_holds_ids_and_integers_only() -> None:
    p = pd.read_csv(OUT / "case3_placements_by_seed_set.csv.gz")
    assert len(p) == 11218 and p["id"].is_unique
    assert all(pd.api.types.is_integer_dtype(p[c]) for c in p.columns if c != "id")
    assert np.bincount(p["chapter_fixed_12"]).tolist() == cm.VOTE_COUNTS


def test_case3_table_holds_the_printed_counts_and_both_rules() -> None:
    t = pd.read_csv(OUT / "where_words_sit_case3.csv")
    assert t.reference_n.tolist() == [351, 364, 497, 123, 173, 304, 107, 63, 120, 27, 26, 19]
    assert t.placed_n_vote.tolist() == cm.VOTE_COUNTS
    assert t.placed_n_head.sum() == 11218
    assert t.placed_share_head.round(3).iloc[[0, 2, 8]].tolist() == [0.409, 0.289, 0.199]
    assert bool(((t.direction_vote == t.direction_head) == t.rules_agree).all())
    low, high = t.placed_share_vote_low, t.placed_share_vote_high
    assert bool(((low <= t.placed_share_vote) & (t.placed_share_vote <= high)).all())


def test_resampling_takes_whole_companies() -> None:
    owner = np.array(["a"] * 6 + ["b"] * 2)
    cluster = np.array([0] * 6 + [1] * 2)
    shares = cm.get_resampled_shares(cluster, owner, k=2, resamples=500, seed=1)
    seen = set(np.unique(np.round(shares[:, 0], 3)).tolist())
    assert seen <= {0.0, 0.75, 1.0} and len(seen) == 3
    assert np.allclose(shares.sum(axis=1), 1.0)


def test_summary_marks_each_case_as_the_chapter_does() -> None:
    s = pd.read_csv(OUT / "three_cases_summary.csv")
    assert set(s["mark"]) == set(cm.MARKS.values())
    vals = s[["top_two_share", "total_variation"]].to_numpy()
    assert vals.min() >= 0 and vals.max() <= 1
