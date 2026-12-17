"""Tests of the case-3 pictures and review sheets by pairing (scripts/run_case3_review.py).

The helpers run on small made-up data; the committed results are checked against the placement
and the head comparison they rest on. No passage text is read.
"""

from __future__ import annotations

import pytest

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import run_case3_review as rr  # noqa: E402
from case3_rebuild import review as rv  # noqa: E402

CASE = REPO / "results/corporate_presidential/case3_rebuild"
OUT = CASE / "review/extended_centred"
HEAD = CASE / "head/extended_centred"



pytestmark = pytest.mark.skipif(not OUT.exists(),
                                reason="tests the extended map variant, which is not the chapter's map and is not in this repository")


def test_head_vote_leaves_out_map_passages_in_no_cluster() -> None:
    y_map = np.array([[0.0, 0], [0.1, 0], [0.2, 0], [5, 5], [5.1, 5], [5.2, 5], [0.05, 0.01]])
    labels = np.array([0, 0, 0, 1, 1, 1, -1])
    coords = y_map.copy()
    out = rv.get_head_placement(np.array([[0.05, 0.0], [5.1, 5.0]]), y_map, labels, coords, np.array([True, False]), k=3)
    assert out["cluster"].tolist() == [0, -1]  # the second does not pass the background comparison
    assert out["share"].tolist() == [1.0, 1.0]
    assert abs(out.at[0, "x"] - 0.1) < 1e-9  # mean of the three voting passages of cluster 0, not the one in no cluster


def test_spread_order_takes_sources_in_turn() -> None:
    groups = pd.Series(["reports"] * 5 + ["pres_speech"] * 2 + ["calls_answers"] * 3)
    order = rv.get_spread_order(groups, rv.SOURCE_ORDER, np.random.default_rng(1))
    assert sorted(order) == list(range(10))
    assert [groups[i] for i in order[:3]] == ["pres_speech", "calls_answers", "reports"]
    assert [groups[i] for i in order[6:]] == ["reports"] * 4 or [groups[i] for i in order[7:]] == ["reports"] * 3


def test_review_draw_sizes_and_no_island_block() -> None:
    map_frame = pd.DataFrame({"id": [f"m{i}" for i in range(30)], "group": ["pres_speech", "calls_answers"] * 15,
                              "cluster": [0] * 12 + [1] * 12 + [-1] * 6})
    placed = pd.DataFrame({"id": [f"p{i}" for i in range(20)], "group": ["reports"] * 20, "cluster": [0] * 15 + [1] * 5})
    draw = rv.get_review_draw(map_frame, placed, rv.SampleSize(map_passages=10, placed_passages=8), np.random.default_rng(0), np.random.default_rng(1))
    counts = draw.groupby(["cluster", "role"]).size().to_dict()
    assert counts == {(0, "map"): 10, (0, "placed"): 8, (1, "map"): 10, (1, "placed"): 5, (-1, "map"): 6}
    assert draw["cluster"].tolist()[-1] == -1  # the block of passages in no island comes last
    assert not draw["id"].duplicated().any()


def test_neighbour_pairings_reproduce_the_placement() -> None:
    frame = pd.read_csv(OUT / "placed_by_pairing.csv.gz", keep_default_na=False)
    by_rule = pd.read_csv(HEAD / "placed_by_rule.csv.gz", keep_default_na=False)
    placed = pd.read_csv(CASE / "placement/extended_centred/placed.csv.gz", keep_default_na=False)
    assert list(frame["id"]) == list(by_rule["id"]) == list(placed["id"])
    assert (frame["neighbour__islands"].to_numpy() == placed["islands_cluster"].to_numpy()).all()
    for cut in ("two_level", "fine"):
        assert (frame[f"neighbour__{cut}"].to_numpy() == by_rule[f"neighbour__{cut}"].to_numpy()).all()
        assert (frame[f"{rr.HEAD}__{cut}"].to_numpy() == by_rule[f"{rr.HEAD}__{cut}"].to_numpy()).all()


def test_head_islands_follow_the_rules_of_the_placement() -> None:
    frame = pd.read_csv(OUT / "placed_by_pairing.csv.gz", keep_default_na=False)
    passes = frame["passes"].astype(str).str.lower().eq("true")
    c = frame[f"{rr.HEAD}__islands"]
    assert (c[~passes] == -1).all()
    assert (frame.loc[c >= 0, f"{rr.HEAD}__islands_share"] >= 0.5).all()
    assert int(c.to_numpy().max()) == 8  # nine islands, numbered 0 to 8
    summary = json.loads((OUT / "pairings.json").read_text())["results"]["islands"]
    real = frame["kind"].isin(["speech", "written"])
    assert summary["placed"][rr.HEAD]["reports"] == int((real & (frame["group"] == "reports") & (c >= 0)).sum())


def test_drawn_ids_match_their_pairing() -> None:
    frame = pd.read_csv(OUT / "placed_by_pairing.csv.gz", keep_default_na=False).set_index("id")
    m = np.load(HEAD / "map_positions.npz")
    cuts = rr.get_map_cuts("extended_centred")
    own = {cut: dict(zip(m["ids"], cuts[cut])) for cut in rr.CUTS}
    sheets = json.loads((OUT / "sheets.json").read_text())["sheets"]
    for cut in rr.CUTS:
        maps = []
        for rule in rr.RULES:
            d = pd.read_csv(OUT / f"drawn__{cut}__{rule}.csv")
            assert len(d) == sheets[f"{cut}__{rule}"]["rows"]
            assert not d["id"].duplicated().any()
            mp, pl = d.loc[d["role"] == "map"], d.loc[d["role"] == "placed"]
            assert all(own[cut][i] == c for i, c in zip(mp["id"], mp["cluster"]))
            assert (frame.loc[pl["id"], f"{rule}__{cut}"].to_numpy() == pl["cluster"].to_numpy()).all()
            assert mp.groupby("cluster").size().max() <= rr.SIZE.map_passages
            assert pl.groupby("cluster").size().max() <= rr.SIZE.placed_passages
            maps.append(list(mp["id"]))
        assert maps[0] == maps[1]  # both sheets of a cut show the same map passages


def test_cut_names_count_the_clusters() -> None:
    """The cut names count each cut's clusters on the map they describe, leaving out 'in no island'."""
    names = rr.get_cut_names(rr.get_map_cuts("extended_centred"))
    assert names == {"two_level": "two-level k-means, split cutoff 0.5, 11 clusters",
                     "fine": "two-level k-means, split cutoff 0.3, smallest cluster 1%, 23 clusters",
                     "islands": "HDBSCAN, smallest cluster 2%, 9 clusters"}
