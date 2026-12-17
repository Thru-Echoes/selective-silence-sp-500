"""Tests of the case-3 cut search (scripts/get_case3_cut_search.py) and its committed record."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import get_case3_cut_search as cs  # noqa: E402


def test_scaled_score_and_edges():
    rows = pd.DataFrame({"a": [0.0, 1.0, 0.5], "b": [1.0, 0.0, 0.5]})
    assert list(cs.get_scaled_score(rows, ["a"]).round(6)) == [0.0, 1.0, 0.5]
    assert list(cs.get_scaled_score(rows, ["a", "b"]).round(6)) == [0.5, 0.5, 0.5]
    grid = {"bar": [0.3, 0.6], "k_first": [11, 12]}
    assert cs.get_edges({"bar": 0.6, "k_first": 11}, grid, {"bar": 0.1, "k_first": 1}) == {"bar": [0.7], "k_first": [10]}
    assert cs.get_edges({"bar": 0.45, "k_first": 11}, {"bar": [0.3, 0.6]}, {"bar": 0.1}) == {}


def test_committed_search_record_is_consistent():
    out = cs.OUT
    rec = json.loads((out / "cut_search.json").read_text())
    rows = pd.read_csv(out / "cut_search_rows.csv")
    tl = rows[(rows["kind"] == "two_level") & (rows["draw"] == 1)]
    assert len(tl) >= 24 and {"seed_agreement", "seed_agreement_first_level_fixed"} <= set(tl.columns)
    w = rec["two_level"]["winner"]
    hit = tl[(tl["k_first"] == w["k_first"]) & (tl["bar"] == w["bar"]) & (tl["min_share"] == w["min_share"])]
    assert len(hit) == 1
    old = pd.DataFrame(tl.loc[(tl["k_first"] == 11) & (tl["bar"] == 0.5) & (tl["min_share"] == 0.02)]).iloc[0]
    assert old["clusters"] == 21 and old["seed_agreement_first_level_fixed"] == 0.9165 and old["seed_agreement"] < 0.6
    hd = rows[(rows["kind"] == "hdbscan") & (rows["draw"] == 1)]
    assert len(hd) >= 10 and (hd["min_cluster_size"] == rec["hdbscan"]["min_cluster_size"]).all()
    assert rec["status"].startswith("EXPLORATORY")


def test_votes_never_wrap_an_unclustered_label():
    """Every vote that counts by cluster number must keep -1 (a map passage in no cluster) apart
    from the highest cluster. Guards the wrap-round class of bug in each vote function."""
    import numpy as np
    import run_case3_head as hd
    from case3_rebuild import projection as pj
    from case3_rebuild import speech_map as sm
    labels = np.array([-1, -1, -1, 0, 3])
    win, _ = hd.get_vote(np.array([[-1, -1, -1, 3, 0], [3, 3, 0, -1, 0]]))
    assert list(win) == [-3, 0]
    x_ref = np.eye(5)
    probe = np.array([[1.0, 0.9, 0.8, 0.1, 0.2]])
    c, _, _, _ = pj._get_from_similarity(probe @ x_ref.T, labels, np.zeros((5, 2)), 5, -np.inf)
    assert int(c[0]) == pj.UNCLUSTERED
    c2, _, _ = sm.get_placement(probe, x_ref, labels, 5, -np.inf)
    assert int(c2[0]) == -3
    c3, _, _ = sm.get_placement(np.array([[0.1, 0.1, 0.1, 0.2, 0.9]]), x_ref, labels, 3, -np.inf)
    assert int(c3[0]) == 3  # a real cluster still wins where it holds the vote


def test_vote_coordinates_and_zero_mass():
    """An unclustered winner is drawn among its own neighbours; with no positive vote mass the
    nearest map passage decides (both in projection._get_from_similarity)."""
    import numpy as np
    from case3_rebuild import projection as pj
    from case3_rebuild import speech_map as sm
    labels = np.array([-1, -1, 0])
    coords = np.array([[0.0, 0.0], [2.0, 0.0], [10.0, 10.0]])
    s = np.array([[0.9, 0.8, 0.7]])
    c, _, _, xy = pj._get_from_similarity(s, labels, coords, 3, -np.inf)
    assert int(c[0]) == pj.UNCLUSTERED and np.allclose(xy[0], [0.9 * 0 + 0.8 * 2, 0.0] / np.array([1.7, 1.0]))
    neg = np.array([[-0.1, -0.2, -0.3]])
    c2, _, _, _ = pj._get_from_similarity(neg, np.array([2, 0, 1]), coords, 3, -np.inf)
    assert int(c2[0]) == 2
    c3, _, _ = sm.get_placement(np.array([[-0.1, -0.2, -0.3]]), np.eye(3), np.array([2, 0, 1]), 3, -np.inf)
    assert int(c3[0]) == 2


def test_committed_placement_reproduces_with_fixed_votes():
    """The fixed vote functions give the committed core-map placement exactly, for every cut and
    the drawn positions, keyed by passage id. Needs the local data folder."""
    import os
    import numpy as np
    import pytest
    if not os.environ.get("REAP_DATA"):
        pytest.skip("local data folder not set")
    import run_case3_head as hd
    from source_combinations import placement as pl
    name = "env_pres_unit_core_centred"
    ref = hd.get_reference(name)
    placed, x, _ = hd.get_pool(name)
    rules = pd.read_csv(hd.rb._map_dirs(name)[1] / "clusters_by_rule.csv")
    passes = placed["passes"].astype(str).str.lower().eq("true").to_numpy()
    for version in ("two_level", "islands", "rule_now", "islands_smaller"):
        lab = rules[version].to_numpy()
        keep = lab >= 0
        cal = pl.get_calibration(ref["x"][keep], ref["parents"][keep], lab[keep])
        proj = hd.pj.get_projection(x, ref["x"][keep], lab[keep], ref["coords"][keep], cal.k, -np.inf)
        got = pd.Series(np.where(passes, proj["cluster"].to_numpy(), -1), index=placed["id"])
        want = pd.Series(placed[f"{version}_cluster"].to_numpy(), index=placed["id"])
        assert got.equals(want), version
        if version == "two_level":
            assert np.allclose(np.round(proj["x"].to_numpy(), 4), placed["x"].to_numpy()) and np.allclose(np.round(proj["y"].to_numpy(), 4), placed["y"].to_numpy())


def test_calibration_and_placement_votes_agree_on_the_core_map():
    """Calibration (source_combinations.placement.get_vote: signed weights, ties to the nearest)
    and placement (projection._get_from_similarity: clipped weights, ties to the lowest label)
    choose the same cluster for every map passage at every candidate vote size, for every cut of
    the core map; and no pool passage has a negative similarity among its nearest map passages.
    Needs the local data folder."""
    import os
    import numpy as np
    import pytest
    if not os.environ.get("REAP_DATA"):
        pytest.skip("local data folder not set")
    import run_case3_head as hd
    from source_combinations import placement as pl
    name = "env_pres_unit_core_centred"
    ref = hd.get_reference(name)
    rules = pd.read_csv(hd.rb._map_dirs(name)[1] / "clusters_by_rule.csv")
    kmax = max(pl.K_CANDIDATES)
    for version in ("two_level", "islands", "rule_now", "islands_smaller"):
        lab = rules[version].to_numpy()
        keep = lab >= 0
        x, labels = ref["x"][keep], lab[keep]
        s = x @ x.T
        np.fill_diagonal(s, -np.inf)
        idx = np.argsort(-s, axis=1)[:, :kmax]
        sim = np.take_along_axis(s, idx, axis=1)
        assert float(sim.min()) > 0
        for k in pl.K_CANDIDATES:
            a = pl.get_vote(idx[:, :k], sim[:, :k], labels)
            b = hd.pj._get_from_similarity(s, labels, np.zeros((len(x), 2)), k, -np.inf)[0]
            assert np.array_equal(a, b), (version, k, int((a != b).sum()))
    placed, xp, _ = hd.get_pool(name)
    worst = min(float(np.sort(xp[i: i + 4000] @ ref["x"].T, axis=1)[:, -kmax:].min()) for i in range(0, len(xp), 4000))
    assert worst > 0
