"""Tests of the projection of passages onto a speech map (scripts/case3_rebuild/projection.py).

Run against small made-up vectors and tables; no source text is read.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

from case3_rebuild import projection as pj  # noqa: E402
from case3_rebuild import speech_map as sm  # noqa: E402



def _unit(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def _map() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Three tight groups of 40 unit vectors, their clusters and flat positions far apart."""
    rng = np.random.default_rng(5)
    centres = np.eye(3, 16)
    x = _unit(np.vstack([c + rng.normal(scale=0.05, size=(40, 16)) for c in centres]))
    labels = np.repeat(np.arange(3), 40)
    coords = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]])[labels] + rng.normal(scale=0.2, size=(120, 2))
    return x, labels, coords


def test_projection_matches_the_placement_rule_and_draws_inside_the_cluster() -> None:
    x, labels, coords = _map()
    rng = np.random.default_rng(6)
    probes = _unit(np.vstack([np.eye(3, 16)[i % 3] + rng.normal(scale=0.3, size=16) for i in range(60)] + [rng.normal(size=(20, 16))]))
    out = pj.get_projection(probes, x, labels, coords, k=5, cutoff=0.3, chunk=32)
    cluster, top1, share = sm.get_placement(probes, x, labels, 5, 0.3)
    assert (out["cluster"].to_numpy() == cluster).all() and 0 < (cluster < 0).sum() < len(cluster)
    assert np.allclose(out["nearest_similarity"], top1) and np.allclose(out["vote_share"], share)
    for c in range(3):
        inside = out.loc[out["cluster"] == c, ["x", "y"]].to_numpy()
        low, high = coords[labels == c].min(axis=0), coords[labels == c].max(axis=0)
        assert len(inside) and (inside >= low).all() and (inside <= high).all()


def test_self_check_predicts_from_other_documents_only() -> None:
    x, labels, coords = _map()
    one_each = np.arange(120).astype(str)
    check = pj.get_self_check(x, one_each, labels, coords, k=5, cutoff=0.3)
    assert check.passages == 120 and check.placed == 120 and check.right == 120 and check.right_of_all == 1.0
    # when every cluster is one document, a passage can only be predicted from the wrong clusters
    by_cluster = labels.astype(str)
    blind = pj.get_self_check(x, by_cluster, labels, coords, k=5, cutoff=-1.0)
    assert blind.right == 0


def test_draws_are_spread_and_repeatable() -> None:
    frame = pd.DataFrame({
        "id": [f"p{i}" for i in range(12)],
        "parent": ["a1"] * 4 + ["a2"] * 2 + ["b1"] * 5 + ["c1"],
        "owner": ["a"] * 6 + ["b"] * 5 + ["c"],
    })
    hashes = pd.Series(np.linspace(0.05, 0.95, 12)[::-1].copy())
    first = pj.get_spread_draw(frame, 4, hashes)
    assert sorted(first["parent"]) == ["a1", "a2", "b1", "c1"]  # one per document before any second passage
    three = pj.get_spread_draw(frame, 3, hashes)
    assert sorted(three["owner"]) == ["a", "b", "c"]  # the owners take turns before one gets a second document
    six = pj.get_spread_draw(frame, 6, hashes)
    assert six["parent"].value_counts().max() == 2 and list(six["id"]) == list(pj.get_spread_draw(frame, 6, hashes)["id"])
    plain = pj.get_hash_draw(frame, 3, hashes)
    assert list(plain["id"]) == ["p11", "p10", "p9"]


def test_cluster_kinds_and_destinations() -> None:
    labels = np.array([0] * 10 + [1] * 10 + [2] * 10 + [-1] * 2)
    groups = np.array(["pres_speech"] * 10 + ["pres_speech"] * 5 + ["calls_answers"] * 5 + ["calls_prepared"] * 10 + ["pres_speech"] * 2)
    kinds = pj.get_cluster_kinds(labels, groups)
    assert kinds == {0: "presidents", 1: "shared", 2: "companies"}
    d = pj.get_destinations(np.array([0, 0, 2, 1, -1, -1]), np.array([0.5, 0.6, 0.7, 0.4, 0.1, 0.5]), 0.3, kinds)
    assert d["placed"] == 4 and d["unplaced_no_close_match"] == 1 and d["unplaced_other_test"] == 1
    assert d["to_cluster_kind"] == {"presidents": 2, "shared": 1, "companies": 1} and d["largest_destinations"][0]["cluster"] == 0


def test_separation_is_the_chance_of_ranking_on_subject_first() -> None:
    assert pj.get_separation(np.array([3.0, 4.0]), np.array([1.0, 2.0])) == 1.0
    assert pj.get_separation(np.array([1.0, 2.0]), np.array([3.0, 4.0])) == 0.0
    assert pj.get_separation(np.array([1.0, 1.0]), np.array([1.0, 1.0])) == 0.5
    assert pj.get_separation(np.array([1.0, 3.0]), np.array([2.0])) == 0.5


def test_background_comparison_keeps_on_subject_and_rejects_off_subject() -> None:
    rng = np.random.default_rng(8)
    on, off = np.eye(2, 16)[0], np.eye(2, 16)[1]
    x_map = _unit(on + rng.normal(scale=0.05, size=(60, 16)))
    x_bg = _unit(off + rng.normal(scale=0.05, size=(60, 16)))
    probes = _unit(np.vstack([on + rng.normal(scale=0.05, size=(20, 16)), off + rng.normal(scale=0.05, size=(20, 16))]))
    docs_map, docs_bg = np.array([f"m{i}" for i in range(60)]), np.array([f"b{i}" for i in range(60)])
    docs = np.array([f"p{i}" for i in range(40)])
    margin = pj.get_closeness(probes, docs, x_map, docs_map) - pj.get_closeness(probes, docs, x_bg, docs_bg)
    groups = np.array(["a"] * 40)
    thresholds = pj.get_thresholds(margin[20:], groups[20:], 0.95)  # set on the off-subject probes
    passes = pj.get_passes(margin, groups, thresholds)
    assert passes[:20].all() and passes[20:].sum() <= 1
    # a reference passage of the probe's own document never counts
    same = pj.get_closeness(x_map[:1], docs_map[:1], x_map, docs_map, nearest=1)
    other = pj.get_closeness(x_map[:1], np.array(["elsewhere"]), x_map, docs_map, nearest=1)
    assert same[0] < 0.9999 and other[0] > 0.9999
    with pytest.raises(KeyError):
        pj.get_passes(margin, np.array(["z"] * 40), thresholds)

