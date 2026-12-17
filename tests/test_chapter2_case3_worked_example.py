"""Tests of the third case's worked-example draw, and of its committed candidates."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import get_chapter2_case3_worked_example as we  # noqa: E402


def _toy(n: int = 200) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(0)
    return {
        "ref_labels": np.repeat([0, 1], 50),
        "ref_y": rng.normal(size=(100, 3)),
        "passes": np.arange(n) % 2 == 0,
        "vote": np.zeros(n, int),
        "head": np.where(np.arange(n) % 2 == 0, 0, -1),
        "margin": rng.normal(size=n),
    }


def test_roles_meet_their_conditions() -> None:
    t = _toy()
    sets = we.get_sets(**t, clusters=(0,), seed=1)
    assert list(sets["role"]) == ["reference", "kept", "flagged"]
    ref, kept, flagged = (int(r) for r in sets["row"])
    assert t["ref_labels"][ref] == 0
    assert t["passes"][kept] and t["head"][kept] == 0
    assert not t["passes"][flagged] and t["vote"][flagged] == 0
    assert sets["score"].iloc[1] > np.median(t["margin"][t["passes"]])
    assert sets["score"].iloc[2] < np.median(t["margin"][~t["passes"]])


def test_same_seed_same_draw() -> None:
    t = _toy()
    assert we.get_sets(**t, clusters=(0,), seed=3).equals(we.get_sets(**t, clusters=(0,), seed=3))


def test_no_flagged_passage_raises() -> None:
    t = _toy() | {"passes": np.ones(200, bool), "head": np.zeros(200, int)}
    with pytest.raises(ValueError):
        we.get_sets(**t, clusters=(0,), seed=1)


def test_committed_candidates() -> None:
    c = pd.read_csv(we.OUT / "candidates.csv")
    assert len(c) == 3 * len(we.CLUSTERS)
    roles = c["role"].tolist()
    assert all(g in we.COMPANY for g, r in zip(c["group"], roles) if r != "reference")
    assert all(str(g).startswith("pres_") for g, r in zip(c["group"], roles) if r == "reference")
    kept = pd.DataFrame(c.loc[c["role"] == "kept"])
    flagged = pd.DataFrame(c.loc[c["role"] == "flagged"])
    assert (kept["score"] > kept["source_threshold"]).all()
    assert (flagged["score"] <= flagged["source_threshold"]).all()
    assert (kept["vote"] == kept["cluster"]).all() and (kept["head"] == kept["cluster"]).all()
    assert (flagged["vote"] == flagged["cluster"]).all()
