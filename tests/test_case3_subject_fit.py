"""Tests of the blind subject-fit reading (scripts/get_case3_subject_fit.py) and its committed files."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import get_case3_subject_fit as sf  # noqa: E402


def test_sample_is_disagreements_balanced_and_blind():
    placed = pd.read_csv(sf.EXPL / "placed.csv.gz")
    placed["passes"] = placed["passes"].astype(str).str.lower().eq("true")
    s, log = sf.get_replacements(sf.get_sample(placed, sf.SEED), placed, sf.SEED + 3)
    assert len(s) == 200 and (s["neighbour"] != s["head"]).all() and s["id"].is_unique
    kind = dict(zip(placed["id"], placed["kind"]))
    assert all(kind[i] == "out_of_sample" for i in s["id"]) and len(log) == 24
    assert (s.groupby("group").size() == sf.PER_SOURCE).all()
    committed = pd.read_csv(sf.OUT / "sample_ids.csv").merge(pd.read_csv(sf.OUT / "key.csv"), on="item")
    assert list(committed["id"]) == list(s["id"]) and list(committed["a_is"]) == list(s["a_is"])
    assert 0.35 < (s["a_is"] == "neighbour").mean() < 0.65


def test_result_maps_letters_back_to_rules():
    sample = pd.DataFrame({"item": ["F1", "F2", "F3"], "id": ["a", "b", "c"], "group": ["reports"] * 3,
                           "neighbour": [1, 2, 3], "head": [4, 5, 6], "a_is": ["neighbour", "head", "neighbour"]})
    ans = sf.get_answers(pd.DataFrame({"item": ["F1", "F2", "F3"], "fit_A": ["subject", "neither", "broad_subject"],
                                       "fit_B": ["neither", "subject", "broad_subject"], "better": ["A", "B", "same"]}))
    r = sf.get_result(sample, ans)["overall"]
    # F2 has the head as option A, so choosing B there means choosing the neighbour rule
    assert r["neighbour"] == round(2 / 3, 3) and r["head"] == 0.0 and r["same"] == round(1 / 3, 3)
    assert r["fit_neighbour"]["subject"] == round(2 / 3, 3) and r["fit_head"]["neither"] == round(2 / 3, 3)
    with pytest.raises(ValueError):
        sf.get_answers(pd.DataFrame({"item": ["F1"], "fit_A": ["good"], "fit_B": ["neither"], "better": ["A"]}))
