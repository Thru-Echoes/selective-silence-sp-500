"""Tests of the environmental units check comparison (scripts/get_env_unit_blind_check.py) and its record."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import get_env_unit_blind_check as eb  # noqa: E402


def test_sentence_sets_and_comparison():
    assert eb.get_sentences("2;3") == frozenset({2, 3}) and eb.get_sentences("[]") == frozenset() and eb.get_sentences(float("nan")) == frozenset()
    assert eb.get_jaccard(frozenset(), frozenset()) == 1.0 and eb.get_jaccard(frozenset({1, 2}), frozenset({2})) == 0.5
    h = pd.DataFrame({"id": ["a", "b"], "source": ["reports", "reports"], "n_sentences": [3, 2], "sentences": [frozenset({1}), frozenset()],
                      "centrality": ["central", "none"], "register": ["substantive", "substantive"], "position": ["neither", "neither"]})
    m = h.drop(columns=["source", "n_sentences"]).assign(centrality=["partial", "none"])
    r = eb.get_comparison(h, m)
    assert r["env_sentences_per_sentence"]["agreement"] == 1.0 and r["core_map_membership"]["agreement"] == 1.0
    assert r["centrality"]["agreement"] == 0.5


def test_bad_values_are_refused():
    key = pd.DataFrame({"row": [1], "id": ["a"], "source": ["reports"]})
    sheet = pd.DataFrame({"row": [1], "source": ["reports"], "numbered sentences": ["[1] x"], eb.COLS["env_sentences"]: ["1"],
                          eb.COLS["centrality"]: ["very"], eb.COLS["register"]: ["substantive"], eb.COLS["position"]: ["neither"]})
    with pytest.raises(ValueError):
        eb.get_human(sheet, key)


def test_committed_record():
    rec = json.loads((eb.OUT / "blind_check_human.json").read_text())
    assert rec["passages"] == 60 and rec["sentences"] > 400
    codes = pd.read_csv(eb.OUT / "blind_check_human_codes.csv")
    assert len(codes) == 60 and "numbered sentences" not in codes.columns
