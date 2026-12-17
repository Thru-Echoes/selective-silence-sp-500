"""Tests of the cluster 1 profile and its committed tables."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import get_chapter2_cluster1_profile as c1  # noqa: E402


def test_share_table_counts_and_shares() -> None:
    f = pd.DataFrame({"t": ["a", "a", "b", "b", "b"], "x": [True, False, True, True, False]})
    t = c1.get_share_table(f, ["t"], "x").set_index("t")
    assert t.loc["a", "passages"] == 2 and t.loc["b", "in_cluster_1"] == 2
    assert abs(float(t.loc["b", "share"]) - 2 / 3) < 1e-12


def test_committed_reference_profile() -> None:
    r = pd.read_csv(c1.OUT / "cluster1_reference.csv").set_index("term")
    assert r["passages"].to_numpy().sum() == 2174 and r["in_cluster_1"].to_numpy().sum() == 364
    d = json.loads((c1.OUT / "cluster1_reference_detail.json").read_text())
    assert d["units"] == 364 and sum(d["group"].values()) == 364


def test_committed_company_tables_cover_every_placed_passage() -> None:
    for name in ("cluster1_company_by_year.csv", "cluster1_company_by_term.csv"):
        t = pd.read_csv(c1.OUT / name)
        for rule in c1.RULES:
            assert int(t.loc[t["rule"] == rule, "passages"].sum()) == 11218
    term = pd.read_csv(c1.OUT / "cluster1_company_by_term.csv")
    assert int(term.loc[term["rule"] == "vote", "in_cluster_1"].sum()) == 1892
