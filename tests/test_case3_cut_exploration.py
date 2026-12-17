"""Tests of the case-3 cut exploration (scripts/get_case3_cut_exploration.py) and its committed summary."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import get_case3_cut_exploration as ce  # noqa: E402


def test_words_ami_and_codes():
    texts = ["solar wind energy jobs"] * 6 + ["canyon species desert habitat"] * 6
    lab = np.array([0] * 6 + [1] * 6)
    w = ce.get_words(texts, lab, top=3)
    assert set(w) == {0, 1} and set(" ".join(w[0]).split()) <= {"solar", "wind", "energy", "jobs"} and set(" ".join(w[1]).split()) <= {"canyon", "species", "desert", "habitat"}
    r = ce.get_ami_row(lab, lab.astype(str), 1)
    assert r["ami"] == 1.0 and r["chance_95"] < 0.5
    d = pd.DataFrame({"c": [0, 0, 1], "label": ["esg", "neither", "neither"], "climate_vocabulary": ["technical_carbon", "none", "none"],
                      "tone": ["promotional", "informational", "informational"], "verifiability": ["none", "own_metric", "none"],
                      "env_role": ["central", "passing", "central"]})
    t = ce.get_cluster_codes(d, "c").set_index("cluster")
    assert t.loc[0, "label"] == 0.5 and t.loc[1, "coded"] == 1 and t.loc[0, "any_anchor"] == 0.5


def test_committed_summary():
    s = json.loads((ce.OUT / "summary.json").read_text())
    assert s["status"] == "EXPLORATORY" and set(s["cuts"]) == set(ce.CUTS)
    assert s["cuts"]["kmeans_12"]["clusters"] == 12 and s["cuts"]["two_level_21"]["clusters"] == 21
    for v in s["cuts"].values():
        for r in v["rules"].values():
            assert all(a["ami"] > a["chance_95"] for k, a in r["ami"].items() if k in ("label", "subject", "tone"))
    assert s["cuts"]["kmeans_12"]["share_among_unclustered_if_they_voted"]["neighbour"] == 0.0
    assert s["cuts"]["hdbscan_10_eom"]["share_among_unclustered_if_they_voted"]["neighbour"] > 0
    p0 = pd.read_csv(ce.OUT / "placed.csv.gz")
    assert int(p0[[c for c in p0.columns if c.endswith(("__neighbour", "__head"))]].min().min()) == -2  # no unclustered vote in the pipeline rule
    p = pd.read_csv(ce.OUT / "placed.csv.gz")
    assert len(p) > 10000 and {"kmeans_12__neighbour", "kmeans_12__head"} <= set(p.columns)
