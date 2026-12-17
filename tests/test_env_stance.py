"""Tests of the committed stance estimates (scripts/get_env_stance.py) against the committed
estimates of the environmental-language floor tranche."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import get_env_stance as gs  # noqa: E402

FLOOR = ROOT / "results" / "corporate_presidential" / "env_coding" / "floor"
STANCE = pd.read_csv(FLOOR / "stance" / "by_part_term.csv")
LABELLED = pd.DataFrame(STANCE.loc[STANCE["labelled_passages"] > 0])  # a label absent from a cell has no within-label shares


def test_stances_add_up_to_the_committed_label_shares() -> None:
    """The four stances of 'share_all' add to the label's committed share by source and term
    (environmental and energy); the 'within_label' stances add to 1."""
    committed = pd.read_csv(FLOOR / "estimates" / "by_part_term.csv")
    for lab in ("environmental", "energy"):
        mine = pd.Series(STANCE[(STANCE["label"] == lab) & (STANCE["version"] == "share_all")].groupby(["part", "term"])["share"].sum())
        theirs = pd.Series(committed[committed["measure"] == lab].set_index(["part", "term"])["share"])
        assert np.allclose(mine.to_numpy(), theirs.loc[mine.index].to_numpy(), atol=5e-5)
    within = pd.Series(pd.DataFrame(LABELLED.loc[LABELLED["version"] == "within_label"]).groupby(["part", "term", "label"])["share"].sum())
    assert np.allclose(within.to_numpy(), 1.0, atol=5e-5)


def test_net_is_pro_minus_the_rest_and_intervals_hold_the_estimate() -> None:
    """'net' equals pro-environmental minus anti-environmental minus non-environmental framing within
    the label, lies in [-1, 1], and every interval holds its estimate."""
    w = pd.DataFrame(LABELLED.loc[LABELLED["version"] == "within_label"]).pivot_table(index=["part", "term", "label"], columns="stance", values="share")
    net = pd.Series(pd.DataFrame(LABELLED.loc[LABELLED["version"] == "net"]).set_index(["part", "term", "label"])["share"])
    calc = pd.Series(w["pro_environmental"] - w["anti_environmental"] - w["non_environmental_framing"])
    assert np.allclose(net.loc[calc.index].to_numpy(), calc.to_numpy(), atol=5e-5)
    assert bool(net.between(-1, 1).all())
    ok = pd.DataFrame(LABELLED.dropna(subset=["lo95", "hi95"]))
    assert bool(((ok["lo95"] <= ok["share"] + 1e-5) & (ok["share"] <= ok["hi95"] + 1e-5)).all())


def test_flags_refuse_a_missing_stance() -> None:
    """A passage coded environmental with stance 'none' stops the estimate."""
    codes = pd.DataFrame({"id": ["a"], "environmental": [True], "energy": [False], "subtopics": ["climate"], "stance": ["none"]})
    try:
        gs.get_flags(codes)
    except ValueError:
        return
    raise AssertionError("a missing stance was accepted")
