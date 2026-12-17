"""Tests for the production sampling and cost logic (scripts/run_env_coding.py).

The draw decides every inclusion probability that the estimates are weighted by, so it is tested
on a small made-up frame whose answers are known: tranches nest, each company and term gets one
call, probabilities follow the design, and costs add up.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from run_env_coding import TRANCHES, get_carried, get_cost, get_frame_draw, get_passage_draw, get_uniform  # noqa: E402

SEEDS = {"company": 11, "call": 12, "pres_doc": 13, "report": 14, "passage": 15}


def get_toy_frame() -> pd.DataFrame:
    """A made-up passage table: 10 companies x 2 terms x 3 calls x 4 passages, 20 presidential
    speeches per term, and 2 reports per company and term. Pure."""
    rows = []
    for c in range(10):
        for t in ("obama", "biden"):
            for k in range(3):
                for j in range(4):
                    rows.append({"id": f"co{c}|{t}|call{k}|s{j}", "group": "calls_answers", "parent": f"co{c}|{t}|call{k}",
                                 "owner": f"co{c}", "term": t, "year": 2014 if t == "obama" else 2022,
                                 "route": "keyword" if j == 0 else "no_route"})
            for k in range(2):
                rows.append({"id": f"rep-co{c}{t}{k}|s0", "group": "reports", "parent": f"rep-co{c}{t}{k}", "owner": f"co{c}",
                             "term": t, "year": 2016 if t == "obama" else 2022, "route": "keyword"})
    for t in ("obama", "biden"):
        for d in range(20):
            rows.append({"id": f"pres{t}{d}|s0", "group": "pres_speech", "parent": f"pres{t}{d}", "owner": "president",
                         "term": t, "year": 2014 if t == "obama" else 2022, "route": "keyword"})
    return pd.DataFrame(rows)


def test_uniform_is_fixed_and_in_range() -> None:
    """The salted uniform is reproducible and lies in [0, 1)."""
    ids = pd.Series(["a", "b", "c"])
    u1, u2 = get_uniform(ids, 7), get_uniform(ids, 7)
    assert u1.tolist() == u2.tolist()
    assert all(0 <= x < 1 for x in u1)
    assert get_uniform(ids, 8).tolist() != u1.tolist()


def test_one_call_per_company_and_term_and_probabilities() -> None:
    """Each selected company gets one call per term, with probability share / calls in the cell."""
    docs, _ = get_frame_draw(get_toy_frame(), TRANCHES["tranche1"], SEEDS)
    calls = docs[docs.part == "calls"]
    assert bool(calls.groupby(["owner", "term"]).size().eq(1).all())
    assert calls.owner.nunique() == 4  # ceil(0.4 * 10)
    assert bool(calls.doc_p.round(6).eq(round(0.4 / 3, 6)).all())
    reps = docs[docs.part == "reports"]
    assert bool(reps.groupby(["owner", "term"]).size().eq(1).all()) and bool(reps.doc_p.eq(0.5).all())
    pres = docs[docs.part == "pres_speech"]
    assert bool(pres.groupby("term").size().eq(10).all()) and bool(pres.doc_p.eq(0.5).all())


def test_tranches_nest() -> None:
    """Every document and passage of tranche 1 is also in the larger tranches."""
    p = get_toy_frame()
    small_docs, small_p = get_frame_draw(p, TRANCHES["tranche1"], SEEDS)
    big_docs, big_p = get_frame_draw(p, TRANCHES["full"], SEEDS)
    assert set(small_docs.parent) <= set(big_docs.parent)
    small = get_passage_draw(small_p.assign(matched=small_p.route != "no_route"), TRANCHES["tranche1"], SEEDS["passage"])
    big = get_passage_draw(big_p.assign(matched=big_p.route != "no_route"), TRANCHES["full"], SEEDS["passage"])
    assert set(small.id) <= set(big.id)


def test_passage_probabilities() -> None:
    """Matched call passages are all taken; others carry the stratum probability; incl_p multiplies."""
    _, passages = get_frame_draw(get_toy_frame(), TRANCHES["tranche1"], SEEDS)
    s = get_passage_draw(passages.assign(matched=passages.route != "no_route"), TRANCHES["tranche1"], SEEDS["passage"])
    calls_m = s[(s.part == "calls") & s.matched]
    assert bool(calls_m.passage_p.eq(1.0).all())
    assert len(calls_m) == 4 * 2  # one matched passage in each chosen call
    assert bool(s[~s.matched].passage_p.eq(0.05).all())
    assert bool(s[(s.part == "reports") & s.matched].passage_p.eq(0.10).all())
    assert bool((s.incl_p.round(9) == (s.doc_p * s.passage_p).round(9)).all())


def test_cost() -> None:
    """Cost at per-million prices, with an optional discount."""
    tok = {"prompt": 1_000_000, "completion": 200_000}
    assert get_cost(tok, 1, 5) == 2.0
    assert get_cost(tok, 1, 5, 0.5) == 1.0


def test_carry_requires_nesting() -> None:
    """Codes of tranche 1 carry into the full design; a code outside the larger draw is refused."""
    p = get_toy_frame()
    _, small_p = get_frame_draw(p, TRANCHES["tranche1"], SEEDS)
    _, big_p = get_frame_draw(p, TRANCHES["full"], SEEDS)
    small = get_passage_draw(small_p.assign(matched=small_p.route != "no_route"), TRANCHES["tranche1"], SEEDS["passage"])
    big = get_passage_draw(big_p.assign(matched=big_p.route != "no_route"), TRANCHES["full"], SEEDS["passage"])
    prior = [{"id": i, "environmental": True} for i in small.id]
    assert len(get_carried(prior, set(big.id))) == len(prior)
    with pytest.raises(ValueError):
        get_carried(prior + [{"id": "not-drawn", "environmental": False}], set(big.id))
