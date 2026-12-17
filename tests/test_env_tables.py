"""Tests for the report tables (scripts/get_env_tables.py), run on the committed floor estimates."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from get_env_tables import MEASURES, get_cell, get_table, get_tables  # noqa: E402

EST = ROOT / "results" / "corporate_presidential" / "env_coding" / "floor" / "estimates" / "by_part_term.csv"


def test_cells_match_the_estimate_file() -> None:
    """Every cell equals the rounded share and interval of its row in the committed file."""
    est = pd.read_csv(EST)
    for m in MEASURES:
        t = get_table(est, m)
        d = est[est.measure == m]
        for p, tm, s, lo, hi in zip(d["part"], d["term"], d["share"], d["lo95"], d["hi95"]):
            assert t.loc[str(p), str(tm)] == get_cell(float(s), float(lo), float(hi))


def test_committed_tables_are_current() -> None:
    """The committed tables.md is what the script writes from the committed estimates."""
    est = pd.read_csv(EST)
    text = get_tables(est, str(EST.relative_to(ROOT)))
    assert (EST.parent / "tables.md").read_text() == text


def test_missing_cell_fails() -> None:
    """A dropped row raises, never a blank cell."""
    est = pd.read_csv(EST)
    with pytest.raises(KeyError):
        get_table(est.iloc[1:], est.iloc[0].measure)
