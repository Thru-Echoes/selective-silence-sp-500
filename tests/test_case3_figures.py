"""Tests of the chapter pictures of the case-3 counts (scripts/run_case3_figures.py)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import run_case3_figures as fig  # noqa: E402


def test_timing_keeps_quarters_with_calls_and_gives_shares_in_percent() -> None:
    metrics = {"quarters": [
        {"kind": "calls", "quarter": "2020Q1", "documents": 200, "with_climate": 20},
        {"kind": "pres_speech", "quarter": "2020Q1", "documents": 50, "with_climate": 10},
        {"kind": "calls", "quarter": "2020Q2", "documents": 100, "with_climate": 30},
        {"kind": "pres_speech", "quarter": "2020Q3", "documents": 4, "with_climate": 4}]}  # a quarter without calls is left out
    quarters, shares = fig.get_timing(metrics)
    assert quarters == ["2020Q1", "2020Q2"]
    assert shares["calls"] == [10.0, 30.0] and shares["pres_speech"] == [20.0, None]


def test_timing_of_the_committed_record() -> None:
    quarters, shares = fig.get_timing(json.loads((fig.COUNTS / "topic_metrics.json").read_text()))
    assert quarters[0] == "2013Q1" and quarters == sorted(quarters)
    assert all(v is not None and 0.0 <= v <= 100.0 for v in shares["calls"])
    assert (fig.COUNTS / "timing_by_quarter.png").exists()
