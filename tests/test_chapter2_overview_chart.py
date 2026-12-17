"""Tests of the Chapter 2 overview figures (scripts/run_chapter2_overview_chart.py)."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import run_chapter2_figures as fig  # noqa: E402
import run_chapter2_overview_chart as chart  # noqa: E402


def test_call_panels_match_the_overview_text() -> None:
    panels = dict(chart.get_calls_panels())
    # Biden and Trump II values the overview quotes, to the precision it quotes them.
    quoted = {
        '"net zero"': (0.071, 0.009),
        '"climate change"': (0.053, 0.010),
        '"carbon neutral"': (0.028, 0.002),
        "An analyst asks\nabout climate": (0.073, 0.030),
        '"tariff"': (0.051, 0.615),
    }
    for title, (biden, trump_2) in quoted.items():
        assert panels[title]["biden"] == pytest.approx(biden, abs=5e-4)
        assert panels[title]["trump_2"] == pytest.approx(trump_2, abs=5e-4)
    commitment = panels["Climate remarks that\nare a commitment*"]
    assert commitment["biden"] == pytest.approx(0.212, abs=5e-4)
    assert commitment["trump_2"] == pytest.approx(0.103, abs=5e-4)
    assert len(panels) == 8


def test_placement_shares_by_source_match_the_overview_text() -> None:
    p = fig.get_placed_company()
    share = pd.crosstab(p.group, p.cluster, normalize="index")
    assert share.loc["calls_questions", 1] == pytest.approx(0.327, abs=5e-4)
    assert share.loc["calls_answers", 1] == pytest.approx(0.285, abs=5e-4)
    assert share.loc["calls_prepared", 1] == pytest.approx(0.140, abs=5e-4)
    assert share.loc["reports", 5] == pytest.approx(0.190, abs=5e-4)
    calls = [share.loc[g, 5] for g in ("calls_prepared", "calls_answers", "calls_questions")]
    assert round(min(calls), 3) == 0.059 and round(max(calls), 3) == 0.079


def test_both_figures_are_written(tmp_path: Path) -> None:
    calls = chart.set_calls_chart(chart.get_calls_panels(), tmp_path)
    mapped = chart.set_map_chart(tmp_path)
    assert chart.set_map_chart(tmp_path, sample=False).stat().st_size > 0
    for png in (calls, mapped):
        assert png.stat().st_size > 0 and png.with_suffix(".pdf").stat().st_size > 0


def test_company_sample_matches_the_map_size_and_repeats() -> None:
    placed = fig.get_placed_company()
    n = len(fig.get_reference_map().cluster)
    a = chart.get_company_sample(placed, n)
    b = chart.get_company_sample(placed, n)
    assert len(a) == n == 2174 and a.index.equals(b.index)
    drawn = a.cluster.value_counts()
    # Counts printed on the map labels: the drawn passages, not all placed ones.
    assert {k: int(drawn[k]) for k in (0, 1, 2, 4, 5, 8)} == {
        0: 483,
        1: 376,
        2: 566,
        4: 145,
        5: 395,
        8: 46,
    }
    shares = placed.cluster.value_counts(normalize=True)
    assert round(shares[2], 2) == 0.27 and round(shares[0], 2) == 0.23
    with pytest.raises(ValueError):
        chart.get_company_sample(placed, len(placed) + 1)
