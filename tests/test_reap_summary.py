"""Tests for the REAP run summaries (``scripts/call_pilot/reap_summary.py``), on made-up tables."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from call_pilot import reap_summary as rs  # noqa: E402


def test_method_table_averages_over_sets() -> None:
    a = pd.DataFrame({"method": ["reap", "procrustes"], "consensus_silhouette": [0.6, 0.4]})
    b = pd.DataFrame({"method": ["reap", "procrustes"], "consensus_silhouette": [0.8, 0.4]})
    t = rs.get_method_table({"A": a, "B": b}).set_index("method")
    assert t.loc["reap", "consensus_silhouette"] == pytest.approx(0.7)
    assert t.loc["reap", "consensus_silhouette_sd"] == pytest.approx(0.1414, abs=1e-4)
    assert t.loc["procrustes", "n_sets"] == 2


def test_test_table_counts_sets_favouring_reap_by_direction() -> None:
    tests = pd.DataFrame(
        {
            "metric": ["silhouette", "silhouette", "davies_bouldin"],
            "comparator": ["procrustes", "procrustes", "procrustes"],
            "direction": ["higher_is_better", "higher_is_better", "lower_is_better"],
            "mean_diff": [0.1, -0.02, -0.5],
            "wilcoxon_p_holm": [0.001, 0.4, 0.01],
            "cliffs_delta": [0.8, -0.1, -0.6],
        }
    )
    t = rs.get_test_table(tests).set_index("metric")
    assert t.loc["silhouette", "sets"] == 2
    assert t.loc["silhouette", "sets_favouring_reap"] == 1
    assert t.loc["silhouette", "sets_significant_holm"] == 1
    assert t.loc["davies_bouldin", "sets_favouring_reap"] == 1  # lower is better


def test_cluster_table_and_label_agreement() -> None:
    rows = pd.DataFrame(
        {
            "source": ["presidential", "presidential", "call", "call"],
            "term": ["biden", "biden", "obama", "obama"],
            "company_unit": ["", "", "ACME", "ACME"],
            "dataset": ["white_house", "white_house", "fool_transcripts", "fool_transcripts"],
        }
    )
    texts = ["solar solar solar jobs"] * 2 + ["pipeline pipeline gas costs"] * 2
    t = rs.get_cluster_table(np.array([0, 0, 1, 1]), rows, texts)
    assert list(t["share_presidential"]) == [1.0, 0.0]
    assert t.loc[1, "top_companies"].startswith("ACME")
    agree = rs.get_label_agreement(np.array([0, 0, 1, 1]), np.array([1, 1, 0, 0]))
    assert agree["ari"] == pytest.approx(1.0)


FULL = Path(__file__).resolve().parents[1] / "results/corporate_presidential/reap_runs/full"


def _get_entry(dataset: str, encoder: str) -> dict:
    """A summary entry built from the committed full-run tables (no texts needed)."""
    root = FULL / dataset
    per_set = {s: pd.read_csv(root / f"combined_set_{s}" / "all_methods.csv") for s in "ABC"}
    return {
        "encoder": encoder,
        "sets": ["A", "B", "C"],
        "clusters_set": "A",
        "n_clusters": 6,
        "clusters_mostly_one_source": 6,
        "methods": rs.get_method_table(per_set).to_dict(orient="records"),
        "reliability": rs.get_reliability_table(
            pd.read_csv(root / "between_set_reliability.csv")
        ).to_dict(orient="records"),
        "tests": rs.get_test_table(pd.read_csv(root / "pairwise_tests.csv")).to_dict(
            orient="records"
        ),
    }


@pytest.mark.skipif(not FULL.is_dir(), reason="full REAP run not present")
def test_headlines_from_the_committed_full_run() -> None:
    summary = {"datasets": {"e5": _get_entry("calls_presidential_e5", "e5")}}
    heads = {h.topic: h for h in rs.get_reap_headlines(summary)}
    assert list(heads) == [
        "sources",
        "separation",
        "faithfulness",
        "repeatability",
        "seed agreement",
        "cluster count",
        "paired-test wins",
        "paired-test losses",
    ]
    methods = {m["method"]: m for m in summary["datasets"]["e5"]["methods"]}
    base = [m["consensus_silhouette"] for k, m in methods.items() if k not in ("reap",)]
    base = [b for b in base if b == b]  # single seed has no consensus value
    reap = methods["reap"]["consensus_silhouette"]
    assert (heads["separation"].favours_reap is True) == (reap > max(base))
    assert f"{reap:.3f}" in heads["separation"].detail
    rel = {r["method"]: r["ari"] for r in summary["datasets"]["e5"]["reliability"]}
    others = [v for k, v in rel.items() if k != "reap"]
    if rel["reap"] < min(others):
        assert heads["repeatability"].label == "Less repeatable clusters"
        assert heads["repeatability"].favours_reap is False
    assert heads["cluster count"].favours_reap is None
    tests = pd.DataFrame(summary["datasets"]["e5"]["tests"])
    # Metrics measured on the shared seed maps differ by exactly zero in every set.
    assert set(tests.loc[tests["no_difference"], "metric"]) >= {"trustworthiness", "silhouette_A"}
    # Wins and losses are counted over the pairs that can differ only.
    live = tests[~tests["no_difference"]]
    assert f"of {len(live)} metric-baseline pairs" in heads["paired-test wins"].detail
    lost = live[live["sets_against_reap"] == live["sets"]]
    assert heads["paired-test losses"].detail.startswith(
        f"The baseline is better in every seed set in {len(lost)} of"
    )
    assert "trustworthiness" not in heads["paired-test losses"].detail


def test_test_table_flags_metrics_with_no_difference() -> None:
    tests = pd.DataFrame(
        {
            "metric": ["trustworthiness"] * 2 + ["s2c_ari"] * 2,
            "comparator": ["procrustes"] * 4,
            "direction": ["higher_is_better"] * 4,
            "mean_diff": [0.0, 0.0, -0.2, -0.1],
            "wilcoxon_p_holm": [1.0, 1.0, 1.0, 1.0],
            "cliffs_delta": [0.0, 0.0, -1.0, -0.9],
        }
    )
    t = rs.get_test_table(tests).set_index("metric")
    assert bool(t.loc["trustworthiness", "no_difference"]) is True
    assert bool(t.loc["s2c_ari", "no_difference"]) is False
    assert t.loc["s2c_ari", "sets_against_reap"] == 2
    summary = {
        "datasets": {
            "x": {
                "encoder": "x",
                "clusters_set": "A",
                "n_clusters": 2,
                "clusters_mostly_one_source": 1,
                "methods": [
                    {
                        "method": "reap",
                        "consensus_silhouette": 0.6,
                        "consensus_trustworthiness": 0.9,
                        "s2c_ari_mean": 0.5,
                        "consensus_k": 9,
                    },
                    {
                        "method": "procrustes",
                        "consensus_silhouette": 0.5,
                        "consensus_trustworthiness": 0.95,
                        "s2c_ari_mean": 0.9,
                        "consensus_k": 5,
                    },
                ],
                "reliability": [
                    {"method": "reap", "ari": 0.7},
                    {"method": "procrustes", "ari": 0.9},
                ],
                "tests": t.reset_index().to_dict(orient="records"),
            }
        }
    }
    heads = {h.topic: h for h in rs.get_reap_headlines(summary)}
    assert heads["sources"].label == "Mostly single-source clusters"
    assert heads["separation"].label == "Tighter clusters"
    assert heads["faithfulness"].favours_reap is False
    assert heads["paired-test wins"].label == "No paired-test wins"
    assert heads["paired-test losses"].label == "Many paired-test losses"
    assert heads["paired-test losses"].detail.endswith("Procrustes on s2c_ari.")
    assert heads["paired-test losses"].favours_reap is False
