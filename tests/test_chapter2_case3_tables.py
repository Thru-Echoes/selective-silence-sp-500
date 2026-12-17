"""Tests of the third-case benchmark tables (scripts/get_chapter2_case3_tables.py) against the
committed result trees: completeness, an own recount of the pair values, and the reading of K."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import get_chapter2_case3_tables as tb  # noqa: E402
from chapter2_additions import agreement as ag  # noqa: E402
from chapter2_additions import reference as rf  # noqa: E402

BENCH = tb.BENCH
FULL = BENCH / "full" / rf.DATASET
needs_full = pytest.mark.skipif(
    not (FULL / "between_set_reliability.csv").exists(), reason="benchmark stage not run yet"
)


def test_seed_agreement_tree_is_complete() -> None:
    a = tb.get_stage_arrays(BENCH / "seed_agreement")
    assert sorted(a) == ["A", "B", "C"]
    for v in a.values():
        assert v["labels"].shape == (2174,) and v["embedding"].shape == (2174, 18)


def test_seed_agreement_table_matches_an_independent_recount() -> None:
    a = tb.get_stage_arrays(BENCH / "seed_agreement")
    t = pd.read_csv(BENCH / "tables/seed_agreement.csv")
    rule = t[(t.reading == "rule_k") & (t.pair != "mean")].set_index("pair")["ari"]
    for x, y in [("A", "B"), ("A", "C"), ("B", "C")]:
        own = ag.get_ari(a[x]["labels"], a[y]["labels"])
        assert rule[f"{x}-{y}"] == pytest.approx(own, abs=1e-9)
    mean = float(t.loc[(t.reading == "rule_k") & (t.pair == "mean"), "ari"].to_numpy()[0])
    assert mean == pytest.approx(rule.mean(), abs=1e-12)


def test_fixed_12_reading_has_12_clusters_in_every_set() -> None:
    t = pd.read_csv(BENCH / "tables/seed_agreement.csv")
    f = t[(t.reading == "fixed_12") & (t.pair != "mean")]
    assert len(f) == 3 and set(f.k_a) == {12} and set(f.k_b) == {12}


def test_an_incomplete_tree_is_refused(tmp_path: Path) -> None:
    for s in "AB":
        d = tmp_path / rf.DATASET / "reap" / f"set_{s}"
        d.mkdir(parents=True)
        np.save(d / "consensus_labels.npy", np.zeros(2174, dtype=int))
        np.save(d / "consensus_embedding.npy", np.zeros((2174, 18)))
    with pytest.raises(ValueError, match="set_C"):
        tb.get_stage_arrays(tmp_path)


def test_metadata_ami_table_leads_with_the_chapter_values() -> None:
    m = pd.read_csv(BENCH / "tables/metadata_ami.csv")
    first = m.iloc[0]
    assert (first.kind_of_document, first.term, first.subject) == (0.2998, 0.193, 0.1995)
    assert len(m) == 1 + 3 * 2


def test_record_names_clean_commits_input_hashes_and_the_status() -> None:
    r = json.loads((BENCH / "seed_agreement/record.json").read_text())
    p = r["parameters"]
    assert r["code_dirty"] is False
    assert p["status"].startswith("EXPLORATORY. Added on 25 November 2026")
    assert {i["role"] for i in r["inputs"]} >= {"vectors", "sample", "selection", "seed_manifest"}
    assert (p["n_components"], p["n_neighbors"], p["min_dist"]) == (18, 30, 0.0)


def test_rule_k_is_never_at_the_edge_of_its_range() -> None:
    k = pd.read_csv(BENCH / "tables/k_by_set.csv")
    assert list(k.seed_set) == ["A", "B", "C"] and not k.k_at_edge.any()


@needs_full
def test_reap_cell_is_the_same_in_both_runs() -> None:
    a, f = tb.get_stage_arrays(BENCH / "seed_agreement"), tb.get_stage_arrays(BENCH / "full")
    for s in "ABC":
        assert np.array_equal(a[s]["labels"], f[s]["labels"])
        assert np.allclose(a[s]["embedding"], f[s]["embedding"], atol=1e-5)


@needs_full
def test_full_tree_has_six_ranked_methods_by_three_pairs() -> None:
    t = pd.read_csv(FULL / "between_set_reliability.csv")
    assert len(t) == 18 and set(t.method) == set(tb.RANKED)
    assert bool((t.groupby("method").size() == 3).all())


@needs_full
def test_every_method_read_the_same_single_seed_maps() -> None:
    for s in "ABC":
        base = np.load(FULL / "reap" / f"set_{s}" / "seed_labels.npy")
        for m in ["best_of_n", "naive_average", "procrustes"]:
            assert np.array_equal(base, np.load(FULL / m / f"set_{s}" / "seed_labels.npy"))


@needs_full
def test_benchmark_table_ranks_by_the_mean_of_the_three_pairs() -> None:
    b = pd.read_csv(BENCH / "tables/benchmark_between_set.csv").drop_duplicates("method")
    by_mean = list(b.sort_values(by="mean_ari", ascending=False)["method"])
    assert by_mean == list(b.sort_values(by="rank")["method"])


needs_head = pytest.mark.skipif(
    not (BENCH / "tables/default_head_check.csv").exists(), reason="default-head check not run yet"
)


@needs_head
def test_default_head_check_covers_three_sets_with_five_folds_and_the_floor() -> None:
    t = pd.read_csv(BENCH / "tables/default_head_check.csv")
    assert list(t.seed_set) == ["A", "B", "C"] and bool((t.folds == 5).all())
    assert bool((t.floor == 0.5).all()) and bool((t.ari_meets_floor == (t.ari_mean >= 0.5)).all())
    k = pd.read_csv(BENCH / "tables/k_by_set.csv")
    assert list(t.clusters) == [int(v) for v in k["rule_k"].tolist()]


@needs_head
def test_default_head_check_used_the_default_head() -> None:
    for s in "ABC":
        path = BENCH / "full/projection_head" / rf.DATASET / f"set_{s}" / "oos_metrics.json"
        c = json.loads(path.read_text())["config"]
        assert (c["hidden_layers"], c["dropout"], c["n_folds"], c["alpha"]) == (
            [128, 64],
            0.3,
            5,
            0.7,
        )
