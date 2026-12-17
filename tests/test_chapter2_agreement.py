"""Tests of the agreement measures (scripts/chapter2_additions/agreement.py), checked against the
committed AI-art and Korean benchmark trees and the committed AMI values of the chapter's 12
clusters."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import adjusted_rand_score

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from chapter2_additions import agreement as ag  # noqa: E402
from chapter2_additions import reference as ref  # noqa: E402

PRINTED = {
    "ai_art": [0.974628, 0.890917, 0.880021],
    "korean_forest": [0.765912, 0.842429, 0.822917],
}


def _labels(corpus: str) -> dict[str, np.ndarray]:
    return {s: np.load(REPO / f"results/{corpus}/reap/set_{s}/consensus_labels.npy") for s in "ABC"}


KOREAN_FITS = pytest.mark.skipif(
    not (Path(__file__).resolve().parents[1] / "results/korean_forest/reap/set_A").is_dir()
    or not any((Path(__file__).resolve().parents[1] / "results/korean_forest/reap/set_A").glob("*.npy")),
    reason="the fitted Korean maps are not shared; the benchmark values are in results/korean_forest")


@pytest.mark.parametrize("corpus", ["ai_art", pytest.param("korean_forest", marks=KOREAN_FITS)])
def test_pair_table_reproduces_the_committed_between_set_values(corpus: str) -> None:
    t = ag.get_pair_table(_labels(corpus))
    assert [f"{a}{b}" for a, b in zip(t.set_a, t.set_b)] == ["AB", "AC", "BC"]
    assert t["ari"].round(6).tolist() == PRINTED[corpus]


@pytest.mark.parametrize("corpus", ["ai_art", pytest.param("korean_forest", marks=KOREAN_FITS)])
def test_own_ari_equals_scikit_learn(corpus: str) -> None:
    lab = _labels(corpus)
    for a, b in [("A", "B"), ("A", "C"), ("B", "C")]:
        assert abs(ag.get_ari(lab[a], lab[b]) - adjusted_rand_score(lab[a], lab[b])) < 1e-12


def test_ari_is_one_for_a_renamed_partition_and_near_zero_for_a_shuffled_one() -> None:
    a = np.repeat(np.arange(5), 40)
    assert ag.get_ari(a, (a + 2) % 5) == pytest.approx(1.0)
    assert abs(ag.get_ari(a, np.random.default_rng(0).permutation(a))) < 0.05


@pytest.mark.parametrize(
    "corpus,s,k",
    [
        pytest.param("korean_forest", "A", 23, marks=KOREAN_FITS),
        pytest.param("korean_forest", "B", 30, marks=KOREAN_FITS),
        pytest.param("korean_forest", "C", 30, marks=KOREAN_FITS),
        ("ai_art", "A", 20),
        ("ai_art", "B", 19),
        ("ai_art", "C", 18),
    ],
)
def test_rule_and_fixed_k_reproduce_the_committed_clustering(corpus: str, s: str, k: int) -> None:
    emb = np.load(REPO / f"results/{corpus}/reap/set_{s}/consensus_embedding.npy")
    assert ag.get_rule_k(emb)[0] == k
    assert np.array_equal(ag.get_fixed_k_labels(emb, k), _labels(corpus)[s])


def test_metadata_ami_reproduces_the_committed_values_of_the_12_clusters() -> None:
    d = ref.get_committed_reference(REPO)
    m = ag.get_metadata_ami(
        d["chapter_cluster"].to_numpy(),
        d["group"].to_numpy(),
        d["term"].to_numpy(),
        d["subject"].to_numpy(),
    )
    assert (m["kind_of_document"]["ami"], m["term"]["ami"], m["subject"]["ami"]) == (
        0.2998,
        0.193,
        0.1995,
    )
