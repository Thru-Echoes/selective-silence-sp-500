"""Agreement measures on saved maps, for the Chapter 2 additions. EXPLORATORY.

``get_ari`` is written out from pair counts with numpy only, so it can check the benchmark
driver's values independently of scikit-learn. K by the rule and fixed-K labels repeat
``reap.benchmarks``' own calls (k-means seed 42, ``n_init="auto"``).

Exports: ``get_ari``, ``get_pair_table``, ``get_rule_k``, ``get_fixed_k_labels``,
``get_metadata_ami``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from chapter2_additions.reference import K_RANGE

PAIRS = [("A", "B"), ("A", "C"), ("B", "C")]


def get_ari(a: np.ndarray, b: np.ndarray) -> float:
    """Adjusted Rand index of two labelings from their contingency table. Pure."""
    _, ia = np.unique(a, return_inverse=True)
    _, ib = np.unique(b, return_inverse=True)
    table = np.zeros((ia.max() + 1, ib.max() + 1), dtype=np.float64)
    np.add.at(table, (ia, ib), 1)

    def comb2(v: np.ndarray) -> float:
        return float((v * (v - 1) / 2).sum())

    n = float(len(a))
    index, rows, cols = comb2(table), comb2(table.sum(axis=1)), comb2(table.sum(axis=0))
    expected = rows * cols / (n * (n - 1) / 2)
    top = (rows + cols) / 2
    if top == expected:
        return 1.0
    return (index - expected) / (top - expected)


def get_pair_table(labels: dict[str, np.ndarray]) -> pd.DataFrame:
    """ARI, AMI and NMI for the pairs A-B, A-C, B-C, with each set's number of clusters. Pure."""
    from sklearn.metrics import (
        adjusted_mutual_info_score,
        adjusted_rand_score,
        normalized_mutual_info_score,
    )

    rows = []
    for a, b in PAIRS:
        la, lb = labels[a], labels[b]
        rows.append(
            {
                "set_a": a,
                "set_b": b,
                "k_a": len(set(la.tolist())),
                "k_b": len(set(lb.tolist())),
                "ari": float(adjusted_rand_score(la, lb)),
                "ami": float(adjusted_mutual_info_score(la, lb)),
                "nmi": float(normalized_mutual_info_score(la, lb)),
            }
        )
    return pd.DataFrame(rows)


def get_rule_k(embedding: np.ndarray, kmeans_seed: int = 42) -> tuple[int, dict[int, float]]:
    """K with the highest silhouette for K from 5 to 30, and every K's silhouette. Fits k-means."""
    from reap.clustering import find_best_k

    best = find_best_k(embedding, K_RANGE, metric="euclidean", random_state=kmeans_seed)
    return int(best.best_k), {int(k): float(v) for k, v in best.scores.items()}


def get_fixed_k_labels(embedding: np.ndarray, k: int, kmeans_seed: int = 42) -> np.ndarray:
    """k-means labels at K, as ``reap.benchmarks._cluster_embedding``. Fits k-means."""
    from sklearn.cluster import KMeans

    return np.asarray(
        KMeans(n_clusters=k, random_state=kmeans_seed, n_init="auto").fit_predict(embedding)
    )


def get_metadata_ami(
    labels: np.ndarray, group: np.ndarray, term: np.ndarray, subject: np.ndarray
) -> dict[str, dict[str, float]]:
    """AMI of a clustering with kind of document, term and subject, with the 95th percentile of 200
    shuffles, by the recipe of ``get_case3_cut_exploration.get_ami_row`` and its seeds. Pure."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import get_case3_cut_exploration as ce

    return {
        "kind_of_document": ce.get_ami_row(labels, group, ce.SEED + 8),
        "term": ce.get_ami_row(labels, term, ce.SEED + 7),
        "subject": ce.get_ami_row(labels, subject, ce.SEED + 9),
    }
