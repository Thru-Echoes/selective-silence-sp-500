"""Structure of an embedding: clusterings, agreement, neighbourhoods, separability.

Pure functions over L2-normalised matrices (rows are passages in the order
of ``ids``) and ``Partition`` objects. Nothing here imports REAP: these are
plain exploratory clusterings, not REAP maps.

Exports: ``get_kmeans_partitions``, ``get_ward_partitions``,
``get_agreement``, ``get_neighbour_index``, ``get_neighbour_profiles``,
``get_separability``, ``get_cross_source_profiles``, ``get_relevance_scores``,
``get_loo_relevance_predictions``.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score, roc_auc_score

from label_exploration.schemas import (
    Agreement,
    CrossSourceProfile,
    NeighbourProfile,
    Partition,
    Separability,
)


def get_kmeans_partitions(
    encoder_id: str,
    set_id: str,
    ids: list[str],
    matrix: np.ndarray,
    ks: list[int],
    seeds: list[int],
) -> list[Partition]:
    """K-means for every K and seed. Pure given the seeds.

    ``n_init="auto"`` runs one k-means++ initialisation per seed, so the seeds,
    not repeated restarts, show how much the clustering depends on chance.
    """
    out = []
    for k in ks:
        for seed in seeds:
            labels = KMeans(n_clusters=k, n_init="auto", random_state=seed).fit_predict(matrix)
            out.append(
                Partition(
                    partition_id=f"{encoder_id}/{set_id}/kmeans/k{k}/s{seed}",
                    family="embedding",
                    params={"encoder": encoder_id, "method": "kmeans", "k": k, "seed": seed},
                    labels={i: f"c{int(c)}" for i, c in zip(ids, labels, strict=True)},
                )
            )
    return out


def get_ward_partitions(
    encoder_id: str, set_id: str, ids: list[str], matrix: np.ndarray, ks: list[int]
) -> list[Partition]:
    """Ward agglomerative clustering for every K (deterministic). Pure."""
    out = []
    for k in ks:
        labels = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(matrix)
        out.append(
            Partition(
                partition_id=f"{encoder_id}/{set_id}/ward/k{k}",
                family="embedding",
                params={"encoder": encoder_id, "method": "ward", "k": k},
                labels={i: f"c{int(c)}" for i, c in zip(ids, labels, strict=True)},
            )
        )
    return out


def get_agreement(a: Partition, b: Partition) -> Agreement:
    """ARI and AMI on the passages both partitions label. Pure.

    Returns n = 0 with zeros when they share fewer than two passages.
    """
    shared = sorted(set(a.labels) & set(b.labels))
    if len(shared) < 2:
        return Agreement(a=a.partition_id, b=b.partition_id, n=len(shared), ari=0.0, ami=0.0)
    la = [a.labels[i] for i in shared]
    lb = [b.labels[i] for i in shared]
    return Agreement(
        a=a.partition_id,
        b=b.partition_id,
        n=len(shared),
        ari=round(float(adjusted_rand_score(la, lb)), 4),
        ami=round(float(adjusted_mutual_info_score(la, lb)), 4),
    )


def get_neighbour_index(matrix: np.ndarray, k: int) -> np.ndarray:
    """Indices of each row's k nearest other rows by cosine similarity. Pure."""
    sims = matrix @ matrix.T
    np.fill_diagonal(sims, -np.inf)
    return np.argsort(-sims, axis=1, kind="stable")[:, :k]


def get_neighbour_profiles(
    encoder_id: str,
    ids: list[str],
    neighbours: np.ndarray,
    groups: dict[str, str],
    sides: dict[str, str],
    group_by: str,
) -> list[NeighbourProfile]:
    """For each group: mean share of neighbours in the same group and from the other source.

    Only passages with a group in ``groups`` are profiled, but neighbours may
    be any passage. Pure.
    """
    k = neighbours.shape[1]
    same: dict[str, list[float]] = {}
    other: dict[str, list[float]] = {}
    for row, pid in enumerate(ids):
        if pid not in groups:
            continue
        nbrs = [ids[j] for j in neighbours[row]]
        g = groups[pid]
        same.setdefault(g, []).append(sum(groups.get(n) == g for n in nbrs) / k)
        other.setdefault(g, []).append(sum(sides[n] != sides[pid] for n in nbrs) / k)
    return [
        NeighbourProfile(
            encoder_id=encoder_id,
            group_by=group_by,
            group=g,
            n=len(same[g]),
            k=k,
            same_group=round(float(np.mean(same[g])), 4),
            other_source=round(float(np.mean(other[g])), 4),
        )
        for g in sorted(same)
    ]


def _knn_accuracy(neighbours: np.ndarray, labels: np.ndarray) -> float:
    votes = labels[neighbours]
    pred = []
    for row in votes:
        counts = Counter(row.tolist())
        top = max(counts.values())
        tied = {lab for lab, c in counts.items() if c == top}
        pred.append(next(lab for lab in row.tolist() if lab in tied))
    return float(np.mean(np.asarray(pred) == labels))


def _axis_scores(gram: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Leave-one-out centroid-difference scores from a Gram matrix and 0/1 labels. Pure.

    score_i = x_i . (centroid_a without i - centroid_b without i), computed
    from dot products only, so label shuffles cost one matrix-vector product.
    """
    diag = np.diag(gram)
    n_a, n_b = y.sum(), len(y) - y.sum()
    to_a = (gram @ y - y * diag) / (n_a - y)
    to_b = (gram @ (1 - y) - (1 - y) * diag) / (n_b - (1 - y))
    return to_a - to_b


def get_separability(
    encoder_id: str,
    matrix: np.ndarray,
    labels: list[str],
    label_a: str,
    label_b: str,
    k: int = 5,
    n_perm: int = 1000,
    seed: int = 0,
) -> Separability:
    """How well the embedding separates passages labeled a from passages labeled b. Pure.

    ``matrix`` and ``labels`` hold only the passages labeled a or b. Two
    measures, each against ``n_perm`` seeded label shuffles: leave-one-out
    k-nearest-neighbour accuracy, and the AUC of a direction axis (the
    difference between the two class centroids, computed without the passage
    being scored). The AUC is the fairer measure when the classes are
    unbalanced, because accuracy then rewards always guessing the larger one.

    Raises
    ------
    ValueError : If either label has fewer than two passages.
    """
    y = np.asarray([1 if lab == label_a else 0 for lab in labels])
    n_a, n_b = int(y.sum()), int(len(y) - y.sum())
    if n_a < 2 or n_b < 2:
        raise ValueError(f"need two passages per label, got {n_a} and {n_b}")
    nbrs = get_neighbour_index(matrix, min(k, len(y) - 1))
    gram = matrix @ matrix.T
    acc = _knn_accuracy(nbrs, y)
    auc = float(roc_auc_score(y, _axis_scores(gram, y)))
    rng = np.random.default_rng(seed)
    null_acc, null_auc = [], []
    for _ in range(n_perm):
        perm = rng.permutation(y)
        null_acc.append(_knn_accuracy(nbrs, perm))
        null_auc.append(float(roc_auc_score(perm, _axis_scores(gram, perm))))
    na, nu = np.asarray(null_acc), np.asarray(null_auc)
    return Separability(
        encoder_id=encoder_id,
        label_a=label_a,
        label_b=label_b,
        n_a=n_a,
        n_b=n_b,
        knn_accuracy=round(acc, 4),
        null_mean=round(float(na.mean()), 4),
        null_p95=round(float(np.quantile(na, 0.95)), 4),
        p_value=round(float((1 + (na >= acc).sum()) / (n_perm + 1)), 4),
        axis_auc=round(auc, 4),
        axis_null_p95=round(float(np.quantile(nu, 0.95)), 4),
        axis_p_value=round(float((1 + (nu >= auc).sum()) / (n_perm + 1)), 4),
    )


def get_cross_source_profiles(
    encoder_id: str,
    partition_id: str,
    ids: list[str],
    matrix: np.ndarray,
    labels: dict[str, str],
    sides: dict[str, str],
    k: int,
) -> list[CrossSourceProfile]:
    """For each label and source: do the k nearest passages from the *other* source carry
    the same label? A miniature of the placement test. Pure.

    Only passages with a label are used, on both sides. Chance is the share
    of other-source labeled passages with that label. Labels present on one
    side only are skipped for that side (no match is possible).
    """
    rows = [i for i, pid in enumerate(ids) if pid in labels]
    pids = [ids[i] for i in rows]
    sub = matrix[rows]
    lab = np.asarray([labels[p] for p in pids])
    side = np.asarray([sides[p] for p in pids])
    sims = sub @ sub.T
    out = []
    for from_side in sorted(set(side.tolist())):
        here = np.where(side == from_side)[0]
        there = np.where(side != from_side)[0]
        if len(there) < k:
            continue
        nearest = there[np.argsort(-sims[np.ix_(here, there)], axis=1, kind="stable")[:, :k]]
        other_labels = lab[there]
        for value in sorted(set(lab[here].tolist())):
            mask = lab[here] == value
            chance = float(np.mean(other_labels == value))
            if chance == 0:
                continue
            same = float(np.mean(lab[nearest[mask]] == value))
            out.append(
                CrossSourceProfile(
                    encoder_id=encoder_id,
                    partition_id=partition_id,
                    label=str(value),
                    from_side=str(from_side),
                    n=int(mask.sum()),
                    k=k,
                    same_label=round(same, 4),
                    chance=round(chance, 4),
                )
            )
    return out


def get_relevance_scores(
    train: np.ndarray, train_relevant: np.ndarray, target: np.ndarray, k: int
) -> np.ndarray:
    """Share of each target row's k nearest training rows that are relevant. Pure."""
    sims = target @ train.T
    nearest = np.argsort(-sims, axis=1, kind="stable")[:, :k]
    return train_relevant[nearest].mean(axis=1)


def get_loo_relevance_predictions(matrix: np.ndarray, relevant: np.ndarray, k: int) -> np.ndarray:
    """Leave-one-out k-nearest-neighbour relevance vote (True when above one half). Pure."""
    nbrs = get_neighbour_index(matrix, k)
    return relevant[nbrs].mean(axis=1) > 0.5
