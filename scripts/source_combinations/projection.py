"""Presidential reference map, corporate probes: assignment tables, measures and figures.

EXPLORATORY. Two parts:

- A **stand-in map** (``get_standin_tables``): one UMAP fitted on the
  presidential reference embeddings, k-means with K chosen once by silhouette
  on the reference and then frozen, repeated over several final seeds; probes
  placed with ``UMAP.transform`` and assigned by nearest centroid and by a
  k-nearest-neighbour vote over reference passages. This is REAP's
  single-UMAP baseline, not REAP. It exists so the analysis and figures run
  before REAP's reference-plus-probes driver delivers, and as the comparator
  afterwards.
- **Measures** on long-format assignment tables, which REAP's driver writes in
  the same shape: occupancy of reference clusters by source and year,
  base-rate enrichment, year-over-year change (Jensen-Shannon divergence)
  within each source, the gap between corporate and presidential occupancy
  per year, and label stability across final seeds.

Table shapes (one row per passage and repeat):
    reference_labels:   id, variant, final_seed, cluster
    probe_assignments:  id, probe_set, variant, final_seed, rule, shifted, cluster

Exports: ``get_standin_tables``, ``get_frozen_k``, ``get_js``, ``get_occupancy``,
``get_change_series``, ``get_gap_series``, ``get_enrichment``,
``get_label_stability``, ``get_cluster_words``.
"""

from __future__ import annotations

from collections import Counter
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, silhouette_score

from source_combinations.probes import get_kmeans_labels, get_top_words

UMAP_SETTINGS = {"n_components": 5, "n_neighbors": 15, "min_dist": 0.1, "metric": "cosine"}
K_RANGE = range(5, 31)  # protocol section 9 range for the silhouette choice
KNN_VOTE = 15


def get_frozen_k(z: np.ndarray, seed: int) -> tuple[int, dict[int, float]]:
    """K with the highest silhouette over K_RANGE on reference coordinates ``z``, and all scores. Pure."""
    scores = {k: float(silhouette_score(z, get_kmeans_labels(z, k, seed))) for k in K_RANGE}
    return max(scores, key=lambda k: scores[k]), scores


def _get_centroids(z: np.ndarray, labels: np.ndarray, k: int) -> np.ndarray:
    return np.vstack([z[labels == c].mean(0) for c in range(k)])


def _get_knn_vote(z_ref: np.ndarray, labels: np.ndarray, z_probe: np.ndarray, k: int) -> np.ndarray:
    """Majority cluster among each probe's ``k`` nearest reference points (ties: nearest). Pure."""
    from sklearn.neighbors import NearestNeighbors

    nn = NearestNeighbors(n_neighbors=k).fit(z_ref).kneighbors(z_probe, return_distance=False)
    out = np.empty(len(z_probe), dtype=int)
    for i, row in enumerate(nn):
        votes = Counter(labels[row].tolist())
        top = max(votes.values())
        out[i] = next(labels[j] for j in row if votes[labels[j]] == top)
    return out


def get_standin_tables(
    x_ref: np.ndarray,
    ref_ids: list[str],
    probes: dict[str, tuple[np.ndarray, list[str]]],
    variant: str,
    final_seeds: list[int],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any], np.ndarray, dict[str, np.ndarray]]:
    """Stand-in map tables for one reference variant. Pure apart from model fitting.

    For each final seed: fit UMAP on ``x_ref``, cluster at the frozen K (chosen
    at the first seed), place every probe set raw and mean-shifted (probe mean
    moved to the reference mean, then re-normalized), and assign by nearest
    centroid and by k-NN vote. Returns the reference-label table, the
    probe-assignment table, run info (K, silhouette scores), and the first
    seed's reference and probe coordinates for figures.
    """
    import umap

    ref_rows, probe_rows = [], []
    info: dict[str, Any] = {"variant": variant, "umap": UMAP_SETTINGS, "final_seeds": final_seeds}
    k = 0
    first_ref, first_probe = np.empty(0), {}
    for i, seed in enumerate(final_seeds):
        reducer = umap.UMAP(random_state=seed, **UMAP_SETTINGS)
        z = np.asarray(reducer.fit_transform(x_ref))
        if i == 0:
            k, scores = get_frozen_k(z, seed)
            info |= {"frozen_k": k, "k_silhouette": scores, "k_seed": seed}
        lab = get_kmeans_labels(z, k, seed)
        cent = _get_centroids(z, lab, k)
        ref_rows.append(pd.DataFrame({"id": ref_ids, "variant": variant, "final_seed": seed, "cluster": lab}))
        if i == 0:
            first_ref = z
        for name, (xp, pids) in probes.items():
            shifted = xp - xp.mean(0) + x_ref.mean(0)
            shifted /= np.linalg.norm(shifted, axis=1, keepdims=True)
            for is_shift, xin in ((False, xp), (True, shifted)):
                zp = np.asarray(reducer.transform(xin))
                if i == 0 and not is_shift:
                    first_probe[name] = zp
                near = np.argmin(((zp[:, None, :] - cent[None, :, :]) ** 2).sum(-1), axis=1)
                vote = _get_knn_vote(z, lab, zp, KNN_VOTE)
                for rule, cl in (("nearest_centroid", near), ("knn_vote", vote)):
                    probe_rows.append(
                        pd.DataFrame({"id": pids, "probe_set": name, "variant": variant, "final_seed": seed,
                                      "rule": rule, "shifted": is_shift, "cluster": cl})
                    )
    return pd.concat(ref_rows), pd.concat(probe_rows), info, first_ref, first_probe


def get_js(p: np.ndarray, q: np.ndarray) -> float:
    """Jensen-Shannon divergence (base 2, in [0, 1]) of two count or share vectors. Pure."""
    p = p / p.sum()
    q = q / q.sum()
    m = 0.5 * (p + q)

    def kl(a: np.ndarray, b: np.ndarray) -> float:
        nz = a > 0
        return float((a[nz] * np.log2(a[nz] / b[nz])).sum())

    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def get_occupancy(assign: pd.DataFrame, meta: pd.DataFrame, k: int, by: str = "period") -> pd.DataFrame:
    """Counts of passages per source, ``by`` value and cluster (all K clusters, zeros kept). Pure.

    ``assign`` has id and cluster; ``meta`` has id, source and the ``by`` column.
    """
    df = assign[["id", "cluster"]].merge(meta[["id", "source", by]], on="id", how="inner")
    counts = pd.DataFrame(df.groupby(["source", by, "cluster"]).size()).set_axis(["n"], axis=1).reset_index()
    full = pd.MultiIndex.from_product(
        [sorted(df["source"].unique()), sorted(df[by].unique()), range(k)], names=["source", by, "cluster"]
    )
    return counts.set_index(["source", by, "cluster"]).reindex(full, fill_value=0).reset_index()


def _get_vec(occ: pd.DataFrame, source: str, period: Any, by: str) -> np.ndarray:
    sub = occ.loc[(occ["source"] == source) & (occ[by] == period)].sort_values(by="cluster")
    return sub["n"].to_numpy(dtype=float)


def get_change_series(occ: pd.DataFrame, by: str = "period", min_n: int = 20) -> pd.DataFrame:
    """Year-over-year JS divergence of cluster occupancy within each source. Pure.

    A pair of periods is scored only when both hold at least ``min_n`` passages.
    """
    rows = []
    for source in sorted(occ["source"].unique()):
        periods = sorted(occ.loc[occ["source"] == source, by].unique())
        for a, b in zip(periods, periods[1:]):
            pa, pb = _get_vec(occ, source, a, by), _get_vec(occ, source, b, by)
            if pa.sum() >= min_n and pb.sum() >= min_n:
                rows.append({"source": source, by: b, "js_vs_previous": get_js(pa, pb), "n": int(pb.sum())})
    return pd.DataFrame(rows)


def get_gap_series(occ: pd.DataFrame, reference: str, by: str = "period", min_n: int = 20) -> pd.DataFrame:
    """JS divergence between each other source and ``reference`` in the same period. Pure."""
    rows = []
    for source in sorted(set(occ["source"]) - {reference}):
        for period in sorted(occ.loc[occ["source"] == source, by].unique()):
            ps, pr = _get_vec(occ, source, period, by), _get_vec(occ, reference, period, by)
            if ps.sum() >= min_n and len(pr) and pr.sum() >= min_n:
                rows.append({"source": source, by: period, "js_vs_reference": get_js(ps, pr), "n": int(ps.sum())})
    return pd.DataFrame(rows)


def get_enrichment(probe_counts: np.ndarray, ref_counts: np.ndarray, pseudo: float = 0.5) -> np.ndarray:
    """log2 of a cluster's probe share over its reference share (pseudocount ``pseudo``). Pure."""
    p = (probe_counts + pseudo) / (probe_counts.sum() + pseudo * len(probe_counts))
    r = (ref_counts + pseudo) / (ref_counts.sum() + pseudo * len(ref_counts))
    return np.log2(p / r)


def get_label_stability(ref_labels: pd.DataFrame) -> dict[str, float]:
    """Mean, min and max pairwise ARI of reference labels across final seeds. Pure."""
    wide = ref_labels.pivot(index="id", columns="final_seed", values="cluster")
    aris = [adjusted_rand_score(wide[a], wide[b]) for a, b in combinations(wide.columns, 2)]
    return {"mean_ari": float(np.mean(aris)), "min_ari": float(np.min(aris)), "max_ari": float(np.max(aris)),
            "pairs": len(aris)}


def get_cluster_words(labels: np.ndarray, texts: list[str], k: int, n: int = 8) -> list[str]:
    """Over-represented words of each reference cluster, comma separated. Pure."""
    bg: Counter[str] = Counter()
    import re

    for t in texts:
        bg.update(set(re.findall(r"[a-z][a-z'-]{2,}", t.lower())))
    return [", ".join(get_top_words([t for t, lb in zip(texts, labels) if lb == c], bg, len(texts), n)) for c in range(k)]
