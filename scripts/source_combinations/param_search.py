"""Lightweight REAP parameter search for the case-3 written reference map. EXPLORATORY.

Plan: ``docs/2026-11-20-lightweight-param-search-plan.md``. REAP has no default
parameters (``.claude/rules/reap-parameters.md``): every setting of the final
maps comes from this search.

Per setting (``n_components``, ``n_neighbors``, ``min_dist``) the evaluation
follows REAP's ``reap.search.evaluate_config`` step by step with REAP's own
functions (multi-seed UMAP, distance-matrix consensus, consensus UMAP,
trustworthiness, K by silhouette, seed labels at each seed's own best K,
seed-to-seed ARI), and in addition keeps what the two other uses need:

- arm A (REAP's selection): ``select_best_config``'s equal-weight score
  (trustworthiness + silhouette + mean seed-to-seed ARI);
- arm B (K fixed by the case codebook): consensus and seed labels at the fixed
  K, ARI of consensus labels against codebook labels, seed-to-seed ARI at that
  K, scored with equal weight together with trustworthiness;
- the single-UMAP baseline: mean per-seed trustworthiness, mean per-seed best
  silhouette and the same seed-to-seed ARI, equal weight.

Exports: ``SettingResult``, ``get_setting_result``, ``get_arm_b_scores``,
``get_round2_grid``, ``get_ranked``.
"""

from __future__ import annotations

from itertools import combinations
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

REAP_KMEANS_SEED = 42  # fixed inside reap.search.evaluate_config; kept so arm A equals REAP's own scoring


class SettingResult(BaseModel):
    """Scores of one UMAP setting on the reference."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    n_components: int = Field(..., description="UMAP dimensions.")
    n_neighbors: int = Field(..., description="UMAP neighbourhood size.")
    min_dist: float = Field(..., description="UMAP minimum distance.")
    trustworthiness: float = Field(..., description="Trustworthiness of the consensus map.")
    best_k: int = Field(..., description="K with the best silhouette on the consensus map.")
    best_silhouette: float = Field(..., description="That silhouette.")
    mean_ari_seeds: float = Field(..., description="Mean seed-to-seed ARI, each seed at its own best K.")
    mean_ari_consensus: float = Field(..., description="Mean seed-to-consensus ARI.")
    k_at_edge: bool = Field(..., description="Best K is the first or last value of the K range.")
    score_a: float = Field(..., description="REAP equal-weight score: TW + silhouette + seed ARI, each 1/3.")
    baseline_trustworthiness: float = Field(..., description="Mean per-seed trustworthiness (single UMAP).")
    baseline_silhouette: float = Field(..., description="Mean per-seed best silhouette (single UMAP).")
    baseline_score: float = Field(..., description="Single-UMAP equal-weight score.")
    seconds: float = Field(..., description="Wall time of the evaluation.")


def get_setting_result(
    x: np.ndarray, seeds: list[int], n_components: int, n_neighbors: int, min_dist: float, k_range: list[int]
) -> tuple[SettingResult, np.ndarray, list[np.ndarray]]:
    """Evaluate one setting; also return the consensus map and the per-seed maps. Pure apart from fitting.

    Mirrors ``reap.search.evaluate_config`` (metric cosine, silhouette euclidean).
    """
    import time

    from reap.clustering import find_best_k
    from reap.consensus import get_consensus_distance_matrix, get_consensus_embedding, get_multi_seed_embeddings
    from reap.evaluation import compute_pairwise_ari, compute_trustworthiness

    t0 = time.time()
    seed_maps = get_multi_seed_embeddings(x, seeds, n_components, n_neighbors, min_dist, "cosine")
    d = get_consensus_distance_matrix(seed_maps)
    consensus, _ = get_consensus_embedding(d, n_components, n_neighbors, min_dist)
    n_nn = min(n_neighbors, x.shape[0] - 1)
    tw = float(compute_trustworthiness(x, consensus, n_neighbors=n_nn, metric="cosine"))
    sil = find_best_k(consensus, k_range, metric="euclidean")
    seed_labels, seed_sil, seed_tw = [], [], []
    for emb in seed_maps:
        s = find_best_k(emb, k_range, metric="euclidean")
        seed_sil.append(s.best_score)
        seed_tw.append(float(compute_trustworthiness(x, emb, n_neighbors=n_nn, metric="cosine")))
        seed_labels.append(KMeans(n_clusters=s.best_k, random_state=REAP_KMEANS_SEED, n_init="auto").fit_predict(emb))
    ari = compute_pairwise_ari(seed_labels)
    mean_ari = float(ari[np.triu_indices_from(ari, k=1)].mean())
    cons_labels = KMeans(n_clusters=sil.best_k, random_state=REAP_KMEANS_SEED, n_init="auto").fit_predict(consensus)
    s2c = float(np.mean([adjusted_rand_score(sl, cons_labels) for sl in seed_labels]))
    b_tw, b_sil = float(np.mean(seed_tw)), float(np.mean(seed_sil))
    res = SettingResult(
        n_components=n_components, n_neighbors=n_neighbors, min_dist=min_dist, trustworthiness=tw,
        best_k=sil.best_k, best_silhouette=float(sil.best_score), mean_ari_seeds=mean_ari, mean_ari_consensus=s2c,
        k_at_edge=sil.best_k in (min(k_range), max(k_range)),
        score_a=(tw + float(sil.best_score) + mean_ari) / 3,
        baseline_trustworthiness=b_tw, baseline_silhouette=b_sil, baseline_score=(b_tw + b_sil + mean_ari) / 3,
        seconds=round(time.time() - t0, 1),
    )
    return res, consensus, seed_maps


def get_arm_b_scores(
    consensus: np.ndarray, seed_maps: list[np.ndarray], labels: np.ndarray, labelled: np.ndarray, k: int,
    trustworthiness: float, kmeans_seed: int,
) -> dict[str, float]:
    """Arm B scores at a fixed K. Pure.

    ``labels`` holds codebook categories for every reference row and ``labelled``
    marks the rows with a substantive category (other and cannot-tell excluded
    from the ARI). Score: equal weight of ARI against labels, trustworthiness and
    seed-to-seed ARI at K.
    """
    cons = KMeans(n_clusters=k, random_state=kmeans_seed, n_init="auto").fit_predict(consensus)
    seeds_lab = [KMeans(n_clusters=k, random_state=kmeans_seed, n_init="auto").fit_predict(m) for m in seed_maps]
    stab = float(np.mean([adjusted_rand_score(a, b) for a, b in combinations(seeds_lab, 2)]))
    ari_lab = float(adjusted_rand_score(labels[labelled], cons[labelled]))
    return {"k": k, "ari_labels": ari_lab, "seed_ari_at_k": stab, "score_b": (ari_lab + trustworthiness + stab) / 3}


def get_round2_grid(winner: dict[str, Any], min_dists: list[float]) -> list[tuple[int, int, float]]:
    """Refinement settings around a round-1 winner. Pure.

    Same ``n_components``; ``n_neighbors`` at 0.7, 0.85, 1.0, 1.15 and 1.3 times the
    winner (rounded, at least 5); ``min_dist`` at the winner and its neighbours in
    ``min_dists``. The winner itself is excluded (already scored).
    """
    nc, nn, md = int(winner["n_components"]), int(winner["n_neighbors"]), float(winner["min_dist"])
    nns = sorted({max(5, round(nn * f)) for f in (0.7, 0.85, 1.0, 1.15, 1.3)})
    i = min_dists.index(md)
    mds = sorted({min_dists[j] for j in (i - 1, i, i + 1) if 0 <= j < len(min_dists)})
    return [(nc, a, b) for a in nns for b in mds if (a, b) != (nn, md)]


def get_ranked(rows: list[dict[str, Any]], score: str, eligible_key: str | None = None) -> list[dict[str, Any]]:
    """Rows sorted by ``score`` (highest first), dropping rows where ``eligible_key`` is true. Pure."""
    keep = [r for r in rows if not (eligible_key and r.get(eligible_key))]
    return sorted(keep, key=lambda r: -float(r[score]))


ARM_C_K_RANGE = list(range(5, 31))  # protocol section 9 range
ARM_C_MIN_CLUSTER = 10  # about 2% of a 530-passage reference; WAMA's final K rule used a floor of 10
ARM_C_TW_K = 15  # trustworthiness at a fixed neighbourhood, as in WAMA and green-narrative


def get_arm_c_scores(x: np.ndarray, consensus: np.ndarray, seed_maps: list[np.ndarray], kmeans_seed: int) -> dict[str, Any]:
    """Arm C for one setting: WAMA's K rule and its inputs. Pure.

    For each K in ARM_C_K_RANGE: consensus k-means labels, silhouette (Euclidean, as WAMA),
    smallest cluster size, and mean seed-to-consensus ARI with every seed clustered at the same
    K. K values whose smallest cluster is below ARM_C_MIN_CLUSTER are dropped; silhouette and
    ARI are min-max scaled over the remaining K; K maximises 0.5 x scaled silhouette + 0.5 x
    scaled ARI. Trustworthiness of the consensus is computed at ARM_C_TW_K neighbours.
    """
    from sklearn.manifold import trustworthiness
    from sklearn.metrics import silhouette_score

    rows = []
    for k in ARM_C_K_RANGE:
        cons = KMeans(n_clusters=k, random_state=kmeans_seed, n_init="auto").fit_predict(consensus)
        sizes = np.bincount(cons, minlength=k)
        seeds_lab = [KMeans(n_clusters=k, random_state=kmeans_seed, n_init="auto").fit_predict(m) for m in seed_maps]
        rows.append({"k": k, "silhouette": float(silhouette_score(consensus, cons, metric="euclidean")),
                     "min_cluster": int(sizes.min()),
                     "ari_seed_consensus": float(np.mean([adjusted_rand_score(s, cons) for s in seeds_lab]))})
    ok = [r for r in rows if r["min_cluster"] >= ARM_C_MIN_CLUSTER]
    if not ok:
        return {"k_c": None, "silhouette_c": float("nan"), "ari_c": float("nan"),
                "tw15": float(trustworthiness(x, consensus, n_neighbors=ARM_C_TW_K)), "per_k": rows}
    sil = np.array([r["silhouette"] for r in ok])
    ari = np.array([r["ari_seed_consensus"] for r in ok])
    comb = 0.5 * (sil - sil.min()) / (np.ptp(sil) + 1e-8) + 0.5 * (ari - ari.min()) / (np.ptp(ari) + 1e-8)
    best = ok[int(np.argmax(comb))]
    return {"k_c": best["k"], "silhouette_c": best["silhouette"], "ari_c": best["ari_seed_consensus"],
            "k_c_at_edge": best["k"] in (ARM_C_K_RANGE[0], ARM_C_K_RANGE[-1]),
            "tw15": float(trustworthiness(x, consensus, n_neighbors=ARM_C_TW_K)), "per_k": rows}


def get_arm_c_choice(rows: list[dict[str, Any]], tw_quantile: float = 0.5) -> list[dict[str, Any]]:
    """WAMA's setting rule: keep settings at or above the ``tw_quantile`` of trustworthiness
    (fixed k), min-max scale silhouette and ARI within them, rank by 0.5 x each. Pure.

    Settings whose K is at an end of the range, or that have no admissible K, are dropped first.
    """
    keep = [r for r in rows if r.get("k_c") is not None and not r.get("k_c_at_edge")]
    cut = float(np.quantile([r["tw15"] for r in keep], tw_quantile))
    cand = [r for r in keep if r["tw15"] >= cut]
    sil = np.array([r["silhouette_c"] for r in cand])
    ari = np.array([r["ari_c"] for r in cand])
    s = 0.5 * (sil - sil.min()) / (np.ptp(sil) + 1e-8) + 0.5 * (ari - ari.min()) / (np.ptp(ari) + 1e-8)
    for r, v in zip(cand, s):
        r["score_c"] = float(v)
    return sorted(cand, key=lambda r: -r["score_c"])
