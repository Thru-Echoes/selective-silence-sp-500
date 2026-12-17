"""Head-free placement of passages onto a REAP reference map. EXPLORATORY.

A trained projection head did not place held-out reference passages on the
530-passage case-3 reference, so spoken passages are placed without one:
each passage takes the REAP cluster of its nearest reference passages in
the encoder's own space (cosine on unit vectors). Two calibrations come from
the reference itself, never from the probes:

- the vote size ``k`` is the one whose leave-one-document-out vote best
  reproduces the reference's own REAP clusters (ARI);
- a passage is inside the reference when its nearest reference similarity is
  at least the 1st percentile of the reference passages' own
  nearest-other-document similarities (so 99% of reference passages are
  inside by construction).

Exports: ``get_reference_neighbours``, ``get_vote``, ``get_calibration``,
``get_probe_placement``.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import adjusted_rand_score

from source_combinations.ledger import PlacementCalibration

K_CANDIDATES = (5, 10, 15, 25)
INSIDE_QUANTILE = 0.01


def get_reference_neighbours(x_ref: np.ndarray, groups: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """For each reference row, the indices and similarities of its ``k`` nearest rows from other
    documents (most similar first). Pure."""
    s = x_ref @ x_ref.T
    s[groups[:, None] == groups[None, :]] = -np.inf
    idx = np.argsort(-s, axis=1)[:, :k]
    return idx, np.take_along_axis(s, idx, axis=1)


def get_vote(neigh_idx: np.ndarray, neigh_sim: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Similarity-weighted majority cluster among each row's neighbours (ties: nearest). Pure."""
    out = np.empty(len(neigh_idx), dtype=int)
    for i, (row, sims) in enumerate(zip(neigh_idx, neigh_sim)):
        w: dict[int, float] = {}
        for j, sv in zip(row, sims):
            w[int(labels[j])] = w.get(int(labels[j]), 0.0) + float(sv)
        top = max(w.values())
        out[i] = next(int(labels[j]) for j in row if w[int(labels[j])] == top)
    return out


def get_calibration(x_ref: np.ndarray, groups: np.ndarray, labels: np.ndarray) -> PlacementCalibration:
    """Vote size and inside cutoff from the reference alone. Pure.

    Returns the chosen ``k``, the leave-one-document-out ARI for every candidate, the
    cutoff on nearest-reference similarity and the median of that similarity.
    """
    idx, sim = get_reference_neighbours(x_ref, groups, max(K_CANDIDATES))
    aris = {k: float(adjusted_rand_score(labels, get_vote(idx[:, :k], sim[:, :k], labels))) for k in K_CANDIDATES}
    best_k = max(aris, key=lambda k: aris[k])
    top1 = sim[:, 0]
    return PlacementCalibration(k=best_k, loo_ari_by_k=aris, inside_cutoff=float(np.quantile(top1, INSIDE_QUANTILE)),
                                reference_median_top1=float(np.median(top1)))


def get_probe_placement(
    x_probe: np.ndarray, x_ref: np.ndarray, labels: np.ndarray, k: int, cutoff: float, chunk: int = 4096
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(cluster, nearest-reference similarity, inside flag) for each probe row. Pure."""
    clusters, top1 = np.empty(len(x_probe), dtype=int), np.empty(len(x_probe))
    for i in range(0, len(x_probe), chunk):
        s = x_probe[i : i + chunk] @ x_ref.T
        idx = np.argsort(-s, axis=1)[:, :k]
        sim = np.take_along_axis(s, idx, axis=1)
        clusters[i : i + chunk] = get_vote(idx, sim, labels)
        top1[i : i + chunk] = sim[:, 0]
    return clusters, top1, top1 >= cutoff
