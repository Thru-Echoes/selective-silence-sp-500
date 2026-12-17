"""How close corporate passages come to presidential language, in the original embedding space.

EXPLORATORY. Projected onto a presidential REAP map, corporate passages land
far outside the reference (the projection head extrapolates), so their
cluster shares are unstable. Closeness in the encoder's own space does not
depend on a map, a head or a seed:

- for each probe passage, the cosine similarity to its nearest presidential
  passage and the mean over its 10 nearest, against all presidential
  passages, against presidential speech only and against written acts only;
- a scale for those numbers: the same measures for presidential passages
  against presidential passages from other documents;
- a year-by-year matrix: the mean top-10 similarity of corporate passages
  from year t to presidential passages from year s. A matrix whose diagonal
  stands out means corporate and presidential language of the same year
  resemble each other more than language of other years (shared timing; no
  direction or cause is implied). The diagonal is tested against a null that
  shuffles the year labels of presidential documents.

Exports: ``get_topk``, ``get_reference_scale``, ``get_year_matrix``,
``get_diagonal_excess``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def get_topk(x_probe: np.ndarray, x_ref: np.ndarray, k: int = 10, chunk: int = 4096) -> tuple[np.ndarray, np.ndarray]:
    """(nearest similarity, mean of the ``k`` nearest) to ``x_ref`` for each row of ``x_probe``. Pure.

    Rows are unit-normalized embeddings, so dot products are cosine similarities.
    """
    top1, topk = np.empty(len(x_probe)), np.empty(len(x_probe))
    for i in range(0, len(x_probe), chunk):
        s = x_probe[i : i + chunk] @ x_ref.T
        part = -np.partition(-s, kth=min(k, s.shape[1]) - 1, axis=1)[:, :k]
        top1[i : i + chunk] = part.max(1)
        topk[i : i + chunk] = part.mean(1)
    return top1, topk


def get_reference_scale(x_ref: np.ndarray, groups: np.ndarray, k: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """``get_topk`` of each reference passage against reference passages of other documents. Pure."""
    s = x_ref @ x_ref.T
    s[groups[:, None] == groups[None, :]] = -np.inf
    part = -np.partition(-s, kth=k - 1, axis=1)[:, :k]
    return part.max(1), part.mean(1)


def get_year_matrix(
    x_probe: np.ndarray, probe_years: np.ndarray, x_ref: np.ndarray, ref_years: np.ndarray, k: int = 10
) -> pd.DataFrame:
    """Mean top-``k`` similarity of probe passages of year t to reference passages of year s. Pure."""
    rows = []
    for s_year in sorted(np.unique(ref_years)):
        _, topk = get_topk(x_probe, x_ref[ref_years == s_year], k)
        for t_year in sorted(np.unique(probe_years)):
            m = probe_years == t_year
            rows.append({"probe_year": int(t_year), "reference_year": int(s_year), "mean_topk": float(topk[m].mean()),
                         "n_probe": int(m.sum())})
    return pd.DataFrame(rows)


def get_diagonal_excess(matrix: pd.DataFrame) -> float:
    """Mean same-year cell of the double-centred probe-year x reference-year matrix. Pure.

    Double centring removes row effects (some corporate years are closer to
    every presidential year) and column effects (some presidential years, for
    example larger ones, are closer to every corporate year), so what remains
    on the diagonal is same-year resemblance beyond those.
    """
    w = matrix.pivot(index="probe_year", columns="reference_year", values="mean_topk")
    common = [t for t in w.index if t in w.columns]
    w = w.loc[common, common]
    c = w.sub(w.mean(1), axis=0).sub(w.mean(0), axis=1) + float(w.to_numpy().mean())
    return float(np.mean([c.loc[t, t] for t in common])) if common else float("nan")
