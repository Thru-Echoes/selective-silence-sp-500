"""E8: can a transformation bring corporate and presidential language into line?

Every function is pure and works on L2-normalised matrices whose rows are
passages, with a parallel list of sources ('presidential' or 'corporate').

Transformations (each returns a new matrix, rows renormalised):

- ``get_mean_shift``: subtract each source's mean vector. Removes a constant
  offset between the sources and nothing else; the REAP conformal filter uses
  the same location correction.
- ``get_covariance_alignment``: in a shared principal-component space, whiten
  each source and recolour the corporate rows with the presidential
  covariance (correlation alignment). Removes differences in spread as well
  as position.
- ``get_source_nulled``: repeatedly fit a linear classifier that tells the
  sources apart and project out its direction. Removes whatever linear signal
  separates the sources, which can include real differences of subject.
- ``get_orthogonal_map``: an orthogonal (rotation) map from corporate onto
  presidential space, fitted on shared-concept centroids from one set of
  passages and applied to another, so it is always judged on held-out
  passages.

Scores (``get_bridge_score``): how separable the sources still are, how often
a passage's nearest other-source passages share its concept, and how much
topic structure survives inside each source. ``get_structure_correlation``
compares how each source arranges its topics without any shared space.

Exports: ``BridgeScore``, ``Transform``, ``get_mean_shift``, ``get_covariance_alignment``,
``get_source_nulled``, ``get_orthogonal_map``, ``fit_apply_mean_shift``,
``get_fit_apply_null``, ``get_fit_apply_alignment``, ``get_probe_auc``,
``get_bridge_score``, ``get_structure_correlation``.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from scipy.stats import rankdata
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from label_exploration.structure import get_cross_source_profiles, get_neighbour_index


class BridgeScore(BaseModel):
    """How well one transformation bridges the sources, on one labeled passage set."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    encoder_id: str = Field(..., description="Encoder.")
    method: str = Field(..., description="Transformation, e.g. 'mean_shift' or 'none'.")
    labels: str = Field(..., description="Labeling used to score concepts.")
    n: int = Field(..., ge=1, description="Passages scored.")
    source_auc: float = Field(..., description="Cross-validated linear-probe AUC between sources.")
    probe_null: float = Field(..., description="Mean probe AUC with shuffled source labels.")
    probe_p: float = Field(..., description="One-sided p-value that the probe beats its null.")
    cross_same: float = Field(..., description="Same-concept share among other-source neighbours.")
    cross_chance: float = Field(..., description="That share expected by chance.")
    purity_excess: float = Field(..., description="Within-source concept purity above chance.")


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman rank correlation (Pearson correlation of average ranks). Pure."""
    rx, ry = rankdata(x), rankdata(y)
    if rx.std() == 0 or ry.std() == 0:
        return 0.0
    return float(np.corrcoef(rx, ry)[0, 1])


def _normalise(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return m / norms


def get_mean_shift(matrix: np.ndarray, sides: list[str]) -> np.ndarray:
    """Subtract each source's mean vector, then renormalise. Pure."""
    return fit_apply_mean_shift(matrix, sides, matrix, sides)


def _matrix_power(cov: np.ndarray, power: float, eps: float) -> np.ndarray:
    values, vectors = np.linalg.eigh(cov + eps * np.eye(cov.shape[0]))
    values = np.clip(values, eps, None)
    return (vectors * values**power) @ vectors.T


def get_covariance_alignment(
    matrix: np.ndarray, sides: list[str], n_components: int = 50, eps: float = 1e-3, seed: int = 0
) -> np.ndarray:
    """Correlation alignment in a shared principal-component space. Pure.

    Both sources are centred on their own means; corporate rows are whitened
    with their covariance and recoloured with the presidential covariance.
    Returns the matrix in the reduced space.
    """
    side = np.asarray(sides)
    k = min(n_components, matrix.shape[0] - 1, matrix.shape[1])
    reduced = PCA(n_components=k, random_state=seed).fit_transform(matrix)
    out = reduced.copy()
    for value in ("presidential", "corporate"):
        out[side == value] -= out[side == value].mean(axis=0)
    corp, pres = out[side == "corporate"], out[side == "presidential"]
    whiten = _matrix_power(np.cov(corp, rowvar=False), -0.5, eps)
    recolour = _matrix_power(np.cov(pres, rowvar=False), 0.5, eps)
    out[side == "corporate"] = corp @ whiten @ recolour
    return _normalise(out)


def get_source_nulled(matrix: np.ndarray, sides: list[str], k: int, seed: int = 0) -> np.ndarray:
    """Project out, k times, the direction a linear classifier uses to tell sources apart. Pure."""
    out = matrix.astype(float).copy()
    y = np.asarray([1 if s == "corporate" else 0 for s in sides])
    for _ in range(k):
        clf = LogisticRegression(max_iter=2000, random_state=seed).fit(out, y)
        w = clf.coef_[0]
        w = w / (np.linalg.norm(w) or 1.0)
        out = out - np.outer(out @ w, w)
    return _normalise(out)


def get_orthogonal_map(
    fit_matrix: np.ndarray,
    fit_sides: list[str],
    fit_labels: list[str],
    apply_matrix: np.ndarray,
    apply_sides: list[str],
    n_components: int = 30,
    seed: int = 0,
) -> np.ndarray:
    """Fit a rotation from corporate to presidential concept centroids, apply it elsewhere. Pure.

    A shared principal-component space is fitted on the fit passages; each
    source is centred on its own mean (fit passages); the rotation is the
    orthogonal Procrustes solution between corporate and presidential
    centroids of the concepts both sources hold. The apply passages are
    projected, centred with the fit means, and their corporate rows rotated.

    Raises
    ------
    ValueError : With fewer than three shared concepts to fit on.
    """
    fs, as_ = np.asarray(fit_sides), np.asarray(apply_sides)
    labels = np.asarray(fit_labels)
    k = min(n_components, fit_matrix.shape[0] - 1, fit_matrix.shape[1])
    pca = PCA(n_components=k, random_state=seed).fit(fit_matrix)
    fit, app = pca.transform(fit_matrix), pca.transform(apply_matrix)
    means = {v: fit[fs == v].mean(axis=0) for v in ("presidential", "corporate")}
    shared = sorted(
        c
        for c in set(labels.tolist())
        if ((labels == c) & (fs == "presidential")).any()
        and ((labels == c) & (fs == "corporate")).any()
    )
    if len(shared) < 3:
        raise ValueError(f"need three shared concepts to fit a map, got {len(shared)}")
    a = np.vstack(
        [fit[(labels == c) & (fs == "corporate")].mean(axis=0) - means["corporate"] for c in shared]
    )
    b = np.vstack(
        [
            fit[(labels == c) & (fs == "presidential")].mean(axis=0) - means["presidential"]
            for c in shared
        ]
    )
    u, _, vt = np.linalg.svd(a.T @ b)
    rotation = u @ vt
    out = app.copy()
    out[as_ == "presidential"] -= means["presidential"]
    out[as_ == "corporate"] = (out[as_ == "corporate"] - means["corporate"]) @ rotation
    return _normalise(out)


Transform = Callable[[np.ndarray, list[str], np.ndarray, list[str]], np.ndarray]


def fit_apply_mean_shift(
    fit: np.ndarray, fit_sides: list[str], apply: np.ndarray, apply_sides: list[str]
) -> np.ndarray:
    """Mean shift with source means taken from ``fit`` and applied to ``apply``. Pure."""
    fs, as_ = np.asarray(fit_sides), np.asarray(apply_sides)
    out = apply.astype(float).copy()
    for value in set(fit_sides):
        out[as_ == value] -= fit[fs == value].mean(axis=0)
    return _normalise(out)


def get_fit_apply_null(k: int, seed: int = 0) -> Transform:
    """A source-direction removal whose directions are learned on the fit rows only. Pure."""

    def transform(
        fit: np.ndarray, fit_sides: list[str], apply: np.ndarray, apply_sides: list[str]
    ) -> np.ndarray:
        f, a = fit.astype(float).copy(), apply.astype(float).copy()
        y = np.asarray([1 if s == "corporate" else 0 for s in fit_sides])
        for _ in range(k):
            w = LogisticRegression(max_iter=2000, random_state=seed).fit(f, y).coef_[0]
            w = w / (np.linalg.norm(w) or 1.0)
            f, a = f - np.outer(f @ w, w), a - np.outer(a @ w, w)
        return _normalise(a)

    return transform


def get_fit_apply_alignment(n_components: int = 50, eps: float = 1e-3, seed: int = 0) -> Transform:
    """Covariance alignment with the projection, means and covariances learned on fit rows. Pure."""

    def transform(
        fit: np.ndarray, fit_sides: list[str], apply: np.ndarray, apply_sides: list[str]
    ) -> np.ndarray:
        fs, as_ = np.asarray(fit_sides), np.asarray(apply_sides)
        k = min(n_components, fit.shape[0] - 1, fit.shape[1])
        pca = PCA(n_components=k, random_state=seed).fit(fit)
        f, a = pca.transform(fit), pca.transform(apply)
        means = {v: f[fs == v].mean(axis=0) for v in ("presidential", "corporate")}
        whiten = _matrix_power(
            np.cov(f[fs == "corporate"] - means["corporate"], rowvar=False), -0.5, eps
        )
        recolour = _matrix_power(
            np.cov(f[fs == "presidential"] - means["presidential"], rowvar=False), 0.5, eps
        )
        out = a.copy()
        out[as_ == "presidential"] -= means["presidential"]
        out[as_ == "corporate"] = (out[as_ == "corporate"] - means["corporate"]) @ whiten @ recolour
        return _normalise(out)

    return transform


def _probe_once(
    matrix: np.ndarray, sides: list[str], y: np.ndarray, transform: Transform | None, seed: int
) -> float:
    proba = np.zeros(len(y))
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    for train, test in folds.split(matrix, y):
        tr_sides = [sides[i] for i in train]
        te_sides = [sides[i] for i in test]
        if transform is None:
            tr, te = matrix[train], matrix[test]
        else:
            tr = transform(matrix[train], tr_sides, matrix[train], tr_sides)
            te = transform(matrix[train], tr_sides, matrix[test], te_sides)
        k = min(50, tr.shape[0] - 1, tr.shape[1])
        pca = PCA(n_components=k, random_state=seed).fit(tr)
        clf = LogisticRegression(max_iter=2000, random_state=seed).fit(pca.transform(tr), y[train])
        proba[test] = clf.predict_proba(pca.transform(te))[:, 1]
    return float(roc_auc_score(y, proba))


def get_probe_auc(
    matrix: np.ndarray,
    sides: list[str],
    transform: Transform | None = None,
    n_perm: int = 0,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Cross-validated AUC of a linear probe telling the sources apart, with its null. Pure.

    Five stratified folds; inside each, the transformation (if any) is fitted
    on the training rows only, then a projection to at most 50 components and
    a logistic regression are fitted on them and scored on the held-out rows.
    Cross-validation and label-fitted transformations both bias the AUC below
    0.5 even when the sources do not differ (fitting a shift on all rows,
    held-out rows included, drives it towards zero), so the observed AUC is
    compared with ``n_perm`` runs of the identical pipeline on shuffled source
    labels. Returns (AUC, mean null AUC, one-sided p-value that the AUC beats
    the null); with ``n_perm`` = 0 the null mean is 0.5 and p is 1.
    """
    y = np.asarray([1 if s == "corporate" else 0 for s in sides])
    auc = _probe_once(matrix, sides, y, transform, seed)
    if not n_perm:
        return auc, 0.5, 1.0
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(n_perm):
        perm = rng.permutation(len(y))
        null.append(_probe_once(matrix, [sides[i] for i in perm], y[perm], transform, seed))
    p = (1 + sum(v >= auc for v in null)) / (n_perm + 1)
    return auc, float(np.mean(null)), float(p)


def get_bridge_score(
    encoder_id: str,
    method: str,
    labels_id: str,
    matrix: np.ndarray,
    ids: list[str],
    sides: list[str],
    labels: dict[str, str],
    k: int = 5,
    probe_transform: Transform | None = None,
    probe_matrix: np.ndarray | None = None,
    n_perm: int = 0,
    seed: int = 0,
) -> BridgeScore:
    """Score one transformed matrix. Pure.

    ``source_auc``, ``probe_null``, ``probe_p``: cross-validated AUC of a
    linear probe telling the sources apart and its permutation null
    (``get_probe_auc``); the gap is closed when the AUC falls to its null. For a
    transformation fitted with source labels, pass the untransformed matrix as
    ``probe_matrix`` and the transformation as ``probe_transform`` so it is
    refitted inside each fold. Neighbour scores use ``matrix`` as given: the
    transformations use source labels only, never topic labels.
    ``cross_same`` and ``cross_chance``: the cross-source neighbour profile,
    averaged over labels and both directions, weighted by passages.
    ``purity_excess``: mean over sources of (purity - chance) / (1 - chance)
    for the labels, using the k nearest same-source passages.
    """
    side = np.asarray(sides)
    auc, null_mean, probe_p = get_probe_auc(
        probe_matrix if probe_matrix is not None else matrix, sides, probe_transform, n_perm, seed
    )
    side_of = dict(zip(ids, sides, strict=True))
    profiles = get_cross_source_profiles(encoder_id, method, ids, matrix, labels, side_of, k)
    weight = sum(p.n for p in profiles) or 1
    same = sum(p.same_label * p.n for p in profiles) / weight
    chance = sum(p.chance * p.n for p in profiles) / weight
    excess = []
    for value in ("presidential", "corporate"):
        rows = [i for i, pid in enumerate(ids) if side[i] == value and pid in labels]
        if len(rows) <= k + 1:
            continue
        lab = np.asarray([labels[ids[i]] for i in rows])
        nbrs = get_neighbour_index(matrix[rows], k)
        purity = float(np.mean(lab[nbrs] == lab[:, None]))
        counts = np.asarray(list(Counter(lab.tolist()).values()), dtype=float)
        n = len(lab)
        ch = float(np.sum(counts * (counts - 1)) / (n * (n - 1)))
        excess.append((purity - ch) / (1 - ch) if ch < 1 else 0.0)
    return BridgeScore(
        encoder_id=encoder_id,
        method=method,
        labels=labels_id,
        n=len(ids),
        source_auc=round(auc, 4),
        probe_null=round(null_mean, 4),
        probe_p=round(probe_p, 4),
        cross_same=round(same, 4),
        cross_chance=round(chance, 4),
        purity_excess=round(float(np.mean(excess)) if excess else 0.0, 4),
    )


def get_structure_correlation(
    matrix: np.ndarray,
    sides: list[str],
    labels: list[str],
    min_per_side: int = 3,
    n_perm: int = 1000,
    seed: int = 0,
) -> tuple[float, float, int]:
    """Correlate how each source arranges the topics both hold. Pure.

    For concepts with at least ``min_per_side`` passages in each source, the
    cosine similarities between concept centroids are computed within each
    source; the Spearman correlation of the two sets of pairwise similarities
    is compared with a null that shuffles concept identities on one side.
    Returns (rho, p_value, number of shared concepts); (0, 1, n) with fewer
    than four shared concepts.
    """
    side, lab = np.asarray(sides), np.asarray(labels)
    shared = sorted(
        c
        for c in set(labels)
        if ((lab == c) & (side == "presidential")).sum() >= min_per_side
        and ((lab == c) & (side == "corporate")).sum() >= min_per_side
    )
    if len(shared) < 4:
        return 0.0, 1.0, len(shared)

    def centroids(value: str) -> np.ndarray:
        rows = np.vstack([matrix[(lab == c) & (side == value)].mean(axis=0) for c in shared])
        return _normalise(rows)

    sp, sc = (
        centroids("presidential") @ centroids("presidential").T,
        centroids("corporate") @ centroids("corporate").T,
    )
    iu = np.triu_indices(len(shared), 1)
    rho = _spearman(sp[iu], sc[iu])
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(n_perm):
        perm = rng.permutation(len(shared))
        null.append(_spearman(sp[iu], sc[np.ix_(perm, perm)][iu]))
    p = (1 + sum(v >= rho for v in null)) / (n_perm + 1)
    return round(rho, 4), round(float(p), 4), len(shared)
