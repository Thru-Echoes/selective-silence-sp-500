"""E9: does language change over time in step across the two sources?

Comparing changes instead of positions removes any constant difference
between the sources: if corporate text sits far from presidential text but
both move the same way between two years, the change vectors still point
the same way. Pure functions over L2-normalised matrices.

Exports: ``get_period``, ``get_centroids``, ``get_changes``,
``get_comovement``, ``get_axis``, ``get_mean_by``.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

# Report years are mapped to administrations by publication year; a report
# usually describes the year before it, which is noted wherever timing is read.
_PERIOD_BY_YEAR = [(2016, "obama"), (2020, "trump_1"), (2024, "biden"), (9999, "trump_2")]


def get_period(year: int) -> str:
    """Administration period of a year (2009-2016 Obama, 2017-2020 Trump, 2021-2024 Biden,
    2025 on Trump's second term). Pure."""
    for last, name in _PERIOD_BY_YEAR:
        if year <= last:
            return name
    raise ValueError(year)


def get_centroids(
    matrix: np.ndarray, keys: list[str], min_n: int
) -> dict[str, tuple[np.ndarray, int]]:
    """Mean vector and count per key, for keys with at least ``min_n`` rows. Pure."""
    rows: dict[str, list[int]] = defaultdict(list)
    for i, key in enumerate(keys):
        rows[key].append(i)
    return {k: (matrix[r].mean(axis=0), len(r)) for k, r in rows.items() if len(r) >= min_n}


def get_changes(
    centroids: dict[str, tuple[np.ndarray, int]], order: list[str]
) -> dict[str, np.ndarray]:
    """Change vector into each key from the previous key present in ``order``. Pure.

    The key of a change is the later of the two (for example '2021' is the
    change from 2020 to 2021).
    """
    present = [k for k in order if k in centroids]
    return {b: centroids[b][0] - centroids[a][0] for a, b in zip(present, present[1:])}


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na and nb else 0.0


def get_comovement(
    first: dict[str, np.ndarray],
    second: dict[str, np.ndarray],
    order: list[str],
    lag: int,
    n_perm: int,
    seed: int,
) -> tuple[float, float, int]:
    """Mean cosine between ``first``'s change at step t and ``second``'s at step t + lag. Pure.

    Steps follow ``order``. The null shuffles which of ``second``'s changes
    is paired with which of ``first``'s. Returns (mean cosine, one-sided
    p-value for a higher cosine, number of pairs); (0, 1, n) with fewer than
    three pairs.
    """
    index = {k: i for i, k in enumerate(order)}
    pairs = [
        (first[k], second[order[index[k] + lag]])
        for k in first
        if 0 <= index[k] + lag < len(order) and order[index[k] + lag] in second
    ]
    if len(pairs) < 3:
        return 0.0, 1.0, len(pairs)
    observed = float(np.mean([_cos(a, b) for a, b in pairs]))
    seconds = [b for _, b in pairs]
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(n_perm):
        perm = rng.permutation(len(seconds))
        null.append(np.mean([_cos(a, seconds[j]) for (a, _), j in zip(pairs, perm, strict=True)]))
    p = (1 + sum(v >= observed for v in null)) / (n_perm + 1)
    return round(observed, 4), round(float(p), 4), len(pairs)


def get_axis(
    matrix: np.ndarray, keys: list[str], positive: set[str], negative: set[str]
) -> np.ndarray:
    """Unit vector from the mean of ``negative`` rows to the mean of ``positive`` rows. Pure.

    Raises ``ValueError`` when either group is empty.
    """
    pos = [i for i, k in enumerate(keys) if k in positive]
    neg = [i for i, k in enumerate(keys) if k in negative]
    if not pos or not neg:
        raise ValueError("both groups need rows")
    axis = matrix[pos].mean(axis=0) - matrix[neg].mean(axis=0)
    return axis / np.linalg.norm(axis)


def get_mean_by(values: np.ndarray, keys: list[str]) -> dict[str, tuple[float, float, int]]:
    """Mean, standard error and count of ``values`` per key. Pure."""
    rows: dict[str, list[float]] = defaultdict(list)
    for v, k in zip(values.tolist(), keys, strict=True):
        rows[k].append(v)
    out = {}
    for k, v in rows.items():
        arr = np.asarray(v)
        se = float(arr.std(ddof=1) / np.sqrt(len(arr))) if len(arr) > 1 else 0.0
        out[k] = (round(float(arr.mean()), 4), round(se, 4), len(arr))
    return out
