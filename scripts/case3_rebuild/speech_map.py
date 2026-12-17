"""The sample that forms the speech map, and placement with abstention. EXPLORATORY.

The map is formed from speech only: presidential speech, prepared remarks,
answers and analyst questions, the same number from each, and within each
half climate passages and half energy-only ones where there are enough.
Passages are taken one per document first and in turn across presidential
terms and companies, so no document, company or term fills a group by its
size alone. Everything else is placed onto the map afterwards, and a passage
may stay unplaced.

Exports: ``MAP_GROUPS``, ``MIN_WORDS``, ``K_CHOICES``, ``MIN_CLUSTER_SHARE``, ``get_first_build_subjects``,
``get_map_sample``, ``get_group_means``, ``get_centred``, ``get_k_choice``, ``get_two_level``, ``get_islands``,
``get_mixing``, ``get_placement``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

MAP_GROUPS = ("pres_speech", "calls_prepared", "calls_answers", "calls_questions")
# The sources a reference map can be formed from. "speech": spoken presidential and company
# language. "presidential": presidential speech and written text, with company language projected.
REFERENCE_GROUPS = {"speech": MAP_GROUPS, "presidential": ("pres_speech", "pres_written")}
# Kinds of projected passages. "validation": eligible passages of the reference map's own sources
# that are not in it. "out_of_sample": eligible passages of every other source. "speech" and
# "written" are the same two kinds in placement files written before this split.
PROJECTED_KINDS = ("validation", "out_of_sample", "speech", "written")
OTHER_SOURCE_KINDS = ("out_of_sample", "written")  # kinds whose sources have no average on the reference map


def get_reference_groups(labels: str) -> tuple[str, ...]:
    """The sources a reference map is formed from under a label source: presidential speech and
    written text for 'env_pres' and 'env_pres_only', spoken language otherwise. Pure."""
    return REFERENCE_GROUPS["presidential" if labels.startswith("env_pres") else "speech"]
MIN_WORDS = 25  # a shorter passage gives the encoder too little to place; it is placed afterwards instead
K_CHOICES = tuple(range(5, 31))  # the range of the earlier case-3 maps
MIN_CLUSTER_SHARE = 0.02  # a cluster smaller than this share of the map is too small to read
_FIRST_BUILD = {"climate": "climate", "both": "climate", "energy": "energy_only"}


# Search grids of UMAP settings. 'full' is the grid of the first searches. 'narrow' is for a map of
# the same corpus re-formed on a larger sample: both earlier searches chose 18 dimensions and no
# minimum distance, and the centred one 15 neighbours, so the narrow grid brackets those values,
# with more room upward on neighbours because the sample is larger. A winner on an edge of the
# grid is followed outward (``get_edge_extension``), on either grid, so the grid cannot hide a
# better setting just outside it.
SEARCH_GRIDS: dict[str, dict[str, list[Any]]] = {
    "full": {"n_components": [5, 10, 18], "n_neighbors": [10, 15, 30, 50], "min_dist": [0.0, 0.01, 0.1]},
    "narrow": {"n_components": [18, 25], "n_neighbors": [10, 15, 25, 40], "min_dist": [0.0, 0.01]},
}
SECOND_DRAW_TOP = {"full": 5, "narrow": 3}
MAX_EXTENSIONS = 2  # times a winner on an edge is followed outward before the search stops and says so


def get_edge_extension(winner: dict[str, Any], scored: list[tuple[int, int, float]]) -> list[tuple[int, int, float]]:
    """Settings just outside the scored range, when the winner sits on its edge. Pure.

    ``winner`` holds n_components, n_neighbors and min_dist; ``scored`` every setting scored so
    far. For the number of dimensions and the number of neighbours: when the winner has the
    smallest scored value, the setting with 0.6 times that value is added (at least 3 dimensions,
    5 neighbours); when it has the largest, 1.5 times. The other two values are the winner's.
    Settings already scored are left out. An empty list means the winner is inside the range.
    """
    nc, nn, md = int(winner["n_components"]), int(winner["n_neighbors"]), float(winner["min_dist"])
    out: list[tuple[int, int, float]] = []
    ncs, nns = sorted({a for a, _, _ in scored}), sorted({b for _, b, _ in scored})
    if nc == ncs[0]:
        out.append((max(3, round(nc * 0.6)), nn, md))
    if nc == ncs[-1]:
        out.append((round(nc * 1.5), nn, md))
    if nn == nns[0]:
        out.append((nc, max(5, round(nn * 0.6)), md))
    if nn == nns[-1]:
        out.append((nc, round(nn * 1.5), md))
    return [x for x in dict.fromkeys(out) if x not in set(scored)]


def get_narrow_round2(winner: dict[str, Any], scored: list[tuple[int, int, float]]) -> list[tuple[int, int, float]]:
    """The two refinement settings of a narrow search: the winner with 0.8 and 1.25 times its
    neighbours (at least 5). Settings already scored are left out. Pure."""
    nc, nn, md = int(winner["n_components"]), int(winner["n_neighbors"]), float(winner["min_dist"])
    out = [(nc, max(5, round(nn * f)), md) for f in (0.8, 1.25)]
    return [x for x in dict.fromkeys(out) if x not in set(scored)]


def get_first_build_subjects(table: pd.DataFrame, first: pd.DataFrame, pres_labels: pd.DataFrame, sha: Callable[[str], str]) -> pd.Series:
    """The first build's relevance label of each table passage it can be matched to, as 'climate',
    'energy_only' or ''. Pure.

    Call passages match by position: the first build cut each turn by the same rule and dropped
    passages under 40 words, so its passage ``t<i>|p<k>`` is the k-th passage of at least 40 words
    in the same turn; a match also needs the same word count. Presidential passages match by the
    SHA-256 of their text (``pres_labels``: text_sha256, relevance). ``first`` is the first build's
    table of every passage (id, n_words, relevance). 'climate' and 'both' count as climate.
    """
    out = pd.Series("", index=table.index)
    calls = table.loc[table["group"].isin(["calls_prepared", "calls_answers", "calls_questions"]) & (table["n_words"] >= 40)]
    k = calls.groupby("unit").cumcount()
    key = calls["unit"].astype(str) + "|p" + k.astype(str)
    lookup = {i: (int(n), str(r)) for i, n, r in zip(first["id"], first["n_words"], first["relevance"])}
    for idx, ident, n in zip(calls.index, key, calls["n_words"]):
        hit = lookup.get(ident)
        if hit and hit[0] == int(n):
            out[idx] = _FIRST_BUILD.get(hit[1], "")
    by_sha = {str(h): str(r) for h, r in zip(pres_labels["text_sha256"], pres_labels["relevance"])}
    pres = table.loc[table["group"] == "pres_speech"]
    for idx, text in zip(pres.index, pres["text"]):
        out[idx] = _FIRST_BUILD.get(by_sha.get(sha(text), ""), "")
    return out


def get_map_sample(pool: pd.DataFrame, per_cell: int, hashes: pd.Series) -> pd.DataFrame:
    """The passages that form the map: ``per_cell`` per source group and subject. Pure.

    ``pool`` holds the eligible passages (id, group, subject 'climate' or 'energy_only', parent,
    owner, term); ``hashes`` a salted hash per row. Within a group and subject, passages are
    ordered so that the first passage of every document comes before any second one, and among
    those the terms and companies take turns; ties by hash. When one subject of a group has fewer
    than ``per_cell``, the other subject fills the gap. Adds ``take`` (the order taken in).
    """
    df = pool.assign(h=hashes)
    df["r_parent"] = df.groupby(["group", "subject", "parent"])["h"].rank(method="first")
    df["cell"] = df["term"].astype(str) + "|" + df["owner"].astype(str)
    df["r_cell"] = df.groupby(["group", "subject", "r_parent", "cell"])["h"].rank(method="first")
    df["r_term"] = df.groupby(["group", "subject", "r_parent", "r_cell", "term"])["h"].rank(method="first")
    df = df.sort_values(["r_parent", "r_cell", "r_term", "h"])
    df["take"] = df.groupby(["group", "subject"]).cumcount()
    parts = []
    for _, sub in df.groupby("group"):
        first = sub.loc[sub["take"] < per_cell]
        short = 2 * per_cell - len(first)
        rest = sub.loc[sub["take"] >= per_cell].sort_values("take").head(max(short, 0))
        parts.append(pd.concat([first, rest]))
    return pd.concat(parts).drop(columns=["h", "r_parent", "cell", "r_cell", "r_term"]).reset_index(drop=True)


def get_group_means(x: np.ndarray, groups: np.ndarray) -> dict[str, np.ndarray]:
    """The average vector of each source group. Pure."""
    return {str(g): x[groups == g].mean(axis=0) for g in sorted(set(groups.tolist()))}


def get_centred(x: np.ndarray, groups: np.ndarray, means: dict[str, np.ndarray]) -> np.ndarray:
    """``x`` with its group's average removed from every row, rescaled to unit length. Pure.

    On raw vectors a map of several kinds of speech mostly sorts the kinds apart (who is
    speaking, and in which setting). Removing each group's average takes out what all passages
    of a kind share, so that what remains can sort by subject. It also removes real differences
    in what each kind of speech talks about on average, which is why the map is built both ways.
    Raises KeyError for a group without a stored average.
    """
    out = x.astype(np.float64).copy()
    for g in sorted(set(groups.tolist())):
        out[groups == g] -= means[str(g)]
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    return (out / np.where(norms > 0, norms, 1.0)).astype(np.float32)


def get_k_choice(consensus: np.ndarray, seed_maps: np.ndarray, kmeans_seed: int) -> dict[str, Any]:
    """The number of clusters for a consensus map by REAP's own rule: the K in ``K_CHOICES`` with
    the best silhouette (``reap.clustering.find_best_k``), as in the AI-art and Korean forest case
    studies. No smallest-cluster floor applies (docs/2026-11-23-case3-analysis-on-final-maps.md,
    "Cluster cuts"). For the record, each K's smallest cluster and its agreement with k-means on
    each seed's own map (mean adjusted Rand index) are reported too. Pure apart from fitting.
    Output: ``k``, ``at_edge``, ``per_k``."""
    from reap.clustering import find_best_k
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score

    best = find_best_k(consensus, list(K_CHOICES), metric="euclidean", random_state=kmeans_seed)
    rows = []
    for k in K_CHOICES:
        cons = KMeans(n_clusters=k, random_state=kmeans_seed, n_init="auto").fit_predict(consensus)
        seeds = [KMeans(n_clusters=k, random_state=kmeans_seed, n_init="auto").fit_predict(m) for m in seed_maps]
        rows.append({"k": k, "silhouette": round(float(best.scores[k]), 4), "smallest_cluster": int(np.bincount(cons, minlength=k).min()),
                     "seed_agreement": round(float(np.mean([adjusted_rand_score(x, cons) for x in seeds])), 4)})
    return {"k": int(best.best_k), "at_edge": best.best_k in (K_CHOICES[0], K_CHOICES[-1]), "rule": "reap.clustering.find_best_k (silhouette)",
            "per_k": rows}


SPLIT_CHOICES = tuple(range(2, 13))
MIN_SPLIT_SILHOUETTE = 0.5  # the usual mark for a reasonable structure (Kaufman and Rousseeuw)
ISLAND_MIN_SAMPLES = 10


def get_two_level(consensus: np.ndarray, seed_maps: np.ndarray, k_first: int, kmeans_seed: int,
                  min_split: float = MIN_SPLIT_SILHOUETTE, min_share: float = MIN_CLUSTER_SHARE, refit: bool = True) -> dict[str, Any]:
    """Clusters in two levels. Pure apart from fitting.

    The first cut is k-means at ``k_first`` (the count silhouette alone picks, as REAP does).
    Inside each first-level cluster the rule of ``get_k_choice`` is applied again over
    ``SPLIT_CHOICES``: sub-clusters must each hold at least ``MIN_CLUSTER_SHARE`` of the whole map,
    and the count with the best equal-weight sum of scaled silhouette and scaled seed agreement
    wins. A cluster is split only when that best split has a silhouette of at least
    ``MIN_SPLIT_SILHOUETTE``; otherwise it stays whole. ``min_split`` and ``min_share`` replace
    those two marks for a finer or a coarser cut. Output: ``labels`` (0..n-1), ``first``
    (the first-level cluster of each passage), ``splits`` (per first-level cluster: size, chosen
    count, its silhouette), ``seed_agreement`` (mean adjusted Rand index between the final
    clusters and the whole two-level rule refitted on each seed's own map, with the consensus and
    the other seed maps as its comparison set; computed when ``refit``, else None) and
    ``seed_agreement_first_level_fixed`` (the same second cuts made on each seed's map with the
    first cut held fixed). The second measure ignores how stable the first cut is, so a cut with no
    splits scores 1.0 by construction: it must not be compared with single k-means or HDBSCAN.
    """
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score, silhouette_score

    floor = min_share * len(consensus)
    first = KMeans(n_clusters=k_first, random_state=kmeans_seed, n_init="auto").fit_predict(consensus)
    labels = np.zeros(len(consensus), dtype=int)
    seed_labels = np.zeros((len(seed_maps), len(consensus)), dtype=int)
    splits, offset = {}, 0
    for c in range(k_first):
        idx = np.where(first == c)[0]
        rows = []
        for k in SPLIT_CHOICES:
            if len(idx) < 2 * floor or k * floor > len(idx):
                break
            sub = KMeans(n_clusters=k, random_state=kmeans_seed, n_init="auto").fit_predict(consensus[idx])
            if np.bincount(sub, minlength=k).min() < floor:
                continue
            per_seed = [KMeans(n_clusters=k, random_state=kmeans_seed, n_init="auto").fit_predict(m[idx]) for m in seed_maps]
            rows.append({"k": k, "sub": sub, "per_seed": per_seed,
                         "silhouette": float(silhouette_score(consensus[idx], sub, metric="euclidean")),
                         "agreement": float(np.mean([adjusted_rand_score(x, sub) for x in per_seed]))})
        best = None
        if rows:
            sil = np.array([r["silhouette"] for r in rows])
            ari = np.array([r["agreement"] for r in rows])
            score = 0.5 * (sil - sil.min()) / (np.ptp(sil) + 1e-8) + 0.5 * (ari - ari.min()) / (np.ptp(ari) + 1e-8)
            cand = rows[int(np.argmax(score))]
            if cand["silhouette"] >= min_split:
                best = cand
        if best is None:
            labels[idx] = offset
            seed_labels[:, idx] = offset
            splits[str(c)] = {"passages": int(len(idx)), "sub_clusters": 1, "silhouette": None}
            offset += 1
        else:
            labels[idx] = offset + best["sub"]
            for j, x in enumerate(best["per_seed"]):
                seed_labels[j, idx] = offset + x
            splits[str(c)] = {"passages": int(len(idx)), "sub_clusters": int(best["k"]), "silhouette": round(best["silhouette"], 4)}
            offset += int(best["k"])
    fixed = float(np.mean([adjusted_rand_score(x, labels) for x in seed_labels]))
    full = None
    if refit:
        others = [np.concatenate([consensus[None], np.delete(seed_maps, j, axis=0)]) for j in range(len(seed_maps))]
        full = round(float(np.mean([adjusted_rand_score(get_two_level(m, o, k_first, kmeans_seed, min_split, min_share, refit=False)["labels"], labels)
                                    for m, o in zip(seed_maps, others)])), 4)
    return {"labels": labels, "first": first, "splits": splits, "seed_agreement": full, "seed_agreement_first_level_fixed": round(fixed, 4)}


def get_islands(consensus: np.ndarray, seed_maps: np.ndarray, min_cluster_size: int) -> dict[str, Any]:
    """Islands of the map found by density (HDBSCAN); stray passages stay unassigned (-1). Pure
    apart from fitting.

    ``min_cluster_size`` is the smallest island kept; ``ISLAND_MIN_SAMPLES`` neighbours make a
    passage part of a dense area. Output: ``labels``, ``unassigned`` (share) and
    ``seed_agreement``: the mean adjusted Rand index between these islands and the islands found
    the same way on each seed's own map, over passages assigned in both.
    """
    from sklearn.cluster import HDBSCAN
    from sklearn.metrics import adjusted_rand_score

    def fit(x: np.ndarray) -> np.ndarray:
        return HDBSCAN(min_cluster_size=min_cluster_size, min_samples=ISLAND_MIN_SAMPLES).fit_predict(x)

    labels = fit(consensus)
    scores = []
    for m in seed_maps:
        other = fit(m)
        both = (labels >= 0) & (other >= 0)
        if both.sum() > 1:
            scores.append(adjusted_rand_score(labels[both], other[both]))
    return {"labels": labels, "unassigned": round(float((labels < 0).mean()), 4),
            "seed_agreement": round(float(np.mean(scores)), 4) if scores else 0.0}


def get_mixing(labels: np.ndarray, groups: np.ndarray) -> dict[str, Any]:
    """How far clusters mix presidential and company speech. Pure.

    A cluster is mixed when presidential speech is between 10% and 90% of its passages.
    Unassigned passages (-1) are left out. Output: clusters, mixed clusters, the share of
    presidential passages and of call passages that sit in mixed clusters, and the share of all
    assigned passages in clusters where one kind of speech holds at least 90%.
    """
    kept = labels >= 0
    lab, grp = labels[kept], groups[kept]
    mixed, one_kind = [], 0
    for c in sorted(set(lab.tolist())):
        inside = grp[lab == c]
        pres = float((inside == "pres_speech").mean())
        if 0.1 <= pres <= 0.9:
            mixed.append(int(c))
        top = max(float((inside == g).mean()) for g in set(inside.tolist()))
        if top >= 0.9:
            one_kind += int(len(inside))
    in_mixed = np.isin(lab, mixed)
    is_pres = grp == "pres_speech"
    return {
        "clusters": len(set(lab.tolist())), "mixed_clusters": len(mixed),
        "presidential_passages_in_mixed": round(float(in_mixed[is_pres].mean()), 4) if is_pres.any() else 0.0,
        "call_passages_in_mixed": round(float(in_mixed[~is_pres].mean()), 4) if (~is_pres).any() else 0.0,
        "passages_in_one_kind_clusters": round(one_kind / max(len(lab), 1), 4),
    }


def get_placement(
    x_probe: np.ndarray, x_ref: np.ndarray, labels: np.ndarray, k: int, cutoff: float, chunk: int = 4096
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(cluster or -1, nearest-map similarity, share of the vote) for each probe row. Pure.

    The cluster is the one holding the largest similarity-weighted share of the ``k`` nearest map
    passages' votes. A probe stays unplaced (-1) only when its nearest map passage is less similar
    than ``cutoff``; there is no minimum vote share (REAP's earlier case studies assign every
    out-of-sample passage to its nearest cluster; docs/2026-11-23-case3-analysis-on-final-maps.md,
    "Placement: no half-vote rule"). The share is returned for reporting.
    """
    clusters, top1, share = np.empty(len(x_probe), dtype=int), np.empty(len(x_probe)), np.empty(len(x_probe))
    n_columns = int(labels.max()) + 2  # column 0 counts map passages outside every cluster (-1), so they cannot wrap round
    for i in range(0, len(x_probe), chunk):
        s = x_probe[i: i + chunk] @ x_ref.T
        idx = np.argsort(-s, axis=1)[:, :k]
        sim = np.take_along_axis(s, idx, axis=1)
        votes = np.zeros((len(idx), n_columns))
        for j in range(idx.shape[1]):
            np.add.at(votes, (np.arange(len(idx)), labels[idx[:, j]] + 1), np.clip(sim[:, j], 0, None))
        total = votes.sum(axis=1)
        win = np.where(total > 0, votes.argmax(axis=1) - 1, labels[idx[:, 0]])  # no positive mass: the nearest map passage decides
        win = np.where(win < 0, -3, win)  # -3: placed among unclustered map passages
        sh = np.divide(votes.max(axis=1), total, out=np.zeros(len(idx)), where=total > 0)
        placed = sim[:, 0] >= cutoff
        clusters[i: i + chunk] = np.where(placed, win, -1)
        top1[i: i + chunk] = sim[:, 0]
        share[i: i + chunk] = sh
    return clusters, top1, share
