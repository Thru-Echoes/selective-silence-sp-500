"""Projection of passages that did not form a speech map onto that map. EXPLORATORY.

A passage is projected from its nearest map passages in the encoder's space (cosine on unit
vectors, after each source's average vector is removed). Its cluster is their similarity-weighted
vote, and its position in the flat picture is the similarity-weighted average position of the
neighbours that sit in that cluster. A passage stays unplaced when its nearest map passage is too far or when no cluster holds half the
vote. The same procedure run on the map's own passages, each predicted from other documents
only, says how far the procedure can be trusted before anything new is projected.

Projection shows what a passage is close to. It does not show that the passage fits the
cluster's subject; that takes reading.

Exports: ``CLUSTER_KINDS``, ``SelfCheck``, ``get_hash_draw``, ``get_spread_draw``,
``get_projection``, ``get_self_check``, ``get_separation``, ``get_closeness``, ``get_thresholds``,
``get_passes``, ``get_cluster_kinds``, ``get_destinations``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field


CLUSTER_KINDS = ("presidents", "shared", "companies")
PRESIDENTIAL_SHARE = 0.9  # a cluster is presidential at or above this share of presidential map passages
COMPANY_SHARE = 0.1  # and a company cluster at or below this share


class SelfCheck(BaseModel):
    """How well the projection gives back the map's own clusters, each passage predicted from
    passages of other documents only."""

    model_config = ConfigDict(frozen=True)

    passages: int = Field(..., description="Map passages with a cluster.")
    placed: int = Field(..., description="Passages the procedure placed rather than left unplaced.")
    right: int = Field(..., description="Placed passages that came back in their own cluster.")
    share_placed: float = Field(..., description="placed / passages.")
    right_among_placed: float = Field(..., description="right / placed.")
    right_of_all: float = Field(..., description="right / passages; an unplaced passage counts as not right.")


def get_hash_draw(frame: pd.DataFrame, n: int, hashes: pd.Series) -> pd.DataFrame:
    """The ``n`` rows of ``frame`` with the smallest hash, in hash order. Pure.

    ``hashes`` holds one value in [0, 1) per row, in the row order of ``frame``.
    """
    order = np.argsort(hashes.to_numpy(), kind="stable")[:n]
    return pd.DataFrame(frame.iloc[order]).reset_index(drop=True)


def get_spread_draw(frame: pd.DataFrame, n: int, hashes: pd.Series) -> pd.DataFrame:
    """``n`` rows spread over documents and owners: one passage per document first, the owners
    taking turns, then a second passage per document in the same order, and so on. Pure.

    ``frame`` needs ``parent`` (the document) and ``owner``; ``hashes`` holds one value in [0, 1)
    per row, in the row order of ``frame``. Within a document, passages are taken in hash order;
    a document's place in line is its smallest hash; an owner's documents are taken in that order.
    """
    df = frame.reset_index(drop=True).copy()
    df["_h"] = hashes.to_numpy()
    df["_round"] = df.groupby("parent")["_h"].rank(method="first")
    df["_doc"] = df.groupby("parent")["_h"].transform("min")
    df["_turn"] = df.groupby("owner")["_doc"].rank(method="dense")
    df = df.sort_values(["_round", "_turn", "_doc", "_h"], kind="stable").head(n)
    return pd.DataFrame(df.drop(columns=["_h", "_round", "_doc", "_turn"])).reset_index(drop=True)


UNCLUSTERED = -3  # placed, but among map passages that belong to no cluster (HDBSCAN noise)


def _get_from_similarity(s: np.ndarray, labels: np.ndarray, coords: np.ndarray, k: int, cutoff: float) -> tuple[np.ndarray, ...]:
    """(cluster, nearest similarity, vote share, flat position) from a similarity matrix of probes
    (rows) against map passages (columns). Cluster is -1 when unplaced and ``UNCLUSTERED`` (-3)
    when map passages in no cluster (label -1) win the vote. Pure."""
    idx = np.argsort(-s, axis=1)[:, :k]
    sim = np.take_along_axis(s, idx, axis=1)
    weight = np.clip(sim, 0, None)
    rows = np.arange(len(idx))
    # Votes are counted in columns shifted by one, so a map passage outside every cluster (-1, as
    # HDBSCAN leaves some) votes for its own column 0 instead of wrapping round to the last cluster.
    # A probe that wins that vote sits among unclustered map passages and gets UNCLUSTERED.
    votes = np.zeros((len(idx), int(labels.max()) + 2))
    for j in range(idx.shape[1]):
        np.add.at(votes, (rows, labels[idx[:, j]] + 1), weight[:, j])
    total = votes.sum(axis=1)
    share = np.divide(votes.max(axis=1), total, out=np.zeros(len(idx)), where=total > 0)
    placed = sim[:, 0] >= cutoff  # no minimum vote share (see speech_map.get_placement)
    win = votes.argmax(axis=1) - 1
    # With no positive vote mass (every neighbour similarity at or below 0) the nearest map passage decides.
    win = np.where(total > 0, win, labels[idx[:, 0]])
    cluster = np.where(placed, np.where(win < 0, UNCLUSTERED, win), -1)
    # a placed passage is drawn among the neighbours of its winning label (raw map label, so an
    # unclustered winner uses the unclustered neighbours); an unplaced one among all of them
    counted = np.where(placed[:, None], weight * (labels[idx] == win[:, None]), weight)
    mass = counted.sum(axis=1, keepdims=True)
    w = np.where(mass > 0, counted / np.where(mass > 0, mass, 1.0), 1.0 / idx.shape[1])
    xy = (coords[idx] * w[:, :, None]).sum(axis=1)
    return cluster, sim[:, 0], share, xy


def get_projection(
    x_probe: np.ndarray, x_ref: np.ndarray, labels: np.ndarray, coords: np.ndarray, k: int, cutoff: float, chunk: int = 4096
) -> pd.DataFrame:
    """Project probe passages onto a map. Pure.

    Inputs: unit vectors of the probes and of the map passages, the map passages' clusters (all
    0 or above), their positions in the flat picture, the vote size ``k`` and the cutoff on the
    nearest map similarity. Output, one row per probe: ``cluster`` (-1 when unplaced),
    ``nearest_similarity``, ``vote_share``, and ``x``, ``y``: for a placed passage the
    similarity-weighted average position of those of its ``k`` nearest map passages that sit in
    its cluster, so that it is drawn where its cluster is; for an unplaced passage the same
    average over all ``k`` (a plain average when no neighbour has a positive similarity). The
    cluster rule is the one of ``speech_map.get_placement``.
    """
    parts = [_get_from_similarity(x_probe[i: i + chunk] @ x_ref.T, labels, coords, k, cutoff) for i in range(0, len(x_probe), chunk)]
    if not parts:
        return pd.DataFrame({"cluster": [], "nearest_similarity": [], "vote_share": [], "x": [], "y": []})
    cluster, top1, share, xy = (np.concatenate([p[i] for p in parts]) for i in range(4))
    return pd.DataFrame({"cluster": cluster.astype(int), "nearest_similarity": top1, "vote_share": share, "x": xy[:, 0], "y": xy[:, 1]})


def get_self_check(x_ref: np.ndarray, parents: np.ndarray, labels: np.ndarray, coords: np.ndarray, k: int, cutoff: float) -> SelfCheck:
    """Run the projection on the map's own passages, each from other documents only. Pure.

    ``parents`` names each map passage's document; passages of the same document never vote for
    one another.
    """
    s = (x_ref @ x_ref.T).astype(np.float64)
    s[parents[:, None] == parents[None, :]] = -np.inf
    cluster, _, _, _ = _get_from_similarity(s, labels, coords, k, cutoff)
    placed = cluster >= 0
    right = placed & (cluster == labels)
    n, n_placed, n_right = int(len(labels)), int(placed.sum()), int(right.sum())
    return SelfCheck(passages=n, placed=n_placed, right=n_right, share_placed=round(n_placed / max(n, 1), 4),
                     right_among_placed=round(n_right / max(n_placed, 1), 4), right_of_all=round(n_right / max(n, 1), 4))


def get_separation(on_subject: np.ndarray, off_subject: np.ndarray) -> float:
    """How well a score tells on-subject from off-subject passages: the chance that a random
    on-subject passage scores above a random off-subject one, ties counting half (the area under
    the ROC curve). 0.5 is no better than chance, 1.0 is perfect. Pure. Raises ValueError on an
    empty input."""
    if not len(on_subject) or not len(off_subject):
        raise ValueError("both sets need at least one passage")
    ranks = pd.Series(np.concatenate([on_subject, off_subject])).rank().to_numpy()
    n_on, n_off = len(on_subject), len(off_subject)
    return float((ranks[:n_on].sum() - n_on * (n_on + 1) / 2) / (n_on * n_off))


def get_closeness(x_probe: np.ndarray, parents_probe: np.ndarray, x_ref: np.ndarray, parents_ref: np.ndarray, nearest: int = 5,
                  chunk: int = 4096) -> np.ndarray:
    """Each probe's closeness to a reference set: its mean similarity to the ``nearest`` nearest
    reference passages that come from other documents. Pure.

    ``parents_probe`` and ``parents_ref`` name each passage's document; a reference passage of the
    probe's own document never counts. Raises ValueError when the reference holds fewer than
    ``nearest`` passages.
    """
    if len(x_ref) < nearest:
        raise ValueError("the reference holds fewer passages than are averaged")
    codes = {p: i for i, p in enumerate(dict.fromkeys([*parents_ref.tolist(), *parents_probe.tolist()]))}
    ref = np.array([codes[p] for p in parents_ref.tolist()])
    probe = np.array([codes[p] for p in parents_probe.tolist()])
    out = np.empty(len(x_probe))
    for i in range(0, len(x_probe), chunk):
        s = (x_probe[i: i + chunk] @ x_ref.T).astype(np.float64)
        s[probe[i: i + chunk, None] == ref[None, :]] = -np.inf
        top = np.partition(s, -nearest, axis=1)[:, -nearest:]
        out[i: i + chunk] = np.where(np.isfinite(top), top, np.nan).mean(axis=1)
    return out


def get_thresholds(margin: np.ndarray, groups: np.ndarray, reject_share: float) -> dict[str, float]:
    """Per source, the margin that ``reject_share`` of that source's control passages stay at or
    below. Pure. ``margin`` is closeness to the map minus closeness to the background for the
    control passages, ``groups`` their source."""
    return {str(g): float(np.quantile(margin[groups == g], reject_share)) for g in sorted(set(groups.tolist()))}


def get_passes(margin: np.ndarray, groups: np.ndarray, thresholds: dict[str, float]) -> np.ndarray:
    """Whether each passage is closer to the map than to the background by more than its source's
    threshold. Pure. Raises KeyError for a source without a threshold."""
    limit = np.array([thresholds[str(g)] for g in groups.tolist()])
    return margin > limit


def get_cluster_kinds(labels: np.ndarray, groups: np.ndarray) -> dict[int, str]:
    """Whose cluster each cluster is, from the map passages alone. Pure.

    'presidents' when presidential speech is at least 90% of the cluster's map passages,
    'companies' when it is at most 10%, 'shared' otherwise. Unassigned passages (-1) are left out.
    """
    out: dict[int, str] = {}
    for c in sorted(set(labels[labels >= 0].tolist())):
        share = float((groups[labels == c] == "pres_speech").mean())
        out[int(c)] = "presidents" if share >= PRESIDENTIAL_SHARE else "companies" if share <= COMPANY_SHARE else "shared"
    return out


def get_destinations(cluster: np.ndarray, nearest: np.ndarray, cutoff: float, kinds: dict[int, str], top: int = 5) -> dict[str, Any]:
    """Where a set of projected passages went. Pure.

    Output: passages, placed, the two reasons for staying unplaced (no close match; a close
    match left unplaced by another test, in the placement the background comparison), the number landing in presidential, shared and
    company clusters, and the ``top`` largest destination clusters as (cluster, kind, passages).
    """
    n = int(len(cluster))
    placed = cluster >= 0
    far = nearest < cutoff
    counts = pd.Series(cluster[placed]).value_counts()
    by_kind = {kind: int(sum(v for c, v in counts.items() if kinds[int(str(c))] == kind)) for kind in CLUSTER_KINDS}
    return {
        "passages": n, "placed": int(placed.sum()), "share_placed": round(int(placed.sum()) / max(n, 1), 4),
        "unplaced_no_close_match": int(far.sum()), "unplaced_other_test": int((~far & ~placed).sum()),
        "to_cluster_kind": by_kind,
        "largest_destinations": [{"cluster": int(str(c)), "kind": kinds[int(str(c))], "passages": int(v)} for c, v in counts.head(top).items()],
    }
