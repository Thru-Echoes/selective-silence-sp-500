"""Edge-case selection for the second inline Claude pass (set ``claude_c2``).

The rules are fixed before any edge case is read (plan, step E1): equal
numbers of passages from each of five kinds, chosen by scores computed in
E2, with ties broken by a seeded hash so the choice is reproducible.

Kinds:

- ``near_miss_relevant``: keyword-excluded passages the embeddings rate as
  most likely about climate or energy;
- ``kept_off_topic``: keyword-kept presidential passages rated least likely;
- ``contested``: discovery passages the D4 codebooks split most;
- ``cross_source``: passages whose nearest neighbours mostly come from the
  other source (half corporate, half presidential);
- ``isolated``: keyword-kept passages farthest from their nearest neighbours.

Exports: ``EDGE_KINDS``, ``get_tie_key``, ``get_edge_selection``.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable

EDGE_KINDS = ("near_miss_relevant", "kept_off_topic", "contested", "cross_source", "isolated")


def get_tie_key(seed: int, passage_id: str) -> str:
    """Seeded tie-breaker for a passage. Pure."""
    return hashlib.sha256(f"{seed}:{passage_id}".encode()).hexdigest()


def _top(
    ids: list[str],
    score: Callable[[str], float],
    n: int,
    seed: int,
    taken: set[str],
    docs: set[str],
    doc_of: dict[str, str],
) -> list[str]:
    ranked = sorted(ids, key=lambda i: (-score(i), get_tie_key(seed, i)))
    out = []
    for pid in ranked:
        if pid in taken or doc_of[pid] in docs:
            continue
        out.append(pid)
        taken.add(pid)
        docs.add(doc_of[pid])
        if len(out) == n:
            break
    return out


def get_edge_selection(
    *,
    per_kind: int,
    seed: int,
    doc_of: dict[str, str],
    side_of: dict[str, str],
    near_miss_ids: list[str],
    kept_presidential_ids: list[str],
    kept_ids: list[str],
    relevance_score: dict[str, float],
    contested_ids: list[str],
    contest_score: dict[str, float],
    other_source_share: dict[str, float],
    isolation: dict[str, float],
) -> dict[str, list[str]]:
    """Pick ``per_kind`` passages of each kind, never repeating a passage or a document. Pure.

    ``relevance_score`` is the mean embedding relevance vote (higher = more
    likely relevant); ``contest_score`` is 1 minus the share of codebooks
    agreeing with the plurality group; ``other_source_share`` is the mean
    share of nearest neighbours from the other source; ``isolation`` is 1
    minus the mean similarity to the nearest neighbours.

    Raises
    ------
    ValueError : If some kind cannot be filled.
    """
    taken: set[str] = set()
    docs: set[str] = set()
    out: dict[str, list[str]] = {}
    out["near_miss_relevant"] = _top(
        near_miss_ids, lambda i: relevance_score[i], per_kind, seed, taken, docs, doc_of
    )
    out["kept_off_topic"] = _top(
        kept_presidential_ids, lambda i: -relevance_score[i], per_kind, seed, taken, docs, doc_of
    )
    out["contested"] = _top(
        contested_ids, lambda i: contest_score[i], per_kind, seed, taken, docs, doc_of
    )
    half = per_kind // 2
    corp = [i for i in kept_ids if side_of[i] == "corporate"]
    pres = [i for i in kept_ids if side_of[i] == "presidential"]
    out["cross_source"] = _top(
        corp, lambda i: other_source_share[i], half, seed, taken, docs, doc_of
    ) + _top(pres, lambda i: other_source_share[i], per_kind - half, seed, taken, docs, doc_of)
    out["isolated"] = _top(kept_ids, lambda i: isolation[i], per_kind, seed, taken, docs, doc_of)
    short = {k: len(v) for k, v in out.items() if len(v) < per_kind}
    if short:
        raise ValueError(f"edge kinds not filled: {short}")
    return out
