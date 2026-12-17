"""Passages for exploration: the sealed reserve, passage sets, and blind views.

The reserve split comes first: every pool document is assigned to *explore*
or *reserve* by hashing its id, so later citable samples can be drawn from
passages no exploration step has seen. Every set builder here refuses
reserve passages.

Exports: ``RESERVE_RULE_ID``, ``RESERVE_SALT``, ``get_passage_from_row``,
``get_reserve_value``, ``get_reserve_split``, ``check_explore_only``,
``get_discovery_set``, ``get_wide_set``, ``get_stratified_set``,
``get_blind_view``, ``get_set_from_ids``.
"""

from __future__ import annotations

import hashlib
import random
from collections import Counter, defaultdict
from collections.abc import Iterable
from typing import Any

from label_exploration.schemas import ExplorationPassage, PassageSet, ReserveSplit

RESERVE_RULE_ID = "cp-reserve-v1"
RESERVE_SALT = "cp-reserve-v1"


def get_passage_from_row(row: dict[str, Any], keyword_kept: bool) -> ExplorationPassage:
    """Build an ``ExplorationPassage`` from a pool or near-miss row. Pure.

    Raises
    ------
    KeyError : If a required field is missing.
    """
    side = row["side"]
    return ExplorationPassage(
        passage_id=row["passage_id"],
        doc_id=row["doc_id"],
        side=side,
        stratum=row["admin"] if side == "presidential" else row["industry"],
        keyword_kept=keyword_kept,
        keywords=list(row["keywords"]),
        text=row["text"],
        text_sha256=row["text_sha256"],
    )


def get_reserve_value(salt: str, doc_id: str) -> float:
    """Position of a document in [0, 1) from SHA-256 of ``salt:doc_id``. Pure."""
    digest = hashlib.sha256(f"{salt}:{doc_id}".encode()).hexdigest()
    return int(digest[:8], 16) / 2**32


def _stratum_key(p: ExplorationPassage) -> str:
    return p.stratum if p.side == "presidential" else "corporate"


def get_reserve_split(
    passages: Iterable[ExplorationPassage],
    discovery_doc_ids: set[str],
    salt: str = RESERVE_SALT,
    reserve_fraction: float = 0.5,
) -> ReserveSplit:
    """Split every document of the given passages into explore and reserve. Pure.

    A document goes to the reserve when ``get_reserve_value`` is below
    ``reserve_fraction``, unless the discovery sample already uses it (then
    it is forced to explore). Counts are per stratum (administration, or
    'corporate'), for kept and near-miss passages separately.
    """
    passages = list(passages)
    docs = sorted({p.doc_id for p in passages})
    forced = sorted(
        d for d in docs if d in discovery_doc_ids and get_reserve_value(salt, d) < reserve_fraction
    )
    reserve = sorted(
        d
        for d in docs
        if get_reserve_value(salt, d) < reserve_fraction and d not in discovery_doc_ids
    )
    reserve_set = set(reserve)
    counts: dict[str, dict[str, int]] = defaultdict(lambda: Counter())  # type: ignore[assignment]
    seen_docs: dict[str, set[tuple[str, str]]] = defaultdict(set)
    for p in passages:
        where = "reserve" if p.doc_id in reserve_set else "explore"
        kind = "kept" if p.keyword_kept else "near_miss"
        key = _stratum_key(p)
        counts[key][f"{where}_{kind}_passages"] += 1
        seen_docs[key].add((where, p.doc_id))
    for key, pairs in seen_docs.items():
        for where in ("explore", "reserve"):
            counts[key][f"{where}_documents"] = sum(1 for w, _ in pairs if w == where)
    return ReserveSplit(
        rule_id=RESERVE_RULE_ID,
        salt=salt,
        reserve_fraction=reserve_fraction,
        explore_doc_ids=[d for d in docs if d not in reserve_set],
        reserve_doc_ids=reserve,
        forced_explore_doc_ids=forced,
        counts={k: dict(sorted(v.items())) for k, v in sorted(counts.items())},
    )


def check_explore_only(passages: Iterable[ExplorationPassage], split: ReserveSplit) -> None:
    """Fail when any passage belongs to a reserve document. Pure.

    Raises
    ------
    ValueError : Naming up to five offending passages.
    """
    reserve = set(split.reserve_doc_ids)
    bad = [p.passage_id for p in passages if p.doc_id in reserve]
    if bad:
        raise ValueError(f"{len(bad)} reserve passages in an exploration set, e.g. {bad[:5]}")


def get_discovery_set(sample_rows: list[dict[str, Any]]) -> PassageSet:
    """The D1 discovery sample as a passage set, in its stored order. Pure."""
    return PassageSet(
        set_id="discovery",
        description="The 450-passage D1 discovery sample (halves A and B, keyword-kept and "
        "near-miss passages).",
        passages=[
            get_passage_from_row(r["passage"], keyword_kept=not r["keyword_excluded"])
            for r in sample_rows
        ],
    )


def get_wide_set(
    kept: list[ExplorationPassage],
    near_miss: list[ExplorationPassage],
    split: ReserveSplit,
    n_presidential_near_miss: int,
    seed: int,
) -> PassageSet:
    """Every explore-side kept passage, every explore-side corporate near-miss passage,
    and a seeded random sample of explore-side presidential near-miss passages. Pure.
    """
    explore = set(split.explore_doc_ids)
    kept_e = [p for p in kept if p.doc_id in explore]
    corp_nm = [p for p in near_miss if p.doc_id in explore and p.side == "corporate"]
    pres_nm = sorted(
        (p for p in near_miss if p.doc_id in explore and p.side == "presidential"),
        key=lambda p: p.passage_id,
    )
    rng = random.Random(seed)
    chosen = rng.sample(pres_nm, min(n_presidential_near_miss, len(pres_nm)))
    passages = sorted(kept_e + corp_nm + chosen, key=lambda p: p.passage_id)
    check_explore_only(passages, split)
    return PassageSet(
        set_id="wide",
        description=f"Explore-side keyword-kept passages, explore-side corporate near-miss "
        f"passages, and {len(chosen)} explore-side presidential near-miss passages "
        f"(seed {seed}).",
        passages=passages,
        seed=seed,
    )


def get_stratified_set(
    set_id: str,
    candidates: list[ExplorationPassage],
    per_stratum: dict[str, int],
    seed: int,
    exclude_ids: set[str],
    split: ReserveSplit,
    description: str,
) -> PassageSet:
    """A seeded sample with a fixed count per stratum key (administration or 'corporate').

    Candidates are sorted by passage id before sampling, so the result depends
    only on the inputs and the seed; at most one passage per document is taken
    per stratum. Pure.

    Raises
    ------
    ValueError : If a stratum has too few candidates.
    """
    rng = random.Random(seed)
    explore = set(split.explore_doc_ids)
    chosen: list[ExplorationPassage] = []
    for key, n in sorted(per_stratum.items()):
        pool = sorted(
            (
                p
                for p in candidates
                if _stratum_key(p) == key
                and p.doc_id in explore
                and p.passage_id not in exclude_ids
            ),
            key=lambda p: p.passage_id,
        )
        rng.shuffle(pool)
        picked: list[ExplorationPassage] = []
        docs: set[str] = set()
        for p in pool:
            if p.doc_id not in docs:
                picked.append(p)
                docs.add(p.doc_id)
            if len(picked) == n:
                break
        if len(picked) < n:
            raise ValueError(f"stratum {key} has only {len(picked)} usable passages, needs {n}")
        chosen.extend(picked)
    check_explore_only(chosen, split)
    return PassageSet(set_id=set_id, description=description, passages=chosen, seed=seed)


def get_set_from_ids(
    set_id: str,
    ids: list[str],
    by_id: dict[str, ExplorationPassage],
    description: str,
    seed: int | None,
) -> PassageSet:
    """A passage set from an ordered id list. Pure. Raises ``KeyError`` on an unknown id."""
    return PassageSet(
        set_id=set_id, description=description, passages=[by_id[i] for i in ids], seed=seed
    )


def get_blind_view(
    passages: list[ExplorationPassage], seed: int, prefix: str = "p"
) -> tuple[list[dict[str, str]], dict[str, str]]:
    """Shuffle passages and give them neutral ids, keeping only the text. Pure.

    Returns the blind rows ``[{"id", "text"}]`` and the map from neutral id to
    passage id. Nothing but the text reaches the coder: no source, date,
    company, keyword, or position in the original set.
    """
    order = sorted(passages, key=lambda p: p.passage_id)
    random.Random(seed).shuffle(order)
    width = len(str(len(order)))
    rows, blind_map = [], {}
    for i, p in enumerate(order, start=1):
        neutral = f"{prefix}{i:0{width}d}"
        rows.append({"id": neutral, "text": p.text})
        blind_map[neutral] = p.passage_id
    return rows, blind_map
