"""Reference labelings of the discovery sample, built from committed D2 and D4 artifacts.

Every comparison in exploration is made against these: where the passage
came from (source, administration), whether the keyword rule kept it,
whether the D2 coders judged it about climate or energy, and which D4
concept group most codebooks put it in.

Exports: ``RELEVANCE_PASSES``, ``get_relevance``, ``get_plurality_groups``,
``get_reference_partitions``.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from label_discovery.codebooks import OTHER, Codebook

from label_exploration.schemas import Partition, PassageSet

# The two straightforward D2 passes; a passage is off-topic when both judged
# its topic scope 'neither' (the rule used in the D2 coding summary).
RELEVANCE_PASSES = ("terra_straight_1", "sol_straight")


def get_relevance(codes: dict[str, dict[str, dict[str, Any]]]) -> dict[str, str]:
    """'relevant' or 'off_topic' per passage from the two straightforward D2 passes. Pure.

    Raises
    ------
    KeyError : If a pass or a passage code is missing.
    """
    a, b = (codes[p] for p in RELEVANCE_PASSES)
    if set(a) != set(b):
        raise KeyError("the two relevance passes code different passages")
    return {
        pid: "off_topic"
        if a[pid]["topic_scope"] == "neither" and b[pid]["topic_scope"] == "neither"
        else "relevant"
        for pid in a
    }


def get_plurality_groups(
    books: list[Codebook], category_groups: dict[tuple[str, str], str]
) -> dict[str, str]:
    """The D4 group most codebooks put each passage in ('Other' counts as a group). Pure.

    Ties go to the group id that sorts first, so the result is deterministic.
    """
    votes: dict[str, Counter[str]] = {}
    for book in books:
        for pid, category in book.assignments.items():
            group = OTHER if category == OTHER else category_groups[(book.codebook_id, category)]
            votes.setdefault(pid, Counter())[group] += 1
    return {
        pid: sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))[0][0] for pid, c in votes.items()
    }


def get_reference_partitions(
    discovery: PassageSet,
    relevance: dict[str, str],
    plurality: dict[str, str],
) -> list[Partition]:
    """Source, administration, keyword rule, relevance and D4 plurality group. Pure."""
    p = discovery.passages
    return [
        Partition(
            partition_id="ref/source",
            family="reference",
            labels={x.passage_id: x.side for x in p},
        ),
        Partition(
            partition_id="ref/administration",
            family="reference",
            labels={
                x.passage_id: x.stratum if x.side == "presidential" else "corporate" for x in p
            },
        ),
        Partition(
            partition_id="ref/keyword_kept",
            family="reference",
            labels={x.passage_id: "kept" if x.keyword_kept else "near_miss" for x in p},
        ),
        Partition(partition_id="ref/relevance", family="discovery", labels=dict(relevance)),
        Partition(
            partition_id="ref/d4_plurality",
            family="discovery",
            params={"tie_rule": "most codebooks, then first group id"},
            labels=dict(plurality),
        ),
    ]
