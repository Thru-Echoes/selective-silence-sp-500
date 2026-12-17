"""Comparisons across category systems, embeddings and references.

Pure functions. The central question they answer: which distinctions does
an embedding actually follow (subject, register, function, direction, source),
and do independently built category systems converge.

Exports: ``OUT_OF_SCOPE``, ``get_collapsed``, ``get_d4_concept_partition``,
``get_knn_purity``, ``get_sign_labels``, ``get_label_counts``.
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from label_exploration.align import Alignment
from label_exploration.schemas import CategorySystem, Partition
from label_exploration.structure import get_neighbour_index

OUT_OF_SCOPE = "OUT"


def get_collapsed(partition: Partition, alignment: Alignment) -> Partition:
    """Map every out-of-scope concept id to one shared label, so systems that split
    'not about climate or energy' differently still compare on the rest. Pure.
    """
    out = {c.concept_id for c in alignment.concepts if c.out_of_scope}
    return Partition(
        partition_id=partition.partition_id,
        family=partition.family,
        params={**partition.params, "out_of_scope_collapsed": True},
        labels={pid: OUT_OF_SCOPE if lab in out else lab for pid, lab in partition.labels.items()},
    )


def get_d4_concept_partition(plurality: Partition, alignment: Alignment) -> Partition:
    """The D4 plurality groups translated into shared concepts; 'Other' becomes out of scope.

    Pure. Raises ``KeyError`` when a D4 group has no concept.
    """
    concept_of = {m: c.concept_id for c in alignment.concepts for m in c.members}
    out = {c.concept_id for c in alignment.concepts if c.out_of_scope}
    labels = {}
    for pid, group in plurality.labels.items():
        if group == "Other":
            labels[pid] = OUT_OF_SCOPE
        else:
            concept = concept_of[f"D4::{group}"]
            labels[pid] = OUT_OF_SCOPE if concept in out else concept
    return Partition(
        partition_id="ref/d4_plurality/concept", family="discovery", params={}, labels=labels
    )


def get_knn_purity(matrix: np.ndarray, labels: list[str], k: int) -> tuple[float, float]:
    """Mean share of each passage's k nearest neighbours with the same label, and the share
    expected by chance (sum of squared label shares). Pure.

    Raises
    ------
    ValueError : With fewer than k + 1 passages.
    """
    if len(labels) <= k:
        raise ValueError(f"need more than {k} passages, got {len(labels)}")
    nbrs = get_neighbour_index(matrix, k)
    arr = np.asarray(labels)
    purity = float(np.mean(arr[nbrs] == arr[:, None]))
    n = len(labels)
    counts = np.asarray(list(Counter(labels).values()), dtype=float)
    # Chance for a neighbour drawn from the other n - 1 passages.
    chance = float(np.sum(counts * (counts - 1)) / (n * (n - 1)))
    return round(purity, 4), round(chance, 4)


def get_sign_labels(system: CategorySystem, dimension: str) -> dict[str, str]:
    """'+', '-' or '0' per passage on a signed dimension. Pure.

    Raises
    ------
    ValueError : If the dimension is not signed.
    """
    dim = next(d for d in system.dimensions if d.name == dimension)
    if dim.kind != "signed":
        raise ValueError(f"{dimension} is not a signed dimension")
    sign = {v.value: v.sign for v in dim.values}
    mark = {1: "+", -1: "-", 0: "0"}
    return {pid: mark[int(sign[lab.values[dimension]] or 0)] for pid, lab in system.labels.items()}


def get_label_counts(labels: dict[str, str], strata: dict[str, str]) -> dict[str, dict[str, int]]:
    """Counts of each label within each stratum. Pure."""
    out: dict[str, Counter[str]] = {}
    for pid, lab in labels.items():
        out.setdefault(strata[pid], Counter())[lab] += 1
    return {s: dict(sorted(c.items())) for s, c in sorted(out.items())}
