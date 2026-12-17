"""D5: example passages for the human review of the concept groups.

For each concept group from the D4 crosswalk, this module picks a handful of
discovery passages that show what the group means, plus one passage at its
edge, so a reviewer can decide whether to keep, merge, split, or drop it.

Everything here is computed from committed artifacts; no model is called.

Agreement. A codebook "covers" a passage when the passage is in its
assignments (each codebook covers one half of the sample; the inline Claude
codebooks cover only the inline subset). For a group and a passage, the
agreement is the share of the codebooks that contain the group and cover the
passage which assign the passage to one of the group's member categories.

Selection, per group:

- Candidates are keyword-kept passages with agreement above zero.
- Core examples: up to ``n_core``, highest agreement first. Ties are broken
  by a seeded shuffle. At most one passage per source document, and among
  passages with the same agreement, a stratum (administration or industry)
  not yet shown comes first. When both sources have candidates, the smaller
  source gets at least ``min_minority`` places (or all it has, if fewer).
- Contested example: the remaining candidate with the lowest agreement (ties
  by the same shuffle), when one exists. It shows where the group blurs.

For every example the sheet also lists where the other codebooks placed the
passage (group ids, or 'Other' for the residual bin), which is the evidence
for merge and split calls.

Exports: ``Example``, ``GroupReview``, ``get_group_members``,
``get_category_groups``, ``get_agreement``, ``get_placements``,
``get_group_review``, ``get_review_markdown``.
"""

from __future__ import annotations

import random
from collections import Counter
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from label_discovery.codebooks import OTHER, Codebook
from label_discovery.crosswalk import ConceptGroup


class Example(BaseModel):
    """One example passage chosen for a concept group."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    group_id: str = Field(..., description="Concept group the passage illustrates.")
    role: Literal["core", "contested"] = Field(
        ..., description="'core' shows the group's center; 'contested' shows its edge."
    )
    rank: int = Field(..., ge=1, description="Order within the group's examples.")
    passage_id: str = Field(..., description="Discovery passage id.")
    doc_id: str = Field(..., description="Source document id.")
    side: Literal["presidential", "corporate"] = Field(..., description="Source.")
    stratum: str = Field(..., description="Administration (presidential) or industry (corporate).")
    half: str = Field(..., description="Discovery half, A or B.")
    agreement: float = Field(..., ge=0, le=1, description="Share of covering codebooks agreeing.")
    n_agree: int = Field(..., ge=0, description="Covering codebooks assigning it to the group.")
    n_covering: int = Field(..., ge=1, description="Codebooks with the group covering it.")
    placements: dict[str, int] = Field(
        ...,
        description="Group id (or 'Other') to the number of covering codebooks that put the "
        "passage there; counts every codebook covering the passage, not only those with "
        "this group.",
    )
    source_label: str = Field(..., description="Company and year, or document type and date.")
    text: str = Field(..., description="Passage text, verbatim from the discovery sample.")


class GroupReview(BaseModel):
    """The review material for one concept group."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    group_id: str = Field(..., description="Concept group id.")
    name: str = Field(..., description="Group name from the alignment.")
    definition: str = Field(..., description="Group definition from the alignment.")
    members: list[str] = Field(..., description="Member categories '<codebook id>::<name>'.")
    n_candidates: dict[str, int] = Field(
        ..., description="Keyword-kept passages with agreement above zero, per source."
    )
    n_excluded_hits: int = Field(
        ..., ge=0, description="Keyword-excluded passages some codebook put in the group."
    )
    examples: list[Example] = Field(..., description="Core examples first, then the contested one.")


def get_group_members(group: ConceptGroup) -> dict[str, set[str]]:
    """Codebook id to the group's member category names in it. Pure."""
    members: dict[str, set[str]] = {}
    for member in group.members:
        codebook_id, name = member.split("::", 1)
        members.setdefault(codebook_id, set()).add(name)
    return members


def get_category_groups(groups: list[ConceptGroup]) -> dict[tuple[str, str], str]:
    """(codebook id, category name) to group id. Pure.

    Raises
    ------
    ValueError : If a category belongs to more than one group.
    """
    result: dict[tuple[str, str], str] = {}
    for group in groups:
        for codebook_id, names in get_group_members(group).items():
            for name in names:
                key = (codebook_id, name)
                if key in result:
                    raise ValueError(f"category {codebook_id}::{name} is in two groups")
                result[key] = group.group_id
    return result


def get_agreement(
    members: dict[str, set[str]], codebooks: dict[str, Codebook], passage_id: str
) -> tuple[int, int]:
    """(codebooks agreeing, codebooks covering) for one group and passage. Pure.

    Only codebooks that contain the group count; a codebook covers the
    passage when the passage is in its assignments.
    """
    n_agree = n_covering = 0
    for codebook_id, names in members.items():
        assignments = codebooks[codebook_id].assignments
        if passage_id in assignments:
            n_covering += 1
            n_agree += assignments[passage_id] in names
    return n_agree, n_covering


def get_placements(
    category_groups: dict[tuple[str, str], str],
    codebooks: dict[str, Codebook],
    passage_id: str,
) -> dict[str, int]:
    """Where every codebook covering the passage placed it, as group id (or 'Other') counts. Pure.

    Raises
    ------
    KeyError : If a codebook assigns the passage to a category no group holds.
    """
    counts: Counter[str] = Counter()
    for codebook_id, book in codebooks.items():
        category = book.assignments.get(passage_id)
        if category is None:
            continue
        counts[OTHER if category == OTHER else category_groups[(codebook_id, category)]] += 1
    return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))


def _get_source_label(passage: dict[str, Any]) -> str:
    """Short source description for a passage. Pure."""
    if passage["side"] == "corporate":
        return f"{passage['company_name']}, {passage['year']} report"
    return f"White House {passage['doc_type']}, {passage['doc_date']}"


def _get_stratum(passage: dict[str, Any]) -> str:
    """Administration for presidential passages, industry for corporate ones. Pure."""
    return passage["admin"] if passage["side"] == "presidential" else passage["industry"]


def _pick(
    candidates: list[tuple[float, float, str]],
    passages: dict[str, dict[str, Any]],
    k: int,
    used_docs: set[str],
) -> list[str]:
    """Greedy pick of up to k passage ids from (agreement, tie-break, id) candidates.

    Highest agreement first; one passage per document; among equal agreement,
    a stratum not yet picked comes first, then the tie-break. Mutates
    ``used_docs`` (the caller's set of documents already shown).
    """
    chosen: list[str] = []
    seen_strata: Counter[str] = Counter()
    pool = list(candidates)
    while pool and len(chosen) < k:
        pool = [c for c in pool if passages[c[2]]["doc_id"] not in used_docs]
        if not pool:
            break
        best = max(c[0] for c in pool)
        tier = [c for c in pool if c[0] == best]
        tier.sort(key=lambda c: (seen_strata[_get_stratum(passages[c[2]])], c[1]))
        pick = tier[0]
        chosen.append(pick[2])
        used_docs.add(passages[pick[2]]["doc_id"])
        seen_strata[_get_stratum(passages[pick[2]])] += 1
        pool.remove(pick)
    return chosen


def get_group_review(
    group: ConceptGroup,
    codebooks: dict[str, Codebook],
    category_groups: dict[tuple[str, str], str],
    sample: dict[str, dict[str, Any]],
    seed: int,
    n_core: int = 5,
    min_minority: int = 2,
) -> GroupReview:
    """Choose the core and contested examples for one group (rules in the module docstring).

    Inputs: the group; codebook id to codebook; the category-to-group map;
    passage id to its discovery-sample row; the tie-break seed; the number of
    core examples; the minimum places for the smaller source. Pure: the
    shuffle uses its own ``random.Random(f"{seed}:{group_id}")``.

    Raises
    ------
    KeyError : If a codebook in the group or a passage id is missing.
    """
    members = get_group_members(group)
    for codebook_id in members:
        if codebook_id not in codebooks:
            raise KeyError(f"group {group.group_id} names unknown codebook {codebook_id}")
    passages = {pid: row["passage"] for pid, row in sample.items()}
    order = sorted(passages)
    random.Random(f"{seed}:{group.group_id}").shuffle(order)
    tie = {pid: float(i) for i, pid in enumerate(order)}

    by_side: dict[str, list[tuple[float, float, str]]] = {"presidential": [], "corporate": []}
    scores: dict[str, tuple[int, int]] = {}
    n_excluded_hits = 0
    for pid in sorted(passages):
        n_agree, n_covering = get_agreement(members, codebooks, pid)
        if n_agree == 0:
            continue
        if sample[pid]["keyword_excluded"]:
            n_excluded_hits += 1
            continue
        scores[pid] = (n_agree, n_covering)
        by_side[passages[pid]["side"]].append((n_agree / n_covering, tie[pid], pid))

    sizes = {side: len(c) for side, c in by_side.items()}
    used_docs: set[str] = set()
    core: list[str] = []
    if sizes["presidential"] and sizes["corporate"]:
        minority = min(sizes, key=lambda s: (sizes[s], s))
        majority = "corporate" if minority == "presidential" else "presidential"
        core += _pick(by_side[minority], passages, min_minority, used_docs)
        core += _pick(by_side[majority], passages, n_core - len(core), used_docs)
        if len(core) < n_core:
            rest = [c for c in by_side[minority] if c[2] not in core]
            core += _pick(rest, passages, n_core - len(core), used_docs)
    else:
        side = "presidential" if sizes["presidential"] else "corporate"
        core += _pick(by_side[side], passages, n_core, used_docs)
    core.sort(key=lambda pid: (-scores[pid][0] / scores[pid][1], tie[pid]))

    remaining = [
        (n_agree / n_covering, tie[pid], pid)
        for pid, (n_agree, n_covering) in scores.items()
        if pid not in core and passages[pid]["doc_id"] not in used_docs
    ]
    contested = [min(remaining)[2]] if remaining else []

    examples = []
    for rank, (pid, role) in enumerate(
        [(p, "core") for p in core] + [(p, "contested") for p in contested], start=1
    ):
        passage = passages[pid]
        n_agree, n_covering = scores[pid]
        examples.append(
            Example(
                group_id=group.group_id,
                role=role,  # type: ignore[arg-type]
                rank=rank,
                passage_id=pid,
                doc_id=passage["doc_id"],
                side=passage["side"],
                stratum=_get_stratum(passage),
                half=sample[pid]["half"],
                agreement=round(n_agree / n_covering, 4),
                n_agree=n_agree,
                n_covering=n_covering,
                placements=get_placements(category_groups, codebooks, pid),
                source_label=_get_source_label(passage),
                text=passage["text"],
            )
        )
    return GroupReview(
        group_id=group.group_id,
        name=group.name,
        definition=group.definition,
        members=list(group.members),
        n_candidates=sizes,
        n_excluded_hits=n_excluded_hits,
        examples=examples,
    )


def get_review_markdown(
    reviews: list[GroupReview],
    stats: dict[str, dict[str, str]],
    names: dict[str, str],
    n_codebooks: int,
) -> str:
    """Render the review sheet as Markdown. Pure.

    ``stats`` maps group id to its row of ``concept_groups.csv`` (as strings);
    ``names`` maps group id to group name, used to spell out placements;
    ``n_codebooks`` is the number of candidate codebooks aligned.
    """
    lines = [
        "# D5 review sheet: example passages per concept group",
        "",
        "EXPLORATORY. Generated by `scripts/run_label_discovery.py examples` from the D4",
        "crosswalk and the D3 codebooks; see `bundle.json` in this folder for the inputs,",
        "the seed, and the code commit. Do not edit by hand; rerun the step instead.",
        "",
        "How to read it. *Agreement* is the share of the codebooks that contain the group",
        "and cover the passage which put the passage in the group. *Placed in* lists where",
        "every codebook covering the passage put it. Core examples show the group's",
        "center; the contested example shows its edge. For each group, decide: keep,",
        "merge (with which group), split, or drop.",
        "",
        "Two cautions. When a group has passages from both sources, the smaller source is",
        "given two core places even if the codebooks agree on them less, so a low agreement",
        "there is itself evidence that the group is weak on that side. For a group found in",
        "one codebook only, every agreement is 1.0 by construction and says nothing.",
        "",
    ]
    for review in reviews:
        row = stats[review.group_id]
        lines += [
            f"## {review.group_id} {review.name}",
            "",
            f"{review.definition}",
            "",
            f"- Stability: {row['stability']}; in {row['n_codebooks']} of {n_codebooks} "
            f"codebooks; models {row['models'].replace(';', ', ')}; "
            f"halves {row['halves'].replace(';', ', ')}",
            "- Deductive frames: "
            f"{row['deductive_frames'].replace(';', ', ') or 'none (emergent)'}",
            f"- Mean share: presidential {row['presidential_share_mean']}, "
            f"corporate {row['corporate_share_mean']}",
            f"- Candidate passages: presidential {review.n_candidates['presidential']}, "
            f"corporate {review.n_candidates['corporate']}; keyword-excluded passages placed "
            f"here: {review.n_excluded_hits}",
            f"- Member categories: {'; '.join(m.replace('::', ': ') for m in review.members)}",
            "",
            "Decision: keep / merge with ___ / split / drop. Notes:",
            "",
        ]
        if not review.examples:
            lines += ["No keyword-kept passage was placed in this group.", ""]
        for ex in review.examples:
            placed = ", ".join(
                f"{key} {names.get(key, key)} ({count})" for key, count in ex.placements.items()
            )
            lines += [
                f"### {ex.rank}. {ex.role}: {ex.source_label} ({ex.stratum})",
                "",
                f"`{ex.passage_id}`, half {ex.half}; agreement {ex.agreement} "
                f"({ex.n_agree} of {ex.n_covering}). Placed in: {placed}.",
                "",
                *[f"> {line}" if line else ">" for line in ex.text.splitlines()],
                "",
            ]
    return "\n".join(lines).rstrip() + "\n"
