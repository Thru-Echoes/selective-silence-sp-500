"""One alignment of every category system (and the D4 groups) into shared concepts.

A single model call sees only names and definitions, never passages: every
primary-dimension value of every system and every D4 concept group goes into
exactly one shared concept, and every secondary dimension goes into exactly
one facet type (for example direction, register, function). The result maps
each system's labels onto common concept ids, so systems built by different
lenses and coders can be compared passage by passage.

Exports: ``ALIGN_SYSTEM_PROMPT``, ``SharedConcept``, ``FacetType``,
``Alignment``, ``get_align_prompt``, ``get_align_format``,
``get_alignment_from_content``, ``get_concept_partition``.
"""

from __future__ import annotations

import json
from typing import Any

from label_discovery.crosswalk import ConceptGroup
from pydantic import BaseModel, ConfigDict, Field

from label_exploration.schemas import CategorySystem, Partition

ALIGN_SYSTEM_PROMPT = (
    "You are a qualitative methodologist comparing coding schemes that different coders built "
    "independently for the same kind of passages (public texts about climate, energy and related "
    "matters). Judge meaning, not wording: categories that would capture the same passages "
    "belong together even when named differently."
)


class SharedConcept(BaseModel):
    """Primary categories from different systems that share one meaning."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    concept_id: str = Field(..., description="Short id, e.g. 'K01'.")
    name: str = Field(..., description="Concept name.")
    definition: str = Field(..., description="One-sentence definition.")
    out_of_scope: bool = Field(..., description="True for not-about-climate-or-energy concepts.")
    members: list[str] = Field(..., min_length=1, description="Refs 'system::value' or 'D4::Gxx'.")


class FacetType(BaseModel):
    """Secondary dimensions from different systems that capture the same kind of distinction."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    facet_id: str = Field(..., description="Short id, e.g. 'F01'.")
    name: str = Field(..., description="Facet name, e.g. 'direction toward climate action'.")
    definition: str = Field(..., description="One-sentence definition.")
    members: list[str] = Field(..., min_length=1, description="Refs 'system::dimension'.")


class Alignment(BaseModel):
    """The alignment of every system into shared concepts and facet types."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    concepts: list[SharedConcept] = Field(..., description="Shared primary concepts.")
    facet_types: list[FacetType] = Field(..., description="Shared secondary facet types.")
    observations: list[str] = Field(..., description="What the aligner noticed.")


def get_align_prompt(systems: list[CategorySystem], groups: list[ConceptGroup]) -> str:
    """The alignment prompt: every system's dimensions and values, then the D4 groups. Pure."""
    parts = []
    for s in systems:
        lines = [f"System {s.system_id} (lens {s.lens})"]
        for d in s.dimensions:
            tag = "PRIMARY" if d.name == s.primary_dimension else "secondary"
            lines.append(f"  [{tag}] dimension {s.system_id}::{d.name} ({d.kind}): {d.description}")
            for v in d.values:
                sign = f" (sign {v.sign:+d})" if v.sign is not None else ""
                lines.append(f"    - {v.value}{sign}: {v.definition}")
        parts.append("\n".join(lines))
    d4 = "\n".join(f"  - D4::{g.group_id} {g.name}: {g.definition}" for g in groups)
    return (
        "Align these coding schemes.\n"
        "1. Put every PRIMARY value of every system, and every D4 group, into exactly one shared "
        "concept. Refer to a primary value as '<system id>::<value>' and to a D4 group as "
        "'D4::<group id>'. Mark concepts that mean 'not about climate or energy' as out of scope.\n"
        "2. Put every SECONDARY dimension into exactly one facet type, referred to as "
        "'<system id>::<dimension name>'.\n"
        "3. Add up to 10 observations about where the schemes agree, where they split the same "
        "material differently, and which distinctions only one scheme draws.\n\n"
        + "\n\n".join(parts)
        + f"\n\nD4 concept groups from earlier open coding:\n{d4}"
    )


def get_align_format() -> dict[str, Any]:
    """Strict JSON-schema response format for the alignment. Pure."""
    string = {"type": "string"}
    refs = {"type": "array", "items": string}
    concept = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "concept_id": string,
            "name": string,
            "definition": string,
            "out_of_scope": {"type": "boolean"},
            "members": refs,
        },
        "required": ["concept_id", "name", "definition", "out_of_scope", "members"],
    }
    facet = {
        "type": "object",
        "additionalProperties": False,
        "properties": {"facet_id": string, "name": string, "definition": string, "members": refs},
        "required": ["facet_id", "name", "definition", "members"],
    }
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "alignment",
            "strict": True,
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "concepts": {"type": "array", "items": concept},
                    "facet_types": {"type": "array", "items": facet},
                    "observations": {"type": "array", "items": string},
                },
                "required": ["concepts", "facet_types", "observations"],
            },
        },
    }


def get_alignment_from_content(
    content: str, systems: list[CategorySystem], groups: list[ConceptGroup]
) -> tuple[Alignment | None, list[str]]:
    """Parse and check an alignment: every primary value and D4 group exactly once, every
    secondary dimension exactly once, and no unknown reference. Pure.
    """
    try:
        alignment = Alignment.model_validate(json.loads(content))
    except (ValueError, TypeError) as exc:
        return None, [f"{type(exc).__name__}: {str(exc)[:300]}"]
    primary = {
        f"{s.system_id}::{v.value}"
        for s in systems
        for d in s.dimensions
        if d.name == s.primary_dimension
        for v in d.values
    } | {f"D4::{g.group_id}" for g in groups}
    secondary = {
        f"{s.system_id}::{d.name}"
        for s in systems
        for d in s.dimensions
        if d.name != s.primary_dimension
    }
    errors = []
    seen = [m for c in alignment.concepts for m in c.members]
    errors += [f"unknown concept member {m}" for m in sorted(set(seen) - primary)]
    errors += [
        f"concept member placed twice: {m}" for m in sorted({m for m in seen if seen.count(m) > 1})
    ]
    errors += [f"primary value not placed: {m}" for m in sorted(primary - set(seen))]
    seen_f = [m for f in alignment.facet_types for m in f.members]
    errors += [f"unknown facet member {m}" for m in sorted(set(seen_f) - secondary)]
    errors += [
        f"dimension placed twice: {m}" for m in sorted({m for m in seen_f if seen_f.count(m) > 1})
    ]
    errors += [f"secondary dimension not placed: {m}" for m in sorted(secondary - set(seen_f))]
    ids = [c.concept_id for c in alignment.concepts] + [f.facet_id for f in alignment.facet_types]
    if len(set(ids)) != len(ids):
        errors.append("concept or facet ids repeat")
    return (alignment if not errors else None), errors


def get_concept_partition(system: CategorySystem, alignment: Alignment) -> Partition:
    """A system's primary labels translated into shared concept ids. Pure.

    Raises
    ------
    KeyError : If a primary value has no concept.
    """
    concept_of = {m: c.concept_id for c in alignment.concepts for m in c.members}
    p = system.primary_dimension
    return Partition(
        partition_id=f"{system.system_id}/concept",
        family="reasoner",
        params={"coder": system.coder, "lens": system.lens, "mapped_to": "shared concepts"},
        labels={
            pid: concept_of[f"{system.system_id}::{lab.values[p]}"]
            for pid, lab in system.labels.items()
        },
    )
