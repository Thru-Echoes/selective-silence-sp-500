"""Our passage label sets for step PL of the call pilot: the codebook model and its review sheet.

The codebook holds several label sets (relevance, topic, direction facets),
each with values that carry a definition and inclusion and exclusion rules.
It is drafted, reviewed by Oliver, then frozen: the frozen file's SHA-256 is
recorded before any blind pass output is read.

Exports: ``LabelValue``, ``TopicFamily``, ``LabelSet``, ``Codebook``,
``get_codebook``, ``get_review_sheet``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class LabelValue(BaseModel):
    """One value of a label set."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    value_id: str = Field(..., min_length=1, description="Stable id used in every label record.")
    name: str = Field(..., min_length=1, description="Short readable name.")
    definition: str = Field(..., min_length=1, description="What the value means.")
    include: str = Field(..., min_length=1, description="What belongs here.")
    exclude: str = Field(..., min_length=1, description="What does not, and where it goes.")
    family: str | None = Field(default=None, description="Topic family id (topic set only).")


class TopicFamily(BaseModel):
    """A coarse grouping of topic values, so agreement can be read at two levels."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    family_id: str = Field(..., min_length=1, description="Family id.")
    name: str = Field(..., min_length=1, description="Readable name.")


class LabelSet(BaseModel):
    """One label set: a question and its mutually exclusive values."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    set_id: str = Field(..., min_length=1, description="Stable id.")
    name: str = Field(..., min_length=1, description="Readable name.")
    kind: Literal["single", "single_with_optional_second"] = Field(
        ..., description="One value per passage, or one plus an optional second."
    )
    question: str = Field(..., min_length=1, description="The question a coder answers.")
    applies_when: str | None = Field(default=None, description="Condition on another set.")
    values: list[LabelValue] = Field(..., min_length=2, description="The values.")
    families: list[TopicFamily] = Field(default_factory=list, description="Topic families.")

    @model_validator(mode="after")
    def _check(self) -> LabelSet:
        """Value ids unique; every family a value names exists."""
        ids = [v.value_id for v in self.values]
        if len(ids) != len(set(ids)):
            raise ValueError(f"duplicate value ids in {self.set_id}")
        fams = {f.family_id for f in self.families}
        missing = {v.family for v in self.values if v.family and v.family not in fams}
        if missing:
            raise ValueError(f"{self.set_id}: unknown families {sorted(missing)}")
        return self


class Codebook(BaseModel):
    """Our label sets for passages of presidential speech and earnings calls."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    codebook_id: str = Field(..., min_length=1, description="Version id.")
    status: str = Field(..., min_length=1, description="Draft or frozen, in words.")
    unit: str = Field(..., min_length=1, description="What one labelled unit is.")
    general_rules: list[str] = Field(..., min_length=1, description="Rules for every set.")
    sets: list[LabelSet] = Field(..., min_length=1, description="The label sets.")

    @model_validator(mode="after")
    def _check(self) -> Codebook:
        """Set ids unique."""
        ids = [s.set_id for s in self.sets]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate set ids")
        return self


def get_codebook(path: Path) -> Codebook:
    """Read and validate a codebook file; fails closed on any defect. Side effects: reads."""
    return Codebook.model_validate_json(path.read_text(encoding="utf-8"))


def get_review_sheet(book: Codebook) -> str:
    """A readable review sheet of the codebook, in Markdown. Pure."""
    out = [
        f"# Passage label sets: {book.codebook_id}",
        "",
        f"Status: {book.status}. Generated from the JSON file beside this one by",
        "`scripts/call_pilot/labels.py`; edit the JSON, not this sheet.",
        "",
        f"Unit: {book.unit}.",
        "",
        "Rules for every set:",
        "",
    ]
    out += [f"- {r}" for r in book.general_rules]
    for s in book.sets:
        out += ["", f"## {s.name} (`{s.set_id}`)", "", f"Question: {s.question}"]
        if s.applies_when:
            out += ["", f"Applies when: `{s.applies_when}`."]
        if s.kind == "single_with_optional_second":
            out += ["", "One main value, and an optional second value."]
        fam_name = {f.family_id: f.name for f in s.families}
        current = None
        for v in s.values:
            if v.family and v.family != current:
                current = v.family
                out += ["", f"### {fam_name[v.family]}"]
            out += [
                "",
                f"**{v.value_id}. {v.name}.** {v.definition}",
                f"Include: {v.include} Exclude: {v.exclude}",
            ]
    out += [
        "",
        "## For the review",
        "",
        "For each set and value: keep, rename, merge (with which), split, drop,",
        "or add a value. Topics come from the earlier crosswalk's concept groups;",
        "T09 is new for call language. In draft 2, deregulation (T11) was folded",
        "into T10 and political conflict (T12) became its own set, so that topics",
        "carry no direction or framing.",
        "",
    ]
    return "\n".join(out)
