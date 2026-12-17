"""E6: the exploration breakdown as validated data, rendered to Markdown.

Findings are written by a person (or an inline model) after reading the E0
to E5 outputs, but kept as data: each one has a verdict, one sentence on
what was found, one sentence on what it means for the chapter, and the
artifact files that back its numbers. The Markdown summary and the overview
page are both rendered from the same validated file, so they cannot drift.

Items follow one template so they can be skimmed: the verdict comes first,
then a short title that names the thing found.

Exports: ``VERDICTS``, ``Finding``, ``FindingSet``, ``get_findings_markdown``.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Verdict = Literal["useful", "useful with limits", "not useful", "open question"]
VERDICTS: tuple[str, ...] = ("useful", "useful with limits", "not useful", "open question")
Area = Literal["method", "subject", "design"]


class Finding(BaseModel):
    """One finding of the exploration."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    finding_id: str = Field(..., pattern=r"^X\d{2}$", description="Id, e.g. 'X01'.")
    verdict: Verdict = Field(..., description="What the finding is worth to the chapter.")
    area: Area = Field(
        ..., description="'method' (about REAP), 'subject' (about the texts), 'design' (study)."
    )
    title: str = Field(..., min_length=3, max_length=80, description="Short name of the finding.")
    found: str = Field(..., min_length=10, description="One sentence: what the runs show.")
    means: str = Field(
        ..., min_length=10, description="One sentence: what it means for the chapter."
    )
    evidence: list[str] = Field(
        ..., min_length=1, description="Repository-relative artifact paths."
    )


class FindingSet(BaseModel):
    """Every finding of one exploration round."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    round_id: str = Field(..., description="Exploration round, e.g. 'E-2026-11-18'.")
    caveat: str = Field(..., min_length=10, description="What every finding shares as a limit.")
    findings: list[Finding] = Field(..., min_length=1, description="Findings in reading order.")

    @model_validator(mode="after")
    def _check_ids(self) -> FindingSet:
        ids = [f.finding_id for f in self.findings]
        if len(set(ids)) != len(ids):
            raise ValueError("finding ids repeat")
        if "—" in self.model_dump_json():
            raise ValueError("findings must not contain em dashes")
        return self


def get_findings_markdown(findings: FindingSet) -> str:
    """Render the findings as a skimmable Markdown summary, grouped by area. Pure."""
    lines = [
        "# Label exploration: what the runs show",
        "",
        f"EXPLORATORY ({findings.round_id}). {findings.caveat}",
        "",
        "Each item: the verdict first, then what was found, what it means for the chapter, and "
        "the files behind its numbers. Generated from `findings.json` by "
        "`scripts/run_label_exploration.py findings`; edit that file, not this one.",
        "",
    ]
    names = {
        "method": "About the method",
        "subject": "About the texts",
        "design": "About the study design",
    }
    for area in ("method", "subject", "design"):
        items = [f for f in findings.findings if f.area == area]
        if not items:
            continue
        lines += [f"## {names[area]}", ""]
        for f in items:
            lines += [
                f"- **{f.verdict.capitalize()}: {f.title}** ({f.finding_id}). {f.found} "
                f"*For the chapter:* {f.means} Evidence: "
                + ", ".join(f"`{e}`" for e in f.evidence)
                + ".",
            ]
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"
