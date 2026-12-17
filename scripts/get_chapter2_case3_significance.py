"""What the results mean for Chapter 2: the chapter's main points and how each result relates.

The case study of US presidents and S&P 500 companies produces tables, and the chapter draws
its narrative from them. This module keeps the link between the two in one validated file, so
that "what does this result mean for the chapter" and "what should change in the text" are
lookups and not a new reading of the draft.

The file (`docs/chapter2-case3-significance.json`) holds, for one named version of the chapter:
the chapter's main points in the chapter's own words; the sets of results that bear on it; and
one entry per result that says which points it bears on, how it relates to them, what it means
for the narrative, what it does not show, and the exact changes to the text that are proposed.
Every number in the file names the row of the committed table it comes from, `check` reads each
one again, and every number written in an entry's text must be one of its checked numbers.

Exports:
    Number, ChapterPoint, Change, ResultSet, ResultLink, Significance: the frozen data models.
    get_significance: read and validate the file.
    get_table_value: read one number from its committed table.
    get_mismatches: the numbers of the file that differ from their tables.
    get_unchecked_numbers: numbers written in an entry's text that are not among its numbers.
    get_file_sha256: SHA-256 of a file (tells whether the chapter changed since it was read).
    get_change_list: the proposed changes in the order of the chapter.
    get_markdown: the page a person reads, built from the file.
    set_markdown: write that page.
    main: command line (`show`, `changes`, `check`, `write`).

Side effects: `set_markdown` and the `write` command write one file. Nothing here runs a model,
draws a sample or fits a map.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import re
import tempfile
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator

ROOT = Path(__file__).resolve().parents[1]
FILE = ROOT / "docs" / "chapter2-case3-significance.json"
PAGE = ROOT / "docs" / "chapter2-case3-significance.md"

Relation = Literal["corrects", "supports", "extends", "refines", "qualifies", "limits"]
Priority = Literal["required", "recommended", "optional"]
Status = Literal["proposed", "accepted", "rejected", "applied", "no change"]
Unit = Literal["percent", "points", "count", "number", "per 1,000 passages"]
Action = Literal["replace", "insert after", "add"]

# Parts of the chapter in reading order. A change names one of them first.
SECTIONS: tuple[str, ...] = (
    "Abstract",
    "1",
    "2.1",
    "2.3",
    "3.1",
    "3.2",
    "3.3",
    "3.4",
    "3.5",
    "4",
    "4.1",
    "5",
    "Supplement 2.A",
    "Supplement 2.D",
)
UNIT_SUFFIX: dict[str, str] = {
    "percent": "%",
    "points": " points",
    "count": "",
    "number": "",
    "per 1,000 passages": " per 1,000 passages",
}
ACTION_WORDS: dict[str, str] = {
    "replace": "Replace the sentence that begins",
    "insert after": "Insert after the sentence that begins",
    "add": "Add",
}
# A number as written in text: digits with a decimal part, or digits grouped by commas.
WRITTEN_NUMBER = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+\.\d+")


class Number(BaseModel, frozen=True):
    """One number as the text would quote it, with the table row it comes from."""

    label: str = Field(..., min_length=1, description="What the number is, in words")
    value: float = Field(..., description="The number as the text would quote it")
    decimals: int = Field(..., ge=0, le=4, description="Decimals shown in the text")
    unit: Unit = Field(..., description="Unit of the quoted number")
    file: str = Field(..., min_length=1, description="Committed table, from the repository root")
    where: dict[str, str | list[str]] = Field(
        ..., description="Column and the value or values that select the row or rows"
    )
    column: str = Field(..., min_length=1, description="Column that holds the number")
    scale: float = Field(
        1.0, description="Factor from the stored value to the quoted one (100 for a share)"
    )
    rows: Literal["one", "sum", "count"] = Field(
        "one",
        description="'one': exactly one row must match; 'sum': add up the matching rows; "
        "'count': the number of matching rows",
    )


class ChapterPoint(BaseModel, frozen=True):
    """One main point of the chapter, in the chapter's own words."""

    id: str = Field(..., min_length=1, description="Short name used by the result entries")
    sections: list[str] = Field(..., min_length=1, description="Where the chapter makes it")
    point: str = Field(..., min_length=1, description="The point in one sentence")
    quote: str = Field(..., min_length=1, description="The chapter's own words")
    numbers: list[Number] = Field(default_factory=list, description="Numbers behind the point")


class Change(BaseModel, frozen=True):
    """One exact change to the text of the chapter."""

    section: str = Field(
        ..., min_length=1, description="A name from SECTIONS, then a comma and the place in it"
    )
    action: Action = Field(..., description="What to do there")
    find: str = Field("", description="Opening words of the sentence to replace or to follow")
    wording: str = Field(..., min_length=1, description="The proposed wording")

    @model_validator(mode="after")
    def _place_is_stated(self) -> Change:
        if self.section.split(",", 1)[0].strip() not in SECTIONS:
            raise ValueError(f"section '{self.section}' does not start with a name from SECTIONS")
        if self.action != "add" and not self.find:
            raise ValueError(f"a change that says '{self.action}' needs the words to find")
        return self


class ResultSet(BaseModel, frozen=True):
    """One set of results that bears on the chapter."""

    id: str = Field(..., min_length=1, description="Short name used by the result entries")
    name: str = Field(..., min_length=1, description="What the set is")
    folder: str = Field(..., min_length=1, description="Its folder, from the repository root")
    produced_on: str = Field(..., pattern=r"^\d{4}-\d{2}-\d{2}$", description="Date produced")


class ResultLink(BaseModel, frozen=True):
    """What one result means for the chapter."""

    id: str = Field(..., min_length=1, description="Short name of the result")
    result_set: str = Field(..., min_length=1, description="Id of the set it belongs to")
    points: list[str] = Field(..., min_length=1, description="Ids of the points it bears on")
    result: str = Field(..., min_length=1, description="What the tables show")
    numbers: list[Number] = Field(default_factory=list, description="Numbers of the result")
    other_numbers: list[str] = Field(
        default_factory=list,
        description="Numbers in the text that have no single table cell: stated and tested in "
        "the result folder's own README, or part of a unit such as 'per 1,000'",
    )
    relation: Relation = Field(..., description="How the result relates to those points")
    implication: str = Field(..., min_length=1, description="What it means for the narrative")
    changes: list[Change] = Field(default_factory=list, description="Exact changes to the text")
    priority: Priority | None = Field(None, description="Set when changes are listed")
    status: Status = Field(
        ...,
        description="'proposed' until the author decides; 'applied' when the chapter carries "
        "the result; 'no change' when nothing in the text follows from it",
    )
    does_not_show: list[str] = Field(
        default_factory=list,
        description="What the result does not show; the text must not claim it",
    )

    @model_validator(mode="after")
    def _changes_and_status_agree(self) -> ResultLink:
        if self.changes and (self.priority is None or self.status == "no change"):
            raise ValueError(f"result '{self.id}' lists changes: it needs a priority and a status")
        if not self.changes and (
            self.priority is not None or self.status not in ("applied", "no change")
        ):
            raise ValueError(
                f"result '{self.id}' lists no change: its status is 'applied' or 'no change' "
                "and it has no priority"
            )
        return self


class Significance(BaseModel, frozen=True):
    """The chapter's main points and what each result means for them."""

    schema_version: Literal[2] = Field(..., description="Version of this layout")
    case_study: str = Field(..., min_length=1, description="The case study covered")
    chapter_version: str = Field(..., min_length=1, description="Version of the chapter read")
    chapter_file: str = Field(..., min_length=1, description="The file read, within its project")
    chapter_sha256: str = Field(..., pattern=r"^[0-9a-f]{64}$", description="Its SHA-256")
    read_on: str = Field(..., pattern=r"^\d{4}-\d{2}-\d{2}$", description="Date it was read")
    in_short: str = Field(..., min_length=1, description="The significance in a few sentences")
    rule_for_changes: str = Field(
        ..., min_length=1, description="The author's rule for the changes that are proposed"
    )
    result_sets: list[ResultSet] = Field(..., min_length=1, description="The sets of results")
    points: list[ChapterPoint] = Field(..., min_length=1, description="The chapter's main points")
    links: list[ResultLink] = Field(..., min_length=1, description="One entry per result")
    unchanged: list[str] = Field(..., min_length=1, description="What the results do not change")
    not_entered: list[str] = Field(
        ..., description="Results behind the chapter that have no entry here yet"
    )

    @model_validator(mode="after")
    def _ids_are_unique_and_known(self) -> Significance:
        point_ids = [point.id for point in self.points]
        link_ids = [link.id for link in self.links]
        set_ids = [result_set.id for result_set in self.result_sets]
        for name, ids in (("point", point_ids), ("result", link_ids), ("result set", set_ids)):
            repeated = sorted({i for i in ids if ids.count(i) > 1})
            if repeated:
                raise ValueError(f"{name} ids are used twice: {repeated}")
        for link in self.links:
            unknown = sorted(set(link.points) - set(point_ids))
            if unknown:
                raise ValueError(f"result '{link.id}' names unknown points: {unknown}")
            if link.result_set not in set_ids:
                raise ValueError(f"result '{link.id}' names unknown set '{link.result_set}'")
        empty = sorted(set(set_ids) - {link.result_set for link in self.links})
        if empty:
            raise ValueError(f"result sets without an entry: {empty}")
        return self


def get_significance(path: Path = FILE) -> Significance:
    """Read and validate the file.

    Input: path of the JSON file. Output: the validated `Significance`. Raises
    `FileNotFoundError` when the file is missing and a validation error when it does not fit
    the models. No side effects.
    """
    if not path.is_file():
        raise FileNotFoundError(f"no significance file at {path}")
    return Significance.model_validate_json(path.read_text(encoding="utf-8"))


def get_table_value(number: Number, root: Path = ROOT) -> float:
    """Read one number from its committed table.

    Inputs: the `Number` and the repository root. Output: the stored value times `scale`
    ('one' and 'sum'), or the number of matching rows times `scale` ('count'). Raises when the
    table or a column is missing, when no row matches for 'one' or 'sum', or when `rows` is
    'one' and more than one row matches. No side effects.
    """
    path = root / number.file
    if not path.is_file():
        raise FileNotFoundError(f"{number.file} is not in the repository")
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        columns = list(reader.fieldnames or [])
        missing = [name for name in [*number.where, number.column] if name not in columns]
        if missing:
            raise KeyError(f"{number.file} has no column {missing}")
        cells = [row[number.column] for row in reader if _matches(row, number.where)]
    if number.rows == "count":
        return len(cells) * number.scale
    if not cells or (number.rows == "one" and len(cells) != 1):
        raise ValueError(
            f"'{number.label}': {len(cells)} rows of {number.file} match {number.where}"
        )
    return sum(float(cell) for cell in cells) * number.scale


def _matches(row: dict[str, str], where: dict[str, str | list[str]]) -> bool:
    for column, wanted in where.items():
        allowed = [wanted] if isinstance(wanted, str) else wanted
        if row[column] not in allowed:
            return False
    return True


def _numbers(significance: Significance) -> list[tuple[str, Number]]:
    owners: list[tuple[str, Number]] = []
    for point in significance.points:
        owners.extend((f"point '{point.id}'", number) for number in point.numbers)
    for link in significance.links:
        owners.extend((f"result '{link.id}'", number) for number in link.numbers)
    return owners


def get_mismatches(significance: Significance, root: Path = ROOT) -> list[str]:
    """List the numbers of the file that differ from their committed tables.

    Inputs: the `Significance` and the repository root. Output: one message per number that
    is off by more than half a unit of its last decimal shown (the file holds the number as
    the text quotes it; the table holds it in full). An empty list means every number agrees.
    Raises when a table, column or row is missing. No side effects.
    """
    messages: list[str] = []
    for owner, number in _numbers(significance):
        found = get_table_value(number, root)
        allowed = 0.5 * 10.0 ** (-number.decimals) + 1e-9
        if abs(found - number.value) > allowed:
            messages.append(
                f"{owner}, '{number.label}': the file says {number.value}, "
                f"{number.file} gives {found:.6g}"
            )
    return messages


def _written(number: Number) -> str:
    return f"{abs(number.value):.{number.decimals}f}"


def get_unchecked_numbers(significance: Significance) -> list[str]:
    """List numbers written in an entry's text that are not among its checked numbers.

    Input: the `Significance`. Output: one message per number, written with a decimal part or
    with commas, that appears in a result's text, in the wording of its changes or in what it
    does not show, and is neither one of the result's numbers, nor a number of a point it
    bears on, nor listed under `other_numbers`. Signs are ignored. An empty list means the
    text of every entry quotes only numbers that `get_mismatches` checks. No side effects.
    """
    points = {point.id: point for point in significance.points}
    messages: list[str] = []
    for link in significance.links:
        allowed = {_written(number) for number in link.numbers}
        for name in link.points:
            allowed |= {_written(number) for number in points[name].numbers}
        allowed |= {text.replace(",", "") for text in link.other_numbers}
        texts = [link.result, *[change.wording for change in link.changes], *link.does_not_show]
        for text in texts:
            for token in WRITTEN_NUMBER.findall(text):
                if token.replace(",", "") not in allowed:
                    messages.append(f"result '{link.id}': {token} is not one of its numbers")
    return messages


def get_file_sha256(path: Path) -> str:
    """SHA-256 of a file. Input: its path. Output: the hex digest. No side effects."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _shown(number: Number) -> str:
    return f"{number.value:,.{number.decimals}f}{UNIT_SUFFIX[number.unit]}"


def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def _number_lines(numbers: list[Number]) -> list[str]:
    return [f"- {number.label}: {_shown(number)} (`{number.file}`)" for number in numbers]


def _rank(change: Change) -> int:
    return SECTIONS.index(change.section.split(",", 1)[0].strip())


def _change_lines(change: Change) -> list[str]:
    place = f"**{change.section}.** {ACTION_WORDS[change.action]}"
    if change.find:
        place += f' "{change.find}"'
    return [f"{place}:", "", f"> {change.wording}", ""]


def get_change_list(significance: Significance) -> str:
    """The changes proposed for the chapter, in the order of the chapter.

    Input: the `Significance`. Output: markdown text with one numbered item per change of
    every result whose status is 'proposed' or 'accepted', each with its place, the words to
    find, the proposed wording, its priority and the result it comes from. No side effects.
    """
    open_changes = [
        (_rank(change), position, link, change)
        for position, link in enumerate(significance.links)
        if link.status in ("proposed", "accepted")
        for change in link.changes
    ]
    lines: list[str] = []
    for count, (_, _, link, change) in enumerate(sorted(open_changes, key=lambda c: c[:2]), 1):
        head, *rest = _change_lines(change)
        lines += [f"{count}. {head}", *[f"   {line}".rstrip() for line in rest]]
        lines += [f"   ({link.priority}; {link.status}; from `{link.id}`)", ""]
    return "\n".join(lines).rstrip("\n") + "\n"


def get_markdown(significance: Significance) -> str:
    """Build the page a person reads.

    Input: the `Significance`. Output: the page as markdown text, the same for the same
    input. No side effects.
    """
    s = significance
    points = {point.id: point for point in s.points}
    lines = [
        f"# What the results mean for Chapter 2: {s.case_study}",
        "",
        "Built from `docs/chapter2-case3-significance.json` by",
        "`python scripts/get_chapter2_case3_significance.py write`. Change the JSON file, not",
        "this page. `check` reads every number below from its committed table again.",
        "",
        f"Chapter read: {s.chapter_version} (`{s.chapter_file}`, SHA-256",
        f"`{s.chapter_sha256}`), on {s.read_on}.",
        "",
        "## In short",
        "",
        s.in_short,
        "",
        "## Changes proposed for the chapter",
        "",
        s.rule_for_changes,
        "",
        get_change_list(s).rstrip("\n"),
        "",
        "## What each result means",
        "",
    ]
    for result_set in s.result_sets:
        lines += [
            f"### {result_set.name} (`{result_set.folder}`, {result_set.produced_on})",
            "",
            "| Result | Where in the chapter | Relation | What it means | Status |",
            "|---|---|---|---|---|",
        ]
        for link in s.links:
            if link.result_set != result_set.id:
                continue
            places = sorted({place for name in link.points for place in points[name].sections})
            lines.append(
                f"| `{link.id}` | {_cell('; '.join(places))} | {link.relation} "
                f"| {_cell(link.implication)} | {link.status} |"
            )
        lines.append("")
    lines += ["## What does not change", ""]
    lines += [f"- {item}" for item in s.unchanged]
    lines += ["", "## The chapter's main points", ""]
    for point in s.points:
        lines += [
            f"### `{point.id}`",
            "",
            point.point,
            "",
            f"Where: {'; '.join(point.sections)}.",
            "",
            f"> {point.quote}",
            "",
        ]
        if point.numbers:
            lines += [*_number_lines(point.numbers), ""]
    lines += ["## Each result in full", ""]
    for link in s.links:
        lines += [
            f"### `{link.id}`",
            "",
            f"Bears on: {', '.join(f'`{name}`' for name in link.points)} ({link.relation}; "
            f"{link.status}).",
            "",
            link.result,
            "",
        ]
        if link.numbers:
            lines += [*_number_lines(link.numbers), ""]
        lines += [f"What it means: {link.implication}", ""]
        for change in link.changes:
            lines += _change_lines(change)
        if link.does_not_show:
            lines += ["What it does not show:", "", *[f"- {item}" for item in link.does_not_show]]
            lines.append("")
    if s.not_entered:
        lines += ["## Results behind the chapter with no entry yet", ""]
        lines += [f"- {item}" for item in s.not_entered]
    return "\n".join(lines).rstrip("\n") + "\n"


def set_markdown(significance: Significance, path: Path = PAGE) -> None:
    """Write the page next to the file.

    Inputs: the `Significance` and the target path. Side effect: writes the page to a
    temporary file in the same folder and renames it into place.
    """
    text = get_markdown(significance)
    handle, temporary = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    with os.fdopen(handle, "w", encoding="utf-8") as stream:
        stream.write(text)
    os.replace(temporary, path)


def main(argv: list[str] | None = None) -> int:
    """Command line.

    `show` prints the page and `changes` the proposed changes. `check` reads every number
    from its table again, looks for numbers in the text that are not checked and, with
    `--chapter PATH`, compares the chapter file with the version that was read; it exits with
    an error when anything differs. `write` runs the same checks and writes the page.
    """
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n", 1)[0])
    parser.add_argument("command", choices=["show", "changes", "check", "write"])
    parser.add_argument("--chapter", type=Path, help="the chapter file, to see if it changed")
    args = parser.parse_args(argv)
    significance = get_significance()
    if args.command == "show":
        print(get_markdown(significance), end="")
        return 0
    if args.command == "changes":
        print(get_change_list(significance), end="")
        return 0
    problems = get_mismatches(significance) + get_unchecked_numbers(significance)
    if args.chapter is not None and get_file_sha256(args.chapter) != significance.chapter_sha256:
        problems.append(
            f"the chapter file differs from {significance.chapter_version}: read it again "
            "and update the file"
        )
    if problems:
        raise SystemExit("\n".join(problems))
    if args.command == "write":
        set_markdown(significance)
        print(f"wrote {PAGE.relative_to(ROOT)}")
    else:
        print(f"{len(_numbers(significance))} numbers agree with their tables")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
