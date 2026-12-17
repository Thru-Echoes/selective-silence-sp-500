"""Tests of the file that says what the results mean for Chapter 2
(scripts/get_chapter2_case3_significance.py): each function on a made-up case, and the
committed file against the committed tables, the result folders and the committed page."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import get_chapter2_case3_significance as sg  # noqa: E402

TABLE = "group,kind,share,n\na,x,0.125,3\na,y,0.25,4\nb,x,0.5,5\n"


def _root(tmp_path: Path) -> Path:
    (tmp_path / "t.csv").write_text(TABLE, encoding="utf-8")
    return tmp_path


def _number(**changes: object) -> sg.Number:
    base: dict[str, object] = {
        "label": "share of group a, kind x",
        "value": 12.5,
        "decimals": 1,
        "unit": "percent",
        "file": "t.csv",
        "where": {"group": "a", "kind": "x"},
        "column": "share",
        "scale": 100.0,
    }
    return sg.Number.model_validate({**base, **changes})


def _change(**changes: object) -> dict[str, object]:
    base: dict[str, object] = {
        "section": "3.1, first paragraph",
        "action": "insert after",
        "find": "The first words",
        "wording": "A new sentence.",
    }
    return {**base, **changes}


def _link(**changes: object) -> dict[str, object]:
    base: dict[str, object] = {
        "id": "r1",
        "result_set": "s1",
        "points": ["p1"],
        "result": "A result.",
        "relation": "supports",
        "implication": "It holds.",
        "status": "no change",
        "does_not_show": ["Something else."],
    }
    return {**base, **changes}


def _file(numbers: list[sg.Number], links: list[dict[str, object]]) -> dict[str, object]:
    return {
        "schema_version": 2,
        "case_study": "a made-up case",
        "chapter_version": "version 1",
        "chapter_file": "a made-up file",
        "chapter_sha256": "0" * 64,
        "read_on": "2026-01-01",
        "in_short": "Nothing changes.",
        "rule_for_changes": "State it plainly.",
        "result_sets": [
            {
                "id": "s1",
                "name": "A made-up set",
                "folder": "results/made_up",
                "produced_on": "2026-01-01",
            }
        ],
        "points": [
            {
                "id": "p1",
                "sections": ["1"],
                "point": "A point.",
                "quote": "Its words.",
                "numbers": [number.model_dump() for number in numbers],
            }
        ],
        "links": links,
        "unchanged": ["Everything."],
        "not_entered": ["An older result."],
    }


def _significance(
    numbers: list[sg.Number] | None = None, links: list[dict[str, object]] | None = None
) -> sg.Significance:
    return sg.Significance.model_validate(_file(numbers or [], links or [_link()]))


# Each function on a made-up case


def test_table_value_reads_one_row(tmp_path: Path) -> None:
    assert sg.get_table_value(_number(), _root(tmp_path)) == pytest.approx(12.5)


def test_table_value_adds_up_or_counts_rows(tmp_path: Path) -> None:
    root = _root(tmp_path)
    total = {"column": "n", "scale": 1.0, "unit": "count", "decimals": 0, "rows": "sum"}
    assert sg.get_table_value(_number(where={"group": "a"}, **total), root) == 7
    assert sg.get_table_value(_number(where={}, **total), root) == 12
    assert sg.get_table_value(_number(where={"kind": ["x", "y"]}, **total), root) == 12
    assert sg.get_table_value(_number(where={"kind": ["x"]}, **total), root) == 8
    rows = {**total, "rows": "count"}
    assert sg.get_table_value(_number(where={"kind": "x"}, **rows), root) == 2
    assert sg.get_table_value(_number(where={}, **rows), root) == 3
    assert sg.get_table_value(_number(where={"kind": "z"}, **rows), root) == 0


def test_table_value_stops_when_the_rows_are_not_as_stated(tmp_path: Path) -> None:
    root = _root(tmp_path)
    with pytest.raises(ValueError, match="2 rows"):
        sg.get_table_value(_number(where={"group": "a"}), root)
    with pytest.raises(ValueError, match="0 rows"):
        sg.get_table_value(_number(where={"group": "c"}), root)
    with pytest.raises(ValueError, match="0 rows"):
        sg.get_table_value(_number(where={"group": "c"}, rows="sum"), root)
    with pytest.raises(KeyError):
        sg.get_table_value(_number(column="absent"), root)
    with pytest.raises(KeyError):
        sg.get_table_value(_number(where={"absent": "a"}), root)
    with pytest.raises(FileNotFoundError):
        sg.get_table_value(_number(file="absent.csv"), root)


def test_mismatches_allow_half_a_unit_of_the_last_decimal_shown(tmp_path: Path) -> None:
    root = _root(tmp_path)
    assert sg.get_mismatches(_significance([_number()]), root) == []
    # the table gives 12.5; shown with no decimal, 12 and 13 are both within half a unit
    assert sg.get_mismatches(_significance([_number(value=12, decimals=0)]), root) == []
    assert sg.get_mismatches(_significance([_number(value=13, decimals=0)]), root) == []
    messages = sg.get_mismatches(_significance([_number(value=12.4)]), root)
    assert len(messages) == 1
    assert "point 'p1'" in messages[0] and "12.4" in messages[0] and "12.5" in messages[0]


def test_numbers_written_in_text_must_be_checked_numbers() -> None:
    fall = _number(label="a fall", value=-0.8, decimals=2).model_dump()
    count = _number(label="a count", value=1234, decimals=0, unit="count").model_dump()
    text = "It fell by 0.80 points among 1,234 passages, from 12.5% in 2021 (3 of 19)."
    held = _link(result=text, numbers=[fall, count], does_not_show=["Not 12.5% elsewhere."])
    # 12.5 is a number of the point the result bears on; the sign of -0.80 is ignored
    assert sg.get_unchecked_numbers(_significance([_number()], [held])) == []
    loose = sg.get_unchecked_numbers(_significance([_number()], [_link(result=text)]))
    assert loose == [
        "result 'r1': 0.80 is not one of its numbers",
        "result 'r1': 1,234 is not one of its numbers",
    ]
    listed = _link(result=text, other_numbers=["0.80", "1,234"])
    assert sg.get_unchecked_numbers(_significance([_number()], [listed])) == []
    worded = _link(changes=[_change(wording="Now 7.25%.")], priority="optional", status="proposed")
    assert sg.get_unchecked_numbers(_significance([], [worded])) == [
        "result 'r1': 7.25 is not one of its numbers"
    ]


def test_the_file_is_refused_when_its_parts_do_not_agree() -> None:
    good = _file([], [_link()])
    sg.Significance.model_validate(good)
    one_set: dict[str, object] = {
        "id": "s1",
        "name": "A made-up set",
        "folder": "results/made_up",
        "produced_on": "2026-01-01",
    }
    one_point: dict[str, object] = {
        "id": "p1",
        "sections": ["1"],
        "point": "A point.",
        "quote": "Its words.",
    }

    def refused(match: str | None, **changes: object) -> None:
        with pytest.raises(ValidationError, match=match):
            sg.Significance.model_validate({**good, **changes})

    refused("unknown points", links=[_link(points=["p2"])])
    refused("unknown set", links=[_link(result_set="s2")])
    refused("used twice", links=[_link(), _link()])
    refused("used twice", points=[one_point, one_point])
    refused("without an entry", result_sets=[one_set, {**one_set, "id": "s2"}])
    refused(None, chapter_sha256="not a hash")
    refused(None, links=[_link(relation="proves")])
    refused("needs a priority", links=[_link(changes=[_change()], status="proposed")])
    refused("needs a priority", links=[_link(changes=[_change()], priority="optional")])
    refused("lists no change", links=[_link(status="proposed")])
    refused("lists no change", links=[_link(priority="optional")])
    proposed: dict[str, object] = {"priority": "optional", "status": "proposed"}
    refused("needs the words to find", links=[_link(changes=[_change(find="")], **proposed)])
    refused("does not start with", links=[_link(changes=[_change(section="9.9")], **proposed)])
    added = _link(changes=[_change(action="add", find="", section="Supplement 2.D")], **proposed)
    sg.Significance.model_validate({**good, "links": [added]})


def test_a_missing_file_is_refused(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        sg.get_significance(tmp_path / "absent.json")


def test_file_sha256(tmp_path: Path) -> None:
    path = tmp_path / "f.txt"
    path.write_bytes(b"made-up content")
    assert sg.get_file_sha256(path) == hashlib.sha256(b"made-up content").hexdigest()


def test_change_list_follows_the_chapter_and_leaves_out_what_is_settled() -> None:
    later = _change(section="4.1, last paragraph", find="Later words", wording="A later one.")
    first = _change(section="Abstract", action="replace", find="Old words", wording="New words.")
    table = _change(section="Supplement 2.D", action="add", find="", wording="A table.")
    links = [
        _link(id="r1", changes=[later, table], priority="optional", status="proposed"),
        _link(id="r2", changes=[first], priority="required", status="accepted"),
        _link(id="r3", changes=[_change(wording="Done.")], priority="required", status="applied"),
        _link(id="r4", changes=[_change(wording="No.")], priority="optional", status="rejected"),
        _link(id="r5"),
    ]
    text = sg.get_change_list(_significance([], links))
    assert text == (
        '1. **Abstract.** Replace the sentence that begins "Old words":\n\n'
        "   > New words.\n\n"
        "   (required; accepted; from `r2`)\n\n"
        '2. **4.1, last paragraph.** Insert after the sentence that begins "Later words":\n\n'
        "   > A later one.\n\n"
        "   (optional; proposed; from `r1`)\n\n"
        "3. **Supplement 2.D.** Add:\n\n"
        "   > A table.\n\n"
        "   (optional; proposed; from `r1`)\n"
    )


def test_page_names_every_part_of_the_file(tmp_path: Path) -> None:
    link = _link(
        numbers=[_number().model_dump()],
        changes=[_change()],
        priority="recommended",
        status="proposed",
    )
    significance = _significance([_number()], [link])
    page = sg.get_markdown(significance)
    for piece in (
        "# What the results mean for Chapter 2: a made-up case",
        "Nothing changes.",
        "State it plainly.",
        '1. **3.1, first paragraph.** Insert after the sentence that begins "The first words":',
        "   > A new sentence.",
        "### A made-up set (`results/made_up`, 2026-01-01)",
        "| `r1` | 1 | supports | It holds. | proposed |",
        "- Everything.",
        "### `p1`",
        "> Its words.",
        "- share of group a, kind x: 12.5% (`t.csv`)",
        "### `r1`",
        "Bears on: `p1` (supports; proposed).",
        "What it does not show:",
        "- Something else.",
        "## Results behind the chapter with no entry yet",
        "- An older result.",
    ):
        assert piece in page, piece
    assert page == sg.get_markdown(significance)
    assert page.endswith("\n") and not page.endswith("\n\n")
    target = tmp_path / "page.md"
    sg.set_markdown(significance, target)
    assert target.read_text(encoding="utf-8") == page
    assert [path.name for path in tmp_path.iterdir()] == ["page.md"]


# The committed file


def test_committed_file_fits_the_models() -> None:
    significance = sg.get_significance()
    assert significance.schema_version == 2
    assert {link.status for link in significance.links} <= {"proposed", "applied", "no change"}


def test_every_result_folder_of_the_case_study_has_entries() -> None:
    significance = sg.get_significance()
    entered = {result_set.folder for result_set in significance.result_sets}
    on_disk = {
        f"results/{path.name}"
        for path in (REPO / "results").glob("chapter2_case3_*")
        if path.is_dir()
    }
    assert on_disk, "no result folder of the case study was found"
    assert on_disk <= entered, f"result folders with no entry: {sorted(on_disk - entered)}"
    for folder in entered:
        assert (REPO / folder).is_dir(), folder


def test_every_number_agrees_with_its_committed_table() -> None:
    significance = sg.get_significance()
    assert len(sg._numbers(significance)) >= 200
    assert sg.get_mismatches(significance) == []


def test_text_of_the_committed_file_quotes_only_checked_numbers() -> None:
    assert sg.get_unchecked_numbers(sg.get_significance()) == []


def test_committed_page_is_built_from_the_committed_file() -> None:
    assert sg.PAGE.read_text(encoding="utf-8") == sg.get_markdown(sg.get_significance())


def test_commands(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    significance = sg.get_significance()
    assert sg.main(["show"]) == 0
    assert capsys.readouterr().out == sg.get_markdown(significance)
    assert sg.main(["changes"]) == 0
    assert capsys.readouterr().out == sg.get_change_list(significance)
    assert sg.main(["check"]) == 0
    assert "numbers agree with their tables" in capsys.readouterr().out
    changed = tmp_path / "chapter.docx"
    changed.write_bytes(b"a later version")
    with pytest.raises(SystemExit, match="the chapter file differs"):
        sg.main(["check", "--chapter", str(changed)])
