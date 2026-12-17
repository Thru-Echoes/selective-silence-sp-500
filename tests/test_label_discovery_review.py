"""Tests for the D5 review examples (``label_discovery.review`` and the ``examples`` step).

The synthetic tests check each selection rule on small hand-built codebooks.
The end-to-end test copies the committed D1, D3, and D4 artifacts into a
temporary research root, runs the ``examples`` subcommand for real, and
checks the outputs against those artifacts; it skips, with a reason, when
the artifacts are absent.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from label_discovery.codebooks import OTHER, Category, Codebook, Family  # noqa: E402
from label_discovery.crosswalk import ConceptGroup  # noqa: E402
from label_discovery.records import get_record  # noqa: E402
from label_discovery.review import (  # noqa: E402
    get_agreement,
    get_category_groups,
    get_group_review,
    get_placements,
)

REPO = Path(__file__).resolve().parents[1]
DISCOVERY = REPO / "results" / "corporate_presidential" / "label_discovery"


def _book(codebook_id: str, half: str, assignments: dict[str, str]) -> Codebook:
    names = sorted({c for c in assignments.values() if c != OTHER})
    return Codebook(
        codebook_id=codebook_id,
        source_pass=codebook_id.split("/")[0],
        half=half,
        categories=[
            Category(
                name=n,
                definition="d",
                include_rule="i",
                exclude_rule="e",
                example_ids=["x", "y", "z"],
                family="F",
            )
            for n in names
        ],
        families=[Family(name="F", definition="d")],
        assignments=assignments,
        spans_multiple_dimensions=False,
        dimensions={"subject": names},
        dimension_explanation="e",
        residual_category_dropped=False,
    )


def _passage(pid: str, side: str, doc: str, stratum: str, excluded: bool = False) -> dict[str, Any]:
    return {
        "half": "A",
        "keyword_excluded": excluded,
        "passage": {
            "passage_id": pid,
            "doc_id": doc,
            "side": side,
            "admin": stratum if side == "presidential" else None,
            "industry": stratum if side == "corporate" else None,
            "company_name": "Acme",
            "year": 2025,
            "doc_type": "statements",
            "doc_date": "2024-01-01",
            "text": f"text of {pid}",
        },
    }


def _group(gid: str, members: list[str]) -> ConceptGroup:
    return ConceptGroup(
        group_id=gid,
        name=gid,
        definition="d",
        suggested_family="F",
        members=members,
        deductive_frames=[],
    )


@pytest.fixture()
def toy() -> dict[str, Any]:
    """Two codebooks over eight passages; group G1 holds 'Energy' and 'Power'."""
    sample = {
        "p1": _passage("p1", "presidential", "d1", "obama"),
        "p2": _passage("p2", "presidential", "d1", "obama"),  # same document as p1
        "p3": _passage("p3", "presidential", "d3", "biden"),
        "p4": _passage("p4", "presidential", "d4", "obama"),
        "p5": _passage("p5", "corporate", "c5", "Energy"),
        "p6": _passage("p6", "corporate", "c6", "Banks"),
        "p7": _passage("p7", "corporate", "c7", "Energy"),
        "p8": _passage("p8", "presidential", "d8", "biden", excluded=True),
    }
    a = _book(
        "x/A",
        "A",
        {
            "p1": "Energy",
            "p2": "Energy",
            "p3": "Energy",
            "p4": "Energy",
            "p5": "Energy",
            "p6": "Money",
            "p7": OTHER,
            "p8": "Energy",
        },
    )
    b = _book(
        "y/A",
        "A",
        {
            "p1": "Power",
            "p2": "Power",
            "p3": "Power",
            "p4": "Cash",
            "p5": "Cash",
            "p6": "Power",
            "p7": "Power",
            "p8": "Power",
        },
    )
    groups = [
        _group("G1", ["x/A::Energy", "y/A::Power"]),
        _group("G2", ["x/A::Money", "y/A::Cash"]),
    ]
    return {"sample": sample, "books": {"x/A": a, "y/A": b}, "groups": groups}


def test_agreement_and_placements(toy: dict[str, Any]) -> None:
    members = {"x/A": {"Energy"}, "y/A": {"Power"}}
    assert get_agreement(members, toy["books"], "p1") == (2, 2)
    assert get_agreement(members, toy["books"], "p4") == (1, 2)
    assert get_agreement(members, toy["books"], "p9") == (0, 0)
    cats = get_category_groups(toy["groups"])
    assert get_placements(cats, toy["books"], "p7") == {"G1": 1, OTHER: 1}
    assert get_placements(cats, toy["books"], "p4") == {"G1": 1, "G2": 1}


def test_a_category_in_two_groups_is_refused(toy: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="two groups"):
        get_category_groups([*toy["groups"], _group("G3", ["x/A::Energy"])])


def test_selection_rules(toy: dict[str, Any]) -> None:
    cats = get_category_groups(toy["groups"])
    review = get_group_review(
        toy["groups"][0], toy["books"], cats, toy["sample"], seed=7, n_core=3, min_minority=2
    )
    ids = [ex.passage_id for ex in review.examples]
    core = [ex for ex in review.examples if ex.role == "core"]
    # Excluded passage counted, never shown.
    assert review.n_excluded_hits == 1 and "p8" not in ids
    # Candidates: presidential p1-p4, corporate p5-p7.
    assert review.n_candidates == {"presidential": 4, "corporate": 3}
    # One passage per document: p1 and p2 never both appear.
    assert len({toy["sample"][p]["passage"]["doc_id"] for p in ids}) == len(ids)
    # The smaller source (corporate) gets min_minority core places.
    assert sum(ex.side == "corporate" for ex in core) == 2
    # Core is ordered by agreement, highest first; the contested one comes last.
    assert [ex.agreement for ex in core] == sorted((ex.agreement for ex in core), reverse=True)
    assert review.examples[-1].role == "contested"
    assert [ex.rank for ex in review.examples] == list(range(1, len(ids) + 1))


def test_selection_is_reproducible_and_seed_dependent(toy: dict[str, Any]) -> None:
    cats = get_category_groups(toy["groups"])
    args = (toy["groups"][0], toy["books"], cats, toy["sample"])
    first = get_group_review(*args, seed=7, n_core=3)
    assert get_group_review(*args, seed=7, n_core=3) == first
    picks = {
        tuple(e.passage_id for e in get_group_review(*args, seed=s, n_core=3).examples)
        for s in range(20)
    }
    assert len(picks) > 1


def test_examples_step_end_to_end(tmp_path: Path) -> None:
    """Run the real subcommand on a copy of the committed artifacts."""
    needed = [
        DISCOVERY / "d1_discovery_sample",
        DISCOVERY / "d3_codebooks",
        DISCOVERY / "d4_crosswalk",
    ]
    if not all(p.is_dir() for p in needed):
        pytest.skip("committed D1, D3, D4 artifacts are not present in this checkout")
    target = tmp_path / "results" / "corporate_presidential" / "label_discovery"
    for path in needed:
        shutil.copytree(path, target / path.name)

    import run_label_discovery

    assert run_label_discovery.main(["--research-root", str(tmp_path), "examples"]) == 0
    out = target / "d5_review"
    record = get_record(out / "bundle.json")
    assert record.step == "D5" and record.run_status == "completed"
    assert record.seeds == [20261119] and record.models == []

    sample = {
        r["passage"]["passage_id"]: r
        for r in map(json.loads, (target / "d1_discovery_sample" / "sample_passages.jsonl").open())
    }
    alignment = json.loads((target / "d4_crosswalk" / "alignment.json").read_text())
    groups = json.loads((out / "groups.json").read_text())
    rows = [json.loads(line) for line in (out / "examples.jsonl").open()]
    assert sorted(g["group_id"] for g in groups) == sorted(
        g["group_id"] for g in alignment["groups"]
    )
    for gid in {g["group_id"] for g in groups}:
        mine = [r for r in rows if r["group_id"] == gid]
        assert sum(r["role"] == "core" for r in mine) <= 5
        assert sum(r["role"] == "contested" for r in mine) <= 1
        assert len({r["doc_id"] for r in mine}) == len(mine)
    for row in rows:
        source = sample[row["passage_id"]]
        assert not source["keyword_excluded"]
        assert row["text"] == source["passage"]["text"]
        assert 0 < row["n_agree"] <= row["n_covering"]
    sheet = (out / "review_sheet.md").read_text()
    assert sheet.count("\n## G") == len(groups)
    # Rerunning gives byte-identical artifacts.
    first = {p.name: p.read_bytes() for p in out.iterdir() if p.name != "bundle.json"}
    assert run_label_discovery.main(["--research-root", str(tmp_path), "examples"]) == 0
    assert {p.name: p.read_bytes() for p in out.iterdir() if p.name != "bundle.json"} == first
