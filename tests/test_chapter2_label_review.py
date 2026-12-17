"""Tests of the cluster label review (scripts/get_chapter2_label_review.py): the committed sample
and labels, the draw rule on made-up clusters, and the counting of filled workbooks."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import get_chapter2_label_review as lr  # noqa: E402
from chapter2_additions import reference as rf  # noqa: E402

OUT = lr.OUT


def _made_up_clusters() -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(1)
    n = 150
    frame = pd.DataFrame(
        {
            "id": [f"u{i}" for i in range(n)],
            "chapter_cluster": np.repeat(np.arange(3), 50),
            "parent": [f"d{i // 2}" for i in range(n)],
            "n_words": 80,
        }
    )
    return frame, rng.uniform(-0.2, 0.9, n)


def _made_up_cards(long_text: bool = False) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, str]]:
    cards = pd.DataFrame(
        {
            "card": ["G01", "G02", "G03"],
            "cluster": [2, 0, 1],
            "terms": ["a, b", "c, d", "e, f"],
            "chapter_label": ["Label two", "Label zero", "Label one"],
        }
    )
    sample = pd.DataFrame(
        {
            "cluster": [0, 0, 1, 1, 2, 2],
            "position": [1, 2, 1, 2, 1, 2],
            "id": [f"u{i}" for i in range(6)],
        }
    )
    words = 300 if long_text else 20
    texts = {f"u{i}": " ".join(["river"] * words) for i in range(6)}
    return cards, sample, texts


def _fill(book: Path, answers: dict[str, tuple[str, str, str]]) -> None:
    from openpyxl import load_workbook

    wb = load_workbook(book)
    one, two = wb["1 Answers"], wb["2 Labels"]
    for i in range(2, one.max_row + 1):
        card = str(one.cell(row=i, column=1).value)
        one.cell(row=i, column=2, value=f"own label {card}")
        one.cell(row=i, column=3, value=answers[card][2])
    for i in range(2, two.max_row + 1):
        card = str(two.cell(row=i, column=1).value)
        two.cell(row=i, column=3, value=answers[card][0])
        two.cell(row=i, column=4, value=answers[card][1])
    wb.save(book)


def _unit_cells(book: Path) -> list[str]:
    from openpyxl import load_workbook

    ws = load_workbook(book, read_only=True)["1 Passages"]
    return [str(r[3]) for r in ws.iter_rows(min_row=2, values_only=True) if r[3]]


def test_sample_has_ten_units_per_cluster_three_of_them_near_the_edge() -> None:
    s = pd.read_csv(OUT / "sample.csv")
    assert len(s) == 120 and s["id"].is_unique
    g = s.groupby("cluster")
    sizes = pd.Series(g.size())
    edges = pd.Series(g["near_edge"].sum())
    assert set(sizes.tolist()) == {10} and set(edges.tolist()) == {3}
    d = rf.get_committed_reference(REPO).set_index("id")
    assert (d.loc[s["id"], "chapter_cluster"].to_numpy() == s["cluster"].to_numpy()).all()


def test_edge_units_come_from_the_lowest_fifth_of_their_cluster() -> None:
    frame, sil = _made_up_clusters()
    s = lr.get_review_sample(frame, sil, seed=5)
    for c, part in s[s.near_edge].groupby("cluster"):
        cut = np.quantile(sil[frame.chapter_cluster.to_numpy() == c], 0.2)
        assert (part["silhouette"] <= cut + 1e-12).all()
    assert bool((s.groupby("cluster").size() == 10).all())


def test_the_same_seed_gives_the_same_sample() -> None:
    frame, sil = _made_up_clusters()
    assert lr.get_review_sample(frame, sil, 5).equals(lr.get_review_sample(frame, sil, 5))


def test_committed_labels_are_the_twelve_of_table_2_6() -> None:
    lab = json.loads((OUT / "chapter_labels.json").read_text())["labels"]
    assert sorted(int(k) for k in lab) == list(range(12)) and lab["11"] == "The Flint water crisis"


def test_a_filled_workbook_is_counted(tmp_path: Path) -> None:
    cards, sample, texts = _made_up_cards()
    book = lr.set_workbook(cards, sample, texts, tmp_path / "book.xlsx")
    _fill(
        book,
        {
            "G01": ("yes", "", "one subject"),
            "G02": ("partly", "Water pipes", "mixed"),
            "G03": ("no", "Speeches", "one speaker"),
        },
    )
    c = lr.get_counts(lr.get_answers(book, cards))
    assert c["label_fits"] == {"yes": 1, "partly": 1, "no": 1} and c["reads_as"]["mixed"] == 1


def test_a_blank_or_mistyped_answer_is_refused(tmp_path: Path) -> None:
    cards, sample, texts = _made_up_cards()
    book = lr.set_workbook(cards, sample, texts, tmp_path / "book.xlsx")
    _fill(
        book,
        {
            "G01": ("yes", "", "one subject"),
            "G02": ("maybe", "", "mixed"),
            "G03": ("no", "", "one speaker"),
        },
    )
    with pytest.raises(ValueError, match="G02.*label_fits|G03.*better_label"):
        lr.get_answers(book, cards)


def test_the_workbook_shows_no_source_and_caps_each_unit_at_120_words(tmp_path: Path) -> None:
    cards, sample, texts = _made_up_cards(long_text=True)
    book = lr.set_workbook(cards, sample, texts, tmp_path / "book.xlsx")
    cells = _unit_cells(book)
    assert cells and all(len(c.split()) <= 121 for c in cells)
    assert not any(w in c for c in cells for w in ("pres_speech", "pres_written", "dcpd-"))


def _split(book: Path, tmp_path: Path) -> tuple[Path, Path]:
    """The filled workbook as two files, as given to the reader: step 1, and the labels."""
    from openpyxl import load_workbook

    one, two = load_workbook(book), load_workbook(book)
    del one["2 Labels"]
    del two["1 Passages"], two["1 Answers"]
    one["Read me"]["A8"], one["Read me"]["A9"] = "Reader: alice", "Date: 1 Jan 2026"
    p1, p2 = tmp_path / "step1.xlsx", tmp_path / "labels.xlsx"
    one.save(p1)
    two.save(p2)
    return p1, p2


def test_the_two_steps_in_separate_files_are_counted(tmp_path: Path) -> None:
    cards, sample, texts = _made_up_cards()
    book = lr.set_workbook(cards, sample, texts, tmp_path / "book.xlsx")
    _fill(book, {"G01": ("yes", "", "one subject"), "G02": ("partly", "Pipes", "mixed"),
                 "G03": ("yes", "", "one speaker")})
    p1, p2 = _split(book, tmp_path)
    assert lr.get_step1_answers(p1, cards)["reads_as"].tolist() == ["one subject", "mixed", "one speaker"]
    assert lr.get_reader(p1) == {"reader": "alice", "date": "1 Jan 2026"}
    assert lr.get_counts(lr.get_answers(p1, cards, p2))["label_fits"]["partly"] == 1
    with pytest.raises(ValueError, match="no sheet"):
        lr.get_answers(p1, cards)


def test_a_blank_reader_is_refused(tmp_path: Path) -> None:
    cards, sample, texts = _made_up_cards()
    book = lr.set_workbook(cards, sample, texts, tmp_path / "book.xlsx")
    with pytest.raises(ValueError, match="reader or date blank"):
        lr.get_reader(book)


def test_committed_step1_answers() -> None:
    path = OUT / "answers_step1.csv"
    if not path.exists():
        pytest.skip("step 1 not yet counted")
    a = pd.read_csv(path)
    assert len(a) == 12 and sorted(a["cluster"]) == list(range(12))
    assert all(r in lr.READS_AS for r in a["reads_as"])
    assert all(len(str(v).strip()) > 0 for v in a["own_label"])
