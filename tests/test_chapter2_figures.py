"""Tests of the Chapter 2 figures (scripts/run_chapter2_figures.py), on committed result files."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import run_chapter2_figures as fig  # noqa: E402


def test_between_set_means_equal_table_2_4_and_lowest_point_is_drawn() -> None:
    rows = fig.get_between_set_means(fig.BETWEEN_SET)
    assert len(rows) == 36
    means = rows.groupby(["case", "method"]).ari.mean().round(3)
    for i, case in enumerate(fig.BETWEEN_SET):
        for method, expected in fig.TABLE_2_4.items():
            assert means[(case, method)] == pytest.approx(expected[i], abs=1e-9)
    assert rows.ari.min() == pytest.approx(
        0.188748
    )  # Naive coordinate averaging, Korean plans, A and C: inside the 0 to 1 axis


def test_between_set_means_refuse_a_value_that_differs_from_table_2_4(tmp_path: Path) -> None:
    d = pd.read_csv(fig.BETWEEN_SET["AI-art discourse"])
    d.loc[d.method == "reap", "ari"] -= 0.01
    bad = tmp_path / "between_set_reliability.csv"
    d.to_csv(bad, index=False)
    with pytest.raises(ValueError, match="differs from Table 2.4"):
        fig.get_between_set_means({"AI-art discourse": bad})


def test_reference_map_has_the_table_2_7_cluster_sizes() -> None:
    ref = fig.get_reference_map()
    assert ref.xy.shape == (2174, 2)
    assert tuple(np.bincount(ref.cluster)) == fig.CLUSTER_SIZES
    assert set(ref.group) == {"pres_speech", "pres_written"}


def test_placed_company_passages_match_the_draft_and_leave_controls_out() -> None:
    placed = fig.get_placed_company()
    assert len(placed) == 11218
    assert placed.group.value_counts().to_dict() == {g: n for g, _, n in fig.SOURCES}
    assert not placed.group.str.startswith("pres").any()
    assert tuple(placed.cluster.value_counts().sort_index()) == fig.PLACED_BY_CLUSTER


def test_cluster_labels_mark_a_unit_of_their_own_cluster() -> None:
    ref = fig.get_reference_map()
    for k, anchor, _ in fig.get_label_positions(ref):
        assert any(np.allclose(anchor, p) for p in ref.xy[ref.cluster == k])


def test_first_build_maps_hold_800_passages_per_kind_of_speech() -> None:
    maps = fig.get_first_build_maps()
    for d in maps.values():
        assert d.group.value_counts().to_dict() == {g: 800 for g, _ in fig.SPEECH_GROUPS}


def test_build_writes_every_figure_with_text_kept_as_text(tmp_path: Path) -> None:
    fig.main(["--out", str(tmp_path)])
    manifest = json.loads((tmp_path / "MANIFEST.json").read_text())
    stems = [f["stem"] for f in manifest["figures"]]
    assert len(stems) == 5
    for stem in stems:
        for ext in ("png", "pdf", "svg"):
            assert (tmp_path / f"{stem}.{ext}").stat().st_size > 0
        assert "<text" in (tmp_path / f"{stem}.svg").read_text()  # labels stay editable text
    assert all(len(i["sha256"]) == 64 for f in manifest["figures"] for i in f["inputs"])
    pdf = (tmp_path / "fig2-2-between-set-agreement.pdf").read_bytes()
    assert b"/Type3" not in pdf  # fonts embedded as TrueType, as journals require
    for f in manifest["figures"]:
        assert f["smallest_text_pt_at_text_width"] >= 6.5  # Chapter 1 export rule
        assert f["png_pixels"][0] >= 6.5 * 300 - 1  # at least 300 dpi at the 6.5 in text width


def test_two_panel_figure_is_unchanged_by_the_three_panel_option(tmp_path: Path) -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    fig.set_style()
    fig.set_figure_agreement(fig.get_between_set_means(fig.BETWEEN_SET), tmp_path)
    new = plt.imread(tmp_path / "fig2-2-between-set-agreement.png")
    old = plt.imread(fig.OUT / "fig2-2-between-set-agreement.png")
    assert new.shape == old.shape and np.array_equal(new, old)


THIRD_READY = (
    fig.REPO
    / "results/corporate_presidential/case3_rebuild/benchmark/tables/benchmark_between_set.csv"
).exists()


@pytest.mark.skipif(not THIRD_READY, reason="third-case benchmark not run yet")
def test_three_case_rows_hold_six_methods_by_three_pairs_for_each_case() -> None:
    import run_chapter2_figure_three_cases as f3

    rows = f3.get_three_case_rows()
    assert len(rows) == 54 and rows["case"].nunique() == 3
    assert bool((rows.groupby(["case", "method"]).size() == 3).all())


@pytest.mark.skipif(not THIRD_READY, reason="third-case benchmark not run yet")
def test_three_case_figure_is_written_with_readable_text(tmp_path: Path) -> None:
    import run_chapter2_figure_three_cases as f3

    saved = f3.set_three_case_figure(tmp_path)
    assert {Path(f).suffix for f in saved.files} == {".png", ".pdf", ".svg"}
    assert saved.smallest_text_pt_at_text_width >= fig.MIN_PRINTED_PT
