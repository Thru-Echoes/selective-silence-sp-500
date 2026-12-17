"""Tests of the figures by source, term and year for the Chapter 2 case study of US presidents
and S&P 500 companies (scripts/run_chapter2_figures_by_source.py), on committed result files."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import run_chapter2_figures_by_source as fs  # noqa: E402


def _col(frame: pd.DataFrame, name: str) -> np.ndarray:
    return frame[name].to_numpy()


def _rows(frame: pd.DataFrame, **where: object) -> pd.DataFrame:
    keep = np.ones(len(frame), bool)
    for column, value in where.items():
        keep &= frame[column].to_numpy() == value
    return pd.DataFrame(frame.loc[keep]).reset_index(drop=True)


def test_yearly_shares_are_the_committed_estimates_with_the_part_year_marked() -> None:
    rows = fs.get_yearly_shares()
    assert len(rows) == 14 + 14 + 14 + 11
    committed = pd.read_csv(fs.YEARLY)
    committed = _rows(committed, measure="environmental")
    for part, _ in fs.PANELS:
        mine, theirs = _rows(rows, part=part), _rows(committed, part=part).sort_values("year")
        for column in ("year", "share", "lo95", "hi95", "passages", "documents"):
            assert mine[column].tolist() == theirs[column].tolist()
    partial = pd.DataFrame(rows[_col(rows, "part_year").astype(bool)])
    assert sorted(partial["part"].tolist()) == ["calls", "pres_speech", "pres_written"]
    assert set(partial["year"].tolist()) == {2026}
    assert set(_rows(partial, part="calls")["last_date"]) == {"2026-05-11"}
    calls = _rows(rows, part="calls").set_index("year")["share"]
    assert calls.idxmax() == 2021 and calls.loc[2021] == 0.05311 and calls.loc[2025] == 0.01935


def test_yearly_shares_stop_on_a_missing_year(tmp_path: Path) -> None:
    d = pd.read_csv(fs.YEARLY)
    drop = (d["part"] == "calls") & (d["year"] == 2019) & (d["measure"] == "environmental")
    bad = tmp_path / "by_part_year.csv"
    d[~drop].to_csv(bad, index=False)
    with pytest.raises(ValueError, match="calls: years"):
        fs.get_yearly_shares(bad)


def test_clusters_drawn_follow_the_stated_cutoff() -> None:
    shown = fs.get_shown_clusters()
    assert shown == [2, 0, 1, 5, 4]
    t = pd.read_csv(fs.BY_SOURCE)
    for cluster in range(12):
        shares = [
            float(_rows(t, source=s, cluster=cluster)["share"].iloc[0])
            for s in ("calls", "reports")
        ]
        assert (max(shares) >= fs.MIN_SHARE) == (cluster in shown)
    terms = fs.get_term_shares(shown)
    assert len(terms) == 2 * 4 * 5 and set(terms["name"]) == {fs.SHORT[c] for c in shown}
    full = pd.read_csv(fs.BY_TERM)
    cell = _rows(terms, source="calls", term="biden", cluster=2)
    same = _rows(full, source="calls", term="biden", cluster=2)
    assert float(cell["share"].iloc[0]) == float(same["share"].iloc[0])
    assert round(float(cell["share"].iloc[0]), 3) == 0.481


def test_parts_of_a_year_add_up_to_its_environmental_share() -> None:
    parts = fs.get_share_parts(fs.get_shown_clusters())
    assert len(parts) == (14 + 11) * 7
    summed = parts.groupby(["source", "year"])["share"].sum()
    whole = parts.groupby(["source", "year"])["environmental"].first()
    assert float((summed - whole).abs().max()) < 1e-4
    yearly = fs.get_yearly_shares()
    for source in ("calls", "reports"):
        mine = _rows(parts, source=source).groupby("year")["environmental"].first()
        theirs = _rows(yearly, part=source).set_index("year")["share"]
        assert mine.to_dict() == theirs.to_dict()
    climate = _rows(parts, source="calls", part=fs.SHORT[2]).set_index("year")["share"]
    assert climate.idxmax() == 2021


def test_parts_of_a_term_add_up_and_carry_the_committed_interval() -> None:
    parts = fs.get_share_parts(fs.get_shown_clusters(), fs.PARTS_BY_TERM, "term")
    assert len(parts) == 2 * 4 * 7
    summed = parts.groupby(["source", "term"])["share"].sum()
    whole = parts.groupby(["source", "term"])["environmental"].first()
    assert float((summed - whole).abs().max()) < 1e-4
    committed = pd.read_csv(fs.bs.BY_PART_TERM)
    for source in ("calls", "reports"):
        for term in fs.bs.TERMS:
            mine = _rows(parts, source=source, term=term).iloc[0]
            theirs = _rows(committed, part=source, term=term, measure="environmental").iloc[0]
            for a, b in (("environmental", "share"), ("lo95", "lo95"), ("hi95", "hi95")):
                assert float(mine[a]) == float(theirs[b])
    climate = _rows(parts, source="calls", part=fs.SHORT[2]).set_index("term")["share"]
    assert climate.idxmax() == "biden"
    regulatory = _rows(parts, source="reports", part=fs.SHORT[5]).set_index("term")["share"]
    assert regulatory.loc[fs.bs.TERMS].is_monotonic_increasing


def test_build_writes_every_figure_with_text_kept_as_text(tmp_path: Path) -> None:
    fs.main(["--out", str(tmp_path)])
    manifest = json.loads((tmp_path / "MANIFEST_by_source.json").read_text())
    assert [f["stem"] for f in manifest["figures"]] == list(fs.STEMS)
    for f in manifest["figures"]:
        stem = f["stem"]
        for ext in ("png", "pdf", "svg", "csv"):
            assert (tmp_path / f"{stem}.{ext}").stat().st_size > 0
        svg = (tmp_path / f"{stem}.svg").read_text()
        assert "<text" in svg and "Earnings calls" in svg  # labels stay editable text
        assert b"/Type3" not in (tmp_path / f"{stem}.pdf").read_bytes()  # TrueType fonts
        assert f["smallest_text_pt_at_text_width"] >= 6.5  # Chapter 1 export rule
        assert f["png_pixels"][0] >= 6.5 * 300 - 1  # at least 300 dpi at the 6.5 in text width
        assert f["width_in"] <= 7.0
        assert all(len(i["sha256"]) == 64 for i in f["inputs"])


def test_committed_figures_are_what_the_script_draws(tmp_path: Path) -> None:
    import matplotlib.pyplot as plt

    fs.main(["--out", str(tmp_path)])
    for stem in fs.STEMS:
        new = plt.imread(tmp_path / f"{stem}.png")
        old = plt.imread(fs.OUT / f"{stem}.png")
        assert new.shape == old.shape and np.array_equal(new, old), stem
        assert (tmp_path / f"{stem}.csv").read_bytes() == (fs.OUT / f"{stem}.csv").read_bytes()


def test_committed_manifest_names_the_inputs_as_they_are() -> None:
    manifest = json.loads((fs.OUT / "MANIFEST_by_source.json").read_text())
    assert manifest["script_differs_from_commit"] is False
    assert manifest["clusters_drawn"] == [2, 0, 1, 5, 4]
    for f in manifest["figures"]:
        for i in f["inputs"]:
            digest = hashlib.sha256((REPO / i["path"]).read_bytes()).hexdigest()
            assert digest == i["sha256"], i["path"]
        values = fs.OUT / f["values"]["path"]
        assert hashlib.sha256(values.read_bytes()).hexdigest() == f["values"]["sha256"]


def test_values_files_hold_what_the_figures_draw() -> None:
    yearly = pd.read_csv(fs.OUT / f"{fs.STEMS[0]}.csv")
    assert len(yearly) == 53 and int(_col(yearly, "part_year").sum()) == 3
    terms = pd.read_csv(fs.OUT / f"{fs.STEMS[1]}.csv")
    assert len(terms) == 40 and sorted(set(terms["cluster"])) == [0, 1, 2, 4, 5]
    reports = _rows(terms, source="reports", cluster=5).set_index("term")["share"].round(3)
    assert reports.loc[["obama", "trump_1", "biden", "trump_2"]].tolist() == [
        0.123,
        0.150,
        0.196,
        0.241,
    ]
    parts = pd.read_csv(fs.OUT / f"{fs.STEMS[2]}.csv")
    assert set(parts["part"]) == {*fs.SHORT.values(), fs.OTHER_NAME, fs.REST_NAME}
    by_term = pd.read_csv(fs.OUT / f"{fs.STEMS[3]}.csv")
    assert len(by_term) == 56 and set(by_term["part"]) == set(parts["part"])
    calls = _rows(by_term, source="calls").drop_duplicates("term").set_index("term")
    assert [round(100 * float(v), 2) for v in calls.loc[fs.bs.TERMS, "environmental"]] == [
        0.89,
        1.98,
        3.67,
        1.87,
    ]
