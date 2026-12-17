"""Tests of the third-case benchmark driver (scripts/run_chapter2_case3_benchmark.py) and of its
committed records. The driver path runs end to end on a small made-up corpus; the committed
records are read as they are."""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import run_chapter2_case3_benchmark as bm  # noqa: E402
from chapter2_additions import reference as rf  # noqa: E402

REAP = Path(os.environ.get("REAP_ROOT", REPO.parent / "REAP"))
BENCH = bm.BENCH
needs_reap = pytest.mark.skipif(
    not (REAP / "scripts/run_paper_benchmark.py").exists(), reason="REAP checkout absent"
)
VOCAB = (
    "forest river valley meadow harbor canyon glacier prairie island desert "
    "copper silver granite marble cobalt nickel quartz basalt amber cedar "
    "violin trumpet piano guitar cello flute drum harp organ banjo"
).split()


def _tiny_reference(n_per_group: int = 100, dims: int = 32) -> rf.Case3Reference:
    """Three made-up groups of unit vectors, each with ten-word texts from its own ten words."""
    rng = np.random.default_rng(0)
    centres = rng.normal(size=(3, dims))
    x = np.vstack([c + 0.15 * rng.normal(size=(n_per_group, dims)) for c in centres])
    x = (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)
    texts = [
        " ".join(rng.choice(VOCAB[g * 10 : (g + 1) * 10], size=10))
        for g in range(3)
        for _ in range(n_per_group)
    ]
    n = 3 * n_per_group
    groups = np.repeat(np.arange(3), n_per_group)
    return rf.Case3Reference(
        x=x,
        ids=[f"u{i}" for i in range(n)],
        texts=texts,
        group=groups.astype(str),
        term=groups.astype(str),
        subject=groups.astype(str),
        parent=np.array([f"d{i}" for i in range(n)]),
        chapter_clusters=groups,
        settings={"n_components": 2, "n_neighbors": 10, "min_dist": 0.0},
        x_sha256="0" * 64,
        ids_sha256="0" * 64,
    )


@needs_reap
def test_registering_the_dataset_leaves_the_other_configs_untouched() -> None:
    rpb, rbo, _ = bm.get_reap_modules(REAP)
    before = dict(rpb.DATASET_CONFIGS)
    bm.set_registered(rpb, _tiny_reference())
    assert {k: rpb.DATASET_CONFIGS[k] for k in before} == before
    assert rpb.DATASET_CONFIGS[rf.DATASET].k_range == list(range(5, 31))
    assert rbo.DATASET_CONFIGS is rpb.DATASET_CONFIGS


@needs_reap
def test_driver_writes_the_benchmark_layout_for_a_small_made_up_corpus(tmp_path: Path) -> None:
    ref_small = _tiny_reference()
    seeds = {"A": [11, 12, 13], "B": [21, 22, 23], "C": [31, 32, 33]}
    for s in "ABC":
        bm.set_stage_run(
            REAP,
            ref_small,
            seeds[s],
            s,
            tmp_path,
            ["reap", "naive_average"],
            settings=ref_small.settings,
            k_range=[3],
        )
    bm.set_reliability(REAP, tmp_path, ["reap", "naive_average"])
    t = pd.read_csv(tmp_path / rf.DATASET / "between_set_reliability.csv")
    assert len(t) == 6 and set(t["method"]) == {"reap", "naive_average"}
    lab = np.load(tmp_path / rf.DATASET / "reap/set_A/consensus_labels.npy")
    assert lab.shape == (300,) and len(set(lab.tolist())) == 3


@needs_reap
def test_a_finished_cell_is_not_overwritten(tmp_path: Path) -> None:
    (tmp_path / rf.DATASET / "reap" / "set_A").mkdir(parents=True)
    with pytest.raises(SystemExit, match="already exists"):
        bm.set_stage_run(REAP, _tiny_reference(), [1, 2, 3], "A", tmp_path, ["reap"], k_range=[3])


@needs_reap
def test_reliability_refuses_an_incomplete_tree(tmp_path: Path) -> None:
    (tmp_path / rf.DATASET / "reap" / "set_A").mkdir(parents=True)
    (tmp_path / rf.DATASET / "reap" / "set_A" / "per_seed.csv").write_text("x\n")
    with pytest.raises(ValueError, match="set_B"):
        bm.set_reliability(REAP, tmp_path, ["reap"])


def test_harness_check_record_says_whether_the_committed_cell_is_reproduced() -> None:
    r = json.loads((BENCH / "harness_check.json").read_text())
    assert r["corpus"] == "korean_forest" and r["seed_set"] == "A"
    assert r["verdict"] in {"reproduces", "differs"}
    readme = (BENCH / "README.md").read_text() if (BENCH / "README.md").exists() else ""
    assert r["verdict"] == "reproduces" or readme.count("harness check differs") == 1
    assert len(r["reap_commit"]) == 40 and r["benchmark"]["k"] == 23


def test_two_draw_record_reproduces_the_chapter_cut_and_names_its_seed_count() -> None:
    r = json.loads((BENCH / "tables/two_draws.json").read_text())
    assert r["chapter_cut_reproduced"] is True and r["seeds_per_draw"] == 10
    assert set(r["between_draws"]) == {"rule_k", "fixed_12"}
    assert all(0.0 <= r["between_draws"][m]["ari"] <= 1.0 for m in r["between_draws"])


NEW_TREES = [
    "results/corporate_presidential/case3_rebuild/benchmark",
    "results/corporate_presidential/case3_rebuild/label_review",
    "results/korean_forest_pledges",
    "results/chapter2_comparison",
]


def test_no_new_result_file_holds_passage_text() -> None:
    for tree in NEW_TREES:
        for p in (REPO / tree).rglob("*"):
            assert p.suffix not in {".xlsx", ".parquet"}, p
            if p.suffix in {".csv", ".json", ".md"}:
                body = p.read_text()
                assert not re.search(r"[가-힣]", body), p
                longest = max((len(c) for c in re.split(r'[,\n"]', body)), default=0)
                assert longest < 400, p


@needs_reap
def test_a_run_on_other_settings_is_stamped_as_a_code_check(tmp_path: Path) -> None:
    ref_small = _tiny_reference()
    bm.set_stage_run(REAP, ref_small, [11, 12, 13], "A", tmp_path, ["reap"],
                     settings=ref_small.settings, k_range=[3])
    b = json.loads((tmp_path / rf.DATASET / "reap/set_A/bundle.json").read_text())
    assert b["code_check"] is True


def test_search_records_transcribe_the_map_search() -> None:
    import get_case3_search_records as sr

    sel = json.loads((REPO / rf.MAP_REL / "selection.json").read_text())
    for name in ("reap", "parametric_umap"):
        r = json.loads((sr.OUT / f"{name}.json").read_text())
        assert r["method"] == name and r["n_rows"] == 2174
        assert {k: r[k] for k in ("n_components", "n_neighbors", "min_dist")} == {
            k: sel["chosen"][k] for k in ("n_components", "n_neighbors", "min_dist")}
        assert r["k_range"] == list(range(5, 31)) and r["k"] is None
        assert r["search"]["commit"] == sel["code_commit"]
        assert len(r["search"]["grid"]["settings"]) == sel["settings_scored_draw1"]


def test_search_records_refuse_a_setting_scored_on_one_draw() -> None:
    import get_case3_search_records as sr

    rows = [{"n_components": 18, "n_neighbors": 30, "min_dist": 0.0, "draw": 1}]
    sel = {"chosen": {"n_components": 18, "n_neighbors": 30, "min_dist": 0.0},
           "built_at_utc": "2026-11-23T22:53:10+00:00", "code_commit": "abc"}
    with pytest.raises(ValueError, match="both draws"):
        sr.get_records(rows, sel, [1], "0" * 64, 10)
