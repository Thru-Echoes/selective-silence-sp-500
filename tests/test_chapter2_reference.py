"""Tests of the third case's reference loader and the benchmark seed sets
(scripts/chapter2_additions/reference.py). Committed files are read as they are; the local vectors
are read when the data folder is set."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from chapter2_additions import reference as ref  # noqa: E402

REAP = Path(os.environ.get("REAP_ROOT", REPO.parent / "REAP"))
DATA = Path(os.environ.get("REAP_DATA", "/nonexistent"))
needs_reap = pytest.mark.skipif(
    not (REAP / "manuscript/seeds/seed_manifest.json").exists(), reason="REAP checkout absent"
)
needs_local_data = pytest.mark.skipif(
    not (DATA / "case3_rebuild/speech_map" / ref.NAME / "x.npy").exists(),
    reason="local data folder not set",
)


def _research() -> list[int]:
    return json.loads((REPO / "seeds/analysis_seed_manifest_v2.json").read_text())["seeds"]


def test_committed_reference_matches_the_chapter_counts() -> None:
    d = ref.get_committed_reference(REPO)
    assert len(d) == 2174 and d["parent"].nunique() == 692
    assert d["group"].value_counts().to_dict() == {"pres_speech": 1459, "pres_written": 715}
    assert d["term"].value_counts().to_dict() == {
        "biden": 1090,
        "obama": 598,
        "trump_2": 245,
        "trump_1": 241,
    }
    assert np.bincount(d["chapter_cluster"]).tolist() == [
        351,
        364,
        497,
        123,
        173,
        304,
        107,
        63,
        120,
        27,
        26,
        19,
    ]


def test_rows_out_of_step_are_refused() -> None:
    ids = [f"u{i}" for i in range(6)]
    h = hashlib.sha256("\n".join(ids).encode()).hexdigest()
    ref.set_alignment_checked(ids, ids, ids, h)
    with pytest.raises(ValueError, match="u1"):
        ref.set_alignment_checked([ids[1], ids[0], *ids[2:]], ids, ids, h)
    with pytest.raises(ValueError, match="hash"):
        ref.set_alignment_checked(ids, ids, ids, "0" * 64)


@needs_reap
def test_seed_sets_are_three_disjoint_sets_of_30_apart_from_the_map_seeds() -> None:
    s = ref.get_benchmark_seed_sets(REAP, _research())
    assert sorted(s) == ["A", "B", "C"] and all(len(v) == 30 for v in s.values())
    assert len({x for v in s.values() for x in v}) == 90


@needs_reap
def test_a_seed_shared_with_the_map_search_is_refused() -> None:
    a0 = json.loads((REAP / "manuscript/seeds/seed_manifest.json").read_text())["sets"]["A"][
        "seeds"
    ][0]
    with pytest.raises(ValueError, match="overlap"):
        ref.get_benchmark_seed_sets(REAP, [*_research(), a0])


@needs_local_data
def test_reference_vectors_align_with_the_committed_rows() -> None:
    r = ref.get_case3_reference(REPO, DATA)
    assert r.x.shape == (2174, 1024) and r.ids_sha256.startswith("b3e18d73dbcf974b")
    assert r.settings == {"n_components": 18, "n_neighbors": 30, "min_dist": 0.0}
