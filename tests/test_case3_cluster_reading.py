"""Tests of the structured cluster-reading records (scripts/case3_rebuild/cluster_reading.py).

They build every committed interpretation against the committed result files and check that the
record agrees with its sources, that the committed JSON is current, and that the checks fail
closed on bad interpretations.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import get_case3_cluster_reading as gr  # noqa: E402
from case3_rebuild import cluster_reading as cr  # noqa: E402

ROOT = gr.ROOT
PATHS = gr.get_interpretation_paths(ROOT)


def test_interpretations_exist():
    assert PATHS, "no interpretation files committed"


@pytest.mark.parametrize("path", PATHS, ids=lambda p: p.stem)
def test_reading_matches_sources(path: Path):
    r = cr.get_map_reading(ROOT, path)
    rules = json.loads((ROOT / "speech_map" / r.map / "cluster_rules.json").read_text())["maps"][r.map][r.cut]
    assert r.cut_metrics.seed_agreement == rules["seed_agreement"]
    assert r.cut_metrics.clusters == rules["clusters"] == len(r.clusters)
    placed = pd.read_csv(ROOT / "placement" / r.map / f"clusters_{r.cut}.csv").set_index("cluster")
    for c in r.clusters:
        assert c.metrics.placed_by_source["reports"] == placed.loc[c.cluster, "reports"]
    for fs in r.fit_shares:
        if fs.placed_in_read_clusters:
            assert abs(sum(fs.by_grade.values()) - 1) < 1e-3  # rounding to 4 places per grade
    read = [c for c in r.clusters if c.interpretation is not None]
    assert (len(read) == len(r.clusters)) == (r.coverage == "all_clusters")
    assert not cr.get_long_quotes("\n".join(cr._get_strings(r.model_dump())))


@pytest.mark.parametrize("path", PATHS, ids=lambda p: p.stem)
def test_committed_json_is_current(path: Path):
    r = cr.get_map_reading(ROOT, path)
    committed = ROOT / "reading" / f"{r.map}__{r.cut}.json"
    assert json.loads(committed.read_text()) == json.loads(r.model_dump_json())


def test_core_two_level_fit_shares():
    r = cr.get_map_reading(ROOT, ROOT / "reading" / "interpretations" / "env_pres_unit_core_centred__two_level.yaml")
    calls = next(f for f in r.fit_shares if f.source == "calls")
    assert calls.by_grade_counts == {"topic": 1104, "partial": 204, "poor": 57}  # cluster 3 regraded from poor to partial
    assert [h.method for h in r.heldout] == ["neighbour", "reap_1024_256_d0.1"]


def _write(tmp_path: Path, change) -> Path:
    src = ROOT / "reading" / "interpretations" / "env_pres_unit_core_centred__two_level.yaml"
    d = yaml.safe_load(src.read_text())
    change(d)
    p = tmp_path / "x__two_level.yaml"
    p.write_text(yaml.safe_dump(d))
    return p


def test_fails_on_missing_cluster(tmp_path: Path):
    p = _write(tmp_path, lambda d: d["clusters"].pop())
    with pytest.raises(ValueError, match="not interpreted"):
        cr.get_map_reading(ROOT, p)


def test_fails_on_unknown_cluster(tmp_path: Path):
    p = _write(tmp_path, lambda d: d["clusters"].append({**d["clusters"][0], "cluster": 99}))
    with pytest.raises(KeyError):
        cr.get_map_reading(ROOT, p)


def test_fails_on_long_quote(tmp_path: Path):
    p = _write(tmp_path, lambda d: d["clusters"][0].update(fit_note='"one two three four five six seven eight nine"'))
    with pytest.raises(ValueError, match="quotes over"):
        cr.get_interpretation(p)


def test_fails_on_unknown_field_or_grade(tmp_path: Path):
    p = _write(tmp_path, lambda d: d["clusters"][0].update(fit="good"))
    with pytest.raises(ValidationError):
        cr.get_interpretation(p)
    p = _write(tmp_path, lambda d: d.update(extra=1))
    with pytest.raises(ValidationError):
        cr.get_interpretation(p)


def test_fails_on_missing_metrics(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        cr.get_cluster_metrics(tmp_path, "nothing", "two_level", {})
