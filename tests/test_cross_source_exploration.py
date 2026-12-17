"""Tests for the cross-source exploration (E7 to E11).

Pure functions are checked on synthetic data with known answers: a mean
shift must remove a pure offset between sources, a fitted rotation must undo
a rotation, co-moving changes must be detected and unrelated ones not. The
OpenAI client is replaced by a fake for the rewrite and advisor passes (the
one paid external service). The end-to-end test runs the ceremonial, bridge
and temporal steps on a copy of the committed results, reading the embedding
cache, and skips with a reason when either is absent.
"""

from __future__ import annotations

import csv
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from label_exploration.bridge import (  # noqa: E402
    get_bridge_score,
    get_mean_shift,
    get_orthogonal_map,
    get_source_nulled,
    get_structure_correlation,
)
from label_exploration.ceremonial import get_ceremonial_reason  # noqa: E402
from label_exploration.temporal import (  # noqa: E402
    get_axis,
    get_changes,
    get_comovement,
    get_period,
)

REPO = Path(__file__).resolve().parents[1]


def test_ceremonial_rule() -> None:
    proc = "proclamations"
    assert (
        get_ceremonial_reason(proc, "Proclamation 10109—National Adoption Month, 2020")
        == "observance"
    )
    assert (
        get_ceremonial_reason(
            proc, "Proclamation 9234—Establishment of the Honouliuli National Monument"
        )
        is None
    )
    assert get_ceremonial_reason(proc, "Proclamation 9106—Earth Day, 2014") == "observance"
    assert (
        get_ceremonial_reason(proc, "Proclamation 9106—Earth Day, 2014", keep_environmental=True)
        is None
    )
    assert (
        get_ceremonial_reason(
            proc, "Proclamation 10895—Adjusting Imports of Aluminum Into the United States"
        )
        is None
    )
    assert (
        get_ceremonial_reason("statements", "Statement on the Death of Edward I. Koch")
        == "ceremonial_title"
    )
    assert (
        get_ceremonial_reason("spoken_remarks", "Remarks on Earth Day in Triangle, Virginia")
        is None
    )
    assert (
        get_ceremonial_reason("executive_orders", "Executive Order on Day One Priorities") is None
    )
    assert get_ceremonial_reason(proc, None) is None


def _two_sources(
    rng: np.random.Generator, offset: float = 3.0
) -> tuple[np.ndarray, list[str], list[str]]:
    """Three shared topics in 6-d, the corporate copy pushed off by a constant offset."""
    topics = np.eye(6)[:3] * 4
    shift = np.zeros(6)
    shift[5] = offset
    rows, sides, labels = [], [], []
    for side in ("presidential", "corporate"):
        for t in range(3):
            for _ in range(15):
                v = topics[t] + rng.normal(size=6) * 0.4 + (shift if side == "corporate" else 0)
                rows.append(v)
                sides.append(side)
                labels.append(f"t{t}")
    m = np.vstack(rows)
    return m / np.linalg.norm(m, axis=1, keepdims=True), sides, labels


def test_mean_shift_and_nulling_close_a_pure_offset() -> None:
    from label_exploration.bridge import fit_apply_mean_shift, get_fit_apply_null, get_probe_auc

    m, sides, labels = _two_sources(np.random.default_rng(0))
    ids = [f"p{i}" for i in range(len(sides))]
    lab = dict(zip(ids, labels, strict=True))
    before = get_bridge_score("e", "none", "t", m, ids, sides, lab)
    shifted = get_bridge_score(
        "e",
        "mean_shift",
        "t",
        get_mean_shift(m, sides),
        ids,
        sides,
        lab,
        probe_transform=fit_apply_mean_shift,
        probe_matrix=m,
    )
    nulled = get_bridge_score(
        "e",
        "null",
        "t",
        get_source_nulled(m, sides, 1),
        ids,
        sides,
        lab,
        probe_transform=get_fit_apply_null(1),
        probe_matrix=m,
    )
    assert before.source_auc > 0.95
    # A pure offset is all that separates the sources here: after the shift the
    # probe no longer beats its own permutation null, and topics still line up.
    shifted_null = get_bridge_score(
        "e",
        "mean_shift",
        "t",
        get_mean_shift(m, sides),
        ids,
        sides,
        lab,
        probe_transform=fit_apply_mean_shift,
        probe_matrix=m,
        n_perm=30,
    )
    assert shifted_null.probe_p > 0.05 and shifted.cross_same >= before.cross_same
    assert nulled.source_auc < before.source_auc
    assert shifted.purity_excess > 0.8
    # Guard: fitting the shift on every row (held-out rows included) leaks the
    # held-out source means and drives the probe far below chance.
    assert get_probe_auc(get_mean_shift(m, sides), sides)[0] < 0.25


def test_orthogonal_map_undoes_a_rotation_on_held_out_passages() -> None:
    rng = np.random.default_rng(1)
    q, _ = np.linalg.qr(rng.normal(size=(6, 6)))
    fit, fit_sides, fit_labels = _two_sources(rng, offset=0.0)
    app, app_sides, app_labels = _two_sources(np.random.default_rng(2), offset=0.0)
    for m, s in ((fit, fit_sides), (app, app_sides)):
        corp = np.asarray(s) == "corporate"
        m[corp] = m[corp] @ q
    ids = [f"p{i}" for i in range(len(app_sides))]
    lab = dict(zip(ids, app_labels, strict=True))
    rotated = get_bridge_score("e", "none", "t", app, ids, app_sides, lab)
    mapped = get_orthogonal_map(fit, fit_sides, fit_labels, app, app_sides, n_components=5)
    fixed = get_bridge_score("e", "map", "t", mapped, ids, app_sides, lab)
    assert fixed.cross_same > rotated.cross_same and fixed.cross_same > 0.9
    with pytest.raises(ValueError):
        get_orthogonal_map(fit, fit_sides, ["only"] * len(fit_sides), app, app_sides)


def test_structure_correlation_finds_shared_arrangement() -> None:
    rng = np.random.default_rng(3)
    centres = rng.normal(size=(6, 8)) * 3
    rows, sides, labels = [], [], []
    for side, offset in (("presidential", 0.0), ("corporate", 5.0)):
        for c in range(6):
            for _ in range(5):
                rows.append(centres[c] + offset + rng.normal(size=8) * 0.3)
                sides.append(side)
                labels.append(f"c{c}")
    m = np.vstack(rows)
    m /= np.linalg.norm(m, axis=1, keepdims=True)
    rho, p, n = get_structure_correlation(
        get_mean_shift(m, sides), sides, labels, n_perm=200, seed=0
    )
    assert n == 6 and rho > 0.7 and p < 0.05
    assert get_structure_correlation(m, sides, ["a"] * len(labels))[2] == 1


def test_comovement_detects_parallel_change_and_ignores_noise() -> None:
    rng = np.random.default_rng(4)
    order = [str(y) for y in range(2010, 2022)]
    steps = {y: rng.normal(size=5) for y in order}
    pres = {
        y: (np.zeros(5) + sum(steps[o] for o in order[: i + 1]), 20) for i, y in enumerate(order)
    }
    corp = {y: (pres[y][0] + 7.0, 20) for y in order}
    noise = {y: (rng.normal(size=5) * 3, 20) for y in order}
    same, p, n = get_comovement(
        get_changes(corp, order), get_changes(pres, order), order, 0, 200, 0
    )
    assert same > 0.99 and p < 0.05 and n == len(order) - 1
    _, p_noise, _ = get_comovement(
        get_changes(noise, order), get_changes(pres, order), order, 0, 200, 0
    )
    assert p_noise > 0.05
    assert (
        get_period(2016) == "obama"
        and get_period(2017) == "trump_1"
        and get_period(2025) == "trump_2"
    )
    axis = get_axis(np.eye(3), ["a", "b", "b"], {"a"}, {"b"})
    assert np.isclose(np.linalg.norm(axis), 1.0)


def _reply(content: str) -> Any:
    return SimpleNamespace(
        id="r",
        model="gpt-test",
        choices=[SimpleNamespace(message=SimpleNamespace(content=content), finish_reason="stop")],
        usage=SimpleNamespace(prompt_tokens=3, completion_tokens=4, completion_tokens_details=None),
    )


def test_rewrites_validate_and_retry() -> None:
    from label_exploration.rewrite import get_rewrite_from_content, run_rewrites

    assert get_rewrite_from_content('{"rewrite": "short"}', "p", "neutral")[0] is None
    good = json.dumps({"rewrite": "The passage states a target to cut emissions by half."})
    assert get_rewrite_from_content(good, "p", "neutral")[0] is not None
    replies = iter(["not json", good, good])
    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **_: _reply(next(replies))))
    )
    rewrites, logs = run_rewrites(client, "m", "neutral", [("p1", "x"), ("p2", "y")], max_workers=1)
    assert len(rewrites) == 2 and len(logs) == 3 and logs[0]["error"]


def test_advisor_schema_and_retry_on_empty_content() -> None:
    from label_exploration.advisor import get_schema, run_structured

    for kind in ("analyst", "advisor", "adversary", "consensus"):
        assert get_schema(kind)["json_schema"]["strict"] is True
    replies = iter(["", json.dumps({"ok": True})])
    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **_: _reply(next(replies))))
    )
    data, logs = run_structured(client, "m", "advisor", "prompt")
    assert data == {"ok": True} and len(logs) == 2 and logs[1]["reasoning_effort"] == "medium"


def test_cross_source_steps_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    results = REPO / "results" / "corporate_presidential"
    cache = Path("~/.cache/reap/label_exploration").expanduser()
    needed = [
        results / "label_exploration" / "e5_alignment",
        cache / "discovery" / "mpnet.npz",
        cache / "wide" / "mpnet.npz",
    ]
    if not all(p.exists() for p in needed):
        pytest.skip("committed exploration results or the local embedding cache are absent")
    target = tmp_path / "results" / "corporate_presidential"
    shutil.copytree(results / "label_discovery", target / "label_discovery")
    shutil.copytree(results / "label_exploration", target / "label_exploration")
    monkeypatch.setenv("REAP_EXPLORATION_CACHE", str(cache))
    import run_cross_source_exploration as drv

    root = ["--research-root", str(tmp_path)]
    assert drv.main([*root, "ceremonial"]) == 0
    assert drv.main([*root, "bridge", "--encoders", "mpnet"]) == 0
    assert drv.main([*root, "temporal", "--encoders", "mpnet"]) == 0
    out = target / "label_exploration"
    scores = list(csv.DictReader((out / "e8_bridge" / "scores.csv").open()))
    none = [
        r for r in scores if r["method"] == "none" and r["scope"] == "all" and r["labels"] == "d4"
    ]
    shift = [
        r
        for r in scores
        if r["method"] == "mean_shift" and r["scope"] == "all" and r["labels"] == "d4"
    ]
    assert len(none) == 1 and len(shift) == 1
    assert float(shift[0]["source_auc"]) <= float(none[0]["source_auc"])
    co = list(csv.DictReader((out / "e9_temporal" / "comovement.csv").open()))
    assert {r["lag"] for r in co} == {"-1", "0", "1"}
    docs = json.loads((out / "e7_ceremonial" / "ceremonial_documents.json").read_text())
    assert set(docs) == {"cp-ceremonial-v1", "cp-ceremonial-v1-env"}
    assert len(docs["cp-ceremonial-v1"]) >= len(docs["cp-ceremonial-v1-env"])
