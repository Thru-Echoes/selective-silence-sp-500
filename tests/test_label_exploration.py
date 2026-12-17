"""Tests for label exploration (``scripts/label_exploration``, ``run_label_exploration.py``).

Pure functions are checked on small built inputs with known answers. The
OpenAI client is replaced by a fake that returns scripted JSON (the one paid
external service); validation runs for real. The end-to-end test copies the
committed discovery artifacts into a temporary research root and runs the
reserve, sets, embedding (TF-IDF, and MiniLM when cached locally) and
structure steps for real; it skips, with a reason, when the artifacts are
absent.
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

from label_exploration.edges import EDGE_KINDS, get_edge_selection  # noqa: E402
from label_exploration.passages import (  # noqa: E402
    check_explore_only,
    get_blind_view,
    get_reserve_split,
    get_reserve_value,
)
from label_exploration.reasoner import get_system_from_content, run_reasoner_pass  # noqa: E402
from label_exploration.schemas import (  # noqa: E402
    CategorySystem,
    Dimension,
    DimensionValue,
    ExplorationPassage,
    Partition,
    PassageLabel,
)
from label_exploration.structure import (  # noqa: E402
    get_agreement,
    get_neighbour_index,
    get_neighbour_profiles,
    get_separability,
)

REPO = Path(__file__).resolve().parents[1]
DISCOVERY = REPO / "results" / "corporate_presidential" / "label_discovery"


def _p(pid: str, doc: str, side: str = "presidential", kept: bool = True) -> ExplorationPassage:
    return ExplorationPassage(
        passage_id=pid,
        doc_id=doc,
        side=side,  # type: ignore[arg-type]
        stratum="obama" if side == "presidential" else "Energy",
        keyword_kept=kept,
        keywords=[],
        text=f"text {pid}",
        text_sha256="0" * 64,
    )


def test_reserve_split_is_by_document_deterministic_and_guarded() -> None:
    passages = [_p(f"d{d}-{i}", f"d{d}") for d in range(200) for i in range(2)]
    discovery_docs = {"d1", "d2", "d3"}
    split = get_reserve_split(passages, discovery_docs)
    assert split == get_reserve_split(passages, discovery_docs)
    assert not set(split.explore_doc_ids) & set(split.reserve_doc_ids)
    assert discovery_docs <= set(split.explore_doc_ids)
    assert 70 < len(split.reserve_doc_ids) < 130
    for doc in split.reserve_doc_ids:
        assert get_reserve_value(split.salt, doc) < 0.5
    reserved = [p for p in passages if p.doc_id in set(split.reserve_doc_ids)]
    with pytest.raises(ValueError, match="reserve passages"):
        check_explore_only(reserved[:3], split)
    check_explore_only([p for p in passages if p.doc_id in set(split.explore_doc_ids)], split)


def test_blind_view_hides_metadata_and_is_reproducible() -> None:
    passages = [_p(f"x{i}", f"doc{i}", side="corporate") for i in range(12)]
    rows, blind_map = get_blind_view(passages, seed=7)
    assert (rows, blind_map) == get_blind_view(passages, seed=7)
    assert get_blind_view(passages, seed=8)[1] != blind_map
    assert all(set(r) == {"id", "text"} for r in rows)
    assert sorted(blind_map.values()) == sorted(p.passage_id for p in passages)
    assert all(not r["id"].startswith("x") for r in rows)


def test_agreement_and_neighbour_profiles() -> None:
    a = Partition(partition_id="a", family="t", labels={"1": "x", "2": "x", "3": "y", "4": "y"})
    b = Partition(partition_id="b", family="t", labels={"1": "p", "2": "p", "3": "q", "4": "q"})
    assert get_agreement(a, b).ari == 1.0
    matrix = np.asarray([[1, 0], [0.99, 0.14], [0, 1], [0.14, 0.99]], dtype=float)
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    nbrs = get_neighbour_index(matrix, 1)
    assert nbrs[:, 0].tolist() == [1, 0, 3, 2]
    profiles = get_neighbour_profiles(
        "e",
        ["1", "2", "3", "4"],
        nbrs,
        a.labels,
        {"1": "pres", "2": "corp", "3": "pres", "4": "pres"},
        "g",
    )
    by_group = {p.group: p for p in profiles}
    assert by_group["x"].same_group == 1.0 and by_group["x"].other_source == 1.0
    assert by_group["y"].other_source == 0.0


def test_separability_detects_structure_and_not_noise() -> None:
    rng = np.random.default_rng(0)
    a = rng.normal(size=(30, 8)) + np.array([3] + [0] * 7)
    b = rng.normal(size=(30, 8)) - np.array([3] + [0] * 7)
    m = np.vstack([a, b])
    m /= np.linalg.norm(m, axis=1, keepdims=True)
    labels = ["a"] * 30 + ["b"] * 30
    clear = get_separability("e", m, labels, "a", "b", n_perm=200, seed=1)
    assert clear.knn_accuracy > 0.9 and clear.p_value < 0.05 and clear.axis_auc > 0.9
    assert clear.axis_p_value < 0.05 and clear.axis_null_p95 < clear.axis_auc
    noise = rng.normal(size=(60, 8))
    noise /= np.linalg.norm(noise, axis=1, keepdims=True)
    blurred = get_separability("e", noise, labels, "a", "b", n_perm=200, seed=1)
    assert blurred.p_value > 0.05
    assert blurred.axis_p_value > 0.05
    with pytest.raises(ValueError):
        get_separability("e", m[:3], ["a", "b", "b"], "a", "b")


def _reply(blind_ids: list[str], signed_sign: Any = 1, drop: str | None = None) -> str:
    return json.dumps(
        {
            "dimensions": [
                {
                    "name": "topic",
                    "description": "what it is about",
                    "kind": "categorical",
                    "values": [
                        {"value": "rules", "definition": "d", "sign": None},
                        {"value": "out", "definition": "d", "sign": None},
                    ],
                },
                {
                    "name": "direction",
                    "description": "which way",
                    "kind": "signed",
                    "values": [
                        {"value": "tighten", "definition": "d", "sign": signed_sign},
                        {"value": "loosen", "definition": "d", "sign": -1},
                        {"value": "n/a", "definition": "d", "sign": 0},
                    ],
                },
            ],
            "primary_dimension": "topic",
            "labels": [
                {
                    "id": i,
                    "values": [
                        {"dimension": "topic", "value": "rules"},
                        {"dimension": "direction", "value": "tighten" if n % 2 else "loosen"},
                    ],
                    "edge_case": n == 0,
                    "note": "odd one" if n == 0 else "",
                }
                for n, i in enumerate(blind_ids)
                if i != drop
            ],
            "findings": ["f"],
            "approaches": ["a"],
        }
    )


def test_reasoner_validation_and_retries() -> None:
    blind_map = {"p1": "real-1", "p2": "real-2", "p3": "real-3"}
    system, errors = get_system_from_content(
        _reply(list(blind_map)), blind_map, "s/A", "m", "l", "A"
    )
    assert errors == [] and system is not None
    assert set(system.labels) == {"real-1", "real-2", "real-3"}
    assert system.get_partition("direction").labels["real-2"] == "tighten"
    _, errors = get_system_from_content(
        _reply(list(blind_map), drop="p2"), blind_map, "s", "m", "l", "A"
    )
    assert any("unlabeled" in e for e in errors)
    _, errors = get_system_from_content(
        _reply(list(blind_map), signed_sign=None), blind_map, "s", "m", "l", "A"
    )
    assert errors and "sign" in errors[0]
    replies = iter([_reply(list(blind_map), drop="p1"), _reply(list(blind_map))])

    def create(**_: Any) -> Any:
        return SimpleNamespace(
            id="r",
            model="gpt-test",
            system_fingerprint=None,
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=next(replies)), finish_reason="stop"
                )
            ],
            usage=SimpleNamespace(
                prompt_tokens=5, completion_tokens=7, completion_tokens_details=None
            ),
        )

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    rows = [{"id": k, "text": "t"} for k in blind_map]
    system, logs = run_reasoner_pass(
        client, "gpt-test", "high", 1000, "taxonomy", rows, blind_map, "s/A", "A"
    )
    assert system is not None and len(logs) == 2 and logs[0]["validation_errors"]


def test_category_system_rejects_values_outside_their_dimension() -> None:
    dim = Dimension(
        name="topic",
        description="d",
        kind="categorical",
        values=[
            DimensionValue(value="a", definition="d"),
            DimensionValue(value="b", definition="d"),
        ],
    )
    with pytest.raises(ValueError):
        CategorySystem(
            system_id="s",
            coder="c",
            lens="l",
            set_id="x",
            primary_dimension="topic",
            dimensions=[dim],
            labels={"p": PassageLabel(values={"topic": "z"}, edge_case=False)},
            findings=[],
            approaches=[],
        )


def test_edge_selection_fills_every_kind_without_repeats() -> None:
    ids = [f"w{i}" for i in range(400)]
    doc_of = {i: f"doc-{i}" for i in ids}
    side_of = {i: ("corporate" if n % 3 == 0 else "presidential") for n, i in enumerate(ids)}
    score = {i: (n % 17) / 17 for n, i in enumerate(ids)}
    sel = get_edge_selection(
        per_kind=6,
        seed=3,
        doc_of=doc_of,
        side_of=side_of,
        near_miss_ids=ids[:100],
        kept_presidential_ids=[i for i in ids[100:] if side_of[i] == "presidential"],
        kept_ids=ids[100:],
        relevance_score=score,
        contested_ids=ids[300:],
        contest_score=score,
        other_source_share=score,
        isolation=score,
    )
    picked = [i for k in EDGE_KINDS for i in sel[k]]
    assert all(len(sel[k]) == 6 for k in EDGE_KINDS)
    assert len(set(picked)) == len(picked)


def test_exploration_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    needed = [
        "d0_passage_pool",
        "d1_discovery_sample",
        "d2_open_coding",
        "d3_codebooks",
        "d4_crosswalk",
    ]
    if not all((DISCOVERY / n).is_dir() for n in needed):
        pytest.skip("committed label-discovery artifacts are not present in this checkout")
    target = tmp_path / "results" / "corporate_presidential" / "label_discovery"
    for name in needed:
        shutil.copytree(DISCOVERY / name, target / name)
    monkeypatch.setenv("REAP_EXPLORATION_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    import run_label_exploration as drv

    root = ["--research-root", str(tmp_path)]
    assert drv.main([*root, "reserve"]) == 0
    assert drv.main([*root, "sets"]) == 0
    split, _ = drv.get_split(tmp_path)
    by_id = drv.get_all_passages(tmp_path)
    for set_id in ("discovery", "wide", "claude_c1"):
        pset, _ = drv.get_passage_set(tmp_path, set_id, by_id)
        check_explore_only(pset.passages, split)
    encoders = ["tfidf"]
    cached = Path(
        "~/.cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2"
    ).expanduser()
    if cached.is_dir():
        encoders.append("minilm_l6")
    assert drv.main([*root, "embed", "--set", "discovery", "--encoders", *encoders]) == 0
    assert drv.main([*root, "structure", "--encoders", *encoders]) == 0
    out = tmp_path / drv.EXPLORATION / "e2_structure"
    summary = list(csv.DictReader((out / "agreement_summary.csv").open()))
    assert {r["encoder"] for r in summary} == set(encoders)
    # One summary row per encoder, method, K and reference labeling.
    assert len(summary) == len(encoders) * 2 * len(drv.K_GRID) * 5
    _ids, matrix, ref, _ = drv.get_embedding(tmp_path, "discovery", "tfidf")
    assert matrix.shape == (450, ref.dim) and np.allclose(
        np.linalg.norm(matrix, axis=1), 1, atol=1e-4
    )
    record = json.loads((out / "bundle.json").read_text())
    assert record["citability"] == "exploratory" and record["cache_inputs"]


def _system(system_id: str, labels: dict[str, tuple[str, str]]) -> CategorySystem:
    return CategorySystem(
        system_id=system_id,
        coder="c",
        lens="l",
        set_id="discovery_A",
        primary_dimension="topic",
        dimensions=[
            Dimension(
                name="topic",
                description="d",
                kind="categorical",
                values=[
                    DimensionValue(value=v, definition="d") for v in ("rules", "energy", "out")
                ],
            ),
            Dimension(
                name="direction",
                description="d",
                kind="signed",
                values=[
                    DimensionValue(value="up", definition="d", sign=1),
                    DimensionValue(value="down", definition="d", sign=-1),
                    DimensionValue(value="na", definition="d", sign=0),
                ],
            ),
        ],
        labels={
            pid: PassageLabel(values={"topic": t, "direction": d}, edge_case=False)
            for pid, (t, d) in labels.items()
        },
        findings=[],
        approaches=[],
    )


def test_alignment_validation_and_concept_mapping() -> None:
    from label_discovery.crosswalk import ConceptGroup
    from label_exploration.align import get_alignment_from_content, get_concept_partition
    from label_exploration.compare import get_collapsed, get_d4_concept_partition, get_sign_labels

    s = _system("s/A", {"p1": ("rules", "up"), "p2": ("energy", "down"), "p3": ("out", "na")})
    group = ConceptGroup(
        group_id="G01",
        name="g",
        definition="d",
        suggested_family="f",
        members=["x::y"],
        deductive_frames=[],
    )
    good = {
        "concepts": [
            {
                "concept_id": "K1",
                "name": "rules",
                "definition": "d",
                "out_of_scope": False,
                "members": ["s/A::rules", "D4::G01"],
            },
            {
                "concept_id": "K2",
                "name": "energy",
                "definition": "d",
                "out_of_scope": False,
                "members": ["s/A::energy"],
            },
            {
                "concept_id": "K3",
                "name": "out",
                "definition": "d",
                "out_of_scope": True,
                "members": ["s/A::out"],
            },
        ],
        "facet_types": [
            {
                "facet_id": "F1",
                "name": "direction",
                "definition": "d",
                "members": ["s/A::direction"],
            }
        ],
        "observations": [],
    }
    alignment, errors = get_alignment_from_content(json.dumps(good), [s], [group])
    assert errors == [] and alignment is not None
    concept = get_collapsed(get_concept_partition(s, alignment), alignment)
    assert concept.labels == {"p1": "K1", "p2": "K2", "p3": "OUT"}
    d4 = get_d4_concept_partition(
        Partition(partition_id="ref/d4", family="d", labels={"p1": "G01", "p2": "Other"}), alignment
    )
    assert d4.labels == {"p1": "K1", "p2": "OUT"}
    assert get_sign_labels(s, "direction") == {"p1": "+", "p2": "-", "p3": "0"}
    bad = dict(good, concepts=good["concepts"][:2])
    _, errors = get_alignment_from_content(json.dumps(bad), [s], [group])
    assert any("not placed" in e for e in errors)


def test_knn_purity_against_chance() -> None:
    from label_exploration.compare import get_knn_purity

    rng = np.random.default_rng(1)
    m = np.vstack([rng.normal(size=(20, 4)) + 4, rng.normal(size=(20, 4)) - 4])
    m /= np.linalg.norm(m, axis=1, keepdims=True)
    purity, chance = get_knn_purity(m, ["a"] * 20 + ["b"] * 20, 5)
    assert purity > 0.9 and abs(chance - 19 / 39) < 1e-3


def test_cross_source_profiles_find_labels_that_survive_the_source_gap() -> None:
    from label_exploration.structure import get_cross_source_profiles

    rng = np.random.default_rng(2)
    topic_a, topic_b = np.array([5.0, 0, 0, 0]), np.array([0, 5.0, 0, 0])
    rows, labels, sides, ids = [], {}, {}, []
    for n in range(40):
        side = "presidential" if n % 2 else "corporate"
        lab = "a" if n < 20 else "b"
        rows.append((topic_a if lab == "a" else topic_b) + rng.normal(size=4) * 0.3)
        pid = f"x{n}"
        ids.append(pid)
        labels[pid], sides[pid] = lab, side
    m = np.vstack(rows)
    m /= np.linalg.norm(m, axis=1, keepdims=True)
    profiles = get_cross_source_profiles("e", "p", ids, m, labels, sides, 3)
    assert len(profiles) == 4
    assert all(pr.same_label > 0.9 and abs(pr.chance - 0.5) < 1e-9 for pr in profiles)


def test_findings_render_and_reject_em_dashes() -> None:
    from label_exploration.findings import Finding, FindingSet, get_findings_markdown

    item = {
        "finding_id": "X01",
        "verdict": "useful",
        "area": "method",
        "title": "Sources separate",
        "found": "Embeddings separate the two sources.",
        "means": "Placement crosses a gap.",
        "evidence": ["results/x.csv"],
    }
    fs = FindingSet(
        round_id="E-test", caveat="All exploratory.", findings=[Finding.model_validate(item)]
    )
    md = get_findings_markdown(fs)
    assert "**Useful: Sources separate** (X01)" in md and "`results/x.csv`" in md
    with pytest.raises(ValueError):
        FindingSet(
            round_id="E",
            caveat="All exploratory.",
            findings=[Finding.model_validate(dict(item, found="a \u2014 b"))],
        )
