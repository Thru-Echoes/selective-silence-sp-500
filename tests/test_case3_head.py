"""Tests of the projection-head check of case 3 (scripts/run_case3_head.py).

The helper functions run against small made-up vectors; the committed results are checked for
agreement with one another and with the placement they are compared with. No source text is read.
"""

from __future__ import annotations

import pytest

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import run_case3_head as hd  # noqa: E402

OUT = REPO / "results/corporate_presidential/case3_rebuild/head/extended_centred"
PLACEMENT = REPO / "results/corporate_presidential/case3_rebuild/placement/extended_centred"




pytestmark = pytest.mark.skipif(not OUT.exists(),
                                reason="tests the extended map variant, which is not the chapter's map and is not in this repository")


def _made_up_map() -> dict[str, np.ndarray]:
    """Three groups of 60 unit vectors with map positions far apart, four passages to a document."""
    rng = np.random.default_rng(3)
    centres = np.eye(3, 12)
    x = np.vstack([c + 0.05 * rng.normal(size=(60, 12)) for c in centres]).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    labels = np.repeat(np.arange(3), 60)
    y = (np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]])[labels] + 0.1 * rng.normal(size=(180, 2))).astype(np.float32)
    return {"x": x, "y": y, "labels": labels, "parents": np.array([f"doc{i // 4}" for i in range(180)])}


def test_neighbour_rule_puts_a_passage_in_its_group() -> None:
    ref = _made_up_map()
    probe = ref["x"][[0, 60, 120]] + 0.01
    probe /= np.linalg.norm(probe, axis=1, keepdims=True)
    pos = hd.get_neighbour_positions(probe.astype(np.float32), ref["x"], ref["y"])
    assert pos.shape == (3, 2)
    assert hd.get_cluster_votes(pos, ref["y"], ref["labels"]).tolist() == [0, 1, 2]
    # a position in the middle of one group is voted into that group, whatever produced it
    assert hd.get_cluster_votes(np.array([[10.0, 0.0]], dtype=np.float32), ref["y"], ref["labels"]).tolist() == [1]


def test_folds_keep_documents_whole_and_cover_every_passage() -> None:
    ref = _made_up_map()
    folds = hd.get_folds(ref, seed=7)
    assert len(folds) == hd.FOLDS
    held = np.concatenate([test for _, test in folds])
    assert sorted(held.tolist()) == list(range(180))
    for train, test in folds:
        assert not set(ref["parents"][train]) & set(ref["parents"][test])
    assert all(np.array_equal(a[1], b[1]) for a, b in zip(folds, hd.get_folds(ref, seed=7)))


def test_measures_of_a_perfect_and_a_shifted_prediction() -> None:
    ref = _made_up_map()
    perfect = hd.get_measures(ref["y"], ref["y"], ref["labels"], ref["labels"], unit=0.5)
    assert perfect["in_own_cluster"] == 1.0 and perfect["adjusted_rand"] == 1.0 and perfect["miss"] == 0.0
    assert perfect["distance_correlation"] > 0.999
    shifted = hd.get_measures(ref["y"], ref["y"] + 1.0, ref["labels"], np.roll(ref["labels"], 60), unit=0.5)
    assert shifted["in_own_cluster"] == 0.0 and abs(shifted["miss"] - np.sqrt(2) / 0.5) < 1e-3  # every point moved by (1, 1)


def test_training_rows_leave_no_batch_of_one() -> None:
    assert hd.get_trainable_rows(4799, 64, 2) == 4799 and hd.get_trainable_rows(4800, 64, 2) == 4800
    assert hd.get_trainable_rows(4801, 64, 2) == 4800  # 75 batches of 64 and one passage over
    assert hd.get_trainable_rows(130, 64, 2) == 128  # 130 splits into inner halves of 65; 129 leaves one over
    for n in range(200, 400):
        k = hd.get_trainable_rows(n, 64, 2)
        assert n - 3 <= k <= n and all(size % 64 != 1 for size in (k, k // 2, k - k // 2))


def _made_up_reference() -> dict:
    """The made-up map with what the check reads beside it: two cuts, kinds of speech, a sample table."""
    m = _made_up_map()
    groups = np.array([hd.sm.MAP_GROUPS[i % 4] for i in range(180)])
    sample = pd.DataFrame({"id": [f"p{i}" for i in range(180)], "group": groups, "owner": "acme", "term": "biden", "subject": "climate"})
    words = {c: [f"word{c}"] for c in range(3)}
    return m | {"cuts": {"two_level": m["labels"], "fine": m["labels"]}, "groups": groups, "coords": m["y"], "sample": sample,
                "words": {"two_level": words, "fine": words}}


def test_vote_gives_the_largest_cluster_and_its_share() -> None:
    cluster, share = hd.get_vote(np.array([[0, 0, 1, 1, 2], [2, 2, 2, 1, 0], [1, 1, 1, 1, 1]]))
    assert cluster.tolist() == [0, 2, 1] and share.tolist() == [0.4, 0.6, 1.0]


def test_heldout_measures_of_a_perfect_and_a_misplaced_method() -> None:
    ref = _made_up_reference()
    folds = hd.get_folds(ref, seed=7)
    perfect = hd.get_heldout(ref, folds, ref["y"], unit=0.5)
    assert perfect["in_own_cluster"] == 1.0 and perfect["in_own_cluster_fine_cut"] == 1.0 and perfect["neighbour_recall"] == 1.0
    assert perfect["with_a_majority"] == 1.0 and len(perfect["in_own_cluster_by_fold"]) == hd.FOLDS and perfect["miss"] == 0.0
    assert set(perfect["in_own_cluster_by_kind_of_speech"]) == set(hd.sm.MAP_GROUPS)
    moved = ref["y"].copy()
    moved[ref["labels"] == 0] = [10.0, 0.0]  # every passage of the first group predicted in the middle of the second
    wrong = hd.get_heldout(ref, folds, moved, unit=0.5)
    assert abs(wrong["in_own_cluster"] - 2 / 3) < 1e-3 and wrong["in_own_cluster_by_cluster"]["0"] == 0.0
    assert wrong["neighbour_recall"] < perfect["neighbour_recall"] and wrong["miss_90th"] > 1.0
    placed = hd.get_rule_as_placed(ref, folds)
    assert set(placed) == set(hd.CUTS) and placed["two_level"]["in_own_cluster_of_those_given_a_cluster"] == 1.0


def test_cluster_table_counts_map_and_placed_passages_apart_by_source() -> None:
    ref = _made_up_reference()
    frame = pd.DataFrame({
        "kind": ["speech", "written", "written", "control_unrelated", "speech"],
        "id": ["a", "b", "c", "d", "e"], "group": ["calls_answers", "reports", "pres_written", "reports", "calls_prepared"],
        "owner": ["acme", "acme", "president", "acme", "clientco"], "term": ["obama", "biden", "biden", "biden", "trump_2"],
        "subject": ["climate"] * 5, "rule__two_level": [1, 1, 2, 1, -1]})
    table = hd.get_cluster_table(ref, "two_level", frame, "rule__two_level").set_index("cluster")
    assert table["forms_the_map"].tolist() == [60, 60, 60] and table["passages"].tolist() == [60, 62, 61]  # the control and the unplaced one are left out
    assert table.loc[1, "calls_obama"] == 1 and table.loc[1, "reports_biden"] == 1 and table.loc[2, "presidential_biden"] == 15 + 1
    assert table.loc[1, "reports"] == 1 and table.loc[0, "words"] == "word0"


def test_ids_hash_depends_on_order() -> None:
    assert hd.get_ids_hash(["a", "b"]) != hd.get_ids_hash(["b", "a"]) and hd.get_ids_hash(["a", "b"]) == hd.get_ids_hash(["a", "b"])


def test_committed_check_agrees_with_itself() -> None:
    held = json.loads((OUT / "heldout.json").read_text())
    assert set(held["methods"]) == set(hd.METHODS) and set(held["settings"]) == set(hd.SETTINGS)
    for m in held["methods"].values():
        table = np.array(m["own_cluster_by_voted_cluster"])
        assert m["passages"] == held["map_passages"] == int(table.sum())
        assert abs(np.trace(table) / table.sum() - m["in_own_cluster"]) < 1e-4  # the diagonal is the share in their own cluster
        assert len(m["in_own_cluster_by_fold"]) == held["folds"] and 0.0 <= m["neighbour_recall"] <= 1.0
    assert held["best_head"] == max(hd.HEADS, key=lambda k: held["methods"][k]["in_own_cluster"])
    assert held["training_passages_by_fold"]["used"] == [hd.get_trainable_rows(n) for n in held["training_passages_by_fold"]["available"]]
    assert held["true_position"]["in_own_cluster"] > max(m["in_own_cluster"] for m in held["methods"].values())


def test_committed_projection_agrees_with_the_placement() -> None:
    held, proj = json.loads((OUT / "heldout.json").read_text()), json.loads((OUT / "projection.json").read_text())
    placed = json.loads((PLACEMENT / "placement_summary.json").read_text())["versions"]["two_level"]["by_kind_and_source"]
    frame = pd.read_csv(OUT / "placed_by_rule.csv.gz", keep_default_na=False)
    assert "text" not in frame.columns and len(frame) == proj["pool_passages"] and tuple(proj["rules"]) == hd.RULES
    for key, row in placed.items():  # the neighbour rule here is the placement's own
        mine = proj["results"]["two_level"]["neighbour"]["by_kind_and_source"][key]
        assert all(mine[k] == row[k] for k in ("passages", "pass_the_background_comparison", "placed"))
    real = frame["kind"].isin(["speech", "written"])
    for cut in hd.CUTS:
        for rule in hd.RULES:
            result = proj["results"][cut][rule]
            assert result["eligible_passages_placed"] == int((real & (frame[f"{rule}__{cut}"] >= 0)).sum())
            assert result["of_those_in_the_same_cluster"] <= result["placed_by_this_rule_and_the_neighbour_rule"] <= result["eligible_passages_placed"]
            table = pd.read_csv(OUT / f"clusters__{rule}__{cut}.csv")
            assert int(table["passages"].to_numpy().sum()) == held["map_passages"] + result["eligible_passages_placed"]
            assert int(table["forms_the_map"].to_numpy().sum()) == held["map_passages"] and len(table) == proj["cuts"][cut]
            assert not (frame.loc[~frame["passes"].astype(str).str.lower().eq("true"), f"{rule}__{cut}"] >= 0).any()  # no cluster without passing
        assert (OUT / f"map__{hd.RULES[0]}.png").exists()


def test_committed_bundle_recomputes_the_record_without_local_data() -> None:
    held = json.loads((OUT / "heldout.json").read_text())
    m, positions = np.load(OUT / "map_positions.npz"), np.load(OUT / "heldout_positions.npz")
    y, labels, fold = m["consensus"], m["two_level"], m["fold"]
    assert set(positions.files) == set(hd.METHODS) and len(y) == held["map_passages"] and sorted(set(fold.tolist())) == [1, 2, 3, 4, 5]
    for method in hd.METHODS:  # the share in their own cluster, worked out again from the committed positions alone
        voted = np.zeros(len(y), dtype=int)
        for f in range(1, hd.FOLDS + 1):
            train, test = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
            train = train[: hd.get_trainable_rows(len(train))]
            voted[test] = hd.get_cluster_votes(positions[method][test], y[train], labels[train])
        assert abs(float((voted == labels).mean()) - held["methods"][method]["in_own_cluster"]) < 1e-4
    table = pd.read_csv(OUT / "heldout_by_passage.csv.gz")
    assert len(table) == len(y) and "text" not in table.columns and list(table["id"]) == m["ids"].tolist()
    assert abs(float((table["neighbour__cluster"] == table["own_cluster"]).to_numpy().mean()) - held["methods"]["neighbour"]["in_own_cluster"]) < 1e-4


def test_saved_heads_load_and_reproduce_their_probe() -> None:
    probe = np.load(OUT / "model_probe.npz")
    environment = json.loads((OUT / "environment.json").read_text())
    for key in hd.HEADS:
        record = json.loads((OUT / "models" / f"{key}.json").read_text())
        # positions are of the order of 10; a second training on the same machine gave no difference at all
        assert record["largest_difference_from_the_positions_kept_before"] <= 1e-4
        head = hd.get_saved_head("extended_centred", key)
        assert np.allclose(head.forward(probe["probe"]), probe[key], atol=1e-4)
        pool = np.load(OUT / f"pool_positions__{key}.npz")["consensus"]
        assert pool.shape == (environment["inputs"]["pool_passages"], record["output_dimensions"])
    assert set(np.load(OUT / "centring_averages.npz").files) == set(hd.SOURCES)
