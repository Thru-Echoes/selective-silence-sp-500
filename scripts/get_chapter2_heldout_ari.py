"""Cluster agreement (ARI) of the neighbour vote on held-out reference units at the chapter's 12
clusters, beside the head's and the neighbour positions' values already recorded. EXPLORATORY.

The held-out check of ``scripts/get_case3_heldout_k12.py`` gives, for the vote as the placement
uses it, only the share of held-out units placed in their own cluster (0.9255, the chapter's
92.6%). This script rebuilds the vote's cluster for every held-out unit on the same folds (five,
by document, stratified by the 12 clusters, seed position 45) and the same calibration, checks
that it reproduces the recorded share and vote sizes, and adds the ARI. Nothing is trained.

These values use folds by document and a vote of nearest units, a different recipe from the
default-head check of Table 2.5 (stratified folds, a new k-means of the predicted positions).
They belong beside the shares of Supplement 2.B, not in Table 2.5.

Usage: python scripts/get_chapter2_heldout_ari.py
Side effects: reads the local map and the committed held-out record; writes
``results/corporate_presidential/case3_rebuild/benchmark/tables/heldout_k12_ari.json``.
Exports: ``get_vote_heldout``, ``main``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_case3_head as hd  # noqa: E402
from chapter2_additions import agreement as ag  # noqa: E402
from chapter2_additions import reference as rf  # noqa: E402
from source_combinations import records as rc  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
RECORD = REPO / "results/corporate_presidential/case3_rebuild/head" / rf.NAME / "heldout_k12.json"
OUT = REPO / "results/corporate_presidential/case3_rebuild/benchmark/tables/heldout_k12_ari.json"


def get_vote_heldout(
    ref: dict[str, Any], labels: np.ndarray, folds: list[tuple[np.ndarray, np.ndarray]]
) -> tuple[np.ndarray, list[int]]:
    """The vote's cluster for every held-out unit, and the vote size of each fold, exactly as
    ``run_case3_head.get_rule_as_placed`` computes them. Pure apart from computing neighbours."""
    from source_combinations import placement as pl

    cluster, sizes = np.full(len(labels), -1), []
    for train, test in folds:
        train = train[: hd.get_trainable_rows(len(train))]
        cal = pl.get_calibration(ref["x"][train], ref["parents"][train], labels[train])
        cluster[test] = hd.pj.get_projection(
            ref["x"][test], ref["x"][train], labels[train], ref["coords"][train], cal.k, -np.inf
        )["cluster"].to_numpy()
        sizes.append(int(cal.k))
    return cluster, sizes


def main() -> None:
    """See the module docstring for side effects."""
    ref = hd.get_reference(rf.NAME)
    k12 = pd.read_csv(REPO / rf.MAP_REL / "clusters_by_rule.csv")["rule_now"].to_numpy()
    ref = dict(ref) | {"labels": k12, "cuts": {"two_level": k12, "fine": k12}}
    seeds = rf.get_research_seeds(REPO)
    folds = hd.get_folds(ref, seeds[45] % (2**31))
    cluster, sizes = get_vote_heldout(ref, k12, folds)
    recorded = json.loads(RECORD.read_text())
    share = round(float((cluster == k12).mean()), 4)
    want = recorded["neighbour_rule_as_placed"]
    if share != want["in_own_cluster"] or sizes != want["vote_sizes_by_fold"]:
        raise SystemExit(f"the vote does not reproduce the recorded check: {share} {sizes}")
    m = recorded["methods"]
    commit, dirty = rc.get_code_state(REPO)
    out = {
        "schema_version": "1.0",
        "status": "EXPLORATORY",
        "map": rf.NAME,
        "cut": "kmeans_12 (rule_now)",
        "folds": "five, by document, stratified by the 12 clusters (seed position 45)",
        "vote_as_placed": {
            "in_own_cluster": share,
            "adjusted_rand": ag.get_ari(cluster, k12),
            "vote_sizes_by_fold": sizes,
        },
        "head": {
            "in_own_cluster": m["head"]["in_own_cluster"],
            "adjusted_rand": m["head"]["adjusted_rand"],
            "setting": recorded["head_setting"],
        },
        "neighbour_position": {
            "in_own_cluster": m["neighbour_position"]["in_own_cluster"],
            "adjusted_rand": m["neighbour_position"]["adjusted_rand"],
        },
        "recipe_note": "Different from Table 2.5: folds by document, "
        "cluster by a vote of nearest units. "
        "For Supplement 2.B beside the shares, not for Table 2.5.",
        "source_record": str(RECORD.relative_to(REPO)),
        "source_sha256": rc.get_sha256(RECORD),
        "code_commit": commit,
        "code_dirty": dirty,
        "created_at_utc": rc.get_now(),
    }
    tmp = OUT.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(out, indent=1) + "\n")
    tmp.replace(OUT)
    print(
        json.dumps({k: out[k] for k in ("vote_as_placed", "head", "neighbour_position")}, indent=1)
    )


if __name__ == "__main__":
    main()
