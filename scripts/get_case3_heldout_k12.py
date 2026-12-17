"""Held-out check of the placement rules at the chapter's cut: single k-means, 12 clusters, on the
core map ``env_pres_unit_core_centred``.

The earlier check (``run_case3_head.py check``) was run at the 21-cluster cut, and REAP's
projection head was trained with those 21-cluster labels in its loss. This check redoes it for the
12-cluster cut:
- folds: five, by document, stratified by the 12 clusters (seed position 45, as before);
- methods, each predicting a held-out passage's map position from the other four folds:
  - ``head``: REAP's head, setting ``reap_1024_256_d0.1`` (the best on the earlier check), trained
    with the 12-cluster labels (training seed position 46, as before);
  - ``neighbour_position``: the mean map position of the nearest map passages in text space; it
    is voted exactly like the head, so the pair compares the two ways of finding a position
    with the same vote;
  - ``true_position``: the passage's own position, as the ceiling for any position-based rule;
- ``neighbour_rule_as_placed``: the similarity-weighted vote in text space that the placement
  uses, with its calibrated vote size;
- ``head_pool``: the head retrained on the whole map with the 12-cluster labels, placing every
  pool passage, compared with the head trained on the 21-cluster labels (as used in the cut
  exploration and the subject-fit sample).

Measures per method are ``run_case3_head.get_heldout``'s: own cluster, adjusted Rand index,
neighbour recall, miss, trustworthiness, distance correlation, pull toward the centre.

EXPLORATORY. Side effects: trains networks; writes local fold predictions under
``$REAP_DATA/case3_rebuild/head_k12/`` and the committed record
``case3_rebuild/head/env_pres_unit_core_centred/heldout_k12.json``.
Usage: python scripts/get_case3_heldout_k12.py [--threads N]
Exports: ``main``.
"""

from __future__ import annotations

import argparse
import json
import time
from typing import Any

import numpy as np
import pandas as pd

import run_case3_head as hd

NAME = "env_pres_unit_core_centred"
HEAD = "reap_1024_256_d0.1"


def main() -> None:
    """See the module docstring for side effects."""
    from sklearn.metrics import adjusted_rand_score
    from sklearn.neighbors import NearestNeighbors

    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    import torch
    torch.set_num_threads(a.threads)
    ref, seeds = hd.get_reference(NAME), hd.rb.get_seeds()
    k12 = pd.read_csv(hd.rb._map_dirs(NAME)[1] / "clusters_by_rule.csv")["rule_now"].to_numpy()
    if int(k12.max()) + 1 != 12 or int(k12.min()) < 0:
        raise SystemExit("rule_now is not the 12-cluster cut")
    ref = dict(ref) | {"labels": k12, "cuts": {"two_level": k12, "fine": k12}}  # get_heldout reads these keys
    x, y = ref["x"], ref["y"]
    folds = hd.get_folds(ref, seeds[45] % (2**31))
    local = hd.rb._dd("head_k12", NAME)
    local.mkdir(parents=True, exist_ok=True)
    unit = float(np.median(NearestNeighbors(n_neighbors=2).fit(y).kneighbors(y)[0][:, 1]))
    preds: dict[str, np.ndarray] = {"head": np.zeros_like(y), "neighbour_position": np.zeros_like(y)}
    seconds = {"head": 0.0}
    for f, (train, test) in enumerate(folds):
        train = train[: hd.get_trainable_rows(len(train))]
        part = local / f"heldout_head_fold{f + 1}.npz"
        if part.exists():
            z = np.load(part)
            if not np.array_equal(z["test"], test):
                raise SystemExit("kept predictions belong to other folds")
            preds["head"][test], s = z["pred"], float(z["seconds"])
        else:
            t = time.time()
            p = hd.get_head(x[train], y[train], k12[train], HEAD, seeds[46] % (2**31)).forward(x[test])
            s = time.time() - t
            tmp = part.with_name(part.stem + ".tmp.npz")
            np.savez(tmp, pred=p, test=test, seconds=np.array(s))
            tmp.replace(part)
            preds["head"][test] = p
        seconds["head"] += s
        preds["neighbour_position"][test] = hd.get_neighbour_positions(x[test], x[train], y[train])
        print(f"fold {f + 1}/5 done ({s:.0f} s)", flush=True)
    keep = ["in_own_cluster", "adjusted_rand", "neighbour_recall", "miss", "miss_90th", "trustworthiness", "distance_correlation",
            "distance_from_centre_against_true", "with_a_majority", "in_own_cluster_of_those_with_a_majority", "in_own_cluster_by_kind_of_speech",
            "in_own_cluster_by_cluster", "in_own_cluster_by_fold"]
    methods: dict[str, Any] = {}
    for k, p in preds.items():
        r = hd.get_heldout(ref, folds, p, unit)
        methods[k] = {m: r[m] for m in keep if m in r}
    r = hd.get_heldout(ref, folds, y, unit)
    methods["true_position"] = {m: r[m] for m in keep if m in r}
    placed_rule = hd.get_rule_as_placed(ref, folds)["two_level"]  # the key holds the 12-cluster labels here
    # The whole-map head for the pool, trained with the 12-cluster labels, against the head trained with the 21-cluster labels.
    placed, xp, _ = hd.get_pool(NAME)
    passes = placed["passes"].astype(str).str.lower().eq("true").to_numpy()
    full = local / "pool_head.npz"
    if full.exists():
        pred_pool = np.load(full)["pred"]
    else:
        t = time.time()
        pred_pool = hd.get_head(x[: hd.get_trainable_rows(len(x))], y[: hd.get_trainable_rows(len(x))], k12[: hd.get_trainable_rows(len(x))],
                                HEAD, seeds[46] % (2**31)).forward(xp)
        np.savez(full, pred=pred_pool, seconds=np.array(time.time() - t))
    old = np.load(hd.rb._dd("head", NAME) / f"pool_{HEAD}.npz")["pred"]
    new_c = hd.get_vote(k12[hd.get_nearest(pred_pool, y)])[0]
    old_c = hd.get_vote(k12[hd.get_nearest(old, y)])[0]
    comp = passes & placed["kind"].eq("out_of_sample").to_numpy() & placed["group"].isin(["calls_prepared", "calls_answers", "calls_questions", "reports"]).to_numpy()
    pd.DataFrame({"id": placed["id"], "head_k12_labels": np.where(passes, new_c, -2)}).to_csv(local / "pool_head_k12_clusters.csv.gz", index=False)
    record = {"schema_version": "1.0", "map": NAME, "cut": "kmeans_12 (rule_now)", "status": "EXPLORATORY", "head_setting": HEAD,
              "folds": 5, "fold_rule": "by document, stratified by the 12 clusters", "seed_positions": {"folds": 45, "training": 46},
              "vote": "head, neighbour_position and true_position: vote of the 5 nearest training passages in map coordinates around the position",
              "methods": methods, "neighbour_rule_as_placed": placed_rule, "seconds": seconds,
              "pool": {"company_passages_placed": int(comp.sum()),
                       "head_trained_on_12_cluster_labels_vs_21_cluster_labels_same_cluster": round(float((new_c[comp] == old_c[comp]).mean()), 4),
                       "adjusted_rand": round(float(adjusted_rand_score(old_c[comp], new_c[comp])), 4),
                       "largest_cluster_share_head_k12": round(float(pd.Series(new_c[comp]).value_counts(normalize=True).max()), 4),
                       "by_cluster_head_k12": {str(k): int(v) for k, v in pd.Series(new_c[comp]).value_counts().sort_index().items()}},
              "code_commit": hd.rc.get_code_state(hd.rb.REPO)[0], "built_at_utc": hd.rc.get_now()}
    out = hd.rb.OUT / "head" / NAME / "heldout_k12.json"
    tmp = out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(record, indent=1) + "\n")
    tmp.replace(out)
    print(json.dumps({k: {m: v[m] for m in ("in_own_cluster", "adjusted_rand", "neighbour_recall", "distance_from_centre_against_true")}
                      for k, v in methods.items()}, indent=1))
    print("as placed", placed_rule, "pool", record["pool"])


if __name__ == "__main__":
    main()
