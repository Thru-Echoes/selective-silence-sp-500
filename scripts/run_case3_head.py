"""REAP's projection head on a centred speech map: a held-out check, and every eligible passage
placed with each setting of the head beside the neighbour rule. EXPLORATORY.

Plan: docs/2026-11-22-case3-projection-head-plan.md. Subcommands:
    check    train each method on four fifths of the map's documents and apply it to the rest
             (``--pilot`` times one training and stops; ``--method`` runs one method, so that
             methods can run side by side; without it the methods' results are combined)
    project  with ``--method``: train that head on the whole map and keep its positions for the
             placement pool; without it: the cluster of every pool passage under each rule (the
             neighbour rule and each setting of the head) and each cut of the map, with tables
    figure   pictures of where the passages land under each rule
    bundle   everything needed to analyse the comparison again without the local data folder: the
             map's coordinates, every method's held-out positions, every head's positions for the
             pool, a table by passage, and a record of the libraries and inputs

``project --method`` also keeps the trained head itself under head/<map>/models/, so that new text
can be placed later by exactly the head reported here; run again, it reports how far its positions
are from the ones kept before.

No rule is declared the winner here: the record gives several measures for every method, and the
pool is placed under every setting of the head, so that the choice stays with the researcher.
Whether a passage belongs on the map at all comes from the background comparison of the placement
(scripts/run_case3_placement.py) under every rule; a head gives every passage a position.

Committed outputs go to results/corporate_presidential/case3_rebuild/head/<map>/; nothing holds
passage text. Seeds by position in seeds/analysis_seed_manifest_v2.json: 45 the folds, 46 training.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_case3_preliminary as pre  # noqa: E402
import run_case3_rebuild as rb  # noqa: E402
from case3_rebuild import figures as fg  # noqa: E402
from case3_rebuild import projection as pj  # noqa: E402
from case3_rebuild import speech_map as sm  # noqa: E402
from source_combinations import records as rc  # noqa: E402

SETTINGS: dict[str, dict[str, Any]] = {
    "reap_128_64_d0.3": {"hidden_layers": [128, 64], "dropout": 0.3},
    "reap_512_128_d0.3": {"hidden_layers": [512, 128], "dropout": 0.3},
    "reap_512_128_d0.1": {"hidden_layers": [512, 128], "dropout": 0.1},
    "reap_1024_256_d0.1": {"hidden_layers": [1024, 256], "dropout": 0.1},
    "linear": {},
}
COMMON = {"alpha": 0.7, "n_folds": 2, "batch_size": 64, "max_epochs": 500, "patience": 50, "lr": 0.001, "weight_decay": 0.0001, "device": "cpu"}
VOTE = 5
FOLDS = 5
RECALL = 10  # neighbours compared between the true and the predicted position
METHODS = (*SETTINGS, "neighbour")
HEADS = tuple(k for k in SETTINGS if k != "linear")  # the settings that place the pool; the linear head is a baseline of the check only
RULES = ("neighbour", *HEADS)
CUTS = {"two_level": "two_level", "fine": "two_level_bar_0.3_small"}  # cut of the map -> its column in the map's cluster files
TERMS = ("obama", "trump_1", "biden", "trump_2")
SOURCES = ("pres_speech", "pres_written", "calls_prepared", "calls_answers", "calls_questions", "reports")
CALLS = ("calls_prepared", "calls_answers", "calls_questions")
PANELS = (("pres_speech", "pres_speech_other", "Presidential speech not in the map"), ("pres_written", "pres_written", "Presidential written text"),
          ("calls_prepared", "calls_prepared_other", "Calls: prepared remarks"), ("calls_answers", "calls_answers_other", "Calls: answers"),
          ("calls_questions", "calls_questions_other", "Calls: analyst questions"), ("reports", "reports", "Reports"))


def get_reference(name: str) -> dict[str, Any]:
    """The map: centred vectors, consensus coordinates, clusters under each cut with their words,
    documents, kinds of speech and flat positions. Reads local and committed files; stops when they
    do not describe the same passages."""
    local, out = rb._map_dirs(name)
    chosen = json.loads((out / "selection.json").read_text())["chosen"]
    z = np.load(local / "maps_draw1" / f"nc{chosen['n_components']}_nn{chosen['n_neighbors']}_md{chosen['min_dist']}.npz")
    sample = pd.read_parquet(local / "sample.parquet")
    rules, finer, layout = pd.read_csv(out / "clusters_by_rule.csv"), pd.read_csv(out / "finer_clusters.csv"), pd.read_csv(out / "layout.csv")
    if any(list(f["id"]) != list(sample["id"]) for f in (rules, finer, layout)):
        raise SystemExit("the map's cluster or layout files do not match its sample")
    cuts = {"two_level": rules[CUTS["two_level"]].to_numpy(), "fine": finer[CUTS["fine"]].to_numpy()}
    if any(int(v.min()) < 0 for v in cuts.values()):
        raise SystemExit("a cut of the map leaves passages without a cluster")
    profile = json.loads((out / "cluster_profile.json").read_text())["rules"][CUTS["two_level"]]["clusters"]
    detail = json.loads((out / "finer_clusters.json").read_text())["versions"][CUTS["fine"]]["clusters_detail"]
    words = {"two_level": {int(c): list(v["words"][:7]) for c, v in profile.items()}, "fine": {int(c): list(v["words"][:7]) for c, v in detail.items()}}
    return {"x": np.load(local / "x.npy").astype(np.float32), "y": z["consensus"].astype(np.float32), "labels": cuts["two_level"], "cuts": cuts,
            "words": words, "parents": sample["parent"].to_numpy(), "groups": sample["group"].to_numpy(), "chosen": chosen,
            "coords": layout[["x", "y"]].to_numpy(), "sample": sample[["id", "group", "owner", "term", "subject"]]}


def get_trainable_rows(n: int, batch: int = COMMON["batch_size"], inner_folds: int = COMMON["n_folds"]) -> int:
    """The largest number of training rows up to ``n`` that leaves no batch of a single row. Pure.

    The package's head normalises each batch, which fails on a batch of one row. It cuts batches
    from all rows in the final training and from the training part of each of its inner folds, so
    all of those sizes are checked.
    """
    def has_batch_of_one(k: int) -> bool:
        test_sizes = {k // inner_folds, k // inner_folds + (1 if k % inner_folds else 0)}
        return any(size % batch == 1 for size in {k} | {k - t for t in test_sizes})

    while n > batch and has_batch_of_one(n):
        n -= 1
    return n


def get_head(x: np.ndarray, y: np.ndarray, labels: np.ndarray, key: str, seed: int) -> Any:
    """A projection head of the REAP package trained on (x, y). Side effect: trains a network."""
    from reap.projection import LinearProjectionHead, train_projection_head

    extra = {"head_factory": lambda i, o: LinearProjectionHead(i, o)} if key == "linear" else SETTINGS[key]
    return train_projection_head(x, y, labels, seed=seed, **COMMON, **extra)["model"]


def get_neighbour_positions(x_probe: np.ndarray, x_train: np.ndarray, y_train: np.ndarray) -> np.ndarray:
    """The neighbour rule: the similarity-weighted mean map position of the ``VOTE`` nearest training passages. Pure."""
    out = np.empty((len(x_probe), y_train.shape[1]), dtype=np.float32)
    for i in range(0, len(x_probe), 4096):
        s = x_probe[i: i + 4096] @ x_train.T
        idx = np.argsort(-s, axis=1)[:, :VOTE]
        w = np.clip(np.take_along_axis(s, idx, axis=1), 0, None)
        w = np.where(w.sum(axis=1, keepdims=True) > 0, w / np.where(w.sum(axis=1, keepdims=True) > 0, w.sum(axis=1, keepdims=True), 1), 1.0 / VOTE)
        out[i: i + 4096] = (y_train[idx] * w[:, :, None]).sum(axis=1)
    return out


def get_nearest(y_probe: np.ndarray, y_ref: np.ndarray, k: int = VOTE) -> np.ndarray:
    """Row numbers of the ``k`` reference passages nearest to each probe position in map coordinates, nearest first. Pure."""
    from sklearn.neighbors import NearestNeighbors

    return NearestNeighbors(n_neighbors=k).fit(y_ref).kneighbors(y_probe, return_distance=False)


def get_spread(y_probe: np.ndarray, y_ref: np.ndarray, unit: float) -> tuple[np.ndarray, np.ndarray]:
    """Two distances of each probe position, in units of ``unit``: to the nearest reference passage
    and to the centre of the reference passages. Pure. A head that is unsure of a passage predicts
    a position towards the middle of the map and between its passages; these show it."""
    from sklearn.neighbors import NearestNeighbors

    nearest = NearestNeighbors(n_neighbors=1).fit(y_ref).kneighbors(y_probe)[0][:, 0]
    return nearest / unit, np.linalg.norm(y_probe - y_ref.mean(axis=0), axis=1) / unit


def get_vote(neighbour_labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(cluster, vote share) from the clusters of each probe's nearest passages (one row per probe). Pure.
    The cluster with most votes wins, the lowest number on a tie; the share is its part of the votes.
    The vote of map passages outside every cluster (-1) is counted in its own column, so it cannot
    wrap round to the last cluster; a probe that wins it gets -3 (placed among unclustered passages)."""
    counts = np.zeros((len(neighbour_labels), int(neighbour_labels.max()) + 2), dtype=int)
    np.add.at(counts, (np.arange(len(neighbour_labels))[:, None], neighbour_labels + 1), 1)
    win = counts.argmax(axis=1) - 1
    return np.where(win < 0, -3, win), counts.max(axis=1) / neighbour_labels.shape[1]


def get_cluster_votes(y_pred: np.ndarray, y_train: np.ndarray, labels_train: np.ndarray) -> np.ndarray:
    """The cluster of each predicted position: the vote of the ``VOTE`` nearest training passages in map coordinates. Pure."""
    return get_vote(labels_train[get_nearest(y_pred, y_train)])[0]


def get_measures(y_true: np.ndarray, y_pred: np.ndarray, labels: np.ndarray, predicted: np.ndarray, unit: float) -> dict[str, float]:
    """Held-out measures of one method that need only positions and clusters. Pure. ``unit`` is the
    median nearest-neighbour distance on the map."""
    from reap.evaluation import compute_distance_correlation
    from sklearn.metrics import adjusted_rand_score

    rng = np.random.default_rng(0)
    pick = rng.choice(len(y_true), size=min(len(y_true), 2000), replace=False)  # the correlation is over pairs; a fixed subsample keeps it quick
    miss = np.linalg.norm(y_pred - y_true, axis=1) / unit
    return {"passages": int(len(labels)), "in_own_cluster": round(float((predicted == labels).mean()), 4),
            "adjusted_rand": round(float(adjusted_rand_score(labels, predicted)), 4),
            "miss": round(float(np.median(miss)), 3), "miss_90th": round(float(np.quantile(miss, 0.9)), 3),
            "distance_correlation": round(float(compute_distance_correlation(y_true[pick], y_pred[pick])), 4)}


def get_folds(ref: dict[str, Any], seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Five folds of the map's passages by document, stratified by cluster. Pure given the seed."""
    from sklearn.model_selection import StratifiedGroupKFold

    return list(StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=seed).split(ref["x"], ref["labels"], ref["parents"]))


def get_heldout(ref: dict[str, Any], folds: list[tuple[np.ndarray, np.ndarray]], pred: np.ndarray, unit: float) -> dict[str, Any]:
    """Every held-out measure of one method from its held-out positions ``pred`` (one row per map
    passage, each predicted by the model that did not train on its fold). Pure.

    Beside ``get_measures``: the share in their own cluster at the finer cut and by fold, by kind
    of speech and by cluster; the share with a majority among the ``VOTE`` votes and the share right
    among those; the part of the ``RECALL`` nearest training passages of the true position found
    again around the predicted one; the package's trustworthiness of the predicted positions
    against the text vectors, by fold; how far the predicted positions sit from the nearest
    training passage and from the centre of the map, against the true positions; and the table of
    own cluster (rows) against voted cluster (columns).
    """
    from reap.evaluation import compute_trustworthiness

    n = len(pred)
    cluster = {cut: np.zeros(n, dtype=int) for cut in CUTS}
    share, recall, trust, by_fold = np.zeros(n), np.zeros(n), [], []
    nearest, centre, centre_true = np.zeros(n), np.zeros(n), np.zeros(n)
    for train, test in folds:
        train = train[: get_trainable_rows(len(train))]
        near = get_nearest(pred[test], ref["y"][train], RECALL)
        true = get_nearest(ref["y"][test], ref["y"][train], RECALL)
        for cut in CUTS:
            c, s = get_vote(ref["cuts"][cut][train][near[:, :VOTE]])
            cluster[cut][test] = c
            if cut == "two_level":
                share[test] = s
        recall[test] = [len(set(a) & set(b)) / RECALL for a, b in zip(near.tolist(), true.tolist())]
        trust.append(float(compute_trustworthiness(ref["x"][test], pred[test], n_neighbors=15)))
        nearest[test], centre[test] = get_spread(pred[test], ref["y"][train], unit)
        centre_true[test] = get_spread(ref["y"][test], ref["y"][train], unit)[1]
        by_fold.append(round(float((cluster["two_level"][test] == ref["labels"][test]).mean()), 4))
    right = cluster["two_level"] == ref["labels"]
    majority = share >= 0.5
    out: dict[str, Any] = dict(get_measures(ref["y"], pred, ref["labels"], cluster["two_level"], unit))
    out |= {"in_own_cluster_by_fold": by_fold, "in_own_cluster_fine_cut": round(float((cluster["fine"] == ref["cuts"]["fine"]).mean()), 4),
            "with_a_majority": round(float(majority.mean()), 4), "in_own_cluster_of_those_with_a_majority": round(float(right[majority].mean()), 4),
            "neighbour_recall": round(float(recall.mean()), 4), "trustworthiness": round(float(np.mean(trust)), 4),
            "distance_to_nearest_training_passage": round(float(np.median(nearest)), 2),
            "distance_from_centre_against_true": round(float(centre.mean() / centre_true.mean()), 4),
            "in_own_cluster_by_kind_of_speech": {str(g): round(float(right[ref["groups"] == g].mean()), 4) for g in sorted(set(ref["groups"]))},
            "in_own_cluster_by_cluster": {str(c): round(float(right[ref["labels"] == c].mean()), 4) for c in sorted(set(ref["labels"].tolist()))},
            "own_cluster_by_voted_cluster": pd.crosstab(pd.Series(ref["labels"]), pd.Series(cluster["two_level"])).reindex(
                index=sorted(set(ref["labels"].tolist())), columns=sorted(set(ref["labels"].tolist())), fill_value=0).to_numpy().tolist()}
    return out


def get_rule_as_placed(ref: dict[str, Any], folds: list[tuple[np.ndarray, np.ndarray]]) -> dict[str, Any]:
    """The neighbour rule exactly as the placement uses it (a similarity-weighted vote among the
    nearest map passages in text-vector space, no minimum vote share), on the
    same folds. Pure. For each cut: the share of held-out passages given a cluster, the share in
    their own cluster of all, and of those given a cluster."""
    from source_combinations import placement as pl

    out: dict[str, Any] = {}
    for cut in CUTS:
        cluster, sizes = np.full(len(ref["x"]), -1), []
        for train, test in folds:
            train = train[: get_trainable_rows(len(train))]
            labels = ref["cuts"][cut][train]
            cal = pl.get_calibration(ref["x"][train], ref["parents"][train], labels)
            cluster[test] = pj.get_projection(ref["x"][test], ref["x"][train], labels, ref["coords"][train], cal.k, -np.inf)["cluster"].to_numpy()
            sizes.append(int(cal.k))
        right, placed = cluster == ref["cuts"][cut], cluster >= 0
        out[cut] = {"vote_sizes_by_fold": sizes, "given_a_cluster": round(float(placed.mean()), 4), "in_own_cluster": round(float(right.mean()), 4),
                    "in_own_cluster_of_those_given_a_cluster": round(float(right[placed].mean()), 4)}
    return out


def run_check(args: argparse.Namespace) -> None:
    """The held-out check.

    With ``--method`` it trains that one method on each set of four folds, applies it to the fifth
    and keeps the held-out predictions in the local data folder, so that methods can run side by
    side. Without it, it combines the kept predictions of every method into head/<map>/heldout.json
    and stops when one is missing or was made on other folds. Each fold's predictions are kept as soon
    as the fold is done, so a stopped run resumes. Side effects: trains networks; writes local
    prediction files and the committed record.
    """
    ref, seeds = get_reference(args.name), rb.get_seeds()
    x, y, labels = ref["x"], ref["y"], ref["labels"]
    folds = get_folds(ref, seeds[45] % (2**31))
    local = rb._dd("head", args.name)
    if args.threads:
        import torch

        torch.set_num_threads(args.threads)
    if args.pilot:
        train, _ = folds[0]
        start = time.time()
        get_head(x[train], y[train], labels[train], "reap_128_64_d0.3", seeds[46] % (2**31))
        print(f"pilot: one training of the first setting on {len(train)} passages took {time.time() - start:.0f} s")
        return
    if args.method:
        if args.method not in METHODS:
            raise SystemExit(f"unknown method {args.method}; one of {METHODS}")
        for f, (train, test) in enumerate(folds):
            part = local / f"heldout_{args.method}_fold{f + 1}.npz"
            if part.exists():
                continue  # a fold is kept as soon as it is done, so a stopped run resumes
            train, start = train[: get_trainable_rows(len(train))], time.time()
            if args.method == "neighbour":
                pred = get_neighbour_positions(x[test], x[train], y[train])
            else:
                pred = get_head(x[train], y[train], labels[train], args.method, seeds[46] % (2**31)).forward(x[test])
            votes = get_cluster_votes(pred, y[train], labels[train])
            print(f"fold {f + 1}/{FOLDS} {args.method:20s} in own cluster {float((votes == labels[test]).mean()):.3f} "
                  f"({time.time() - start:.0f} s)", flush=True)
            tmp = part.with_name(part.stem + ".tmp.npz")
            np.savez(tmp, pred=pred, votes=votes, test=test, trained_on=np.array(len(train)), seconds=np.array(time.time() - start))
            tmp.replace(part)
        return
    from sklearn.neighbors import NearestNeighbors

    unit = float(np.median(NearestNeighbors(n_neighbors=2).fit(y).kneighbors(y)[0][:, 1]))
    methods: dict[str, Any] = {}
    trained_on: list[int] = []
    for k in METHODS:
        pred, seconds, trained_on = np.zeros_like(y), 0.0, []
        for f, (train, test) in enumerate(folds):
            part = local / f"heldout_{k}_fold{f + 1}.npz"
            if not part.exists():
                raise SystemExit(f"no held-out predictions yet for {k}, fold {f + 1}")
            z = np.load(part)
            if not np.array_equal(z["test"], test) or int(z["trained_on"]) != get_trainable_rows(len(train)):
                raise SystemExit(f"the held-out predictions of {k}, fold {f + 1}, were made on other folds")
            pred[test] = z["pred"]
            seconds += float(z["seconds"])
            trained_on.append(int(z["trained_on"]))
        methods[k] = get_heldout(ref, folds, pred, unit) | {"seconds": round(seconds, 1)}
    ceiling = get_heldout(ref, folds, y, unit)  # the vote from the true position: what a perfect head would reach
    higher = ("in_own_cluster", "in_own_cluster_fine_cut", "adjusted_rand", "neighbour_recall", "distance_correlation", "trustworthiness")
    best = {m: max(HEADS, key=lambda k: methods[k][m]) for m in higher} | {m: min(HEADS, key=lambda k: methods[k][m]) for m in ("miss", "miss_90th")}
    rb._write_json(rb.OUT / "head" / args.name / "heldout.json", {
        "schema_version": "1.1", "map": args.name, "map_passages": int(len(y)), "folds": FOLDS,
        "clusters": {cut: int(len(set(v.tolist()))) for cut, v in ref["cuts"].items()},
        "fold_rule": "by document, stratified by cluster", "seed_positions": {"folds": 45, "training": 46},
        "cluster_rule": f"vote of the {VOTE} nearest training passages in map coordinates, from the predicted position",
        "measures": {
            "in_own_cluster": "share of held-out passages whose vote gives their own cluster of the two-level cut",
            "in_own_cluster_fine_cut": "the same at the finer cut",
            "adjusted_rand": "adjusted Rand index between the voted and the own clusters",
            "with_a_majority": f"share of held-out passages for which one cluster holds at least half of the {VOTE} votes",
            "in_own_cluster_of_those_with_a_majority": "share in their own cluster among those",
            "neighbour_recall": f"mean part of the {RECALL} training passages nearest to the true position that are also among the {RECALL} nearest to the predicted position",
            "miss": "median distance between predicted and true position, in units of the median distance from a map passage to its nearest neighbour",
            "miss_90th": "the same distance at the ninth decile",
            "distance_correlation": "the package's distance correlation between predicted and true positions, on 2,000 held-out passages",
            "trustworthiness": "the package's trustworthiness of the predicted positions against the text vectors, 15 neighbours, mean over the folds",
            "distance_to_nearest_training_passage": "median distance from the predicted position to the nearest training passage, in the same units; "
                                                    "large values mean positions between the map's passages",
            "distance_from_centre_against_true": "mean distance of the predicted positions from the centre of the map, divided by the same for the "
                                                 "true positions; below 1 means the method pulls passages towards the middle",
            "own_cluster_by_voted_cluster": "passages by own cluster (rows) and voted cluster (columns), clusters in ascending order"},
        "miss_unit_value": round(unit, 4), "settings": {k: SETTINGS[k] | COMMON for k in SETTINGS}, "methods": methods,
        "true_position": {k: ceiling[k] for k in ("in_own_cluster", "in_own_cluster_fine_cut", "with_a_majority", "trustworthiness",
                                                  "distance_to_nearest_training_passage")},
        "neighbour_rule_as_the_placement_uses_it": get_rule_as_placed(ref, folds),
        "best_head_by_measure": best, "best_head": best["in_own_cluster"],
        "training_passages_by_fold": {"available": [int(len(train)) for train, _ in folds], "used": trained_on},
        "note": "no head is declared the winner: best_head_by_measure names the setting of the package's head that leads on each measure, and "
                "best_head repeats the one for in_own_cluster. Each method ran as its own process; seconds are for all five folds. Where the "
                "number of training passages would leave a last batch of one passage, which the package's head cannot train on, the last "
                "training passage is left out, for every method alike.",
        "built_at_utc": rc.get_now(), "code_commit": rc.get_code_state(rb.REPO)[0]})
    for k, v in methods.items():
        print(f"{k:20s} own {v['in_own_cluster']:.3f} fine {v['in_own_cluster_fine_cut']:.3f} recall {v['neighbour_recall']:.3f} miss {v['miss']:.2f} "
              f"dcor {v['distance_correlation']:.3f} trust {v['trustworthiness']:.3f}")
    print("best head by measure:", best)


def get_pool(name: str) -> tuple[pd.DataFrame, np.ndarray, dict[str, np.ndarray]]:
    """The placement pool without its background: one row per passage with the placement's own
    result, the centred text vectors in the same order, and the average vector removed from each
    source (the map's own averages for the kinds of speech, the pool's for written text). Reads the
    placement's local passages, its committed results and the vector cache; stops when they disagree."""
    passages = pd.read_parquet(rb._dd("placement", name) / "passages.parquet")
    placed = pd.read_csv(rb.OUT / "placement" / name / "placed.csv.gz", keep_default_na=False)
    x_raw, _ = rb.get_vectors(rb._dd("speech_map", "_vectors"), "e5_large_v2", list(passages["id"]), list(passages["text"]))
    groups, kinds = passages["group"].to_numpy(), passages["kind"].to_numpy()
    other = np.isin(kinds, list(sm.OTHER_SOURCE_KINDS))
    means = dict(pre.get_map(name)["means"]) | sm.get_group_means(x_raw[other], groups[other])
    keep = kinds != "background"
    if list(passages.loc[keep, "id"]) != list(placed["id"]):
        raise SystemExit("the placement's passages and results do not match")
    return placed, sm.get_centred(x_raw, groups, means)[keep].astype(np.float32), {str(k): np.asarray(v, dtype=np.float32) for k, v in means.items()}


def get_ids_hash(ids: list[str]) -> str:
    """A hash of an ordered list of passage ids, to tie kept positions to their passages. Pure."""
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()


def get_cluster_table(ref: dict[str, Any], cut: str, frame: pd.DataFrame, column: str) -> pd.DataFrame:
    """One row per cluster of a cut: its words, whose cluster it is, and the passages in it (those
    that form the map and those placed under ``column``), by source and by presidential term for
    presidents, calls and reports apart. Pure."""
    labels = ref["cuts"][cut]
    in_map = pd.DataFrame(ref["sample"]).assign(cluster=labels)
    later = pd.DataFrame(frame.loc[frame["kind"].isin(list(sm.PROJECTED_KINDS)) & (frame[column] >= 0), ["id", "group", "owner", "term", "subject"]]).assign(
        cluster=frame.loc[frame["kind"].isin(list(sm.PROJECTED_KINDS)) & (frame[column] >= 0), column].to_numpy())
    both = pd.DataFrame(pd.concat([in_map, later], ignore_index=True))
    kinds = pj.get_cluster_kinds(labels, ref["groups"])
    rows = []
    for c in sorted(kinds):
        sub = both.loc[both["cluster"] == c]
        row: dict[str, Any] = {"cluster": c, "kind": kinds[c], "words": ", ".join(ref["words"][cut][c]), "forms_the_map": int((labels == c).sum()),
                               "passages": int(len(sub))}
        row |= {g: int((sub["group"] == g).sum()) for g in SOURCES}
        for name, groups in (("presidential", ("pres_speech", "pres_written")), ("calls", CALLS), ("reports", ("reports",))):
            part = sub.loc[sub["group"].isin(list(groups))]
            row |= {f"{name}_{t}": int((part["term"] == t).sum()) for t in TERMS}
        rows.append(row)
    return pd.DataFrame(rows)


def run_project(args: argparse.Namespace) -> None:
    """Place the pool under every rule.

    With ``--method`` it trains that setting of the head on the whole map and keeps its positions
    for the pool in the local data folder. Without it, it gives every pool passage a cluster under
    the neighbour rule and under each setting of the head, at each cut of the map, and writes
    placed_by_rule.csv.gz, one clusters__<rule>__<cut>.csv per rule and cut, and projection.json.
    A passage has a cluster when it passes the placement's background comparison (no minimum vote
    share). Stops when a head's positions are missing or belong to other
    passages, or when the neighbour rule does not reproduce the placement. Side effects: trains a
    network (with ``--method``); reads the placement; writes the files named.
    """
    from source_combinations import placement as pl

    ref, seeds = get_reference(args.name), rb.get_seeds()
    local, out = rb._dd("head", args.name), rb.OUT / "head" / args.name
    placed, x, _ = get_pool(args.name)
    ids = get_ids_hash(list(placed["id"]))
    if args.method:
        if args.method not in HEADS:
            raise SystemExit(f"unknown head {args.method}; one of {HEADS}")
        if args.threads:
            import torch

            torch.set_num_threads(args.threads)
        n_train, start = get_trainable_rows(len(ref["x"])), time.time()
        head = get_head(ref["x"][:n_train], ref["y"][:n_train], ref["labels"][:n_train], args.method, seeds[46] % (2**31))
        pred, seconds = head.forward(x).astype(np.float32), time.time() - start
        models = out / "models"
        models.mkdir(parents=True, exist_ok=True)
        tmp_model = models / f"{args.method}.tmp.pt"
        head.save(str(tmp_model))
        tmp_model.replace(models / f"{args.method}.pt")
        record: dict[str, Any] = {"schema_version": "1.0", "map": args.name, "head": args.method, "settings": SETTINGS[args.method] | COMMON,
                                  "input_dimensions": int(ref["x"].shape[1]), "output_dimensions": int(ref["y"].shape[1]),
                                  "trained_on_passages": n_train, "seed_position": 46, "threads": args.threads or None, "seconds": round(seconds, 1),
                                  "weights_sha256": hashlib.sha256((models / f"{args.method}.pt").read_bytes()).hexdigest()}
        kept = local / f"pool_{args.method}.npz"
        if kept.exists():  # a second training: the kept positions stay, and the record says how far the new ones are from them
            z = np.load(kept)
            if str(z["ids"]) != ids:
                raise SystemExit(f"the positions kept for {args.method} belong to other passages")
            record["largest_difference_from_the_positions_kept_before"] = float(np.abs(z["pred"] - pred).max())
            record["positions_compared"] = int(pred.size)
        else:
            tmp = local / f"pool_{args.method}.tmp.npz"
            np.savez(tmp, pred=pred, ids=np.array(ids), trained_on=np.array(n_train), seconds=np.array(seconds))
            tmp.replace(kept)
        rb._write_json(models / f"{args.method}.json", record | {"built_at_utc": rc.get_now(), "code_commit": rc.get_code_state(rb.REPO)[0]})
        print(f"{args.method}: trained on {n_train} passages ({seconds:.0f} s); largest difference from the kept positions: "
              f"{record.get('largest_difference_from_the_positions_kept_before', 'none kept before')}", flush=True)
        return
    passes = placed["passes"].astype(str).str.lower().eq("true").to_numpy()
    frame = pd.DataFrame(placed[["kind", "half", "id", "group", "subject", "owner", "term", "year"]]).assign(passes=passes)
    vote_sizes: dict[str, int] = {}
    for cut, labels in ref["cuts"].items():
        cal = pl.get_calibration(ref["x"], ref["parents"], labels)
        proj = pj.get_projection(x, ref["x"], labels, ref["coords"], cal.k, -np.inf)
        frame[f"neighbour__{cut}"] = np.where(passes, proj["cluster"].to_numpy(), -1)
        vote_sizes[cut] = int(cal.k)
        if cut == "two_level":
            if not np.array_equal(frame[f"neighbour__{cut}"].to_numpy(), placed["two_level_cluster"].to_numpy()):
                raise SystemExit("the neighbour rule here does not reproduce the placement's clusters")
            frame["neighbour_x"], frame["neighbour_y"] = np.round(proj["x"].to_numpy(), 4), np.round(proj["y"].to_numpy(), 4)
    from sklearn.neighbors import NearestNeighbors

    unit = float(np.median(NearestNeighbors(n_neighbors=2).fit(ref["y"]).kneighbors(ref["y"])[0][:, 1]))
    centre_of = {str(c): round(float(np.linalg.norm(ref["y"][ref["labels"] == c].mean(axis=0) - ref["y"].mean(axis=0)) / unit), 1)
                 for c in sorted(set(ref["labels"].tolist()))}
    positions: dict[str, Any] = {}
    trained: dict[str, Any] = {}
    for key in HEADS:
        part = local / f"pool_{key}.npz"
        if not part.exists():
            raise SystemExit(f"no positions yet for {key}")
        z = np.load(part)
        if str(z["ids"]) != ids:
            raise SystemExit(f"the positions kept for {key} belong to other passages")
        near = get_nearest(z["pred"], ref["y"])
        nearest, centre = get_spread(z["pred"], ref["y"], unit)
        positions[key] = {"|".join(cast(tuple[str, str], k)): {
            "median_distance_to_nearest_map_passage": round(float(np.median(nearest[sub.index.to_numpy()])), 1),
            "mean_distance_from_the_centre_of_the_map": round(float(centre[sub.index.to_numpy()].mean()), 1)} for k, sub in frame.groupby(["kind", "group"])}
        for cut, labels in ref["cuts"].items():
            cluster, _ = get_vote(labels[near])
            frame[f"{key}__{cut}"] = np.where(passes, cluster, -1)  # no minimum vote share, as in the placement
            if cut == "two_level":  # drawn at the mean flat position of the nearest map passages that sit in the winning cluster
                weight = (labels[near] == cluster[:, None]).astype(float)
                xy = (ref["coords"][near] * weight[:, :, None]).sum(axis=1) / weight.sum(axis=1, keepdims=True)
                frame[f"{key}_x"], frame[f"{key}_y"] = np.round(xy[:, 0], 4), np.round(xy[:, 1], 4)
        trained[key] = {"trained_on_passages": int(z["trained_on"]), "seconds": round(float(z["seconds"]), 1)}
    rb._write_frame(out / "placed_by_rule.csv.gz", frame)
    real = frame["kind"].isin(list(sm.PROJECTED_KINDS)).to_numpy()
    summary: dict[str, Any] = {}
    for cut, labels in ref["cuts"].items():
        kinds = pj.get_cluster_kinds(labels, ref["groups"])
        base = frame[f"neighbour__{cut}"].to_numpy()
        summary[cut] = {}
        for rule in RULES:
            mine = frame[f"{rule}__{cut}"].to_numpy()
            rb._write_frame(out / f"clusters__{rule}__{cut}.csv", get_cluster_table(ref, cut, frame, f"{rule}__{cut}"))
            by: dict[str, Any] = {}
            for key, sub in frame.groupby(["kind", "group"]):
                kind, group = cast(tuple[Any, Any], key)
                i = sub.index.to_numpy()
                both = (mine[i] >= 0) & (base[i] >= 0)
                by[f"{kind}|{group}"] = {
                    "passages": int(len(i)), "pass_the_background_comparison": int(passes[i].sum()), "placed": int((mine[i] >= 0).sum()),
                    "to_cluster_kind": {k: int(sum(kinds[int(c)] == k for c in mine[i][mine[i] >= 0])) for k in pj.CLUSTER_KINDS},
                    "placed_by_this_rule_and_the_neighbour_rule": int(both.sum()), "of_those_in_the_same_cluster": int((mine[i][both] == base[i][both]).sum()),
                    "placed_by_this_rule_only": int(((mine[i] >= 0) & (base[i] < 0)).sum()),
                    "placed_by_the_neighbour_rule_only": int(((mine[i] < 0) & (base[i] >= 0)).sum())}
            both = real & (mine >= 0) & (base >= 0)
            summary[cut][rule] = {"by_kind_and_source": by, "eligible_passages_placed": int((real & (mine >= 0)).sum()),
                                  "placed_by_this_rule_and_the_neighbour_rule": int(both.sum()),
                                  "of_those_in_the_same_cluster": int((mine[both] == base[both]).sum())}
    rb._write_json(out / "projection.json", {
        "schema_version": "1.1", "map": args.name, "rules": list(RULES), "cuts": {cut: int(len(set(v.tolist()))) for cut, v in ref["cuts"].items()},
        "what": "every passage of the placement pool given a cluster under the neighbour rule and under each setting of the package's head "
                "trained on the whole map. Under every rule a passage has a cluster only when it passes the placement's background "
                "comparison; there is no minimum vote share. The neighbour rule votes among the nearest map passages in "
                "text-vector space, weighted by similarity; a head votes among the nearest map passages around its predicted position.",
        "vote_size": {"neighbour": vote_sizes, "head": VOTE}, "settings": {k: SETTINGS[k] | COMMON for k in HEADS}, "heads": trained,
        "pool_passages": int(len(frame)), "eligible_passages": int(real.sum()), "results": summary,
        "head_positions": {
            "what": "where each head puts the pool's passages in the map's own coordinates, in units of the median distance from a map passage "
                    "to its nearest neighbour. A head that is unsure predicts towards the middle of the map and between its passages.",
            "map_passages_mean_distance_from_the_centre": round(float(np.linalg.norm(ref["y"] - ref["y"].mean(axis=0), axis=1).mean() / unit), 1),
            "cluster_centres_distance_from_the_centre": centre_of, "by_head_kind_and_source": positions},
        "built_at_utc": rc.get_now(), "code_commit": rc.get_code_state(rb.REPO)[0]})
    for cut in ref["cuts"]:
        for rule in RULES:
            v = summary[cut][rule]
            print(f"{cut:10s} {rule:20s} placed {v['eligible_passages_placed']:6d} both {v['placed_by_this_rule_and_the_neighbour_rule']:6d} "
                  f"same cluster {v['of_those_in_the_same_cluster']:6d}")


def run_figure(args: argparse.Namespace) -> None:
    """One picture per rule: the map, and for each source the passages that rule places, at the
    two-level cut. Side effects: reads placed_by_rule.csv.gz; writes map__<rule>.png. The pictures
    are flat layouts for viewing only."""
    ref, out = get_reference(args.name), rb.OUT / "head" / args.name
    frame = pd.read_csv(out / "placed_by_rule.csv.gz", keep_default_na=False)
    names = {"neighbour": "the neighbour rule"} | {k: f"the head with {' and '.join(str(h) for h in SETTINGS[k]['hidden_layers'])} units, dropout {SETTINGS[k]['dropout']}"
                                                   for k in HEADS}
    for rule in RULES:
        on = frame["kind"].isin(list(sm.PROJECTED_KINDS)) & (frame[f"{rule}__two_level"] >= 0)
        panels = [{"key": key, "title": f"{title}: {int((on & (frame['group'] == group)).sum()):,} placed",
                   "xy": frame.loc[on & (frame["group"] == group), [f"{rule}_x", f"{rule}_y"]].to_numpy(dtype=float)} for group, key, title in PANELS]
        fg.set_projection_figure(ref["coords"], ref["groups"], ref["labels"], panels, out / f"map__{rule}.png",
                                 f"'{args.name}': passages placed by {names[rule]}")
        print(out / f"map__{rule}.png")


def get_saved_head(name: str, key: str) -> Any:
    """A head trained on the whole map, read back from head/<map>/models/. Reads the committed
    weights and their record; stops when the weights are not the recorded ones."""
    from reap.projection import ProjectionHead

    models = rb.OUT / "head" / name / "models"
    record = json.loads((models / f"{key}.json").read_text())
    if hashlib.sha256((models / f"{key}.pt").read_bytes()).hexdigest() != record["weights_sha256"]:
        raise SystemExit(f"the weights of {key} are not the recorded ones")
    head = ProjectionHead(record["input_dimensions"], record["output_dimensions"], hidden_layers=list(record["settings"]["hidden_layers"]),
                          dropout=record["settings"]["dropout"])
    head.load(str(models / f"{key}.pt"))
    return head


def get_environment() -> dict[str, Any]:
    """Versions of what moves the numbers: Python, the platform, the libraries, the REAP package
    and its code state. Reads the installed packages and the package's repository."""
    import platform
    import subprocess

    import reap
    import sklearn
    import torch
    import umap

    package = Path(reap.__file__).resolve().parents[2]
    commit = subprocess.run(["git", "-C", str(package), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(package), "status", "--porcelain", "--", "src"], capture_output=True, text=True, check=True).stdout.strip()
    return {"python": platform.python_version(), "platform": platform.platform(), "torch": torch.__version__, "numpy": np.__version__,
            "scikit_learn": sklearn.__version__, "pandas": pd.__version__, "umap_learn": umap.__version__,
            "reap_package": {"version": reap.__version__, "commit": commit, "source_tree_clean": dirty == ""}, "device": COMMON["device"]}


def run_bundle(args: argparse.Namespace) -> None:
    """Write what a later analysis needs, into head/<map>/, so that it does not depend on the local
    data folder: the map's coordinates and folds, every method's held-out positions, every head's
    positions for the pool, a table by passage, a probe for the saved heads, and the environment.
    None of it holds passage text. Side effects: reads the local positions; writes the files named."""
    from sklearn.neighbors import NearestNeighbors

    ref, seeds = get_reference(args.name), rb.get_seeds()
    local, out = rb._dd("head", args.name), rb.OUT / "head" / args.name
    y, sample = ref["y"], ref["sample"]
    folds = get_folds(ref, seeds[45] % (2**31))
    fold = np.zeros(len(y), dtype=int)
    for f, (_, test) in enumerate(folds):
        fold[test] = f + 1
    unit = float(np.median(NearestNeighbors(n_neighbors=2).fit(y).kneighbors(y)[0][:, 1]))

    def set_npz(path: Path, **arrays: np.ndarray) -> None:
        tmp = path.with_name(path.stem + ".tmp.npz")
        np.savez_compressed(tmp, **cast(dict[str, Any], arrays))
        tmp.replace(path)

    set_npz(out / "map_positions.npz", ids=sample["id"].to_numpy().astype(str), consensus=y, flat=ref["coords"].astype(np.float32),
            two_level=ref["cuts"]["two_level"], fine=ref["cuts"]["fine"], fold=fold, group=ref["groups"].astype(str))
    held: dict[str, np.ndarray] = {}
    table = pd.DataFrame({"id": sample["id"].to_numpy(), "group": ref["groups"], "term": sample["term"].to_numpy(), "fold": fold,
                          "own_cluster": ref["cuts"]["two_level"], "own_cluster_fine": ref["cuts"]["fine"]})
    for k in METHODS:
        pred = np.zeros_like(y)
        for f, (train, test) in enumerate(folds):
            z = np.load(local / f"heldout_{k}_fold{f + 1}.npz")
            if not np.array_equal(z["test"], test) or int(z["trained_on"]) != get_trainable_rows(len(train)):
                raise SystemExit(f"the held-out predictions of {k}, fold {f + 1}, were made on other folds")
            pred[test] = z["pred"]
            train = train[: get_trainable_rows(len(train))]
            near = get_nearest(pred[test], y[train])
            for cut, column in (("two_level", f"{k}__cluster"), ("fine", f"{k}__cluster_fine")):
                cluster, share = get_vote(ref["cuts"][cut][train][near])
                table.loc[test, column] = cluster
                if cut == "two_level":
                    table.loc[test, f"{k}__vote_share"] = share
            nearest, centre = get_spread(pred[test], y[train], unit)
            table.loc[test, f"{k}__to_nearest_map_passage"], table.loc[test, f"{k}__from_centre"] = np.round(nearest, 2), np.round(centre, 2)
        table[f"{k}__miss"] = np.round(np.linalg.norm(pred - y, axis=1) / unit, 2)
        held[k] = pred
    for column in [c for c in table.columns if c.endswith("__cluster") or c.endswith("__cluster_fine")]:
        table[column] = table[column].astype(int)
    set_npz(out / "heldout_positions.npz", **held)
    rb._write_frame(out / "heldout_by_passage.csv.gz", table)
    placed = pd.read_csv(out / "placed_by_rule.csv.gz", keep_default_na=False, usecols=["id"])
    ids = get_ids_hash(list(placed["id"]))
    pool, _, averages = get_pool(args.name)
    if list(pool["id"]) != list(placed["id"]):
        raise SystemExit("the pool has changed since its passages were placed")
    set_npz(out / "centring_averages.npz", **averages)
    probe = np.random.default_rng(0).normal(size=(16, ref["x"].shape[1])).astype(np.float32)
    probe /= np.linalg.norm(probe, axis=1, keepdims=True)
    answers: dict[str, np.ndarray] = {"probe": probe}
    pool_files: dict[str, str] = {}
    for key in HEADS:
        z = np.load(local / f"pool_{key}.npz")
        if str(z["ids"]) != ids:
            raise SystemExit(f"the positions kept for {key} belong to other passages")
        set_npz(out / f"pool_positions__{key}.npz", consensus=z["pred"])
        pool_files[key] = hashlib.sha256((out / f"pool_positions__{key}.npz").read_bytes()).hexdigest()
        answers[key] = get_saved_head(args.name, key).forward(probe)
    set_npz(out / "model_probe.npz", **answers)
    x_file = rb._map_dirs(args.name)[0] / "x.npy"
    rb._write_json(out / "environment.json", {
        "schema_version": "1.0", "map": args.name, "environment": get_environment(),
        "training": {"threads": 2, "note": "each method ran as its own process with two threads; seeds by position in "
                                           "seeds/analysis_seed_manifest_v2.json: 45 the folds, 46 the training",
                     "fold_seed": int(seeds[45] % (2**31)), "training_seed": int(seeds[46] % (2**31))},
        "unit": {"what": "median distance from a map passage to its nearest neighbour in the map's coordinates", "value": round(unit, 6)},
        "inputs": {"map_text_vectors_sha256": hashlib.sha256(x_file.read_bytes()).hexdigest(), "map_text_vectors": "centred e5-large-v2 vectors of "
                   "the map's passages, kept in the local data folder (not committed)",
                   "map_coordinates_sha256": hashlib.sha256(np.ascontiguousarray(y).tobytes()).hexdigest(),
                   "map_passage_ids_sha256": get_ids_hash(list(sample["id"])), "pool_passage_ids_sha256": ids,
                   "pool_passages": int(len(placed)), "pool_order": "the rows of placed_by_rule.csv.gz"},
        "files": {"map_positions.npz": "arrays ids, consensus (the map's own coordinates), flat (the picture's coordinates), two_level, fine "
                                       "(clusters at the two cuts), fold (1 to 5), group (kind of speech), one row per map passage",
                  "heldout_positions.npz": "one array per method: the position predicted for each map passage by the model that did not train on its fold",
                  "heldout_by_passage.csv.gz": "per map passage and method: voted cluster at both cuts, vote share, miss, distance to the nearest "
                                               "training passage and from the centre of the map, all distances in units",
                  "pool_positions__<head>.npz": "array consensus: the head's position for every pool passage, rows as in placed_by_rule.csv.gz",
                  "models/<head>.pt and .json": "the head trained on the whole map and its record",
                  "model_probe.npz": "sixteen made-up unit vectors and each saved head's positions for them, to check a loaded head",
                  "centring_averages.npz": "one array per source: the average text vector that is removed from a passage of that source before it "
                                           "is placed (the map's own averages for the four kinds of speech, the pool's for written text)"},
        "pool_positions_sha256": pool_files, "built_at_utc": rc.get_now(), "code_commit": rc.get_code_state(rb.REPO)[0]})
    print(json.dumps({"map_passages": int(len(y)), "methods": list(METHODS), "heads": list(HEADS)}))


def main() -> None:
    """Command-line entry point."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    ck, pr, fi, bu = sub.add_parser("check"), sub.add_parser("project"), sub.add_parser("figure"), sub.add_parser("bundle")
    ck.add_argument("--pilot", action="store_true", help="Time one training and stop.")
    for x in (ck, pr):
        x.add_argument("--method", default=None, help="Run this one method and keep its result locally; without it, combine all methods.")
        x.add_argument("--threads", type=int, default=0, help="Threads for training (0: the library's own choice).")
    for x in (ck, pr, fi, bu):
        x.add_argument("--name", required=True, help="The map (a folder of speech_map/).")
    args = p.parse_args()
    {"check": run_check, "project": run_project, "figure": run_figure, "bundle": run_bundle}[args.cmd](args)


if __name__ == "__main__":
    main()
