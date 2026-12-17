"""Two further checks of how REAP's projection head and the neighbour vote place passages on the
third case's reference map, at the chapter's 12 clusters.

``shift``: a held-out test under a change of register with a known answer. Each rule is built from
the reference units of one kind (presidential speech, or presidential written text) and places the
units of the other kind; a placement is right when it gives the unit its own cluster on the full
map. This is the jump the case makes when it places company text, with the answer known. Scored
over clusters that hold at least ``MIN_TRAIN`` units of the training kind (a rule cannot learn a
cluster it has not seen); the clusters left out are listed. Beside it, the same units under the
existing same-register check (five folds by document), so the drop from the change of register can
be read directly. Rules: the vote as the placement uses it (nearest units in the encoder's space,
calibrated vote size); the projection head the case set beside it (``reap_1024_256_d0.1``,
positions voted by their five nearest training units on the map); and positions found from the
nearest units in the encoder's space, voted the same way as the head.

``calibration``: whether each rule's own confidence predicts a person's judgement of fit, on the
200 company passages of the human placement check (passages on which the two rules disagree;
first reading, fit to subject). Confidence: each rule's vote share among its nearest units, and
its closeness to the nearest reference unit (the vote's similarity in the encoder's space; minus
the head position's distance on the map). Reported: the share of placements judged to fit (exact
or broader subject) in the more and the less confident half, and the area under the ROC curve of
confidence for fit.

Usage: python scripts/get_chapter2_placement_checks.py {shift|calibration}
Side effects: reads the local map and placement pool and committed files; trains two networks
(``shift``); writes ``results/corporate_presidential/case3_rebuild/placement_checks/``.
Exports: ``get_shift_scores``, ``get_auc``, ``main``.
"""

from __future__ import annotations

import argparse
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
CP = REPO / "results/corporate_presidential/case3_rebuild"
OUT = CP / "placement_checks"
HEAD = "reap_1024_256_d0.1"
MIN_TRAIN = 10
KINDS = ("pres_speech", "pres_written")
FITS = ("subject", "broad_subject")
BOOT_POSITION = 74  # analysis seed manifest position of the AUC resampling
SIZE_POSITION = 75  # analysis seed manifest position of the size control's draw of documents


def get_shift_scores(
    truth: np.ndarray, placed: np.ndarray, kinds_train_counts: np.ndarray
) -> dict[str, Any]:
    """Share in own cluster and ARI over units whose cluster the training kind holds at least
    ``MIN_TRAIN`` times. Pure."""
    learnable = kinds_train_counts[truth] >= MIN_TRAIN
    t, p = truth[learnable], placed[learnable]
    return {
        "units_scored": int(learnable.sum()),
        "units_left_out": int((~learnable).sum()),
        "in_own_cluster": float((t == p).mean()),
        "adjusted_rand": ag.get_ari(t, p),
    }


def get_auc(score: np.ndarray, good: np.ndarray) -> float:
    """Area under the ROC curve: the chance that a fitting placement has a higher score than a
    non-fitting one, ties counted half. Pure."""
    pos, neg = score[good], score[~good]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    diff = pos[:, None] - neg[None, :]
    return float(((diff > 0).sum() + 0.5 * (diff == 0).sum()) / diff.size)


def get_auc_interval(
    score: np.ndarray, good: np.ndarray, seed: int, resamples: int = 2000
) -> list[float]:
    """Percentile 95% interval of the AUC over resamples of items with replacement. Pure given the
    seed."""
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(resamples):
        i = rng.integers(0, len(score), len(score))
        v = get_auc(score[i], good[i])
        if v == v:
            vals.append(v)
    return [float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))]


def _write(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=float) + "\n")
    tmp.replace(path)


def run_shift() -> dict[str, Any]:
    """The change-of-register test. Side effects: trains two networks; writes shift.json."""
    import torch
    from source_combinations import placement as pl

    torch.set_num_threads(4)
    ref = hd.get_reference(rf.NAME)
    x, y, coords, parents = ref["x"], ref["y"], ref["coords"], ref["parents"]
    k12 = pd.read_csv(REPO / rf.MAP_REL / "clusters_by_rule.csv")["rule_now"].to_numpy()
    groups = ref["groups"]
    seeds = rf.get_research_seeds(REPO)
    out: dict[str, Any] = {"directions": {}}
    for train_kind, test_kind in ((KINDS[0], KINDS[1]), (KINDS[1], KINDS[0])):
        tr, te = np.flatnonzero(groups == train_kind), np.flatnonzero(groups == test_kind)
        tr = tr[: hd.get_trainable_rows(len(tr))]
        counts = np.bincount(k12[tr], minlength=12)
        cal = pl.get_calibration(x[tr], parents[tr], k12[tr])
        vote = hd.pj.get_projection(x[te], x[tr], k12[tr], coords[tr], cal.k, -np.inf)[
            "cluster"
        ].to_numpy()
        pred = hd.get_head(x[tr], y[tr], k12[tr], HEAD, seeds[46] % (2**31)).forward(x[te])
        head = hd.get_vote(k12[tr][hd.get_nearest(pred, y[tr])])[0]
        npos = hd.get_neighbour_positions(x[te], x[tr], y[tr])
        nbr = hd.get_vote(k12[tr][hd.get_nearest(npos, y[tr])])[0]
        out["directions"][f"{train_kind}_to_{test_kind}"] = {
            "train_units": int(len(tr)),
            "test_units": int(len(te)),
            "vote_size": int(cal.k),
            "clusters_left_out": [int(c) for c in range(12) if counts[c] < MIN_TRAIN],
            "vote": get_shift_scores(k12[te], vote, counts),
            "head": get_shift_scores(k12[te], head, counts),
            "neighbour_position": get_shift_scores(k12[te], nbr, counts),
        }
    # Same units under the existing same-register check, for the drop.
    from get_chapter2_heldout_ari import get_vote_heldout

    ref_k = dict(ref) | {"labels": k12, "cuts": {"two_level": k12, "fine": k12}}
    folds = hd.get_folds(ref_k, seeds[45] % (2**31))
    vote_same, _ = get_vote_heldout(ref_k, k12, folds)
    head_same = np.full(len(k12), -1)
    local = hd.rb._dd("head_k12", rf.NAME)
    for f, (train, test) in enumerate(folds):
        z = np.load(local / f"heldout_head_fold{f + 1}.npz")
        if not np.array_equal(z["test"], test):
            raise SystemExit("kept head predictions belong to other folds")
        train = train[: hd.get_trainable_rows(len(train))]
        head_same[test] = hd.get_vote(k12[train][hd.get_nearest(z["pred"], y[train])])[0]
    if round(float((head_same == k12).mean()), 4) != 0.8399:
        raise SystemExit("the head's same-register check does not reproduce 0.8399")
    for name, d in out["directions"].items():
        test_kind = name.split("_to_")[1]
        sel = groups == test_kind
        learn = np.isin(k12, [c for c in range(12) if c not in d["clusters_left_out"]]) & sel
        d["same_register_check_on_these_units"] = {
            "vote": {
                "in_own_cluster": float((vote_same[learn] == k12[learn]).mean()),
                "adjusted_rand": ag.get_ari(k12[learn], vote_same[learn]),
            },
            "head": {
                "in_own_cluster": float((head_same[learn] == k12[learn]).mean()),
                "adjusted_rand": ag.get_ari(k12[learn], head_same[learn]),
            },
        }
    return out


def run_calibration() -> dict[str, Any]:
    """The confidence check on the human placement check. Side effect: writes calibration.json."""
    from source_combinations import placement as pl

    sf = CP / "subject_fit"
    key = pd.read_csv(sf / "key.csv")
    reading = pd.read_csv(sf / "human_reading_1_subject_only.csv")
    ids = pd.read_csv(sf / "sample_ids.csv")
    d = key.merge(reading, on="item").merge(ids, on="item")
    if len(d) != 200:
        raise SystemExit(f"expected 200 graded items, got {len(d)}")
    d["fit_vote"] = np.where(d.a_is == "head", d.fit_B, d.fit_A)
    d["fit_head"] = np.where(d.a_is == "head", d.fit_A, d.fit_B)
    ref = hd.get_reference(rf.NAME)
    k12 = pd.read_csv(REPO / rf.MAP_REL / "clusters_by_rule.csv")["rule_now"].to_numpy()
    placed, x, _ = hd.get_pool(rf.NAME)
    rows = pd.Index(placed["id"]).get_indexer(d["id"])
    if (rows < 0).any():
        raise SystemExit("a graded passage is not in the placement pool")
    cal = pl.get_calibration(ref["x"], ref["parents"], k12)
    proj = hd.pj.get_projection(x[rows], ref["x"], k12, ref["coords"], cal.k, -np.inf)
    zpos = np.load(hd.rb._dd("head", rf.NAME) / f"pool_{HEAD}.npz")
    head_c, head_share = hd.get_vote(k12[hd.get_nearest(zpos["pred"][rows], ref["y"])])
    if not (
        np.array_equal(proj["cluster"].to_numpy(), d["neighbour"].to_numpy())
        and np.array_equal(head_c, d["head"].to_numpy())
    ):
        raise SystemExit("recomputed clusters differ from the placement check's key")
    from sklearn.neighbors import NearestNeighbors

    head_near = (
        NearestNeighbors(n_neighbors=1).fit(ref["y"]).kneighbors(zpos["pred"][rows])[0][:, 0]
    )
    scores = {
        "vote": {
            "vote_share": proj["vote_share"].to_numpy(),
            "nearest_similarity": proj["nearest_similarity"].to_numpy(),
        },
        "head": {"vote_share": head_share, "closeness_to_nearest_unit": -head_near},
    }
    out: dict[str, Any] = {
        "items": 200,
        "fit_means": "subject or broad_subject in the first reading",
        "halves": "split by rank of the confidence score, ties broken by item order",
    }
    seeds = rf.get_research_seeds(REPO)
    for rule, by in scores.items():
        good = d[f"fit_{rule}"].isin(FITS).to_numpy()
        out[rule] = {"fit_share": float(good.mean()), "confidence": {}}
        for name, s in by.items():
            hi = np.zeros(len(s), bool)
            hi[np.argsort(-s, kind="stable")[: len(s) // 2]] = True
            out[rule]["confidence"][name] = {
                "auc_for_fit": get_auc(s, good),
                "auc_95_interval": get_auc_interval(s, good, seeds[BOOT_POSITION]),
                "distinct_values": int(len(np.unique(s))),
                "fit_share_more_confident_half": float(good[hi].mean()),
                "fit_share_less_confident_half": float(good[~hi].mean()),
            }
    return out


def run_controls() -> dict[str, Any]:
    """Controls raised by adversarial review. (1) Size: each rule trained on as many spoken units
    as the written-to-speech direction had (715 or the trainable part), drawn at random by
    document, placing the remaining spoken units; separates the cost of fewer training units from
    the cost of a change of register. (2) Inheritance: agreement between seed sets of the
    reference clusters beside agreement of the company placements, at K 12. (3) Spoken units only:
    between-set agreement of REAP's clusters restricted to spoken units. Side effects: trains one
    network; writes controls.json."""
    import torch
    from source_combinations import placement as pl

    torch.set_num_threads(4)
    ref = hd.get_reference(rf.NAME)
    x, y, coords, parents, groups = ref["x"], ref["y"], ref["coords"], ref["parents"], ref["groups"]
    k12 = pd.read_csv(REPO / rf.MAP_REL / "clusters_by_rule.csv")["rule_now"].to_numpy()
    seeds = rf.get_research_seeds(REPO)
    rng = np.random.default_rng(seeds[SIZE_POSITION])
    n_written = int((groups == KINDS[1]).sum())
    docs = np.unique(parents[groups == KINDS[0]])
    rng.shuffle(docs)
    chosen: list[int] = []
    for doc in docs:
        rows = np.flatnonzero((parents == doc) & (groups == KINDS[0]))
        if len(chosen) + len(rows) > n_written:
            continue
        chosen.extend(rows.tolist())
    tr = np.array(sorted(chosen))
    tr = tr[: hd.get_trainable_rows(len(tr))]
    te = np.setdiff1d(
        np.flatnonzero(groups == KINDS[0]), np.flatnonzero(np.isin(parents, parents[tr]))
    )
    counts = np.bincount(k12[tr], minlength=12)
    cal = pl.get_calibration(x[tr], parents[tr], k12[tr])
    vote = hd.pj.get_projection(x[te], x[tr], k12[tr], coords[tr], cal.k, -np.inf)[
        "cluster"
    ].to_numpy()
    pred = hd.get_head(x[tr], y[tr], k12[tr], HEAD, seeds[46] % (2**31)).forward(x[te])
    head = hd.get_vote(k12[tr][hd.get_nearest(pred, y[tr])])[0]
    out: dict[str, Any] = {
        "size_control": {
            "train_units": int(len(tr)),
            "test_units": int(len(te)),
            "train_kind": KINDS[0],
            "test": "spoken units of documents not used for training",
            "vote_size": int(cal.k),
            "clusters_left_out": [int(c) for c in range(12) if counts[c] < MIN_TRAIN],
            "vote": get_shift_scores(k12[te], vote, counts),
            "head": get_shift_scores(k12[te], head, counts),
        }
    }
    seed_root = (
        REPO
        / "results/corporate_presidential/case3_rebuild/benchmark/seed_agreement"
        / rf.DATASET
        / "reap"
    )
    emb = {s: np.load(seed_root / f"set_{s}" / "consensus_embedding.npy") for s in "ABC"}
    rule = {s: np.load(seed_root / f"set_{s}" / "consensus_labels.npy") for s in "ABC"}
    lab12 = {s: ag.get_fixed_k_labels(e, 12) for s, e in emb.items()}
    placed = pd.read_csv(REPO / "results/chapter2_comparison/case3_placements_by_seed_set.csv.gz")
    speech = groups == KINDS[0]
    pairs = []
    for a, b in ag.PAIRS:
        pairs.append(
            {
                "pair": f"{a}-{b}",
                "reference_clusters_k12": ag.get_ari(lab12[a], lab12[b]),
                "company_placements_k12": ag.get_ari(
                    placed[f"{a}_fixed_12"].to_numpy(), placed[f"{b}_fixed_12"].to_numpy()
                ),
                "reference_rule_k_all_units": ag.get_ari(rule[a], rule[b]),
                "reference_rule_k_spoken_units": ag.get_ari(rule[a][speech], rule[b][speech]),
                "reference_rule_k_written_units": ag.get_ari(rule[a][~speech], rule[b][~speech]),
            }
        )
    out["inheritance_and_spoken_only"] = pairs
    return out


def main() -> None:
    """Command line; see the module docstring."""
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("which", choices=["shift", "calibration", "controls"])
    a = ap.parse_args()
    res = {"shift": run_shift, "calibration": run_calibration, "controls": run_controls}[a.which]()
    commit, dirty = rc.get_code_state(REPO)
    res |= {
        "schema_version": "1.0",
        "map": rf.NAME,
        "cut": "kmeans_12 (rule_now)",
        "head_setting": HEAD,
        "code_commit": commit,
        "code_dirty": dirty,
        "created_at_utc": rc.get_now(),
    }
    _write(OUT / f"{a.which}.json", res)
    print(json.dumps(res, indent=1, default=float)[:4000])


if __name__ == "__main__":
    main()
