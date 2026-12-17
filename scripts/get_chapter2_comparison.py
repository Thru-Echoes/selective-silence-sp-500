"""Whether the comparison of sources repeats across seed sets, and where the placed source sits
beside the reference, for dissertation Chapter 2 (items F and G of
``docs/2026-11-25-chapter2-additions-plan.md``).

The chapter asks three things of a group placed on a reference map: where its words sit, which
fall outside, and which parts of the conversation it leaves unsaid. This script measures the
first and third on every rebuilt map, with three measures that need no cutoff:
- the share of placed passages in the two topics that receive the most;
- the number of topics that receive none, and the share of the reference they hold;
- the total variation distance between the reference's shares and the placed source's shares
  over topics (0 when they are spread alike, 1 when they share no topic).

Subcommands:
- ``ai-art``: the AI-art artist probes and style-matched public passages on the maps of seed sets
  A, B and C, from the committed benchmark-pipeline placements (default head, K by the rule).
  These are not the paper's own values: the paper used its own head and 20 topics.
- ``case3``: company passages placed by the case's own vote on the chapter's map and on the maps
  of seed sets A, B and C (from the seed-agreement tree), at each set's rule K and at K 12.
- ``where``: one table per case of each topic's share of the reference beside its share of the
  placed source; for the third case under the vote and under the projection head, with intervals
  from resampling whole companies.

Side effects: reads committed results and, for ``case3``, the local placement pool; writes files
into ``results/chapter2_comparison/`` (ids and integers only, no text).
Exports: ``get_occupancy``, ``get_summary``, ``get_vote_clusters``, ``get_matched``,
``get_resampled_shares``, ``main``.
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
from chapter2_additions import agreement as ag  # noqa: E402
from chapter2_additions import reference as rf  # noqa: E402
from source_combinations import records as rc  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results/chapter2_comparison"
CP = REPO / "results/corporate_presidential/case3_rebuild"
SEED_AGREEMENT = CP / "benchmark/seed_agreement" / rf.DATASET
COMPANY = ["calls_prepared", "calls_answers", "calls_questions", "reports"]
CALLS = COMPANY[:3]
TERMS = ["obama", "trump_1", "biden", "trump_2"]
RESAMPLES, RESAMPLE_POSITION = 2000, 73
VOTE_COUNTS = [2539, 1892, 3018, 290, 812, 1970, 132, 182, 229, 34, 47, 73]
MARKS = {
    "ai_art": "chapter benchmark pipeline",
    "case3": "exploratory",
    "korean": "computed for the chapter from the placement files of the Korean paper",
}


def get_occupancy(reference: np.ndarray, placed: np.ndarray, k: int) -> pd.DataFrame:
    """One row per topic 0..k-1: reference_n, reference_share, placed_n, placed_share. Pure."""
    r = np.bincount(reference, minlength=k)[:k]
    p = np.bincount(placed[placed >= 0], minlength=k)[:k]
    return pd.DataFrame(
        {
            "topic": np.arange(k),
            "reference_n": r,
            "reference_share": r / r.sum(),
            "placed_n": p,
            "placed_share": p / max(p.sum(), 1),
        }
    )


def get_summary(occupancy: pd.DataFrame) -> dict[str, float]:
    """The three cutoff-free measures of one occupancy table. Pure."""
    p, r = occupancy["placed_share"].to_numpy(), occupancy["reference_share"].to_numpy()
    empty = occupancy["placed_n"].to_numpy() == 0
    return {
        "top_two_share": float(np.sort(p)[::-1][:2].sum()),
        "topics_without_placed": int(empty.sum()),
        "reference_share_without_placed": float(r[empty].sum()),
        "total_variation": float(0.5 * np.abs(p - r).sum()),
    }


def get_vote_clusters(
    ref_x: np.ndarray,
    parents: np.ndarray,
    labels: np.ndarray,
    coords: np.ndarray,
    pool_x: np.ndarray,
) -> np.ndarray:
    """The case's own vote among nearest reference units, as the placement and the cut exploration
    call it, with no minimum vote share. Pure apart from computing neighbours."""
    import run_case3_head as hd
    from source_combinations import placement as pl

    cal = pl.get_calibration(ref_x, parents, labels)
    return hd.pj.get_projection(pool_x, ref_x, labels, coords, cal.k, -np.inf)["cluster"].to_numpy()


def get_matched(chapter: np.ndarray, rebuilt: np.ndarray) -> dict[int, int]:
    """Rebuilt cluster to chapter cluster, by the assignment that maximises shared reference units.
    Only for clusterings with the same number of clusters. Pure."""
    from scipy.optimize import linear_sum_assignment

    k = int(chapter.max()) + 1
    if int(rebuilt.max()) + 1 != k:
        raise ValueError("the two clusterings have different numbers of clusters")
    table = np.zeros((k, k))
    np.add.at(table, (rebuilt, chapter), 1)
    rows, cols = linear_sum_assignment(-table)
    return {int(a): int(b) for a, b in zip(rows, cols)}


def get_resampled_shares(
    cluster: np.ndarray, owner: np.ndarray, k: int, resamples: int, seed: int
) -> np.ndarray:
    """Cluster shares under resampling of whole companies with replacement, one row per resample.
    Pure given the seed."""
    rng = np.random.default_rng(seed)
    owners, inv = np.unique(owner, return_inverse=True)
    counts = np.zeros((len(owners), k))
    np.add.at(counts, (inv, cluster), 1)
    out = np.zeros((resamples, k))
    for i in range(resamples):
        total = np.zeros(k)
        while total.sum() == 0:
            total = counts[rng.integers(0, len(owners), len(owners))].sum(axis=0)
        out[i] = total / total.sum()
    return out


def _write(frame: pd.DataFrame, name: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = OUT / (name + ".tmp")
    frame.to_csv(tmp, index=False)
    tmp.replace(OUT / name)
    return OUT / name


def run_ai_art() -> list[Path]:
    """Item F for AI-art from committed files. Side effect: writes two tables."""
    from sklearn.metrics import adjusted_mutual_info_score

    head = REPO / "results/projection_head/ai_art/oos_demo"
    rows, placed = [], {}
    for s in "ABC":
        ref = np.load(REPO / f"results/ai_art/reap/set_{s}/consensus_labels.npy")
        k = int(ref.max()) + 1
        for src in ("artist", "public"):
            p = np.load(head / f"set_{s}" / f"assignment_{src}.npy")
            if int(p.max()) >= k or int(p.min()) < 0:
                raise ValueError(f"set {s} {src}: topic outside 0..{k - 1}")
            placed[(s, src)] = p
            rows.append(
                {
                    "seed_set": s,
                    "placed_source": src,
                    "k": k,
                    "placed_n": int(len(p)),
                    **get_summary(get_occupancy(ref, p, k)),
                }
            )
    pairs = [
        {
            "placed_source": src,
            "pair": f"{a}-{b}",
            "ari": ag.get_ari(placed[(a, src)], placed[(b, src)]),
            "ami": float(adjusted_mutual_info_score(placed[(a, src)], placed[(b, src)])),
        }
        for src in ("artist", "public")
        for a, b in ag.PAIRS
    ]
    return [
        _write(pd.DataFrame(rows), "ai_art_by_seed_set.csv"),
        _write(pd.DataFrame(pairs), "ai_art_between_sets.csv"),
    ]


def _company_pool() -> tuple[pd.DataFrame, np.ndarray, dict[str, Any]]:
    """Placed company passages with their vectors, and the reference. Reads local data."""
    import run_case3_head as hd

    ref = hd.get_reference(rf.NAME)
    placed, x, _ = hd.get_pool(rf.NAME)
    passes = placed["passes"].astype(str).str.lower().eq("true").to_numpy()
    comp = (
        passes
        & placed["kind"].eq("out_of_sample").to_numpy()
        & placed["group"].isin(COMPANY).to_numpy()
    )
    return placed.loc[comp].reset_index(drop=True), x[comp], ref


def run_case3() -> list[Path]:
    """Item F for the third case. Side effect: writes three tables; reads local data."""
    from sklearn.metrics import adjusted_mutual_info_score

    pool, x, ref = _company_pool()
    chapter = rf.get_committed_reference(REPO)["chapter_cluster"].to_numpy()
    if not np.array_equal(ref["labels"].shape, chapter.shape):
        raise SystemExit("reference rows differ")
    own = get_vote_clusters(ref["x"], ref["parents"], chapter, ref["coords"], x)
    committed = pd.read_csv(CP / "cut_exploration/placed.csv.gz").set_index("id")[
        "kmeans_12__neighbour"
    ]
    if not np.array_equal(own, committed.loc[pool["id"]].to_numpy()):
        raise SystemExit("the vote on the chapter's map does not reproduce the committed placement")
    if np.bincount(own, minlength=12).tolist() != VOTE_COUNTS or len(own) != 11218:
        raise SystemExit("company passages placed by cluster differ from Table 2.6")
    maps: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {
        ("chapter", "fixed_12"): (chapter, own)
    }
    for s in "ABC":
        d = SEED_AGREEMENT / "reap" / f"set_{s}"
        lab, emb = np.load(d / "consensus_labels.npy"), np.load(d / "consensus_embedding.npy")
        for reading, labels in (("rule_k", lab), ("fixed_12", ag.get_fixed_k_labels(emb, 12))):
            maps[(s, reading)] = (
                labels,
                get_vote_clusters(ref["x"], ref["parents"], labels, ref["coords"], x),
            )
    group = pool["group"].to_numpy()
    rows = []
    for (m, reading), (labels, placed) in maps.items():
        k = int(labels.max()) + 1
        for venue in ["all", *COMPANY]:
            sel = np.ones(len(placed), bool) if venue == "all" else group == venue
            rows.append(
                {
                    "map": m,
                    "reading": reading,
                    "venue": venue,
                    "k": k,
                    "placed_n": int(sel.sum()),
                    **get_summary(get_occupancy(labels, placed[sel], k)),
                }
            )
    pairs = []
    for reading in ("rule_k", "fixed_12"):
        for a, b in ag.PAIRS:
            pa, pb = maps[(a, reading)][1], maps[(b, reading)][1]
            pairs.append(
                {
                    "reading": reading,
                    "pair": f"{a}-{b}",
                    "ari": ag.get_ari(pa, pb),
                    "ami": float(adjusted_mutual_info_score(pa, pb)),
                }
            )
        for s in "ABC":
            pa = maps[(s, reading)][1]
            pairs.append(
                {
                    "reading": reading,
                    "pair": f"chapter-{s}",
                    "ari": ag.get_ari(own, pa),
                    "ami": float(adjusted_mutual_info_score(own, pa)),
                }
            )
    matched = []
    for s in "ABC":
        labels, placed = maps[(s, "fixed_12")]
        to_chapter = get_matched(chapter, labels)
        shares = np.bincount([to_chapter[int(c)] for c in placed], minlength=12) / len(placed)
        ref_overlap = np.mean([to_chapter[int(a)] == b for a, b in zip(labels, chapter)])
        for c in range(12):
            matched.append(
                {
                    "seed_set": s,
                    "chapter_cluster": c,
                    "chapter_share": VOTE_COUNTS[c] / 11218,
                    "rebuilt_share": float(shares[c]),
                    "reference_units_in_matched_cluster": float(ref_overlap),
                }
            )
    placements = pd.DataFrame(
        {"id": pool["id"], **{f"{m}_{r}": v[1] for (m, r), v in maps.items()}}
    )
    paths = [
        _write(pd.DataFrame(rows), "case3_by_seed_set.csv"),
        _write(pd.DataFrame(pairs), "case3_between_sets.csv"),
        _write(pd.DataFrame(matched), "case3_matched_shares_fixed_12.csv"),
    ]
    OUT.mkdir(parents=True, exist_ok=True)
    placements.to_csv(OUT / "case3_placements_by_seed_set.csv.gz", index=False)
    return [*paths, OUT / "case3_placements_by_seed_set.csv.gz"]


def run_where() -> list[Path]:
    """Item G: the third case's table under both rules, and the three-case summary. Side effect:
    writes two tables. Reads committed files only."""
    seeds = rf.get_research_seeds(REPO)
    labels = json.loads((CP / "label_review/chapter_labels.json").read_text())["labels"]
    chapter = rf.get_committed_reference(REPO)["chapter_cluster"].to_numpy()
    placed = pd.read_csv(CP / "cut_exploration/placed.csv.gz")
    comp = pd.DataFrame(
        placed[
            placed["passes"].astype(str).str.lower().eq("true")
            & placed["kind"].eq("out_of_sample")
            & placed["group"].isin(COMPANY)
        ]
    ).reset_index(drop=True)
    if len(comp) != 11218 or comp["owner"].nunique() != 391:
        raise SystemExit(
            "placed company passages differ from the chapter's 11,218 from 391 companies"
        )
    k = 12
    ref_n = np.bincount(chapter, minlength=k)
    t = pd.DataFrame(
        {
            "cluster": np.arange(k),
            "label": [labels[str(c)] for c in range(k)],
            "reference_n": ref_n,
            "reference_share": ref_n / ref_n.sum(),
        }
    )
    for i, rule in enumerate(("vote", "head")):
        c = comp["kmeans_12__neighbour" if rule == "vote" else "kmeans_12__head"].to_numpy()
        n = np.bincount(c, minlength=k)
        boot = get_resampled_shares(
            c, comp["owner"].to_numpy(), k, RESAMPLES, seeds[RESAMPLE_POSITION] + i
        )
        t[f"placed_n_{rule}"], t[f"placed_share_{rule}"] = n, n / n.sum()
        t[f"placed_share_{rule}_low"] = np.quantile(boot, 0.025, axis=0)
        t[f"placed_share_{rule}_high"] = np.quantile(boot, 0.975, axis=0)
        t[f"direction_{rule}"] = np.where(
            t[f"placed_share_{rule}"] > t["reference_share"], "above", "below"
        )
    t["rules_agree"] = t["direction_vote"] == t["direction_head"]
    vote = comp["kmeans_12__neighbour"].to_numpy()
    venue = np.where(comp["group"].isin(CALLS), "calls", "reports")
    for v in ("calls", "reports"):
        t[f"share_vote_{v}"] = np.bincount(vote[venue == v], minlength=k) / (venue == v).sum()
    for term in TERMS:
        sel = comp["term"].to_numpy() == term
        t[f"share_vote_{term}"] = np.bincount(vote[sel], minlength=k) / sel.sum()
    summary = []
    for r in pd.read_csv(OUT / "ai_art_by_seed_set.csv").to_dict("records"):
        if r["placed_source"] == "artist":
            summary.append(
                {
                    "case": "AI-art",
                    "pipeline": f"seed set {r['seed_set']}",
                    "mark": MARKS["ai_art"],
                    **{
                        m: r[m]
                        for m in (
                            "top_two_share",
                            "topics_without_placed",
                            "reference_share_without_placed",
                            "total_variation",
                        )
                    },
                }
            )
    th = pd.read_csv(REPO / "results/korean_forest_pledges/themes.csv")
    th = pd.DataFrame(th[th["theme"] != "total"])
    plan = np.repeat(np.arange(len(th)), th["plan_units"].to_numpy().astype(int))
    for col, name in (("pledges_placed", "all placed pledges"), ("pledges_kept", "kept pledges")):
        p = np.repeat(np.arange(len(th)), th[col].to_numpy().astype(int))
        summary.append(
            {
                "case": "Korean plans",
                "pipeline": name,
                "mark": MARKS["korean"],
                **get_summary(get_occupancy(plan, p, len(th))),
            }
        )
    for rule, col in (("vote", "kmeans_12__neighbour"), ("head", "kmeans_12__head")):
        summary.append(
            {
                "case": "Presidents and companies",
                "pipeline": rule,
                "mark": MARKS["case3"],
                **get_summary(get_occupancy(chapter, comp[col].to_numpy(), k)),
            }
        )
    return [
        _write(t, "where_words_sit_case3.csv"),
        _write(pd.DataFrame(summary), "three_cases_summary.csv"),
    ]


def run_empty_overlap() -> list[Path]:
    """AI-art: whether the same public reference passages sit in topics that receive no artist
    probe on each seed set's map. For each pair of sets, the Jaccard overlap of those passage sets,
    and the share of passages in an empty topic on all three maps. Side effect: writes one table."""
    empty = {}
    for s in "ABC":
        ref = np.load(REPO / f"results/ai_art/reap/set_{s}/consensus_labels.npy")
        probes = np.load(
            REPO / f"results/projection_head/ai_art/oos_demo/set_{s}/assignment_artist.npy"
        )
        k = int(ref.max()) + 1
        none = np.flatnonzero(np.bincount(probes, minlength=k) == 0)
        empty[s] = np.isin(ref, none)
    rows = [
        {
            "pair": f"{a}-{b}",
            "jaccard": float((empty[a] & empty[b]).sum() / (empty[a] | empty[b]).sum()),
            "passages_a": int(empty[a].sum()),
            "passages_b": int(empty[b].sum()),
        }
        for a, b in ag.PAIRS
    ]
    allthree = empty["A"] & empty["B"] & empty["C"]
    anyone = empty["A"] | empty["B"] | empty["C"]
    rows.append(
        {
            "pair": "all three",
            "jaccard": float(allthree.sum() / anyone.sum()),
            "passages_a": int(allthree.sum()),
            "passages_b": int(anyone.sum()),
        }
    )
    return [_write(pd.DataFrame(rows), "ai_art_empty_topic_overlap.csv")]


def set_record() -> Path:
    """The record file of the folder. Side effect: writes record.json (hashes every output)."""
    commit, dirty = rc.get_code_state(REPO)
    outputs = [
        rc.get_file_ref("table", p, REPO, None)
        for p in sorted(OUT.glob("*"))
        if p.name != "record.json" and p.name != "README.md"
    ]
    inputs = [
        rc.get_file_ref("input", p, REPO, None)
        for p in (
            CP / "cut_exploration/placed.csv.gz",
            CP / "speech_map" / rf.NAME / "clusters_by_rule.csv",
            REPO / "results/korean_forest_pledges/themes.csv",
        )
    ]
    record = rc.StepRecord(
        step="chapter2_comparison",
        script="scripts/get_chapter2_comparison.py",
        code_commit=commit,
        code_dirty=dirty,
        inputs=inputs,
        outputs=outputs,
        seeds={
            "manifest": "seeds/analysis_seed_manifest_v2.json",
            "positions": {"company_resampling": RESAMPLE_POSITION},
        },
        parameters={"resamples": RESAMPLES, "status": MARKS},
        environment=rc.get_versions(),
        created_at_utc=rc.get_now(),
        notes=[
            "AI-art rows come from the chapter benchmark pipeline "
            "(default projection head, K by the rule); "
            "not the paper's values: the paper used its own head and 20 topics.",
            "Third case: the vote is re-run on each rebuilt map; "
            "the projection head is not retrained "
            "on rebuilt maps, because the case reports the vote and sets the head beside it on the "
            "chapter's own map (Supplement 2.B).",
        ],
    )
    return rc.set_record(OUT, record)


def main() -> None:
    """Command line; see the module docstring."""
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("which", choices=["ai-art", "case3", "where", "empty-overlap", "record"])
    which = ap.parse_args().which
    paths = {
        "ai-art": run_ai_art,
        "case3": run_case3,
        "where": run_where,
        "empty-overlap": run_empty_overlap,
        "record": lambda: [set_record()],
    }[which]()
    for p in paths:
        print(p.relative_to(REPO))


if __name__ == "__main__":
    main()
