"""Search over the settings of the two case-3 cuts that were never searched.

Oliver chose the core map ``env_pres_unit_core_centred``, cut by two-level k-means as the primary
view and by HDBSCAN at a smallest cluster of 1% as a side view. The choice stands only once this
search is done and supports it (docs/2026-11-24-case3-parameter-audit.md, section 2). The search
runs on the consensus map and seed maps at the UMAP setting already chosen by its own search.

Grids:
- two-level k-means: first-level K {11, 12} x split bar {0.3, 0.4, 0.5, 0.6} x smallest
  sub-cluster {1%, 2%, 3%} of the map (24 cuts);
- HDBSCAN, smallest cluster 1% of the map: min_samples {5, 10, 15, 20, 30} x cluster selection
  {eom, leaf} (10 cuts).

Selection, the same form as the UMAP search:
- seed agreement of a two-level cut refits BOTH levels on each seed map and compares with the
  consensus cut (mean adjusted Rand index), as single k-means and HDBSCAN are compared; each
  refit uses the consensus and the other seed maps as its own comparison set. The
  measure in ``speech_map.get_two_level`` holds the first level fixed, so a cut with no splits
  scores 1.0 by construction; it is kept as ``seed_agreement_first_level_fixed`` for the record
  only;
- each cut is scored on seed draw 1 (seed-map positions 0-9);
  - two-level: 0.5 x scaled seed agreement + 0.5 x scaled silhouette, scaled to 0-1 across the
    grid;
  - HDBSCAN: seed agreement over passages assigned in both maps, with the unassigned share
    reported but not scored;
- the top 5 are scored again on seed draw 2 (positions 10-19);
- the cut with the best mean over both draws wins;
- a winner on a grid edge is followed one step outward, at most twice.

Diagnostic: the K that REAP's silhouette rule picks on the consensus map under each of the ten
draw-1 seeds used as the k-means seed, since K 11 (search scoring) and 12 (k-means seed 39)
differ.

Usage: python scripts/get_case3_cut_search.py [--smoke]
Exports: ``TWO_LEVEL_GRID``, ``HDBSCAN_GRID``, ``get_two_level_row``, ``get_hdbscan_row``,
``get_scaled_score``, ``get_selection``, ``main``.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from case3_rebuild import speech_map as sm  # noqa: E402
from run_case3_rebuild import get_seeds  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
NAME = "env_pres_unit_core_centred"
OUT = REPO / "results" / "corporate_presidential" / "case3_rebuild" / "speech_map" / NAME
TWO_LEVEL_GRID = {"k_first": [11, 12], "bar": [0.3, 0.4, 0.5, 0.6], "min_share": [0.01, 0.02, 0.03]}
HDBSCAN_GRID = {"min_samples": [5, 10, 15, 20, 30], "selection": ["eom", "leaf"]}
HDBSCAN_SHARE = 0.01
TOP = 5
MAX_EXTENSIONS = 2
KMEANS_SEED_POSITION = 39


def get_two_level_row(consensus: np.ndarray, seed_maps: np.ndarray, k_first: int, bar: float, min_share: float, seed: int) -> dict[str, Any]:
    """One two-level cut and its measures. Pure apart from fitting."""
    from sklearn.metrics import silhouette_score
    cut = sm.get_two_level(consensus, seed_maps, k_first, seed, min_split=bar, min_share=min_share)
    labels = cut["labels"]
    full = float(cut["seed_agreement"])
    refit = [sm.get_two_level(m, np.concatenate([consensus[None], np.delete(seed_maps, j, axis=0)]), k_first, seed, min_split=bar,
                              min_share=min_share, refit=False)["labels"] for j, m in enumerate(seed_maps)]
    return {"k_first": k_first, "bar": bar, "min_share": min_share, "clusters": int(labels.max() + 1),
            "seed_agreement": round(full, 4), "seed_agreement_first_level_fixed": float(cut["seed_agreement_first_level_fixed"]),
            "clusters_on_seed_maps_median": float(np.median([x.max() + 1 for x in refit])),
            "silhouette": round(float(silhouette_score(consensus, labels)), 4),
            "smallest_cluster": int(np.bincount(labels).min()), "splits": int(sum(v["sub_clusters"] > 1 for v in cut["splits"].values()))}


def get_hdbscan_row(consensus: np.ndarray, seed_maps: np.ndarray, min_size: int, min_samples: int, selection: str) -> dict[str, Any]:
    """One HDBSCAN cut and its measures; seed agreement over passages assigned in both maps. Pure apart from fitting."""
    from sklearn.cluster import HDBSCAN
    from sklearn.metrics import adjusted_rand_score, silhouette_score

    def fit(x: np.ndarray) -> np.ndarray:
        return HDBSCAN(min_cluster_size=min_size, min_samples=min_samples, cluster_selection_method=selection).fit_predict(x)
    labels = fit(consensus)
    scores = []
    for m in seed_maps:
        other = fit(m)
        both = (labels >= 0) & (other >= 0)
        if both.sum() > 1:
            scores.append(adjusted_rand_score(labels[both], other[both]))
    kept = labels >= 0
    n = int(labels.max() + 1)
    sil = float(silhouette_score(consensus[kept], labels[kept])) if n > 1 else float("nan")
    return {"min_samples": min_samples, "selection": selection, "min_cluster_size": min_size, "clusters": n,
            "seed_agreement": round(float(np.mean(scores)), 4) if scores else 0.0, "unassigned": round(float((~kept).mean()), 4),
            "silhouette_assigned": round(sil, 4)}


def get_scaled_score(rows: pd.DataFrame, cols: list[str]) -> pd.Series:
    """Equal-weight mean of the columns, each scaled to 0-1 across the rows. Pure."""
    parts = [(rows[c] - rows[c].min()) / (rows[c].max() - rows[c].min() + 1e-12) for c in cols]
    return pd.Series(np.mean(np.vstack([p.to_numpy() for p in parts]), axis=0), index=rows.index)


def get_selection(draw1: pd.DataFrame, draw2: pd.DataFrame, key: list[str], score_cols: list[str]) -> dict[str, Any]:
    """Top ``TOP`` cuts on draw 1 by score, rescored on draw 2 (scaled within the draw-2 rows of
    the same top set), and the best mean of the two scores. Pure."""
    if draw1.duplicated(key).any() or draw2.duplicated(key).any():
        raise ValueError("duplicate settings in a draw")
    d1 = draw1.assign(score=get_scaled_score(draw1, score_cols)).sort_values("score", ascending=False)
    top = d1.head(TOP)
    d2 = draw2.merge(top[key], on=key)
    if len(d2) != len(top):
        raise ValueError("draw 2 does not hold every shortlisted setting exactly once")
    d2 = d2.assign(score=get_scaled_score(d2, score_cols))
    both = top[key + ["score"]].merge(d2[key + ["score"]], on=key, suffixes=("_draw1", "_draw2"))
    both["mean"] = (both["score_draw1"] + both["score_draw2"]) / 2
    raw = top[key + score_cols].merge(d2[key + score_cols], on=key, suffixes=("_draw1", "_draw2"))
    raw["raw_mean"] = raw[[f"{c}_{d}" for c in score_cols for d in ("draw1", "draw2")]].mean(axis=1)
    win = both.sort_values("mean", ascending=False).iloc[0]
    return {"top_draw1": top.to_dict("records"), "draw2_rows": d2.to_dict("records"), "two_draws": both.sort_values("mean", ascending=False).to_dict("records"),
            "raw_means": raw.sort_values("raw_mean", ascending=False).to_dict("records"),  # unscaled check on the same shortlist
            "winner": {k: (win[k].item() if hasattr(win[k], "item") else win[k]) for k in key}}


def get_edges(winner: dict[str, Any], grid: dict[str, list[Any]], step: dict[str, Any]) -> dict[str, list[Any]]:
    """For each numeric setting where the winner sits on the grid's edge, the next value outward. Pure."""
    out: dict[str, list[Any]] = {}
    for k, vals in grid.items():
        if k not in step:
            continue
        v = winner[k]
        if v == min(vals) and v - step[k] > 0:
            out[k] = [round(v - step[k], 4)]
        elif v == max(vals):
            out[k] = [round(v + step[k], 4)]
    return out


def main() -> None:
    """Side effects: reads the local consensus and seed maps of both draws; writes
    ``cut_search.json`` and ``cut_search_rows.csv`` beside the map's other records; prints the winners."""
    p = argparse.ArgumentParser()
    p.add_argument("--smoke", action="store_true", help="one cut of each kind, for timing; writes nothing")
    a = p.parse_args()
    local = Path(os.environ["REAP_DATA"]).expanduser() / "case3_rebuild" / "speech_map" / NAME
    chosen = json.loads((OUT / "selection.json").read_text())["chosen"]
    f = f"nc{chosen['n_components']}_nn{chosen['n_neighbors']}_md{chosen['min_dist']}.npz"
    maps = {d: np.load(local / f"maps_draw{d}" / f) for d in (1, 2)}
    seeds = get_seeds()
    kseed = seeds[KMEANS_SEED_POSITION]
    n = len(maps[1]["consensus"])
    min_size = int(HDBSCAN_SHARE * n)
    t0 = time.time()
    if a.smoke:
        r1 = get_two_level_row(maps[1]["consensus"], maps[1]["seed_maps"], 11, 0.5, 0.02, kseed)
        r2 = get_hdbscan_row(maps[1]["consensus"], maps[1]["seed_maps"], min_size, 10, "eom")
        print(json.dumps({"two_level": r1, "hdbscan": r2, "seconds": round(time.time() - t0, 1)}))
        return

    def two(d: int, settings: list[tuple[int, float, float]]) -> pd.DataFrame:
        return pd.DataFrame([get_two_level_row(maps[d]["consensus"], maps[d]["seed_maps"], k, b, s, kseed) for k, b, s in settings])

    def hdb(d: int, settings: list[tuple[int, str]]) -> pd.DataFrame:
        return pd.DataFrame([get_hdbscan_row(maps[d]["consensus"], maps[d]["seed_maps"], min_size, ms, sel) for ms, sel in settings])

    tl_set = [(k, b, s) for k in TWO_LEVEL_GRID["k_first"] for b in TWO_LEVEL_GRID["bar"] for s in TWO_LEVEL_GRID["min_share"]]
    tl1 = two(1, tl_set)
    tl_key, tl_cols = ["k_first", "bar", "min_share"], ["seed_agreement", "silhouette"]
    ext_log: list[dict[str, Any]] = []
    for _ in range(MAX_EXTENSIONS):
        sel = get_selection(tl1, two(2, [tuple(r) for r in tl1.assign(s=get_scaled_score(tl1, tl_cols)).sort_values("s", ascending=False).head(TOP)[tl_key].itertuples(index=False)]), tl_key, tl_cols)
        edges = get_edges(sel["winner"], {k: sorted(set(tl1[k])) for k in tl_key}, {"k_first": 1, "bar": 0.1, "min_share": 0.01})
        if not edges:
            break
        w = sel["winner"]
        new = [(int(k), float(b), float(s)) for k in [w["k_first"], *edges.get("k_first", [])] for b in [w["bar"], *edges.get("bar", [])]
               for s in [w["min_share"], *edges.get("min_share", [])]]
        new = [x for x in new if not ((tl1["k_first"] == x[0]) & (tl1["bar"] == x[1]) & (tl1["min_share"] == x[2])).any()]
        ext_log.append({"winner": sel["winner"], "added": [list(x) for x in new]})
        if not new:
            break
        tl1 = pd.concat([tl1, two(1, new)], ignore_index=True)
    top_set = [tuple(r) for r in tl1.assign(s=get_scaled_score(tl1, tl_cols)).sort_values("s", ascending=False).head(TOP)[tl_key].itertuples(index=False)]
    tl2 = two(2, top_set)  # type: ignore[arg-type]
    tl_sel = get_selection(tl1, tl2, tl_key, tl_cols)

    h_set = [(ms, s) for ms in HDBSCAN_GRID["min_samples"] for s in HDBSCAN_GRID["selection"]]
    h1 = hdb(1, h_set)
    h_key, h_cols = ["min_samples", "selection"], ["seed_agreement"]
    h_ext: list[dict[str, Any]] = []
    for _ in range(MAX_EXTENSIONS):
        top = h1.sort_values("seed_agreement", ascending=False).iloc[0]
        edges = get_edges({"min_samples": int(top["min_samples"])}, {"min_samples": sorted(set(h1["min_samples"]))}, {"min_samples": 5 if top["min_samples"] > 5 else 2})
        if not edges:
            break
        new = [(int(edges["min_samples"][0]), s) for s in HDBSCAN_GRID["selection"]]
        new = [x for x in new if not ((h1["min_samples"] == x[0]) & (h1["selection"] == x[1])).any()]
        h_ext.append({"winner_min_samples": int(top["min_samples"]), "added": [list(x) for x in new]})
        if not new:
            break
        h1 = pd.concat([h1, hdb(1, new)], ignore_index=True)
    h_top = [tuple(r) for r in h1.sort_values("seed_agreement", ascending=False).head(TOP)[h_key].itertuples(index=False)]
    h2 = hdb(2, h_top)  # type: ignore[arg-type]
    h_sel = get_selection(h1, h2, h_key, h_cols)
    side = pd.DataFrame([get_hdbscan_row(maps[1]["consensus"], maps[1]["seed_maps"], int(share * n), int(h_sel["winner"]["min_samples"]), str(h_sel["winner"]["selection"]))
                         for share in (0.005, 0.02)]).assign(share=[0.005, 0.02])

    from reap.clustering import find_best_k
    kdiag = []
    for pos in range(10):
        b = find_best_k(maps[1]["consensus"], list(sm.K_CHOICES), metric="euclidean", random_state=seeds[pos])
        kdiag.append({"kmeans_seed_position": pos, "k": int(b.best_k), "silhouette": round(float(b.scores[b.best_k]), 4)})
    b39 = find_best_k(maps[1]["consensus"], list(sm.K_CHOICES), metric="euclidean", random_state=kseed)
    kdiag.append({"kmeans_seed_position": KMEANS_SEED_POSITION, "k": int(b39.best_k), "silhouette": round(float(b39.scores[b39.best_k]), 4)})

    rows = pd.concat([tl1.assign(kind="two_level", draw=1), tl2.assign(kind="two_level", draw=2), h1.assign(kind="hdbscan", draw=1), h2.assign(kind="hdbscan", draw=2)])
    tmp = OUT / "cut_search_rows.csv.tmp"
    rows.to_csv(tmp, index=False)
    tmp.replace(OUT / "cut_search_rows.csv")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()
    import sklearn
    record = {"schema_version": "1.0", "map": NAME, "umap_setting": chosen, "map_passages": n, "status": "EXPLORATORY until Oliver accepts the result",
              "plan": "docs/2026-11-24-case3-parameter-audit.md, section 2", "code_commit": commit, "script": "scripts/get_case3_cut_search.py",
              "seeds": {"manifest": "seeds/analysis_seed_manifest_v2.json", "draw1_positions": "0-9", "draw2_positions": "10-19", "kmeans_position": KMEANS_SEED_POSITION},
              "two_level": {"grid": TWO_LEVEL_GRID, "score": "0.5 scaled seed agreement + 0.5 scaled silhouette", "edge_extensions": ext_log, **tl_sel},
              "hdbscan": {"grid": HDBSCAN_GRID, "min_cluster_size": min_size, "share": HDBSCAN_SHARE, "score": "seed agreement over passages assigned in both maps",
                          "edge_extensions": h_ext, **h_sel, "neighbouring_sizes_at_winner": side.to_dict("records")},
              "k_diagnostic": kdiag, "seconds": round(time.time() - t0, 1),
              "environment": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__, "scikit_learn": sklearn.__version__}}
    tmp = OUT / "cut_search.json.tmp"
    tmp.write_text(json.dumps(record, indent=1, default=float) + "\n")
    tmp.replace(OUT / "cut_search.json")
    print(json.dumps({"two_level_winner": tl_sel["winner"], "hdbscan_winner": h_sel["winner"], "k_diagnostic": kdiag, "seconds": record["seconds"]}))


if __name__ == "__main__":
    main()
