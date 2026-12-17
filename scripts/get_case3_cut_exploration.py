"""Exploration of the candidate cuts of the case-3 core map, with company passages placed under
the neighbour rule and under REAP's projection head.

Cuts compared (all on the consensus map of ``env_pres_unit_core_centred``):
- ``kmeans_12``: single k-means at K 12, the winner of the cut search (``rule_now`` in the map's
  cluster file);
- ``hdbscan_5_leaf``: HDBSCAN, smallest cluster 1% of the map, min_samples 5, leaf selection (the
  search's HDBSCAN winner);
- ``hdbscan_10_eom``: the same with min_samples 10 and excess-of-mass selection (the earlier cut);
- ``two_level_21``: the earlier 21-cluster two-level cut, for reference.

For each cut this writes, without passage text:
- per cluster: map passages by kind of speech, term and subject, and the words most distinctive
  of the cluster (class-based TF-IDF over the map passages);
- company passages placed under each rule: counts by source and term per cluster, and the shares
  of the stable hand codes (label, climate or carbon words, promotional tone, any anchor) among
  coded passages;
- measures across clusters: adjusted mutual information (AMI) between cluster and each code, with
  the 95th percentile of 200 shuffles as a chance line; the share of company passages whose
  subject (climate or other environmental) matches the majority subject of their cluster's map
  passages; the agreement between the two rules.

A local reading pack per cut (map and company passages per cluster) is written for reading.

EXPLORATORY. Usage: python scripts/get_case3_cut_exploration.py
Exports: ``CUTS``, ``get_words``, ``get_ami_row``, ``get_cluster_codes``, ``main``.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_case3_head as hd  # noqa: E402
from source_combinations import placement as pl  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
NAME = "env_pres_unit_core_centred"
OUT = REPO / "results" / "corporate_presidential" / "case3_rebuild" / "cut_exploration"
HEAD = "reap_1024_256_d0.1"
CUTS = ["kmeans_12", "hdbscan_5_leaf", "hdbscan_10_eom", "two_level_21"]
CODES = REPO / "results" / "corporate_presidential" / "env_discourse" / "inline" / "codes_v12.csv"  # first pass with the v1.2 re-code merged
SHUFFLES, SEED = 200, 20261127
COMPANY = ["calls_prepared", "calls_answers", "calls_questions", "reports"]


def get_words(texts: list[str], labels: np.ndarray, top: int = 10) -> dict[int, list[str]]:
    """The ``top`` words and two-word phrases most distinctive of each cluster (class-based TF-IDF:
    term share in the cluster times log(1 + mean cluster size in words / term count overall)). Pure."""
    from sklearn.feature_extraction.text import CountVectorizer
    v = CountVectorizer(stop_words="english", ngram_range=(1, 2), min_df=5, token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]+\b")
    x = v.fit_transform(texts)
    vocab = np.array(v.get_feature_names_out())
    cl = sorted(int(c) for c in set(labels.tolist()) if c >= 0)
    counts = np.vstack([np.asarray(x[labels == c].sum(axis=0)).ravel() for c in cl]).astype(float)
    tf = counts / counts.sum(axis=1, keepdims=True)
    idf = np.log(1 + counts.sum(axis=1).mean() / (counts.sum(axis=0) + 1))
    score = tf * idf
    return {c: list(vocab[np.argsort(-score[i])[:top]]) for i, c in enumerate(cl)}


def get_ami_row(clusters: np.ndarray, values: np.ndarray, seed: int) -> dict[str, float]:
    """AMI between clusters and a code, and the 95th percentile of AMI under shuffled clusters. Pure."""
    from sklearn.metrics import adjusted_mutual_info_score as ami
    rng = np.random.default_rng(seed)
    null = [ami(rng.permutation(clusters), values) for _ in range(SHUFFLES)]
    return {"ami": round(float(ami(clusters, values)), 4), "chance_95": round(float(np.quantile(null, 0.95)), 4), "passages": int(len(values))}


def get_cluster_codes(d: pd.DataFrame, col: str) -> pd.DataFrame:
    """Per cluster: coded company passages and shares of the stable codes. Pure."""
    g = d.groupby(col)
    out = pd.DataFrame({"coded": g.size(), "label": g["label"].apply(lambda s: float((s != "neither").mean())),
                        "climate_or_carbon": g["climate_vocabulary"].apply(lambda s: float(s.isin(["explicit_climate", "technical_carbon"]).mean())),
                        "promotional": g["tone"].apply(lambda s: float((s == "promotional").mean())),
                        "any_anchor": g["verifiability"].apply(lambda s: float((s != "none").mean())),
                        "central": g["env_role"].apply(lambda s: float((s == "central").mean())),
                        "passing_or_boilerplate": g["env_role"].apply(lambda s: float(s.isin(["passing", "boilerplate"]).mean()))}).round(3)
    return out.reset_index().rename(columns={col: "cluster"})


def main() -> None:
    """Side effects: reads the local map, pool vectors and head positions and the committed codes;
    writes ``cut_exploration/summary.json``, ``map_clusters.csv``, ``placed.csv.gz`` and per-cut
    cluster tables (no text); writes local reading packs; prints the headline measures."""
    from sklearn.cluster import HDBSCAN
    from sklearn.metrics import adjusted_rand_score

    ref = hd.get_reference(NAME)
    local, out = hd.rb._map_dirs(NAME)
    sample = pd.read_parquet(local / "sample.parquet")
    rules = pd.read_csv(out / "clusters_by_rule.csv")
    y = ref["y"]
    n = len(y)
    size = int(0.01 * n)
    labels = {"kmeans_12": rules["rule_now"].to_numpy(), "two_level_21": rules["two_level"].to_numpy(),
              "hdbscan_10_eom": HDBSCAN(min_cluster_size=size, min_samples=10, cluster_selection_method="eom").fit_predict(y),
              "hdbscan_5_leaf": HDBSCAN(min_cluster_size=size, min_samples=5, cluster_selection_method="leaf").fit_predict(y)}
    if not np.array_equal(labels["hdbscan_10_eom"], rules["islands_smaller"].to_numpy()):
        raise SystemExit("HDBSCAN 10/eom does not reproduce the map's committed 1% islands")
    placed, x, _ = hd.get_pool(NAME)
    passes = placed["passes"].astype(str).str.lower().eq("true").to_numpy()
    zpos = np.load(hd.rb._dd("head", NAME) / f"pool_{HEAD}.npz")
    if str(zpos["ids"]) != hd.get_ids_hash(list(placed["id"])):
        raise SystemExit("the head positions belong to other passages")
    near_head = hd.get_nearest(zpos["pred"], y)
    frame = pd.DataFrame(placed[["kind", "id", "group", "subject", "owner", "term"]]).assign(passes=passes)
    from sklearn.neighbors import NearestNeighbors
    unclustered: dict[str, dict[str, float]] = {}
    for cut, lab in labels.items():
        # As in the placement (run_case3_placement.py), only map passages in a cluster vote; HDBSCAN's
        # unclustered map passages (-1) are left out. The share of company passages that would instead
        # sit among unclustered map passages, if those voted as their own region, is kept for the record.
        keep = lab >= 0
        cal = pl.get_calibration(ref["x"][keep], ref["parents"][keep], lab[keep])
        proj = hd.pj.get_projection(x, ref["x"][keep], lab[keep], ref["coords"][keep], cal.k, -np.inf)
        frame[f"{cut}__neighbour"] = np.where(passes, proj["cluster"].to_numpy(), -2)  # -2: not placed (fails the background comparison)
        near_kept = NearestNeighbors(n_neighbors=hd.VOTE).fit(y[keep]).kneighbors(zpos["pred"], return_distance=False)
        frame[f"{cut}__head"] = np.where(passes, hd.get_vote(lab[keep][near_kept])[0], -2)
        region_nb = hd.pj.get_projection(x, ref["x"], lab, ref["coords"], cal.k, -np.inf)["cluster"].to_numpy()
        region_hd = hd.get_vote(lab[near_head])[0]
        is_company = np.isin(frame["group"].to_numpy(), COMPANY) & passes & frame["kind"].eq("out_of_sample").to_numpy()
        unclustered[cut] = {"neighbour": round(float((region_nb[is_company] == hd.pj.UNCLUSTERED).mean()), 4),
                            "head": round(float((region_hd[is_company] == -3).mean()), 4)}
    if not np.array_equal(frame["two_level_21__neighbour"].to_numpy(), np.where(passes, placed["two_level_cluster"].to_numpy(), -2)):
        raise SystemExit("the neighbour rule does not reproduce the committed placement")
    codes = pd.read_csv(CODES)
    # Company passages are the out-of-sample ones only. The pool also holds company control passages
    # (near-miss and unrelated text used to set the placement thresholds); they are not company
    # environmental language and are left out (167 of them pass the background comparison).
    comp = frame.loc[frame["group"].isin(COMPANY) & frame["passes"] & frame["kind"].eq("out_of_sample")]
    coded = comp.merge(codes[["id", "label", "climate_vocabulary", "tone", "verifiability", "env_role"]], on="id")
    summary: dict[str, Any] = {"map": NAME, "map_passages": n, "head": HEAD, "status": "EXPLORATORY",
                               "company_passages_placed": int(len(comp)), "coded_company_passages_placed": int(len(coded)),
                               "company_control_passages_left_out": int((frame["group"].isin(COMPANY) & frame["passes"] & frame["kind"].str.startswith("control")).sum()),
                               "notes": {"vote": "only map passages in a cluster vote, as in the placement; HDBSCAN's unclustered map passages are left out",
                                         "-2": "not placed: fails the background comparison",
                                         "share_among_unclustered_if_they_voted": "share of placed company passages that would sit among unclustered map passages if those voted as their own region"},
                               "cuts": {}}
    OUT.mkdir(parents=True, exist_ok=True)
    pack_dir = Path(os.environ["REAP_DATA"]).expanduser() / "case3_rebuild" / "cut_exploration"
    pack_dir.mkdir(parents=True, exist_ok=True)
    pool_text = pd.read_parquet(hd.rb._dd("placement", NAME) / "passages.parquet", columns=["id", "text"])
    texts: dict[str, str] = {str(i): str(s) for i, s in zip(pool_text["id"], pool_text["text"])}
    rng = np.random.default_rng(SEED)
    for cut, lab in labels.items():
        words = get_words(list(sample["text"]), lab)
        prof = []
        for c in sorted(set(lab.tolist())):
            m = sample.loc[lab == c]
            prof.append({"cluster": int(c), "map_passages": int(len(m)), "speech": int((m["group"] == "pres_speech").sum()),
                         "written": int((m["group"] == "pres_written").sum()), "climate": round(float((m["subject"] == "climate").mean()), 3),
                         **{f"term_{t}": int((m["term"] == t).sum()) for t in ["obama", "trump_1", "biden", "trump_2"]},
                         "words": words.get(int(c), [])})
        pf = pd.DataFrame(prof)
        maj = {int(r["cluster"]): ("climate" if r["climate"] >= 0.5 else "environmental_other") for r in prof}
        per_rule: dict[str, Any] = {}
        for rule in ("neighbour", "head"):
            col = f"{cut}__{rule}"
            ct = pd.crosstab(comp[col], comp["group"]).reindex(columns=COMPANY, fill_value=0)
            tt = pd.crosstab(comp[col], comp["term"]).reindex(columns=["obama", "trump_1", "biden", "trump_2"], fill_value=0)
            cc = get_cluster_codes(coded, col)
            tab = ct.join(tt, how="outer").fillna(0).astype(int).reset_index().rename(columns={col: "cluster"}).merge(cc, on="cluster", how="left")
            tab.to_csv(OUT / f"company_by_cluster__{cut}__{rule}.csv", index=False)
            cl = coded[col].to_numpy()
            amis = {"label": get_ami_row(cl, (coded["label"] != "neither").to_numpy(), SEED),
                    "climate_vocabulary": get_ami_row(cl, coded["climate_vocabulary"].to_numpy(), SEED + 1),
                    "tone": get_ami_row(cl, coded["tone"].to_numpy(), SEED + 2),
                    "verifiability": get_ami_row(cl, coded["verifiability"].to_numpy(), SEED + 3),
                    "env_role": get_ami_row(cl, coded["env_role"].to_numpy(), SEED + 10),
                    "subject": get_ami_row(comp[col].to_numpy(), comp["subject"].to_numpy(), SEED + 4),
                    "source": get_ami_row(comp[col].to_numpy(), comp["group"].to_numpy(), SEED + 5),
                    "term": get_ami_row(comp[col].to_numpy(), comp["term"].to_numpy(), SEED + 6)}
            match = comp[col].map(lambda c: maj.get(int(c))) == comp["subject"]
            per_rule[rule] = {"ami": amis, "subject_matches_cluster_majority": round(float(match[comp[col] >= 0].mean()), 4),
                              "largest_cluster_share": round(float(comp[col].value_counts(normalize=True).max()), 4),
                              "clusters_used": int(comp[col].nunique())}
        a, b = comp[f"{cut}__neighbour"], comp[f"{cut}__head"]
        pf.to_csv(OUT / f"map_clusters__{cut}.csv", index=False)
        map_ami = {"term": get_ami_row(lab, sample["term"].to_numpy(), SEED + 7), "kind_of_speech": get_ami_row(lab, sample["group"].to_numpy(), SEED + 8),
                   "subject": get_ami_row(lab, sample["subject"].to_numpy(), SEED + 9)}
        summary["cuts"][cut] = {"clusters": int(len([c for c in set(lab.tolist()) if c >= 0])), "map_unassigned": round(float((lab < 0).mean()), 4),
                                "map_ami": map_ami, "rules": per_rule, "share_among_unclustered_if_they_voted": unclustered[cut],
                                "rules_agree": {"same_cluster": round(float((a == b).mean()), 4), "adjusted_rand": round(float(adjusted_rand_score(a, b)), 4)}}
        lines = [f"# Reading pack: {cut} (local, holds text)\n"]
        for r in prof:
            c = int(r["cluster"])
            lines.append(f"\n## Cluster {c}: {r['map_passages']} map passages (speech {r['speech']}, written {r['written']}); climate share {r['climate']}; "
                         f"terms O {r['term_obama']} T1 {r['term_trump_1']} B {r['term_biden']} T2 {r['term_trump_2']}\nWords: {', '.join(r['words'])}\n")
            m = sample.loc[lab == c]
            for t in m.iloc[rng.permutation(len(m))[:4]]["text"]:
                lines.append(f"- PRES: {' '.join(str(t).split()[:70])}")
            for rule in ("neighbour", "head"):
                pc = comp.loc[comp[f"{cut}__{rule}"] == c]
                lines.append(f"  {rule}: {len(pc)} company passages")
                for i in pc.iloc[rng.permutation(len(pc))[:3]]["id"] if len(pc) else []:
                    g = pc.loc[pc["id"] == i, "group"].iloc[0]
                    lines.append(f"  - CO[{rule}, {g}]: {' '.join(str(texts[i]).split()[:60])}")
        (pack_dir / f"reading__{cut}.md").write_text("\n".join(lines) + "\n")
    frame.to_csv(OUT / "placed.csv.gz", index=False)  # kind kept, so controls can be told apart
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    for cut, s in summary["cuts"].items():
        print(cut, s["clusters"], s["map_unassigned"], s["rules_agree"], {r: {k: v["ami"] for k, v in s["rules"][r]["ami"].items()} for r in s["rules"]},
              {r: s["rules"][r]["subject_matches_cluster_majority"] for r in s["rules"]})


if __name__ == "__main__":
    main()
