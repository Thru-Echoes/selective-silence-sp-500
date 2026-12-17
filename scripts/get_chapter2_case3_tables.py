"""Tables of the third-case benchmark, read from its result trees. EXPLORATORY.

Plan: ``docs/2026-11-25-chapter2-additions-plan.md``, Tasks 6, 7 and 13. Every table is computed
from the saved REAP maps and the driver's own CSV files, and checked against them: the pair ARIs
recomputed from pair counts must equal the driver's values, each set's labels must equal k-means
at its K, and each record's seeds must equal the manifest's set.

Usage: python scripts/get_chapter2_case3_tables.py {seed-agreement|benchmark|default-head|numbers}
Side effects: reads ``results/corporate_presidential/case3_rebuild/benchmark/`` and the committed
reference rows; writes CSV and Markdown files into its ``tables/`` folder.
Exports: ``get_stage_arrays``, ``get_seed_agreement``, ``get_benchmark_tables``, ``set_tables``,
``main``.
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

REPO = Path(__file__).resolve().parents[1]
BENCH = REPO / "results/corporate_presidential/case3_rebuild/benchmark"
TABLES = BENCH / "tables"
RANKED = ["reap", "best_of_n", "bertopic", "procrustes", "parametric_umap", "naive_average"]
CHAPTER_AMI = {"kind_of_document": 0.2998, "term": 0.193, "subject": 0.1995}


def get_stage_arrays(stage_root: Path, method: str = "reap") -> dict[str, dict[str, np.ndarray]]:
    """Labels and embedding of one method for sets A, B, C. Raises ValueError naming the missing
    cell or a wrong length. Reads files."""
    out: dict[str, dict[str, np.ndarray]] = {}
    for s in "ABC":
        d = stage_root / rf.DATASET / method / f"set_{s}"
        arrays = {}
        for key, name in (
            ("labels", "consensus_labels.npy"),
            ("embedding", "consensus_embedding.npy"),
        ):
            if not (d / name).exists():
                raise ValueError(f"missing {method}/set_{s}/{name}")
            arrays[key] = np.load(d / name)
        if arrays["labels"].shape[0] != 2174:
            raise ValueError(f"{method}/set_{s} holds {arrays['labels'].shape[0]} rows, not 2174")
        out[s] = arrays
    return out


def _check_tree(
    stage_root: Path,
    arrays: dict[str, dict[str, np.ndarray]],
    method: str,
    seeds: dict[str, list[int]],
) -> None:
    """The driver's pair ARIs, the labels at each set's K and the recorded seeds, checked.
    Raises ValueError on any difference. Reads files; fits k-means."""
    from sklearn.metrics import adjusted_rand_score

    rel = pd.read_csv(stage_root / rf.DATASET / "between_set_reliability.csv")
    rel = rel[rel.method == method].set_index(["set_a", "set_b"])["ari"]
    for a, b in ag.PAIRS:
        own = ag.get_ari(arrays[a]["labels"], arrays[b]["labels"])
        if abs(own - float(rel.loc[(a, b)])) > 1e-6:
            raise ValueError(
                f"{method} {a}-{b}: own ARI {own} differs from the driver's {rel.loc[(a, b)]}"
            )
        if abs(own - adjusted_rand_score(arrays[a]["labels"], arrays[b]["labels"])) > 1e-12:
            raise ValueError(f"{method} {a}-{b}: own ARI differs from scikit-learn")
    for s, v in arrays.items():
        k = len(set(v["labels"].tolist()))
        if method in ("reap", "best_of_n", "naive_average", "procrustes") and not np.array_equal(
            ag.get_fixed_k_labels(v["embedding"], k), v["labels"]
        ):
            raise ValueError(f"{method}/set_{s}: labels are not k-means at K {k}")
        b = json.loads((stage_root / rf.DATASET / method / f"set_{s}" / "bundle.json").read_text())
        if b["seeds"] != seeds[s]:
            raise ValueError(f"{method}/set_{s}: recorded seeds differ from the manifest")


def get_seed_agreement(
    arrays: dict[str, dict[str, np.ndarray]], ref: pd.DataFrame, kmeans_seeds: list[int]
) -> dict[str, pd.DataFrame]:
    """The item A tables from REAP's maps of sets A, B, C. ``ref`` holds group, term, subject and
    chapter_cluster in row order. Fits k-means."""
    from sklearn.metrics import adjusted_mutual_info_score

    labels = {
        "rule_k": {s: v["labels"] for s, v in arrays.items()},
        "fixed_12": {s: ag.get_fixed_k_labels(v["embedding"], 12) for s, v in arrays.items()},
    }
    krows = []
    for s, v in arrays.items():
        k, scores = ag.get_rule_k(v["embedding"])
        if k != len(set(v["labels"].tolist())):
            raise ValueError(f"set {s}: the rule gives K {k}, the saved labels another")
        krows.append(
            {
                "seed_set": s,
                "rule_k": k,
                "k_at_edge": k in (5, 30),
                "silhouette_at_rule_k": scores[k],
                "silhouette_at_12": scores[12],
                **{f"silhouette_k{kk}": sv for kk, sv in sorted(scores.items())},
            }
        )
    rows = []
    for reading, lab in labels.items():
        t = ag.get_pair_table(lab).assign(reading=reading)
        t["pair"] = t.set_a + "-" + t.set_b
        rows.append(t)
        rows.append(
            pd.DataFrame(
                [
                    {
                        "reading": reading,
                        "pair": "mean",
                        "ari": t.ari.mean(),
                        "ami": t.ami.mean(),
                        "nmi": t.nmi.mean(),
                    }
                ]
            )
        )
    agreement = pd.DataFrame(pd.concat(rows, ignore_index=True)).loc[
        :, ["reading", "pair", "k_a", "k_b", "ari", "ami", "nmi"]
    ]
    seed_rows = []
    for i, ks in enumerate(kmeans_seeds):
        lab = {s: ag.get_fixed_k_labels(v["embedding"], 12, ks) for s, v in arrays.items()}
        t = ag.get_pair_table(lab)
        seed_rows.append(
            {
                "kmeans_seed_position": i,
                **{f"{a}-{b}": x for a, b, x in zip(t.set_a, t.set_b, t.ari)},
                "mean": t.ari.mean(),
            }
        )
    by_seed = pd.DataFrame(seed_rows)
    summary = by_seed.drop(columns="kmeans_seed_position").agg(["min", "mean", "max"]).reset_index()
    by_seed = pd.concat(
        [by_seed, summary.rename(columns={"index": "kmeans_seed_position"})], ignore_index=True
    )
    chapter = ref["chapter_cluster"].to_numpy()
    with_chapter = pd.DataFrame(
        [
            {
                "seed_set": s,
                "reading": r,
                "k": len(set(lab[s].tolist())),
                "ari_with_chapter": ag.get_ari(lab[s], chapter),
                "ami_with_chapter": float(adjusted_mutual_info_score(lab[s], chapter)),
            }
            for r, lab in labels.items()
            for s in "ABC"
        ]
    )
    meta = [
        {
            "map": "chapter",
            "reading": "chapter_12",
            "kind_of_document": CHAPTER_AMI["kind_of_document"],
            "term": CHAPTER_AMI["term"],
            "subject": CHAPTER_AMI["subject"],
        }
    ]
    for r, lab in labels.items():
        for s in "ABC":
            m = ag.get_metadata_ami(
                lab[s], ref["group"].to_numpy(), ref["term"].to_numpy(), ref["subject"].to_numpy()
            )
            meta.append(
                {
                    "map": s,
                    "reading": r,
                    **{k: v["ami"] for k, v in m.items()},
                    **{f"{k}_chance_95": v["chance_95"] for k, v in m.items()},
                }
            )
    return {
        "k_by_set": pd.DataFrame(krows),
        "seed_agreement": pd.DataFrame(agreement),
        "seed_agreement_kmeans_seeds": pd.DataFrame(by_seed),
        "agreement_with_chapter_clusters": pd.DataFrame(with_chapter),
        "metadata_ami": pd.DataFrame(meta),
    }


def get_benchmark_tables(full: Path) -> dict[str, pd.DataFrame]:
    """The item B tables from the full tree: between-set agreement by method and pair with mean,
    lowest pair and rank; and per method and set the K, silhouette, trustworthiness and time.
    Reads files."""
    rel = pd.read_csv(full / rf.DATASET / "between_set_reliability.csv")
    methods = [m for m in RANKED if m in set(rel.method)]
    rel = pd.DataFrame(rel[rel.method.isin(methods)]).copy()
    rel["pair"] = rel.set_a + "-" + rel.set_b
    g = rel.groupby("method")["ari"]
    rel["mean_ari"] = rel.method.map(g.mean())
    rel["lowest_pair_ari"] = rel.method.map(g.min())
    order = pd.Series(g.mean()).sort_values(ascending=False)
    rel["rank"] = rel.method.map({m: i + 1 for i, m in enumerate(order.index)})
    between = (
        pd.DataFrame(rel)
        .sort_values(by=["rank", "pair"])
        .loc[:, ["method", "pair", "ari", "ami", "nmi", "mean_ari", "lowest_pair_ari", "rank"]]
    )
    rows = []
    for m in methods:
        for s in "ABC":
            c = json.loads((full / rf.DATASET / m / f"set_{s}" / "consensus.json").read_text())
            k = c["consensus"]["k"]
            rows.append(
                {
                    "method": m,
                    "seed_set": s,
                    "k": k,
                    "k_at_edge": k in (5, 30),
                    "consensus_silhouette": c["consensus"]["silhouette_cell_D"],
                    "consensus_trustworthiness": c["consensus"]["trustworthiness"],
                    "seconds": c["runtime_seconds"],
                }
            )
    return {"benchmark_between_set": pd.DataFrame(between), "benchmark_by_set": pd.DataFrame(rows)}


FLOOR = 0.5  # the floor set for the other two corpora before their runs (chapter Section 4.2)


def get_default_head_table(full: Path) -> pd.DataFrame:
    """Table 2.5's measures for the third case from REAP's default-head records of sets A, B, C:
    fold mean, sd, min and max of trustworthiness, ARI and distance correlation. Raises ValueError
    when a record is missing or did not use the default head. Reads files."""
    rows = []
    for s in "ABC":
        path = full / "projection_head" / rf.DATASET / f"set_{s}" / "oos_metrics.json"
        if not path.exists():
            raise ValueError(f"missing default-head record for set {s}")
        r = json.loads(path.read_text())
        c = r["config"]
        if (c["hidden_layers"], c["dropout"], c["n_folds"], c["alpha"]) != ([128, 64], 0.3, 5, 0.7):
            raise ValueError(f"set {s}: not REAP's default head")
        row: dict[str, Any] = {
            "seed_set": s,
            "clusters": r["input_labels_n_unique"],
            "folds": len(r["per_fold"]),
        }
        for m in ("trustworthiness", "ari", "distance_correlation"):
            for stat in ("mean", "std", "min", "max"):
                row[f"{m}_{stat}"] = r["cv_summary"][m][stat]
        row |= {
            "floor": FLOOR,
            "ari_meets_floor": row["ari_mean"] >= FLOOR,
            "recipe": "ARI of a new k-means of each fold's predicted positions "
            "with the map clusters",
        }
        rows.append(row)
    return pd.DataFrame(rows)


def get_benchmark_fixed_k(full: Path, k: int = 12) -> pd.DataFrame:
    """Every ranked method re-clustered at the same K from its saved set-level map (k-means seed
    42), and its between-set ARI, so methods are compared at one K. Reads files; fits k-means."""
    rows = []
    for m in RANKED:
        arrays = get_stage_arrays(full, m)
        lab = {s: ag.get_fixed_k_labels(v["embedding"], k) for s, v in arrays.items()}
        t = ag.get_pair_table(lab)
        for r in t.to_dict("records"):
            rows.append(
                {"method": m, "k": k, "pair": f"{r['set_a']}-{r['set_b']}", "ari": r["ari"]}
            )
    out = pd.DataFrame(rows)
    out["mean_ari"] = out.method.map(out.groupby("method")["ari"].mean())
    return out


def _write(frame: pd.DataFrame, name: str) -> Path:
    TABLES.mkdir(parents=True, exist_ok=True)
    tmp = TABLES / (name + ".tmp")
    frame.to_csv(tmp, index=False)
    tmp.replace(TABLES / name)
    return TABLES / name


def get_numbers() -> str:
    """Every case 3 benchmark number, at three decimals, with its file and column. Reads the
    tables. Pure apart from reading."""
    lines = [
        "# Case 3 benchmark results",
        "",
        "Generated by `scripts/get_chapter2_case3_tables.py numbers`. Do not edit by hand.",
        "Full precision is in the files named. EXPLORATORY.",
        "",
    ]

    def add(title: str, rows: list[tuple[str, Any, str]]) -> None:
        lines.extend([f"## {title}", "", "| Quantity | Value | Source |", "|---|---|---|"])
        for q, v, src in rows:
            lines.append(
                f"| {q} | {v:.3f} | {src} |" if isinstance(v, float) else f"| {q} | {v} | {src} |"
            )
        lines.append("")

    sa = TABLES / "seed_agreement.csv"
    if sa.exists():
        t = pd.read_csv(sa)
        add(
            "Seed-set agreement (item A)",
            [
                (f"{r['reading']}, {r['pair']}", float(r["ari"]), "tables/seed_agreement.csv, ari")
                for r in t.to_dict("records")
            ],
        )
        k = pd.read_csv(TABLES / "k_by_set.csv")
        add(
            "K chosen by the rule",
            [
                (f"set {r['seed_set']}", int(r["rule_k"]), "tables/k_by_set.csv, rule_k")
                for r in k.to_dict("records")
            ],
        )
        w = pd.read_csv(TABLES / "agreement_with_chapter_clusters.csv")
        add(
            "Agreement with the chapter's 12 clusters",
            [
                (
                    f"{r['reading']}, set {r['seed_set']}",
                    float(r["ari_with_chapter"]),
                    "tables/agreement_with_chapter_clusters.csv, ari_with_chapter",
                )
                for r in w.to_dict("records")
            ],
        )
        m = pd.read_csv(TABLES / "metadata_ami.csv")
        add(
            "AMI with kind of document, term, subject",
            [
                (
                    f"{r['map']}, {r['reading']}, {c}",
                    float(r[c]),
                    f"tables/metadata_ami.csv, {c}",
                )
                for r in m.to_dict("records")
                for c in ("kind_of_document", "term", "subject")
            ],
        )
        ks = pd.read_csv(TABLES / "seed_agreement_kmeans_seeds.csv")
        add(
            "K 12 under ten k-means seeds, mean of the three pairs",
            [
                (
                    f"{r['kmeans_seed_position']}",
                    float(r["mean"]),
                    "tables/seed_agreement_kmeans_seeds.csv, mean",
                )
                for r in ks.to_dict("records")
                if str(r["kmeans_seed_position"]) in ("min", "mean", "max")
            ],
        )
    td = TABLES / "two_draws.json"
    if td.exists():
        r = json.loads(td.read_text())
        add(
            "The two ten-seed draws",
            [
                (f"between draws, {k}", float(v["ari"]), "tables/two_draws.json")
                for k, v in r["between_draws"].items()
            ],
        )
    bb = TABLES / "benchmark_between_set.csv"
    if bb.exists():
        b = pd.read_csv(bb).drop_duplicates("method")
        add(
            "Benchmark between-set ARI (item B)",
            [
                *(
                    (
                        f"{r['method']}, mean (rank {r['rank']})",
                        float(r["mean_ari"]),
                        "tables/benchmark_between_set.csv, mean_ari",
                    )
                    for r in b.to_dict("records")
                ),
                *(
                    (
                        f"{r['method']}, lowest pair",
                        float(r["lowest_pair_ari"]),
                        "tables/benchmark_between_set.csv, lowest_pair_ari",
                    )
                    for r in b.to_dict("records")
                ),
            ],
        )
    dh = TABLES / "default_head_check.csv"
    if dh.exists():
        d = pd.read_csv(dh)
        add(
            "Default-head check (Table 2.5)",
            [
                (
                    f"set {r['seed_set']}, {c}",
                    float(r[c]),
                    f"tables/default_head_check.csv, {c}",
                )
                for r in d.to_dict("records")
                for c in ("trustworthiness_mean", "ari_mean", "distance_correlation_mean")
            ],
        )
    return "\n".join(lines) + "\n"


def set_tables(repo: Path, which: str) -> list[Path]:
    """Write one group of tables. Side effect: writes files into the tables folder."""
    reap = Path(__import__("os").environ.get("REAP_ROOT", repo.parent / "REAP"))
    seeds = rf.get_benchmark_seed_sets(reap, rf.get_research_seeds(repo))
    if which == "seed-agreement":
        root = BENCH / "seed_agreement"
        arrays = get_stage_arrays(root)
        _check_tree(root, arrays, "reap", seeds)
        tabs = get_seed_agreement(
            arrays, rf.get_committed_reference(repo), rf.get_research_seeds(repo)[:10]
        )
        return [_write(f, f"{n}.csv") for n, f in tabs.items()]
    if which == "benchmark":
        full = BENCH / "full"
        for m in (
            "reap",
            "best_of_n",
            "naive_average",
            "procrustes",
            "bertopic",
            "parametric_umap",
        ):
            if (full / rf.DATASET / m).exists():
                _check_tree(full, get_stage_arrays(full, m), m, seeds)
        tabs = get_benchmark_tables(full)
        paths = [_write(f, f"{n}.csv") for n, f in tabs.items()]
        paths.append(_write(get_benchmark_fixed_k(full), "benchmark_fixed_12.csv"))
        pt = pd.read_csv(full / rf.DATASET / "pairwise_tests.csv")
        pt.insert(
            0, "usable", np.where((pt.metric == "silhouette_A") | (pt.mean_diff == 0), "no", "yes")
        )
        paths.append(_write(pt, "pairwise_tests.csv"))
        return paths
    if which == "default-head":
        return [_write(get_default_head_table(BENCH / "full"), "default_head_check.csv")]
    if which == "numbers":
        path = TABLES / "NUMBERS.md"
        path.write_text(get_numbers())
        return [path]
    raise ValueError(which)


def main() -> None:
    """Command line; see the module docstring."""
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("which", choices=["seed-agreement", "benchmark", "default-head", "numbers"])
    for p in set_tables(REPO, ap.parse_args().which):
        print(p.relative_to(REPO))


if __name__ == "__main__":
    main()
