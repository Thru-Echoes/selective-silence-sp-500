"""Summaries of REAP benchmark runs on the calls-and-presidential snapshots.

REAP's driver writes, per dataset (one per encoder), method and seed set,
its metrics and record files, plus, across seed sets, between-set
reliability and paired tests of REAP against each baseline. This module
reads those tables and REAP's consensus clusters and summarizes them for
the report: a method table averaged over seed sets, a reliability table, a
table of the paired tests, the make-up of REAP's consensus clusters (source,
term, company, dataset) and their most over-represented words, and the
agreement of the two encoders' consensus clusterings on the same rows, and
plain-language headlines that compare REAP with the baselines.

Exports: ``METHOD_COLUMNS``, ``METHOD_NAMES``, ``HEADLINE_METRICS``, ``ReapHeadline``,
``get_method_table``, ``get_reliability_table``, ``get_test_table``,
``get_cluster_table``, ``get_label_agreement``, ``get_reap_headlines``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from call_pilot.explore import get_composition, get_distinctive_words

# Columns of the driver's all_methods.csv shown in the method table.
METHOD_COLUMNS = (
    "consensus_silhouette",
    "consensus_trustworthiness",
    "silhouette",
    "trustworthiness",
    "s2c_ari_mean",
    "s2s_ari_mean",
    "consensus_k",
    "best_k",
    "runtime_seconds",
)


def get_method_table(per_set: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Mean and standard deviation across seed sets of each method's headline metrics. Pure.

    Input: seed set -> the driver's ``all_methods.csv``. Output: one row per
    method; for each column of ``METHOD_COLUMNS`` present, ``<col>`` (mean
    across sets) and ``<col>_sd`` (sample standard deviation, empty with one
    set), plus ``n_sets``.
    """
    frames = [df.assign(seed_set=s) for s, df in per_set.items()]
    all_rows = pd.DataFrame(pd.concat(frames, ignore_index=True))
    cols = [c for c in METHOD_COLUMNS if c in all_rows.columns]
    for c in cols:
        all_rows[c] = pd.to_numeric(all_rows[c], errors="coerce")
    grouped = all_rows.groupby("method", sort=False)
    out = pd.DataFrame(grouped[cols].mean())
    if len(per_set) > 1:
        sd = pd.DataFrame(grouped[cols].std(ddof=1))
        sd.columns = [f"{c}_sd" for c in sd.columns]
        out = out.join(sd)
    out["n_sets"] = grouped.size()
    return out.reset_index()


def get_reliability_table(rel: pd.DataFrame) -> pd.DataFrame:
    """Mean between-set agreement of each method's consensus labels (ARI, AMI). Pure."""
    df = rel.copy()
    for c in ("ari", "ami", "nmi"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    means = pd.DataFrame(df.groupby("method", sort=False)[["ari", "ami", "nmi"]].mean())
    return pd.DataFrame(means.reset_index())


def get_test_table(tests: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
    """REAP against each baseline, per metric, across seed sets. Pure.

    Output: one row per (metric, comparator): the direction, the mean of
    REAP's mean difference across sets, how many sets favour REAP, how many
    of those survive Holm correction at ``alpha``, how many sets favour the
    baseline, whether the difference is exactly zero in every set (a metric
    measured on the seed maps that every method shares), the largest Holm
    p-value, and the mean Cliff's delta. The driver's tests are one-sided
    (REAP better), so a Holm p-value near 1 means REAP is not better, not
    that the baseline is significantly better.
    """
    df = tests.copy()
    for c in ("mean_diff", "wilcoxon_p_holm", "cliffs_delta"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    sign = np.where(df["direction"] == "lower_is_better", -1.0, 1.0)
    df["favours_reap"] = (df["mean_diff"] * sign) > 0
    df["against_reap"] = (df["mean_diff"] * sign) < 0
    df["holm_significant"] = df["favours_reap"] & (df["wilcoxon_p_holm"] < alpha)
    g = df.groupby(["metric", "comparator"], sort=False)
    out = pd.DataFrame(
        {
            "direction": g["direction"].first(),
            "mean_diff": g["mean_diff"].mean(),
            "sets": g.size(),
            "sets_favouring_reap": g["favours_reap"].sum(),
            "sets_significant_holm": g["holm_significant"].sum(),
            "sets_against_reap": g["against_reap"].sum(),
            "no_difference": g["mean_diff"].apply(lambda x: bool((x == 0).all())),
            "max_p_holm": g["wilcoxon_p_holm"].max(),
            "cliffs_delta": g["cliffs_delta"].mean(),
        }
    )
    return out.reset_index()


def get_cluster_table(labels: np.ndarray, rows: pd.DataFrame, texts: list[str]) -> pd.DataFrame:
    """Make-up and most over-represented words of each consensus cluster. Pure.

    Inputs: one cluster label per row, the snapshot's row table (source,
    term, company_unit, dataset) in the same order, and the rows' texts.
    """
    out = []
    terms = [f"{s}|{t}" for s, t in zip(rows["source"], rows["term"])]
    for c in sorted(set(labels.tolist())):
        idx = np.flatnonzero(labels == c)
        src = get_composition(list(rows["source"]), idx)
        out.append(
            {
                "cluster": int(c),
                "n": int(len(idx)),
                "share_presidential": round(src.get("presidential", 0.0), 3),
                "top_terms": "; ".join(
                    f"{k} {v:.0%}" for k, v in list(get_composition(terms, idx).items())[:3]
                ),
                "top_companies": "; ".join(
                    f"{k or '(presidential)'} {v:.0%}"
                    for k, v in list(get_composition(list(rows["company_unit"]), idx).items())[:3]
                ),
                "datasets": "; ".join(
                    f"{k} {v:.0%}"
                    for k, v in list(get_composition(list(rows["dataset"]), idx).items())[:3]
                ),
                "distinctive_words": ", ".join(get_distinctive_words(texts, labels == c, top=10)),
            }
        )
    return pd.DataFrame(out)


def get_label_agreement(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    """Agreement of two clusterings of the same rows (ARI and AMI). Pure."""
    from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score

    return {
        "ari": round(float(adjusted_rand_score(a, b)), 4),
        "ami": round(float(adjusted_mutual_info_score(a, b)), 4),
        "n": int(len(a)),
    }


class ReapHeadline(BaseModel):
    """One plain-language headline comparing REAP with the baselines on one encoder."""

    model_config = ConfigDict(frozen=True)

    encoder: str = Field(..., description="Encoder key the headline is about, or 'both'")
    topic: str = Field(..., description="What is compared, for example 'separation'")
    label: str = Field(..., description="Short verdict shown first, for example 'Tighter clusters'")
    detail: str = Field(..., description="One sentence giving the numbers behind the verdict")
    favours_reap: bool | None = Field(
        ..., description="True if the result is better for REAP, False if worse, None if neither"
    )


# (topic, table, column, label if REAP is above every baseline, label if below every baseline,
#  label otherwise, what the number is, whether higher is better; None for neither)
HEADLINE_METRICS = (
    (
        "separation",
        "methods",
        "consensus_silhouette",
        "Tighter clusters",
        "Looser clusters",
        "Similar cluster tightness",
        "consensus silhouette",
        True,
    ),
    (
        "faithfulness",
        "methods",
        "consensus_trustworthiness",
        "More faithful map",
        "Less faithful map",
        "Similar faithfulness",
        "trustworthiness",
        True,
    ),
    (
        "repeatability",
        "reliability",
        "ari",
        "More repeatable clusters",
        "Less repeatable clusters",
        "Similar repeatability",
        "between-seed-set ARI",
        True,
    ),
    (
        "seed agreement",
        "methods",
        "s2c_ari_mean",
        "Closer to single seeds",
        "Further from single seeds",
        "Similar agreement with single seeds",
        "seed-to-consensus ARI",
        True,
    ),
    (
        "cluster count",
        "methods",
        "consensus_k",
        "More clusters",
        "Fewer clusters",
        "Same cluster count",
        "K",
        None,
    ),
)


def _get_value(x: object) -> float | None:
    """A finite float, or None for a missing value. Pure."""
    if x is None:
        return None
    v = float(x)  # type: ignore[arg-type]
    return None if np.isnan(v) else v


METHOD_NAMES = {
    "reap": "REAP",
    "single_seed": "single seed",
    "best_of_n": "best of N",
    "naive_average": "naive average",
    "procrustes": "Procrustes",
    "bertopic": "BERTopic",
    "parametric_umap": "parametric UMAP",
}


def _get_pair_list(pairs: pd.DataFrame, with_sets: bool) -> str:
    """Metric-baseline pairs grouped by baseline, in plain words. Pure.

    Example: "best of N on silhouette_C and s2c_ari; parametric UMAP on
    s2c_ami (2 of 3 sets)". With ``with_sets``, each metric carries how many
    sets were significant.
    """
    parts = []
    for comp, g in pairs.groupby("comparator", sort=False):
        metrics = [
            f"{r.metric} ({int(r.sets_significant_holm)} of {int(r.sets)} sets)"  # type: ignore[attr-defined]
            if with_sets
            else str(r.metric)  # type: ignore[attr-defined]
            for r in g.itertuples()
        ]
        names = metrics[0] if len(metrics) == 1 else ", ".join(metrics[:-1]) + " and " + metrics[-1]
        parts.append(f"{METHOD_NAMES.get(str(comp), str(comp))} on {names}")
    return "; ".join(parts)


def get_reap_headlines(summary: dict) -> list[ReapHeadline]:
    """Plain-language headlines on a REAP run summary (``summary.json``). Pure.

    Per encoder, in the same order: the share of single-source clusters,
    each metric of ``HEADLINE_METRICS`` with REAP against the range of the
    baselines that have the metric, and two on the paired tests that can
    differ (metrics with no difference by design are left out): the
    metric-baseline pairs where REAP is significantly better after Holm
    correction in at least one seed set, and the pairs where the baseline is
    better in every seed set. Then one headline on the encoders' agreement.
    Every number comes from the summary; a missing table raises KeyError.
    """
    out: list[ReapHeadline] = []
    for e in summary["datasets"].values():
        enc = e["encoder"]
        n, one = e["n_clusters"], e["clusters_mostly_one_source"]
        out.append(
            ReapHeadline(
                encoder=enc,
                topic="sources",
                label="Single-source clusters" if one == n else "Mostly single-source clusters",
                detail=f"{one} of {n} REAP clusters are at least 90% one source "
                f"(seed set {e['clusters_set']}).",
                favours_reap=None,
            )
        )
        tables = {
            "methods": {m["method"]: m for m in e["methods"]},
            "reliability": {r["method"]: r for r in e["reliability"]},
        }
        for topic, table, col, up, down, same, noun, higher_better in HEADLINE_METRICS:
            rows = tables[table]
            reap = _get_value(rows["reap"].get(col))
            base = [
                v
                for m, r in rows.items()
                if m != "reap" and (v := _get_value(r.get(col))) is not None
            ]
            if reap is None or not base:
                raise KeyError(f"{enc}: no {col} for REAP or the baselines")
            lo, hi = min(base), max(base)
            d = 1 if col == "consensus_k" else 3
            if reap > hi:
                label, better = up, higher_better
            elif reap < lo:
                label, better = down, None if higher_better is None else not higher_better
            else:
                label, better = same, None
            out.append(
                ReapHeadline(
                    encoder=enc,
                    topic=topic,
                    label=label,
                    detail=f"{noun[0].upper()}{noun[1:]} {reap:.{d}f} for REAP against "
                    f"{lo:.{d}f} to {hi:.{d}f} for the {len(base)} baselines (above "
                    f"{sum(reap > b for b in base)} of {len(base)}).",
                    favours_reap=better,
                )
            )
        tests = pd.DataFrame(e["tests"])
        live = pd.DataFrame(tests[~tests["no_difference"].astype(bool)])
        won = pd.DataFrame(live[live["sets_significant_holm"] > 0])
        lost = pd.DataFrame(live[live["sets_against_reap"] == live["sets"]])
        out.append(
            ReapHeadline(
                encoder=enc,
                topic="paired-test wins",
                label="Some paired-test wins" if len(won) else "No paired-test wins",
                detail=f"REAP is significantly better (Holm) in at least one seed set in "
                f"{len(won)} of {len(live)} metric-baseline pairs"
                + (f": {_get_pair_list(won, with_sets=True)}." if len(won) else "."),
                favours_reap=True if len(won) else None,
            )
        )
        out.append(
            ReapHeadline(
                encoder=enc,
                topic="paired-test losses",
                label="Many paired-test losses"
                if len(lost) * 2 > len(live)
                else "Some paired-test losses"
                if len(lost)
                else "No paired-test losses",
                detail=f"The baseline is better in every seed set in {len(lost)} of "
                f"{len(live)} metric-baseline pairs"
                + (f": {_get_pair_list(lost, with_sets=False)}." if len(lost) else "."),
                favours_reap=False if len(lost) else None,
            )
        )
    agree = summary.get("encoder_agreement", {})
    if agree:
        aris = [a["ari"] for a in agree.values()]
        amis = [a["ami"] for a in agree.values()]
        out.append(
            ReapHeadline(
                encoder="both",
                topic="encoder agreement",
                label="Encoder agreement",
                detail=f"The e5 and OpenAI REAP clusterings of the same passages have ARI "
                f"{min(aris):.3f} to {max(aris):.3f} and AMI {min(amis):.3f} to "
                f"{max(amis):.3f} across {len(agree)} seed sets.",
                favours_reap=None,
            )
        )
    return out
