"""Statistics on the hand-coded company passages (codebook env-discourse-v1.1). EXPLORATORY.

Reads the committed codes (``results/corporate_presidential/env_discourse/inline/codes.csv``), the
company set with sectors (``case3_rebuild/extension/company_set.csv``) and the passage placements
on the all-units map (``case3_rebuild/placement/env_pres_unit_centred/placed.csv.gz``), and writes
tables to ``results/corporate_presidential/env_discourse/inline/stats/``:

- ``term_shares.csv``: share of each outcome by source and presidential term, with a 95% interval
  from a company bootstrap (companies are resampled with all their passages, so passages from
  one company are not treated as independent).
- ``term_contrasts.csv``: differences between terms (Obama to Trump I, Trump I to Biden, Biden to
  Trump II, Trump I to Trump II, Obama to Biden) with bootstrap intervals and two-sided bootstrap
  p-values, Holm-adjusted across outcomes within each source and contrast.
- ``within_company.csv``: for calls and for reports, companies coded in both terms of a contrast: the mean change in each
  company's own share and a sign test over the companies that changed.
- ``calls_vs_reports.csv``: difference in differences, the change between terms in calls minus
  the change in reports, with a joint company bootstrap and Holm-adjusted p-values.
- ``term_contrasts_without_census.csv``: the term contrasts again without the call censuses
  (every remaining Trump II call passage with a company-matched Biden draw, then every remaining
  Obama, Trump I and Biden call passage), whose draws are not random samples within the term.
- ``term_contrasts_within_stratum.csv``: for each contrast, call shares of the two terms within each
  stratum that holds both (each stratum was coded in one stretch), and their passage-weighted mean
  difference, to separate the term difference from drift in coding between batches.
- ``call_shares_by_coding_phase.csv``: call shares by term and coding phase (early random strata
  against each later panel or census stratum), which shows that drift.
- ``sector_term_shares.csv`` and ``cluster_shares.csv``: shares by sector and term, and by the
  all-units map's two-level cluster, with counts.

Passages drawn because of the cluster they were placed in (strata ``passing_cluster``,
``substantive_cluster``, ``passing_cluster_by_term``) are left out of the term, contrast, within-company
and sector tables, since their draw depends on placement. Every other stratum is a random draw
within source and term. "Calls" pools prepared remarks, answers and questions with equal weight
per call source, so that a term with fewer analysts' questions is not shifted by that alone.
``recast_as_efficiency`` is included but marked unreliable (see ``self_check_c1c.json``).

Usage: python scripts/get_env_discourse_stats.py
Exports: ``OUTCOMES``, ``get_frame``, ``get_share``, ``get_boot``, ``get_holm``, ``get_term_tables``,
``get_within_company``, ``get_within_family``, ``get_divergence``, ``get_within_stratum``, ``get_phase_shares``, ``main``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

REPO = Path(__file__).resolve().parents[1]
IN = REPO / "results" / "corporate_presidential" / "env_discourse" / "inline"
OUT = IN / "stats"
SEED, REPS = 20261124, 2000  # fixed seed and bootstrap replicates, stated in stats.json
TERMS = ["obama", "trump_1", "biden", "trump_2"]
CONTRASTS = [("obama", "trump_1"), ("trump_1", "biden"), ("biden", "trump_2"), ("trump_1", "trump_2"), ("obama", "biden")]
CENSUS = "company_panel_census"  # every uncoded Trump II call passage plus Biden calls matched by company
PLACEMENT_STRATA = {"passing_cluster", "substantive_cluster", "passing_cluster_by_term"}
CALLS = ["calls_prepared", "calls_answers", "calls_questions"]
UTILITY_ENERGY = ["Utilities", "Energy"]  # the two sectors whose calls discuss generation and fuels directly
OUTCOMES: dict[str, str] = {
    "central": "environment is central",
    "passing_or_boilerplate": "environment only in passing or boilerplate",
    "label": "uses the ESG or sustainability label",
    "climate_or_carbon": "explicit climate or technical carbon words",
    "explicit_climate": "explicit climate words",
    "policy_reference": "refers to a policy, law or administration",
    "any_anchor": "cites an external standard, assurance or own metric",
    "promotional": "promotional tone",
    "claim_cue": "a leadership, award, vague or offset claim",
    "recast_as_efficiency": "recast as efficiency or cost (unreliable)",
}


def get_frame(codes: pd.DataFrame, companies: pd.DataFrame, placed: pd.DataFrame) -> pd.DataFrame:
    """Codes with binary outcome columns, sector and all-units cluster joined. Raises if a passage
    has no sector row or no placement. Pure."""
    sector = pd.DataFrame({"owner": companies["company_unit"].to_numpy(), "sector": companies["sector"].to_numpy()})
    cluster = pd.DataFrame({"id": placed["id"].to_numpy(), "cluster_all_units": placed["two_level_cluster"].to_numpy()})
    d = codes.merge(sector, on="owner", how="left").merge(cluster, on="id", how="left")
    if bool(d["sector"].isna().to_numpy().any()) or bool(d["cluster_all_units"].isna().to_numpy().any()):
        raise ValueError("a coded passage has no sector or no placement")
    d = d.assign(central=d["env_role"] == "central", passing_or_boilerplate=d["env_role"].isin(["passing", "boilerplate"]),
                 label=d["label"] != "neither", climate_or_carbon=d["climate_vocabulary"].isin(["explicit_climate", "technical_carbon"]),
                 explicit_climate=d["climate_vocabulary"] == "explicit_climate", policy_reference=d["policy_reference"] != "none",
                 any_anchor=d["verifiability"] != "none", promotional=d["tone"] == "promotional",
                 claim_cue=d["claim_cues"] != "none", recast_as_efficiency=d["recast_as_efficiency"].astype(str).str.lower() == "true")
    for k in OUTCOMES:
        d[k] = d[k].astype(float)
    return d


def get_share(g: pd.DataFrame, outcome: str, family: str) -> float:
    """Share of ``outcome`` in ``g``; for a calls family the mean of the per-call-source shares
    present in ``g``. NaN when ``g`` is empty. Pure."""
    if g.empty:
        return float("nan")
    if not family.startswith("calls"):
        return float(g[outcome].to_numpy().mean())
    return float(np.mean([float(s[outcome].to_numpy().mean()) for _, s in g.groupby("group")]))


def get_boot(f: pd.DataFrame, family: str, reps: int, seed: int) -> np.ndarray:
    """Company bootstrap of the shares of every outcome by term, shape (reps, terms, outcomes).
    Each replicate draws companies with replacement (multinomial weights) and keeps all their
    passages; for a calls family a term's share is the mean over call sources present in
    that replicate. Shares and contrasts are read from the same replicates. Pure given ``seed``."""
    rng = np.random.default_rng(seed)
    owners = sorted(f["owner"].unique())
    groups = sorted(f["group"].unique()) if family.startswith("calls") else ["all"]
    key = f["group"] if family.startswith("calls") else pd.Series("all", index=f.index)
    n = np.zeros((len(owners), len(TERMS), len(groups)))
    y = np.zeros((len(owners), len(TERMS), len(groups), len(OUTCOMES)))
    io, it, ig = {o: i for i, o in enumerate(owners)}, {t: i for i, t in enumerate(TERMS)}, {g: i for i, g in enumerate(groups)}
    oi = np.array([io[x] for x in f["owner"]]); ti = np.array([it[x] for x in f["term"]]); gi = np.array([ig[x] for x in key])
    vals = f[list(OUTCOMES)].to_numpy()
    np.add.at(n, (oi, ti, gi), 1)
    np.add.at(y, (oi, ti, gi), vals)
    w = rng.multinomial(len(owners), [1 / len(owners)] * len(owners), size=reps).astype(float)
    tn = np.einsum("rc,ctg->rtg", w, n)
    ty = np.einsum("rc,ctgk->rtgk", w, y)
    with np.errstate(invalid="ignore", divide="ignore"):
        sh = ty / tn[..., None]
    return np.nanmean(sh, axis=2) if family.startswith("calls") else sh[:, :, 0, :]


def get_holm(p: list[float]) -> list[float]:
    """Holm-adjusted p-values, in the input order. Pure."""
    order = np.argsort(p)
    m, adj, run = len(p), [0.0] * len(p), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * p[i]))
        adj[i] = run
    return adj


def get_families(d: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Source families for the term tables: calls (pooled), each call source, reports, and calls
    split into utilities and energy companies and all other sectors. Pure."""
    fam = {"calls": d.loc[d["group"].isin(CALLS)], "reports": d.loc[d["group"] == "reports"]}
    fam.update({g: d.loc[d["group"] == g] for g in CALLS})
    calls = d["group"].isin(CALLS)
    fam["calls_utilities_energy"] = d.loc[calls & d["sector"].isin(UTILITY_ENERGY)]
    fam["calls_other_sectors"] = d.loc[calls & ~d["sector"].isin(UTILITY_ENERGY)]
    return {k: pd.DataFrame(v) for k, v in fam.items()}


def get_term_tables(d: pd.DataFrame, reps: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Term shares and term contrasts with company-bootstrap intervals and Holm-adjusted bootstrap
    p-values. ``d`` excludes placement-drawn strata. Pure given ``seed``."""
    shares, contrasts = [], []
    for j, (fam, f) in enumerate(get_families(d).items()):
        b = get_boot(f, fam, reps, seed + j)
        for k, outcome in enumerate(OUTCOMES):
            point = {t: get_share(pd.DataFrame(f.loc[f["term"] == t]), outcome, fam) for t in TERMS}
            for i, t in enumerate(TERMS):
                g = f.loc[f["term"] == t]
                shares.append({"family": fam, "outcome": outcome, "term": t, "passages": len(g), "companies": g["owner"].nunique(),
                               "share": round(point[t], 3), "low": round(float(np.nanquantile(b[:, i, k], 0.025)), 3),
                               "high": round(float(np.nanquantile(b[:, i, k], 0.975)), 3)})
            for a, z in CONTRASTS:
                bd = b[:, TERMS.index(z), k] - b[:, TERMS.index(a), k]
                bd = bd[~np.isnan(bd)]
                p = float(min(1.0, 2 * min((bd <= 0).mean(), (bd >= 0).mean())))
                contrasts.append({"family": fam, "contrast": f"{a}->{z}", "outcome": outcome, "difference": round(point[z] - point[a], 3),
                                  "low": round(float(np.quantile(bd, 0.025)), 3), "high": round(float(np.quantile(bd, 0.975)), 3),
                                  "p_boot": round(p, 4), "replicates_used": int(len(bd))})
    c = pd.DataFrame(contrasts)
    c["p_holm"] = np.nan
    for _, idx in c.groupby(["family", "contrast"]).groups.items():
        c.loc[idx, "p_holm"] = [round(x, 4) for x in get_holm(list(c.loc[idx, "p_boot"]))]
    return pd.DataFrame(shares), c


def get_within_company(d: pd.DataFrame) -> pd.DataFrame:
    """For each source family (calls pooled over call sources, reports), contrast and outcome,
    companies coded in both terms: the mean change in a company's own share, and a two-sided sign
    test over companies whose share changed. Pure."""
    rows = []
    for family, groups in (("calls", CALLS), ("reports", ["reports"])):
        rows += get_within_family(pd.DataFrame(d.loc[d["group"].isin(groups)]), family)
    return pd.DataFrame(rows)


def get_within_family(f: pd.DataFrame, family: str) -> list[dict[str, object]]:
    """Rows of ``get_within_company`` for one source family. Pure."""
    rows: list[dict[str, object]] = []
    for a, z in CONTRASTS:
        terms_by = {str(o): set(t) for o, t in f.groupby("owner")["term"]}
        owners = sorted(o for o, t in terms_by.items() if {a, z} <= t)
        g = f.loc[f["owner"].isin(owners) & f["term"].isin([a, z])]
        for outcome in OUTCOMES:
            m = g.groupby(["owner", "term"])[outcome].mean().unstack()
            delta = (m[z] - m[a]).to_numpy()
            up, down = int((delta > 0).sum()), int((delta < 0).sum())
            p = binomtest(up, up + down).pvalue if up + down else float("nan")
            rows.append({"family": family, "contrast": f"{a}->{z}", "outcome": outcome, "companies": len(owners), "passages": len(g),
                         "mean_change": round(float(delta.mean()), 3) if len(delta) else float("nan"), "companies_up": up,
                         "companies_down": down, "p_sign": round(float(p), 4)})
    return rows


def get_divergence(d: pd.DataFrame, reps: int, seed: int) -> pd.DataFrame:
    """Difference in differences between calls and reports: for each contrast and outcome, the
    change in calls (pooled over call sources) minus the change in reports, with a company
    bootstrap that resamples companies once for both families, so a company's calls and reports
    move together. ``d`` excludes placement-drawn strata. Pure given ``seed``."""
    owners = sorted(set(d["owner"]))
    rng = np.random.default_rng(seed)
    w = rng.multinomial(len(owners), [1 / len(owners)] * len(owners), size=reps).astype(float)
    boot, point = {}, {}
    for fam, groups in (("calls", CALLS), ("reports", ["reports"])):
        f = pd.DataFrame(d.loc[d["group"].isin(groups)])
        key = list(f["group"]) if fam == "calls" else ["all"] * len(f)
        gl = sorted(set(key))
        io, it, ig = {o: i for i, o in enumerate(owners)}, {t: i for i, t in enumerate(TERMS)}, {g: i for i, g in enumerate(gl)}
        oi = np.array([io[x] for x in f["owner"]]); ti = np.array([it[x] for x in f["term"]]); gi = np.array([ig[x] for x in key])
        n = np.zeros((len(owners), len(TERMS), len(gl)))
        y = np.zeros((len(owners), len(TERMS), len(gl), len(OUTCOMES)))
        np.add.at(n, (oi, ti, gi), 1)
        np.add.at(y, (oi, ti, gi), f[list(OUTCOMES)].to_numpy())
        with np.errstate(invalid="ignore", divide="ignore"):
            sh = np.einsum("rc,ctgk->rtgk", w, y) / np.einsum("rc,ctg->rtg", w, n)[..., None]
            boot[fam] = np.nanmean(sh, axis=2)
        point[fam] = {(t, o): get_share(pd.DataFrame(f.loc[f["term"] == t]), o, fam) for t in TERMS for o in OUTCOMES}
    rows = []
    for a, z in CONTRASTS:
        ia, iz = TERMS.index(a), TERMS.index(z)
        for k, o in enumerate(OUTCOMES):
            bd = (boot["calls"][:, iz, k] - boot["calls"][:, ia, k]) - (boot["reports"][:, iz, k] - boot["reports"][:, ia, k])
            bd = bd[~np.isnan(bd)]
            est = (point["calls"][(z, o)] - point["calls"][(a, o)]) - (point["reports"][(z, o)] - point["reports"][(a, o)])
            p = float(min(1.0, 2 * min((bd <= 0).mean(), (bd >= 0).mean())))
            rows.append({"contrast": f"{a}->{z}", "outcome": o, "calls_minus_reports": round(est, 3), "low": round(float(np.quantile(bd, 0.025)), 3),
                         "high": round(float(np.quantile(bd, 0.975)), 3), "p_boot": round(p, 4)})
    out = pd.DataFrame(rows)
    out["p_holm"] = np.nan
    for _, idx in out.groupby("contrast").groups.items():
        out.loc[idx, "p_holm"] = [round(x, 4) for x in get_holm(list(out.loc[idx, "p_boot"]))]
    return out


def get_phase_shares(d: pd.DataFrame) -> pd.DataFrame:
    """Call shares by term and coding phase: the early random strata against each later company
    panel or census stratum, to show drift in coding between phases. Pure."""
    f = pd.DataFrame(d.loc[d["group"].isin(CALLS)])
    f["phase"] = [s if s.startswith("company_panel") else "early_random" for s in f["stratum"]]
    return get_group_shares(f, ["term", "phase"])


def get_within_stratum(d: pd.DataFrame, a: str = "biden", z: str = "trump_2") -> pd.DataFrame:
    """Call shares for terms ``a`` and ``z`` within each stratum that holds both, and their
    difference: since each stratum was coded in one stretch, a difference that holds within strata
    is not a product of drift in the coding between batches. Last rows: the passage-weighted mean
    difference over those strata. Pure."""
    f = pd.DataFrame(d.loc[d["group"].isin(CALLS) & d["term"].isin([a, z])])
    rows = []
    for st, g in f.groupby("stratum"):
        if set(g["term"]) != {a, z}:
            continue
        for o in OUTCOMES:
            sa, sz = float(g.loc[g["term"] == a, o].mean()), float(g.loc[g["term"] == z, o].mean())
            rows.append({"stratum": str(st), "outcome": o, "passages_a": int((g["term"] == a).sum()), "passages_z": int((g["term"] == z).sum()),
                         "share_a": round(sa, 3), "share_z": round(sz, 3), "difference": round(sz - sa, 3)})
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    w = out["passages_a"] + out["passages_z"]
    pooled = [{"stratum": "weighted_mean", "outcome": o, "passages_a": int(out.loc[out["outcome"] == o, "passages_a"].sum()),
               "passages_z": int(out.loc[out["outcome"] == o, "passages_z"].sum()), "share_a": float("nan"), "share_z": float("nan"),
               "difference": round(float(np.average(out.loc[out["outcome"] == o, "difference"], weights=w[out["outcome"] == o])), 3),
               "strata": int((out["outcome"] == o).sum()), "strata_same_sign": int((np.sign(out.loc[out["outcome"] == o, "difference"]) == np.sign(np.average(out.loc[out["outcome"] == o, "difference"], weights=w[out["outcome"] == o]))).sum())}
              for o in OUTCOMES]
    return pd.concat([out, pd.DataFrame(pooled)], ignore_index=True)


def get_group_shares(d: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Passages, companies and the share of each outcome by the ``by`` columns. Pure."""
    g = d.groupby(by)
    out = pd.DataFrame(g[list(OUTCOMES)].mean()).round(3)
    out.insert(0, "companies", pd.Series(g["owner"].nunique()))
    out.insert(0, "passages", pd.Series(g.size()))
    return out.reset_index()


def get_v12_codes(first: pd.DataFrame, recode: pd.DataFrame) -> pd.DataFrame:
    """First-pass codes with the eight re-coded fields replaced by the v1.2 re-code, and the
    re-code's 60-passage block as ``recode_block``. Raises unless both cover the same passages. Pure."""
    fields = ["env_role", "specificity", "time_frame", "framing", "agency", "policy_reference", "claim_cues", "recast_as_efficiency"]
    if set(first["id"]) != set(recode["id"]) or not recode["id"].is_unique:
        raise ValueError("the re-code does not cover the first-pass passages exactly once")
    rc = pd.DataFrame(recode[["id", "block", *fields]])
    rc.columns = ["id", "recode_block", *fields]
    out = first.drop(columns=fields).merge(rc, on="id", validate="one_to_one")
    return pd.DataFrame(out[[*first.columns, "recode_block"]])


def main() -> None:
    """Side effects: reads the committed codes (first pass, or with ``--pass v12`` the v1.2
    re-code of eight fields merged in, written to ``codes_v12.csv``), company set and placements;
    writes the stats tables and ``stats.json`` under ``stats/`` or ``stats_v12/``; prints the main contrasts."""
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--pass", dest="coding", choices=["first", "v12"], default="first")
    coding = ap.parse_args().coding
    global OUT
    codes = pd.read_csv(IN / "codes.csv")
    if coding == "v12":
        codes = get_v12_codes(codes, pd.read_csv(IN / "codes_recode.csv"))
        codes.to_csv(IN / "codes_v12.csv", index=False)
        OUT = IN / "stats_v12"
    rb = REPO / "results" / "corporate_presidential" / "case3_rebuild"
    d = get_frame(codes, pd.read_csv(rb / "extension" / "company_set.csv"),
                  pd.read_csv(rb / "placement" / "env_pres_unit_centred" / "placed.csv.gz", usecols=pd.Index(["id", "two_level_cluster"])))
    random = pd.DataFrame(d.loc[~d["stratum"].isin(sorted(PLACEMENT_STRATA))])
    shares, contrasts = get_term_tables(random, REPS, SEED)
    OUT.mkdir(exist_ok=True)
    shares.to_csv(OUT / "term_shares.csv", index=False)
    contrasts.to_csv(OUT / "term_contrasts.csv", index=False)
    get_within_company(random).to_csv(OUT / "within_company.csv", index=False)
    get_divergence(random, REPS, SEED + 50).to_csv(OUT / "calls_vs_reports.csv", index=False)
    pd.concat([get_within_stratum(random, a, z).assign(contrast=f"{a}->{z}") for a, z in CONTRASTS]).to_csv(OUT / "term_contrasts_within_stratum.csv", index=False)
    get_phase_shares(random).to_csv(OUT / "call_shares_by_coding_phase.csv", index=False)
    no_census = pd.DataFrame(random.loc[~random["stratum"].isin([CENSUS, CENSUS + "2", CENSUS + "3"])])
    get_term_tables(no_census, REPS, SEED)[1].to_csv(OUT / "term_contrasts_without_census.csv", index=False)
    calls = pd.DataFrame(random.loc[random["group"].isin(CALLS)])
    pd.concat([get_group_shares(calls, ["sector", "term"]).assign(family="calls"),
               get_group_shares(pd.DataFrame(random.loc[random["group"] == "reports"]), ["sector", "term"]).assign(family="reports")]).to_csv(OUT / "sector_term_shares.csv", index=False)
    cl = get_group_shares(d, ["cluster_all_units", "group"])
    cl.to_csv(OUT / "cluster_shares.csv", index=False)
    (OUT / "stats.json").write_text(json.dumps({
        "status": ("EXPLORATORY; one coder, codebook env-discourse-v1.1; recast_as_efficiency unreliable" if coding == "first" else
                   "EXPLORATORY; eight fields re-coded under codebook env-discourse-v1.2 in one random order by a separate blind session "
                   "(codes_recode.csv); other fields from the first pass; no second coder yet"),
        "coding_pass": coding,
        "passages_coded": int(len(d)), "passages_in_term_tables": int(len(random)), "companies": len(set(random["owner"])),
        "excluded_strata": sorted(PLACEMENT_STRATA), "bootstrap": {"unit": "company", "replicates": REPS, "seed": SEED, "interval": "percentile 95%"},
        "p_values": "two-sided company-bootstrap p, Holm-adjusted across outcomes within each source family and contrast",
        "calls_pooling": "mean of the per-source shares of prepared remarks, answers and questions",
        "census_stratum": "company_panel_census holds every uncoded Trump II call passage and Biden call passages matched by company; it is pooled in the term tables and left out in term_contrasts_without_census.csv",
        "outcomes": OUTCOMES}, indent=1) + "\n")
    top = contrasts.loc[contrasts["family"].isin(["calls", "calls_prepared", "reports"]) & (contrasts["p_holm"] < 0.05)]
    print(top.to_string(index=False))


if __name__ == "__main__":
    main()
