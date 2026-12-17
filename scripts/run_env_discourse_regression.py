"""Estimate the registered company fixed-effects plan (``env_discourse_regression.get_plan_v2``).

Every model is fitted to every outcome on the merged v1.2 codes. Passages in strata drawn because
of their map placement are left out. Each passage is one row; its cell is its presidential term
by its venue (prepared remarks, management answers, analysts' questions, reports), and for the
sector-split model also its sector group.

- **lpm_within:** a linear probability model on cell indicators, with the cell (biden, reports)
  as reference and the plan's fixed effects removed by alternating weighted demeaning.
  Contrasts are linear combinations of the cell effects:
  - a term change in a set of venues is the mean over those venues of (cell z minus cell a);
  - calls minus reports is the calls change minus the reports change.
  Uncertainty comes from 2000 company-bootstrap replicates (whole companies, with replacement,
  each copy a distinct company), with percentile intervals and two-sided p, plus a
  company-clustered (CR1) standard error for each coefficient.
- **conditional_logit:** ``statsmodels`` ConditionalLogit grouped by company, on the same cell
  indicators. Its contrasts are on the log-odds scale. Replicates whose fit fails to converge, or
  which lack a cell, are not used, and their count is recorded.
- **Holm adjustment:** across the plan's outcomes, within each contrast and model.

Companies seen in only one fixed-effect cell carry no within-company information. They are
dropped and counted.

EXPLORATORY: the result is not citable until the second-coder check (``RegressionRun.citable``
is False).
Side effects: reads the committed codes and company set; writes
``results/corporate_presidential/env_discourse/regression/plan_v2.json`` and ``run_v2.json``.
Usage: python scripts/run_env_discourse_regression.py [--replicates N]
Exports: ``get_frame``, ``get_cells``, ``get_demeaned``, ``get_fit``, ``get_contrast_vector``, ``main``.
"""

from __future__ import annotations

import argparse
import hashlib
import platform
import subprocess
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import env_discourse_regression as er  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results" / "corporate_presidential" / "env_discourse" / "regression"
UTIL = ("Utilities", "Energy")


def get_frame(codes: pd.DataFrame, sectors: pd.DataFrame, plan: er.RegressionPlan) -> tuple[pd.DataFrame, dict[str, int]]:
    """Passages in the term tables with 0/1 outcome columns, sector group and venue, and the count
    removed per always-excluded stratum. Raises on a passage without a sector. Pure."""
    ex = {s: int((codes["stratum"] == s).sum()) for s in plan.always_excluded_strata}
    d = pd.DataFrame(codes.loc[~codes["stratum"].isin(plan.always_excluded_strata) & codes["group"].isin(er.VENUES) & codes["term"].isin(er.TERMS)])
    sec = dict(zip(sectors["company_unit"], sectors["sector"]))
    if any(o not in sec for o in d["owner"]):
        raise ValueError("a passage has no sector")
    d["sector_group"] = ["utilities_energy" if sec[o] in UTIL else "other" for o in d["owner"]]
    for o in plan.outcomes:
        v = d[o.field].astype(str)
        hit = v.isin(o.positive_values)
        d[o.name] = (~hit if o.negate else hit).astype(float)
    return d.reset_index(drop=True), ex


def get_cells(d: pd.DataFrame, sector: bool) -> tuple[np.ndarray, list[tuple[str, ...]]]:
    """Cell indicator matrix without the reference cell (biden, reports[, other]) and the cell keys. Pure."""
    keys = [(t, v) for t in er.TERMS for v in er.VENUES]
    if sector:
        keys = [(t, v, g) for t, v in keys for g in ("utilities_energy", "other")]
    ref = ("biden", "reports", "other") if sector else ("biden", "reports")
    keys = [k for k in keys if k != ref]
    cell = list(zip(d["term"], d["group"], d["sector_group"])) if sector else list(zip(d["term"], d["group"]))
    idx = {k: i for i, k in enumerate(keys)}
    x = np.zeros((len(d), len(keys)))
    for r, c in enumerate(cell):
        if c in idx:
            x[r, idx[c]] = 1.0
    return x, keys


def get_demeaned(m: np.ndarray, groups: list[np.ndarray], w: np.ndarray, tol: float = 1e-9, max_iter: int = 20000) -> np.ndarray:
    """``m`` with the weighted means of every grouping removed, by alternating projections until
    the largest change is below ``tol``. Raises if it does not converge. Pure."""
    out = m.copy()
    for _ in range(max_iter):
        prev = out.copy()
        for g in groups:
            sums = np.zeros((int(g.max()) + 1, out.shape[1]))
            np.add.at(sums, g, out * w[:, None])
            wsum = np.bincount(g, weights=w, minlength=int(g.max()) + 1)
            out = out - sums[g] / wsum[g][:, None]
        if np.abs(out - prev).max() < tol:
            return out
    raise RuntimeError("alternating demeaning did not converge")


def get_fit(x: np.ndarray, y: np.ndarray, groups: list[np.ndarray], w: np.ndarray) -> np.ndarray:
    """Weighted within estimates for every outcome column of ``y``: (cells, outcomes). Pure."""
    xd, yd = get_demeaned(x, groups, w), get_demeaned(y, groups, w)
    xw = xd * w[:, None]
    return np.linalg.lstsq(xw.T @ xd, xw.T @ yd, rcond=None)[0]


def get_cr1(x: np.ndarray, y: np.ndarray, groups: list[np.ndarray], w: np.ndarray, cluster: np.ndarray, beta: np.ndarray) -> np.ndarray:
    """Company-clustered (CR1) covariance of the within estimates, one matrix per outcome: (outcomes, cells, cells). Pure."""
    xd, yd = get_demeaned(x, groups, w), get_demeaned(y, groups, w)
    bread = np.linalg.pinv((xd * w[:, None]).T @ xd)
    n, k = xd.shape
    g_ids = np.unique(cluster)
    gq = len(g_ids)
    covs = []
    for j in range(yd.shape[1]):
        u = (yd[:, j] - xd @ beta[:, j]) * w
        score = np.zeros((int(cluster.max()) + 1, k))
        np.add.at(score, cluster, xd * u[:, None])
        meat = score[g_ids].T @ score[g_ids]
        covs.append(bread @ meat @ bread * (gq / (gq - 1)) * ((n - 1) / (n - k)))
    return np.array(covs)


def get_contrast_vector(spec: er.ContrastSpec, keys: list[tuple[str, ...]]) -> np.ndarray:
    """Weights over the cell effects for one contrast; the reference cell has effect 0. Pure."""
    idx = {k: i for i, k in enumerate(keys)}
    sector = len(keys[0]) == 3
    groups = {"utilities_energy": [("utilities_energy", 1.0)], "other": [("other", 1.0)],
              "difference": [("utilities_energy", 1.0), ("other", -1.0)], None: [(None, 1.0)]}[spec.sector_group]
    if sector and spec.sector_group is None:
        groups = [("utilities_energy", 0.5), ("other", 0.5)]  # a pooled contrast in a sector-split model: equal weight on the two groups
    c = np.zeros(len(keys))

    def add(term: str, venue: str, weight: float) -> None:
        for g, gw in groups:
            key = (term, venue, g) if sector else (term, venue)
            if key in idx:
                c[idx[key]] += weight * gw

    def change(venues: list[str], weight: float) -> None:
        for v in venues:
            add(spec.term_z, v, weight / len(venues))
            add(spec.term_a, v, -weight / len(venues))
    if spec.kind == "term_change_in_venues":
        change(list(spec.venues), 1.0)
    else:
        change(list(er.CALLS), 1.0)
        change(["reports"], -1.0)
    return c


def get_holm(p: list[float]) -> list[float]:
    """Holm-adjusted p-values in the input order. Pure."""
    order, m, adj, run = np.argsort(p), len(p), [0.0] * len(p), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * p[i]))
        adj[i] = run
    return adj


def _design(d: pd.DataFrame, model: er.ModelSpec) -> tuple[pd.DataFrame, list[str], int, dict[str, int]]:
    """Rows of one model after exclusions and singleton drop, fixed-effect column names, singletons dropped, strata removed. Pure."""
    rows = pd.DataFrame(d.loc[~d["stratum"].isin(model.exclude_strata)]).reset_index(drop=True)
    removed = {s: int((d["stratum"] == s).sum()) for s in model.exclude_strata}
    rows["company_venue"] = rows["owner"] + "|" + rows["group"]
    fe = [{"company": "owner", "coding_batch": "stratum", "company_venue": "company_venue"}[f] for f in model.fixed_effects if f != "sector_term"]
    unit = "company_venue" if "company_venue" in model.fixed_effects else "owner"
    cell = rows["term"] + "|" + rows["group"] + ("|" + rows["sector_group"] if model.sector_split != "none" else "")
    n_cells = cell.groupby(rows[unit]).nunique()
    keep = rows[unit].map(n_cells) > 1
    dropped = int((~keep).sum())
    return pd.DataFrame(rows.loc[keep]).reset_index(drop=True), fe, dropped, removed


def _codes(s: Any) -> np.ndarray:
    return pd.factorize(pd.Series(s))[0]


def get_lpm_model(d: pd.DataFrame, model: er.ModelSpec, plan: er.RegressionPlan, reps: int, seed: int) -> list[er.ModelFit]:
    """One fit per outcome for a linear model. Pure apart from the random draws given by ``seed``."""
    rows, fe, dropped, removed = _design(d, model)
    sector = model.sector_split != "none"
    x, keys = get_cells(rows, sector)
    names = [o.name for o in plan.outcomes]
    y = rows[names].to_numpy()
    if model.weights == "company_cell":
        cell = rows["owner"] + "|" + rows["term"] + "|" + rows["group"]
        w = 1.0 / cell.map(cell.value_counts()).to_numpy()
    else:
        w = np.ones(len(rows))
    groups = [_codes(rows[c]) for c in fe]
    beta = get_fit(x, y, groups, w)
    cov = get_cr1(x, y, groups, w, _codes(rows["owner"]), beta)
    specs = [c for c in plan.contrasts if c.models is None or model.model_id in c.models]
    cvec = {c.name: get_contrast_vector(c, keys) for c in specs}
    owners = rows["owner"].to_numpy()
    uniq = np.unique(owners)
    by_owner = {o: np.where(owners == o)[0] for o in uniq}
    rng = np.random.default_rng(seed)
    boot = {c: [] for c in cvec}
    for _ in range(reps):
        pick = rng.choice(uniq, len(uniq), replace=True)
        idx = np.concatenate([by_owner[o] for o in pick])
        copy = np.concatenate([np.full(len(by_owner[o]), i) for i, o in enumerate(pick)])  # each drawn copy is its own company
        sub = rows.iloc[idx].reset_index(drop=True)
        gb = []
        for c in fe:
            col = sub[c].astype(str).to_numpy()
            gb.append(_codes(pd.Series([f"{k}#{v}" for k, v in zip(copy, col)])) if c in ("owner", "company_venue") else _codes(pd.Series(col)))
        try:
            b = get_fit(x[idx], y[idx], gb, w[idx])
        except (RuntimeError, np.linalg.LinAlgError):
            continue
        present = x[idx].sum(axis=0) > 0
        for c, v in cvec.items():
            boot[c].append(np.where(np.all(present[v != 0]), v @ b, np.nan))
    fits = []
    for j, o in enumerate(plan.outcomes):
        cons = []
        for c in specs:
            bd = np.array([r[j] for r in boot[c.name]])
            bd = bd[~np.isnan(bd)]
            est = float(cvec[c.name] @ beta[:, j])
            p = float(min(1.0, 2 * min((bd <= 0).mean(), (bd >= 0).mean()))) if len(bd) else 1.0
            cons.append({"contrast": c.name, "estimate": round(est, 4), "low": round(float(np.quantile(bd, 0.025)), 4) if len(bd) else est,
                         "high": round(float(np.quantile(bd, 0.975)), 4) if len(bd) else est, "p_boot": round(p, 4), "replicates_used": int(len(bd)),
                         "companies_identifying": _identifying(rows, c)})
        coefs = [er.Coefficient(name="|".join(k), estimate=round(float(beta[i, j]), 4), se_cluster=round(float(np.sqrt(max(cov[j][i, i], 0))), 4))
                 for i, k in enumerate(keys)]
        fits.append((o.name, cons, coefs, float(y[:, j].mean()), _r2(x, y[:, j], groups, w, beta[:, j])))
    return _wrap(model, plan, fits, rows, dropped, removed, len(d))


def _identifying(rows: pd.DataFrame, c: er.ContrastSpec) -> int:
    """Companies observed in both terms of the contrast in at least one of its venues. Pure."""
    venues = list(er.VENUES) if c.kind == "calls_minus_reports_change" else list(c.venues)
    sub = rows.loc[rows["group"].isin(venues)]
    if c.sector_group in ("utilities_energy", "other"):
        sub = sub.loc[sub["sector_group"] == c.sector_group]
    both = sub.groupby(["owner", "group"])["term"].agg(lambda s: {c.term_a, c.term_z} <= set(s))
    return int(np.asarray(both.groupby(level=0).any()).sum())


def _r2(x: np.ndarray, y: np.ndarray, groups: list[np.ndarray], w: np.ndarray, b: np.ndarray) -> float:
    xd, yd = get_demeaned(x, groups, w), get_demeaned(y[:, None], groups, w)[:, 0]
    tot = float((w * yd**2).sum())
    return round(1 - float((w * (yd - xd @ b) ** 2).sum()) / tot, 4) if tot > 0 else 0.0


def _wrap(model: er.ModelSpec, plan: er.RegressionPlan, fits: list[Any], rows: pd.DataFrame, dropped: int, removed: dict[str, int], n_in: int) -> list[er.ModelFit]:
    """Model fits with Holm-adjusted p across outcomes within each contrast. Pure."""
    names = {c["contrast"] for _, cons, *_ in fits for c in cons}
    holm: dict[tuple[str, str], float] = {}
    for c in names:
        ps = [next(x for x in cons if x["contrast"] == c)["p_boot"] for _, cons, *_ in fits]
        for (o, *_), p in zip(fits, get_holm(ps)):
            holm[(o, c)] = round(p, 4)
    cells = {str(k): int(v) for k, v in zip(*np.unique((rows["term"] + "|" + rows["group"]).to_numpy(), return_counts=True))}
    sample = er.SampleAccounting(passages_in=n_in, excluded_by_stratum=removed, dropped_singletons=dropped, passages_used=len(rows),
                                 companies_used=len(set(rows["owner"])), cells=cells)
    out = []
    for o, cons, coefs, mean, r2 in fits:
        ce = [er.ContrastEstimate(**(c | {"p_holm": max(holm[(o, c["contrast"])], c["p_boot"])})) for c in cons]
        out.append(er.ModelFit(model_id=model.model_id, outcome=o, sample=sample, outcome_mean=round(mean, 4), r2_within=r2,
                               coefficients=coefs, contrasts=ce, warnings=[]))
    return out


def get_clogit_model(d: pd.DataFrame, model: er.ModelSpec, plan: er.RegressionPlan, reps: int, seed: int) -> list[er.ModelFit]:
    """One fit per outcome for the conditional logit (log-odds scale). Pure apart from the random draws."""
    from statsmodels.discrete.conditional_models import ConditionalLogit
    rows, _, dropped, removed = _design(d, model)
    x, keys = get_cells(rows, False)
    specs = [c for c in plan.contrasts if c.models is None or model.model_id in c.models]
    cvec = {c.name: get_contrast_vector(c, keys) for c in specs}
    owners = rows["owner"].to_numpy()
    uniq = np.unique(owners)
    by_owner = {o: np.where(owners == o)[0] for o in uniq}

    def fit(xx: np.ndarray, yy: np.ndarray, gg: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        keep = xx.sum(axis=0) > 0
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                r = ConditionalLogit(yy, xx[:, keep], groups=gg).fit(disp=False, maxiter=200)
            except Exception:  # noqa: BLE001  (a failed fit is counted, not hidden)
                return None
        if not np.all(np.isfinite(r.params)):
            return None
        b = np.full(xx.shape[1], np.nan)
        b[keep] = r.params
        se = np.full(xx.shape[1], np.nan)
        se[keep] = r.bse
        return b, se
    fits = []
    rng = np.random.default_rng(seed)
    draws = [rng.choice(uniq, len(uniq), replace=True) for _ in range(reps)]
    for o in plan.outcomes:
        y = rows[o.name].to_numpy()
        base = fit(x, y, _codes(rows["owner"]))
        if base is None:
            raise RuntimeError(f"conditional logit failed for {o.name}")
        b0 = base[0]
        from joblib import Parallel, delayed

        def one(pick: np.ndarray) -> list[float] | None:
            idx = np.concatenate([by_owner[p] for p in pick])
            gid = np.concatenate([np.full(len(by_owner[p]), i) for i, p in enumerate(pick)])
            r = fit(x[idx], y[idx], gid)
            if r is None:
                return None
            return [float(np.nansum(v * r[0])) if np.all(np.isfinite(r[0][v != 0])) else np.nan for v in cvec.values()]
        res = Parallel(n_jobs=8)(delayed(one)(pick) for pick in draws)  # same draws in every run, so the result does not depend on scheduling
        boot: dict[str, list[float]] = {c: [r[i] for r in res if r is not None] for i, c in enumerate(cvec)}
        cons = []
        for c in specs:
            v = cvec[c.name]
            est = float(np.nansum(v * b0)) if np.all(np.isfinite(b0[v != 0])) else float("nan")
            bd = np.array(boot[c.name])
            bd = bd[np.isfinite(bd) & (np.abs(bd) < 50)]  # separation in a replicate gives huge log-odds; those replicates are not used
            p = float(min(1.0, 2 * min((bd <= 0).mean(), (bd >= 0).mean()))) if len(bd) else 1.0
            cons.append({"contrast": c.name, "estimate": round(est, 4), "low": round(float(np.quantile(bd, 0.025)), 4) if len(bd) else est,
                         "high": round(float(np.quantile(bd, 0.975)), 4) if len(bd) else est, "p_boot": round(p, 4), "replicates_used": int(len(bd)),
                         "companies_identifying": _identifying(rows, c)})
        coefs = [er.Coefficient(name="|".join(k), estimate=round(float(b0[i]), 4), se_cluster=None) for i, k in enumerate(keys) if np.isfinite(b0[i])]
        fits.append((o.name, cons, coefs, float(y.mean()), None))
    return _wrap(model, plan, fits, rows, dropped, removed, len(d))


def main() -> None:
    """Side effects: see the module docstring."""
    import sklearn
    import statsmodels
    ap = argparse.ArgumentParser()
    ap.add_argument("--replicates", type=int, default=None, help="override the plan's replicates, for a timing run only (writes nothing)")
    a = ap.parse_args()
    codes_path = REPO / "results" / "corporate_presidential" / "env_discourse" / "inline" / "codes_v12.csv"
    codes = pd.read_csv(codes_path)
    plan = er.get_plan_v2(hashlib.sha256(codes_path.read_bytes()).hexdigest(), len(codes))
    reps = a.replicates or plan.inference.replicates
    d, ex = get_frame(codes, pd.read_csv(REPO / plan.data.sector_file), plan)
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    t0 = time.time()
    fits: list[er.ModelFit] = []
    for m in plan.models:
        t = time.time()
        f = get_clogit_model if m.estimator == "conditional_logit" else get_lpm_model
        fits += f(d, m, plan, a.replicates or m.replicates or plan.inference.replicates, plan.inference.seed)
        print(f"{m.model_id}: {time.time() - t:.0f} s", flush=True)
    for f in fits:
        if f.model_id == "primary":
            print(f.outcome, {c.contrast: (c.estimate, c.p_holm) for c in f.contrasts if c.contrast in ("calls_biden_to_trump_2", "calls_minus_reports_biden_to_trump_2", "calls_trump_1_to_trump_2")})
    if a.replicates:
        print(f"timing run with {reps} replicates: {time.time() - t0:.0f} s; nothing written")
        return
    OUT.mkdir(parents=True, exist_ok=True)
    plan_json = plan.model_dump_json(indent=2) + "\n"
    (OUT / "plan_v2.json").write_text(plan_json)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()
    run = er.RegressionRun(plan=plan, plan_sha256=hashlib.sha256(plan_json.encode()).hexdigest(), code_commit=commit,
                           script="scripts/run_env_discourse_regression.py",
                           library_versions={"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                                             "statsmodels": statsmodels.__version__, "scikit_learn": sklearn.__version__},
                           started_utc=started, finished_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                           status="complete", failure_reason=None, citable=False, fits=fits)
    tmp = OUT / "run_v2.json.tmp"
    tmp.write_text(run.model_dump_json(indent=1) + "\n")
    tmp.replace(OUT / "run_v2.json")
    print(f"wrote run_v2.json ({time.time() - t0:.0f} s); excluded placement strata {ex}")


if __name__ == "__main__":
    main()
