"""Echo test: does company environmental language lean toward the sitting president's?

Plan, fixed before the run: docs/2026-11-22-case3-env-reference-map-plan.md and
docs/2026-11-23-case3-echo-test-plan.md. On a presidential reference map, each passage's lean is
its closeness to the Trump-term map passages minus its closeness to the Obama- and Biden-term map
passages (equal-size sets, 20 draws). Lean and cluster lean are estimated by source and term for
company environmental passages, the presidential validation set (positive control) and off-subject
company controls (negative control), with document-bootstrap intervals and a within-company
version.

Usage: python scripts/get_case3_echo_test.py [--name env_pres_only_pilot_centred]
Exports: ``TRUMP``, ``get_lean``, ``get_cell_mean``, ``get_within``, ``main``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_case3_preliminary as pre  # noqa: E402
import run_case3_rebuild as rb  # noqa: E402
from case3_rebuild import projection as pj  # noqa: E402
from case3_rebuild import speech_map as sm  # noqa: E402

TRUMP = ("trump_1", "trump_2")
TERMS = ("obama", "trump_1", "biden", "trump_2")
NEAREST = 10  # map passages averaged on each side
DRAWS = 20  # equal-size draws of the two map sets
SEED = 7
REPS = 1000
COMPANY = ("calls_prepared", "calls_answers", "calls_questions", "reports")
EXPOSED = ("Energy", "Utilities")  # sectors most exposed to environmental policy
COMPANY_SPEECH = "company speech (prepared remarks and answers)"


def get_split_frame(d: pd.DataFrame) -> pd.DataFrame:
    """The passages expanded into the splits every analysis reports, one copy per split with the
    split's name in ``source``: each source group on its own (call prepared remarks, call answers,
    analyst questions, reports, presidential speech, presidential written); company speech (prepared
    remarks and answers together, never analysts' questions); reports dated by their publication
    date instead of the report year; and company speech and reports each by sector (energy and
    utilities against the rest). Reads the passage table's publication term and the company set's
    sectors."""
    table = pd.read_parquet(rb._dd("table") / "passages.parquet", columns=["id", "term_published"])
    published = dict(zip(table["id"], table["term_published"]))
    cs = pd.read_csv(rb.OUT / "extension" / "company_set.csv")
    sector = dict(zip(cs["company_unit"], cs["sector"]))
    parts = [d.assign(source=d["group"])]
    speech = pd.DataFrame(d.loc[d["group"].isin(["calls_prepared", "calls_answers"])]).assign(source=COMPANY_SPEECH)
    reports = pd.DataFrame(d.loc[d["group"].eq("reports")])
    parts += [speech, reports.assign(source="reports, dated by publication", term=[published[i] for i in reports["id"]])]
    for frame, name in ((speech, COMPANY_SPEECH), (reports, "reports")):
        exposed = frame["owner"].map(lambda o: sector.get(o, "unknown") in EXPOSED)
        parts += [pd.DataFrame(frame.loc[exposed]).assign(source=f"{name} | energy and utilities"),
                  pd.DataFrame(frame.loc[~exposed]).assign(source=f"{name} | other sectors")]
    return pd.concat(parts, ignore_index=True)


def get_lean(x: np.ndarray, parents: np.ndarray, x_ref: np.ndarray, parents_ref: np.ndarray, trump: np.ndarray,
             draws: int, seed: int) -> np.ndarray:
    """Each passage's closeness to the Trump-term map passages minus its closeness to the other map
    passages, both sets cut to the smaller set's size, averaged over ``draws`` random cuts. Pure
    apart from draws from ``seed``."""
    rng = np.random.default_rng(seed)
    a, b = np.flatnonzero(trump), np.flatnonzero(~trump)
    n = min(len(a), len(b))
    out = np.zeros(len(x))
    for _ in range(draws):
        ia, ib = rng.choice(a, n, replace=False), rng.choice(b, n, replace=False)
        out += pj.get_closeness(x, parents, x_ref[ia], parents_ref[ia], NEAREST) - pj.get_closeness(x, parents, x_ref[ib], parents_ref[ib], NEAREST)
    return out / draws


def get_cell_mean(y: np.ndarray, w: np.ndarray, parents: np.ndarray, reps: int, rng: np.random.Generator) -> dict[str, float]:
    """Weighted mean of ``y`` with a 95% interval from resampling documents. Pure apart from ``rng``."""
    docs, idx = np.unique(parents, return_inverse=True)
    num, den = np.bincount(idx, weights=w * y, minlength=len(docs)), np.bincount(idx, weights=w, minlength=len(docs))
    counts = rng.multinomial(len(docs), np.full(len(docs), 1 / len(docs)), size=reps)
    boot = (counts @ num) / (counts @ den)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"mean": round(float(num.sum() / den.sum()), 5), "lo95": round(float(lo), 5), "hi95": round(float(hi), 5),
            "passages": int(len(y)), "documents": int(len(docs))}


def get_contrast(g: pd.DataFrame, measure: str, reps: int, rng: np.random.Generator) -> dict[str, float]:
    """Weighted mean of ``measure`` in the Trump terms minus that in the other terms, with a 95%
    interval from resampling documents (sums per document, so a draw is one matrix product). Pure
    apart from ``rng``."""
    docs, idx = np.unique(g["parent"].to_numpy(), return_inverse=True)
    tr = g["term"].isin(TRUMP).to_numpy()
    y, w = g[measure].to_numpy(float), g["w"].to_numpy(float)
    sums = [np.bincount(idx, weights=v, minlength=len(docs)) for v in (w * y * tr, w * tr, w * y * ~tr, w * ~tr)]
    if not tr.any() or tr.all():
        return {"trump_minus_other": float("nan"), "lo95": float("nan"), "hi95": float("nan"), "passages": int(len(g))}
    counts = rng.multinomial(len(docs), np.full(len(docs), 1 / len(docs)), size=reps)
    b = [counts @ v for v in sums]
    with np.errstate(invalid="ignore", divide="ignore"):
        boot = b[0] / b[1] - b[2] / b[3]
    lo, hi = np.nanpercentile(boot, [2.5, 97.5])
    point = sums[0].sum() / sums[1].sum() - sums[2].sum() / sums[3].sum()
    return {"trump_minus_other": round(float(point), 5), "lo95": round(float(lo), 5), "hi95": round(float(hi), 5), "passages": int(len(g))}


def get_within(d: pd.DataFrame, reps: int, rng: np.random.Generator) -> pd.DataFrame:
    """Term means of lean centred on each company's own mean, for companies with passages in at least
    two terms, and the Trump-minus-other contrast; intervals from resampling companies. Pure apart
    from ``rng``."""
    keep = d.groupby("owner")["term"].transform("nunique") >= 2
    d = pd.DataFrame(d.loc[keep])
    d["c"] = d["lean"] - d.groupby("owner")["lean"].transform("mean")
    owners = np.asarray(d["owner"].unique())
    by = {o: g for o, g in d.groupby("owner")}

    def stats(frame: pd.DataFrame) -> dict[str, float]:
        m = {t: float(np.average(frame.loc[frame["term"] == t, "c"], weights=frame.loc[frame["term"] == t, "w"]))
             if (frame["term"] == t).any() else np.nan for t in TERMS}
        tr = frame["term"].isin(TRUMP)
        m["trump_minus_other"] = float(np.average(frame.loc[tr, "c"], weights=frame.loc[tr, "w"]) - np.average(frame.loc[~tr, "c"], weights=frame.loc[~tr, "w"]))
        return m

    point = stats(d)
    boots = [stats(pd.concat([by[o] for o in rng.choice(owners, len(owners), replace=True)])) for _ in range(reps)]
    rows = []
    for k, v in point.items():
        b = np.array([x[k] for x in boots], dtype=float)
        lo, hi = np.nanpercentile(b, [2.5, 97.5])
        rows.append({"measure": k, "mean": round(v, 5), "lo95": round(float(lo), 5), "hi95": round(float(hi), 5),
                     "companies": int(len(owners)), "passages": int(len(d))})
    return pd.DataFrame(rows)


def main() -> None:
    """Side effects: reads the map, the placement and the local vector cache; writes echo/<name>/
    lean_by_term.csv, cluster_lean_by_term.csv, contrasts.csv, within_company.csv, record.json."""
    a = argparse.ArgumentParser(description="Echo test on a presidential reference map.")
    a.add_argument("--name", default="env_pres_only_pilot_centred")
    a.add_argument("--reps", type=int, default=REPS)
    a.add_argument("--tag", default=None, help="Output folder under echo/ (default: the map name).")
    a.add_argument("--cut", default="two_level", choices=["two_level", "islands", "islands_smaller", "rule_now"],
                   help="Cluster cut behind cluster_lean; lean itself uses no clusters. Other cuts need --tag.")
    args = a.parse_args()
    if args.cut != "two_level" and not args.tag:
        raise SystemExit("give --tag for a cut other than two_level, so the two-level results are not overwritten")
    ref = pre.get_map(args.name)
    sample = ref["sample"]
    if set(sample["group"]) != {"pres_speech", "pres_written"}:
        raise SystemExit("the echo test needs a presidential reference map")
    trump_ref = sample["term"].isin(TRUMP).to_numpy()
    placed = pd.read_csv(rb.OUT / "placement" / args.name / "placed.csv.gz", keep_default_na=False)
    text = pd.read_parquet(rb._dd("placement", args.name) / "passages.parquet")[["id", "parent", "text"]]
    d = placed.merge(text, on="id")
    if len(d) != len(placed):
        raise SystemExit("placed passages without their local text")
    x_raw, _ = rb.get_vectors(rb._dd("speech_map", "_vectors"), "e5_large_v2", list(d["id"]), list(d["text"]))
    groups, kinds = d["group"].to_numpy(), d["kind"].to_numpy()
    other = np.isin(kinds, list(sm.OTHER_SOURCE_KINDS))  # centred as in the placement step
    means = dict(ref["means"]) | sm.get_group_means(x_raw[other], groups[other])
    x = sm.get_centred(x_raw, groups, means)
    d["lean"] = get_lean(x, d["parent"].to_numpy(), ref["x"], sample["parent"].to_numpy(), trump_ref, DRAWS, SEED)
    clusters = ref["rules"][args.cut].to_numpy()
    share = {int(c): float(trump_ref[clusters == c].mean()) for c in set(clusters.tolist()) if c >= 0}
    d["cluster_lean"] = [share[int(c)] - trump_ref.mean() if c >= 0 else np.nan for c in d[f"{args.cut}_cluster"]]
    drawn = pd.read_csv(rb.REPO / "results/corporate_presidential/env_coding" / rb.ENV_TRANCHE / "sample_ids.csv", usecols=["id", "incl_p"])
    d = d.merge(drawn, on="id", how="left")
    if bool(d["incl_p"].isna().any()):
        raise SystemExit("a passage is not in the environmental-language draw")
    d["w"] = 1 / d["incl_p"]
    d["set"] = np.select([d["kind"].eq("out_of_sample"), d["kind"].eq("validation"), d["kind"].str.startswith("control") & d["group"].isin(COMPANY)],
                         ["company_environmental", "presidential_validation", "company_off_subject"], "")
    d = get_split_frame(d)
    d = pd.DataFrame(d.loc[d["set"] != ""])
    rng = np.random.default_rng(SEED)
    out = rb.OUT / "echo" / (args.tag or args.name)
    out.mkdir(parents=True, exist_ok=True)
    tables = {}
    for measure in ("lean", "cluster_lean"):
        rows = []
        for key, g in d.dropna(subset=[measure]).groupby(["set", "source", "term"]):
            s, src, t = cast(tuple[Any, Any, Any], key)
            rows.append({"set": s, "source": src, "term": t} | get_cell_mean(g[measure].to_numpy(), g["w"].to_numpy(), g["parent"].to_numpy(), args.reps, rng))
        tables[measure] = pd.DataFrame(rows)
        rb._write_frame(out / f"{measure}_by_term.csv", tables[measure])
    contrasts = []
    for key, g in d.groupby(["set", "source"]):
        s, src = cast(tuple[Any, Any], key)
        for measure in ("lean", "cluster_lean"):
            gg = pd.DataFrame(g.dropna(subset=[measure]))
            contrasts.append({"set": s, "source": src, "measure": measure} | get_contrast(gg, measure, args.reps, rng))
    rb._write_frame(out / "contrasts.csv", pd.DataFrame(contrasts))
    within = []
    for src in sorted(set(d.loc[d["set"] == "company_environmental", "source"])):
        g = pd.DataFrame(d.loc[(d["set"] == "company_environmental") & (d["source"] == src)])
        within.append(get_within(g, args.reps, rng).assign(source=src))
    rb._write_frame(out / "within_company.csv", pd.concat(within))
    rb._write_json(out / "record.json", {
        "schema_version": "1.0", "map": args.name, "plan": "docs/2026-11-23-case3-echo-test-plan.md",
        "lean": f"closeness (mean similarity of the {NEAREST} nearest map passages of other documents) to Trump-term map passages "
                f"minus closeness to Obama- and Biden-term map passages; equal-size sets, {DRAWS} draws, seed {SEED}",
        "cluster_lean": f"share of Trump-term map passages in the passage's cluster at the cut {args.cut} minus that share over the whole map",
        "cut": args.cut,
        "map_passages_by_term": {str(k): int(v) for k, v in sample["term"].value_counts().items()},
        "weights": "inverse inclusion probability of the environmental-language sample (floor)",
        "intervals": f"2.5 and 97.5 percentiles of {args.reps} bootstrap draws of documents (companies for within_company.csv)",
        "built_at_utc": rb.rc.get_now(), "code_commit": rb.rc.get_code_state(rb.REPO)[0]})
    print(pd.DataFrame(contrasts).to_string())


if __name__ == "__main__":
    main()
