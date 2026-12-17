"""Timing check for the echo test (added after the first results; see the last section of
docs/2026-11-23-case3-echo-test-plan.md).

Each passage's closeness to the map passages of each presidential term (sets cut to equal size,
20 draws), then: the Democratic timing lean (Biden minus Obama), the Republican timing lean
(Trump II minus Trump I), and the term each passage is nearest to, by set, source and term of the
passage, with document-bootstrap intervals and the later-minus-earlier contrasts.

Usage: python scripts/get_case3_echo_timing.py [--name env_pres_only_pilot_centred]
Exports: ``get_term_closeness``, ``get_difference``, ``main``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import get_case3_echo_test as et  # noqa: E402
import run_case3_preliminary as pre  # noqa: E402
import run_case3_rebuild as rb  # noqa: E402
from case3_rebuild import projection as pj  # noqa: E402
from case3_rebuild import speech_map as sm  # noqa: E402


def get_term_closeness(x: np.ndarray, parents: np.ndarray, x_ref: np.ndarray, parents_ref: np.ndarray, terms_ref: np.ndarray,
                       draws: int, seed: int) -> pd.DataFrame:
    """Closeness of each passage to each term's map passages, every set cut to the smallest set's
    size, averaged over ``draws`` cuts. Pure apart from draws from ``seed``."""
    rng = np.random.default_rng(seed)
    sets = {t: np.flatnonzero(terms_ref == t) for t in et.TERMS}
    n = min(len(v) for v in sets.values())
    out = {t: np.zeros(len(x)) for t in et.TERMS}
    for _ in range(draws):
        for t, idx in sets.items():
            pick = rng.choice(idx, n, replace=False)
            out[t] += pj.get_closeness(x, parents, x_ref[pick], parents_ref[pick], et.NEAREST)
    return pd.DataFrame({t: v / draws for t, v in out.items()})


def get_difference(g: pd.DataFrame, measure: str, later: str, earlier: str, reps: int, rng: np.random.Generator) -> dict[str, float]:
    """Weighted mean of ``measure`` among passages of term ``later`` minus that of term
    ``earlier``, with a 95% interval from resampling documents. Pure apart from ``rng``."""
    g = pd.DataFrame(g.loc[g["term"].isin([later, earlier])])
    docs, idx = np.unique(g["parent"].to_numpy(), return_inverse=True)
    a = g["term"].eq(later).to_numpy()
    y, w = g[measure].to_numpy(float), g["w"].to_numpy(float)
    sums = [np.bincount(idx, weights=v, minlength=len(docs)) for v in (w * y * a, w * a, w * y * ~a, w * ~a)]
    if not a.any() or a.all():
        return {"difference": float("nan"), "lo95": float("nan"), "hi95": float("nan")}
    counts = rng.multinomial(len(docs), np.full(len(docs), 1 / len(docs)), size=reps)
    b = [counts @ v for v in sums]
    with np.errstate(invalid="ignore", divide="ignore"):
        boot = b[0] / b[1] - b[2] / b[3]
    lo, hi = np.nanpercentile(boot, [2.5, 97.5])
    point = sums[0].sum() / sums[1].sum() - sums[2].sum() / sums[3].sum()
    return {"difference": round(float(point), 5), "lo95": round(float(lo), 5), "hi95": round(float(hi), 5)}


def main() -> None:
    """Side effects: reads the map, the placement and the local vector cache; writes
    echo/<name>/timing_by_term.csv, timing_contrasts.csv and nearest_term.csv."""
    a = argparse.ArgumentParser(description="Timing check for the echo test.")
    a.add_argument("--name", default="env_pres_only_pilot_centred")
    a.add_argument("--reps", type=int, default=et.REPS)
    a.add_argument("--tag", default=None, help="Output folder under echo/ (default: the map name).")
    args = a.parse_args()
    ref = pre.get_map(args.name)
    sample = ref["sample"]
    placed = pd.read_csv(rb.OUT / "placement" / args.name / "placed.csv.gz", keep_default_na=False)
    text = pd.read_parquet(rb._dd("placement", args.name) / "passages.parquet")[["id", "parent", "text"]]
    d = placed.merge(text, on="id")
    x_raw, _ = rb.get_vectors(rb._dd("speech_map", "_vectors"), "e5_large_v2", list(d["id"]), list(d["text"]))
    groups, kinds = d["group"].to_numpy(), d["kind"].to_numpy()
    other = np.isin(kinds, list(sm.OTHER_SOURCE_KINDS))
    x = sm.get_centred(x_raw, groups, dict(ref["means"]) | sm.get_group_means(x_raw[other], groups[other]))
    close = get_term_closeness(x, d["parent"].to_numpy(), ref["x"], sample["parent"].to_numpy(), sample["term"].to_numpy(), et.DRAWS, et.SEED)
    d["dem_timing"] = close["biden"] - close["obama"]
    d["rep_timing"] = close["trump_2"] - close["trump_1"]
    d["nearest"] = close.idxmax(axis=1)
    drawn = pd.read_csv(rb.REPO / "results/corporate_presidential/env_coding" / rb.ENV_TRANCHE / "sample_ids.csv")
    d = d.merge(pd.DataFrame(drawn[["id", "incl_p"]]), on="id", how="left")
    if bool(d["incl_p"].isna().any()):
        raise SystemExit("a passage is not in the environmental-language draw")
    d["w"] = 1 / d["incl_p"]
    d["set"] = np.select([d["kind"].eq("out_of_sample"), d["kind"].eq("validation"), d["kind"].str.startswith("control") & d["group"].isin(et.COMPANY)],
                         ["company_environmental", "presidential_validation", "company_off_subject"], "")
    d = et.get_split_frame(d)
    d = pd.DataFrame(d.loc[d["set"] != ""])
    rng = np.random.default_rng(et.SEED)
    out = rb.OUT / "echo" / (args.tag or args.name)
    rows, contrasts, nearest = [], [], []
    for key, g in d.groupby(["set", "source"]):
        s, src = cast(tuple[Any, Any], key)
        for measure, later, earlier in (("dem_timing", "biden", "obama"), ("rep_timing", "trump_2", "trump_1")):
            for t, gt in g.groupby("term"):
                rows.append({"set": s, "source": src, "measure": measure, "term": t}
                            | et.get_cell_mean(gt[measure].to_numpy(), gt["w"].to_numpy(), gt["parent"].to_numpy(), args.reps, rng))
            contrasts.append({"set": s, "source": src, "measure": measure, "later_minus_earlier": f"{later} - {earlier}"}
                             | get_difference(g, measure, later, earlier, args.reps, rng))
        for t, gt in g.groupby("term"):
            share = gt.groupby("nearest")["w"].sum() / gt["w"].sum()
            nearest.append({"set": s, "source": src, "term": t, "passages": int(len(gt))} | {f"nearest_{k}": round(float(share.get(k, 0.0)), 4) for k in et.TERMS})
    rb._write_frame(out / "timing_by_term.csv", pd.DataFrame(rows))
    rb._write_frame(out / "timing_contrasts.csv", pd.DataFrame(contrasts))
    rb._write_frame(out / "nearest_term.csv", pd.DataFrame(nearest))
    print(pd.DataFrame(contrasts).to_string())
    print(pd.DataFrame(nearest).to_string())


if __name__ == "__main__":
    main()
