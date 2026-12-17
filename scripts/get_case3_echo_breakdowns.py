"""Breakdowns of the echo and timing tests: by sector, by company, by how central the environmental
content is, and by whether it takes a position.

The measures are those of the echo test and its timing check (docs/2026-11-23-case3-echo-test-plan.md):
- lean is closeness to Trump-term map passages minus closeness to Obama- and Biden-term ones;
- the Democratic timing lean is Biden minus Obama closeness;
- the Republican timing lean is Trump II minus Trump I closeness.

They are computed once per passage here, then summarised:
- **sector:** every sector of the company set, for company speech (prepared remarks and answers),
  analysts' questions and reports apart;
- **company:** every company with at least ``MIN_PER_SIDE`` environmental passages in the Trump
  terms and in the others, calls and reports together and apart;
- **unit codes** (env-unit-v1, only when the map is built from units): centrality and position.

Added after the first results; EXPLORATORY. Usage:
python scripts/get_case3_echo_breakdowns.py --name env_pres_unit_centred
Exports: ``MIN_PER_SIDE``, ``get_company_rows``, ``main``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import get_case3_echo_test as et  # noqa: E402
import get_case3_echo_timing as tm  # noqa: E402
import run_case3_preliminary as pre  # noqa: E402
import run_case3_rebuild as rb  # noqa: E402
from case3_rebuild import speech_map as sm  # noqa: E402

MIN_PER_SIDE = 10  # environmental passages a company needs in the Trump terms and in the others to be listed
PARTS = {"company speech": ["calls_prepared", "calls_answers"], "analysts' questions": ["calls_questions"], "reports": ["reports"]}


def get_rows(g: pd.DataFrame, reps: int, rng: np.random.Generator) -> dict[str, object]:
    """Echo contrast and both timing contrasts of one group of passages. Pure apart from ``rng``."""
    row: dict[str, object] = {"passages": int(len(g)), "documents": len(set(g["parent"]))}
    c = et.get_contrast(g, "lean", reps, rng)
    row |= {"lean_trump_minus_other": c["trump_minus_other"], "lean_lo95": c["lo95"], "lean_hi95": c["hi95"]}
    for measure, later, earlier in (("dem_timing", "biden", "obama"), ("rep_timing", "trump_2", "trump_1")):
        terms = set(g["term"])
        if later in terms and earlier in terms:
            r = tm.get_difference(g, measure, later, earlier, reps, rng)
            row |= {f"{measure}": r["difference"], f"{measure}_lo95": r["lo95"], f"{measure}_hi95": r["hi95"]}
    return row


def get_company_rows(d: pd.DataFrame, reps: int, rng: np.random.Generator) -> pd.DataFrame:
    """One row per company and part (all, calls, reports) with enough passages on both sides. Pure
    apart from ``rng``."""
    rows = []
    trump = d["term"].isin(et.TRUMP)
    for owner, g in d.groupby("owner"):
        for part, mask in (("all", g.index), ("calls", g.index[g["group"].str.startswith("calls")]), ("reports", g.index[g["group"] == "reports"])):
            gg = pd.DataFrame(d.loc[mask])
            if min(int(trump.loc[mask].sum()), int((~trump.loc[mask]).sum())) < MIN_PER_SIDE:
                continue
            rows.append({"company": owner, "sector": gg["sector"].iloc[0], "part": part} | get_rows(gg, reps, rng))
    return pd.DataFrame(rows)


def main() -> None:
    """Side effects: reads the map, the placement, the local text and the vector cache; writes
    echo/<name>/passage_measures.csv.gz (ids and measures, no text), by_sector.csv, by_company.csv,
    by_unit_code.csv and breakdowns_record.json."""
    a = argparse.ArgumentParser(description="Echo-test breakdowns by sector, company and unit code.")
    a.add_argument("--name", required=True)
    a.add_argument("--reps", type=int, default=et.REPS)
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
    parents, parents_ref = d["parent"].to_numpy(), sample["parent"].to_numpy()
    d["lean"] = et.get_lean(x, parents, ref["x"], parents_ref, sample["term"].isin(et.TRUMP).to_numpy(), et.DRAWS, et.SEED)
    close = tm.get_term_closeness(x, parents, ref["x"], parents_ref, sample["term"].to_numpy(), et.DRAWS, et.SEED)
    d["dem_timing"], d["rep_timing"] = (close["biden"] - close["obama"]).to_numpy(), (close["trump_2"] - close["trump_1"]).to_numpy()
    drawn = pd.read_csv(rb.REPO / "results/corporate_presidential/env_coding" / rb.ENV_TRANCHE / "sample_ids.csv", usecols=["id", "incl_p"])
    d = d.merge(drawn, on="id", how="left")
    d["w"] = 1 / d["incl_p"]
    cs = pd.read_csv(rb.OUT / "extension" / "company_set.csv")
    sectors = dict(zip(cs["company_unit"], cs["sector"]))
    d["sector"] = [sectors.get(o, "unknown") for o in d["owner"]]
    unit_path = rb._dd("env_unit") / "units.parquet"
    if unit_path.exists():
        u = pd.read_parquet(unit_path, columns=["id", "centrality", "position"])
        d = d.merge(u, on="id", how="left")
    out = rb.OUT / "echo" / args.name
    out.mkdir(parents=True, exist_ok=True)
    keep = [c for c in ("id", "kind", "group", "owner", "sector", "term", "lean", "dem_timing", "rep_timing", "centrality", "position") if c in d]
    rb._write_frame(out / "passage_measures.csv.gz", pd.DataFrame(d[keep]))
    rng = np.random.default_rng(et.SEED)
    comp = pd.DataFrame(d.loc[d["kind"].eq("out_of_sample")])
    rows = []
    for part, gs in PARTS.items():
        for sector, g in comp.loc[comp["group"].isin(gs)].groupby("sector"):
            if len(g) >= 2 * MIN_PER_SIDE:
                rows.append({"part": part, "sector": sector} | get_rows(pd.DataFrame(g), args.reps, rng))
    rb._write_frame(out / "by_sector.csv", pd.DataFrame(rows))
    rb._write_frame(out / "by_company.csv", get_company_rows(comp, args.reps, rng))
    if "centrality" in d:
        rows = []
        for part, gs in [*PARTS.items(), ("presidential speech (validation)", ["pres_speech"])]:
            sub = d.loc[d["group"].isin(gs) & d["kind"].isin(["out_of_sample", "validation"])]
            for code in ("centrality", "position"):
                for value, g in sub.groupby(code):
                    if len(g) >= 2 * MIN_PER_SIDE:
                        rows.append({"part": part, "code": code, "value": value} | get_rows(pd.DataFrame(g), args.reps, rng))
        rb._write_frame(out / "by_unit_code.csv", pd.DataFrame(rows))
    rb._write_json(out / "breakdowns_record.json", {
        "schema_version": "1.0", "map": args.name, "added_after_first_results": True, "min_passages_per_side": MIN_PER_SIDE,
        "sectors": "company_set.csv", "weights": "inverse inclusion probability of the environmental-language sample",
        "intervals": f"2.5 and 97.5 percentiles of {args.reps} bootstrap draws of documents",
        "built_at_utc": rb.rc.get_now(), "code_commit": rb.rc.get_code_state(rb.REPO)[0]})
    print("written to", out)


if __name__ == "__main__":
    main()
