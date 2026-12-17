"""Early look at the v1.2 re-code: the first re-coded passages, joined to passage details.

The re-code session codes passages in a fixed random shuffle (seed 20261126), so its first N
passages are a simple random sample of the 2,313. This script reads a frozen copy of those lines
(never the live file), joins them to the first-pass passage details (term, year, company,
sector, source, stratum), and writes:
- shares of the re-coded outcomes, with counts, by term (calls and reports apart), by source,
  by sector group, by year;
- the source mix by term, since call and report shares differ;
- first pass against re-code on the same passages: agreement and kappa per field, and each
  outcome's share under both, by first-pass coding phase (where the drift was).

EXPLORATORY and not citable: a few hundred passages, small cells, no tests. Nothing here goes back
to the coding session, which stays blind.

Usage: python scripts/get_env_discourse_recode_early.py <frozen copy of recode lines>
Exports: ``get_frame``, ``get_shares``, ``main``.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import get_env_discourse_recode_pass as rp  # noqa: E402
from get_env_discourse_recode import get_agreement, get_kappa  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
INLINE = REPO / "results" / "corporate_presidential" / "env_discourse" / "inline"
OUT = REPO / "results" / "corporate_presidential" / "env_discourse" / "recode_early"
SECTORS = REPO / "results" / "corporate_presidential" / "case3_rebuild" / "extension" / "company_set.csv"
PLACEMENT_STRATA = ["passing_cluster", "substantive_cluster", "passing_cluster_by_term"]
CALLS = ["calls_prepared", "calls_answers", "calls_questions"]
OUTCOMES = {"central": ("env_role", ["central"]), "one_value_among_several": ("env_role", ["one_value_among_several"]),
            "passing_or_boilerplate": ("env_role", ["passing", "boilerplate"]), "no_environmental_content": ("env_role", ["no_environmental_content"]),
            "quantified": ("specificity", ["quantified"]), "named_action": ("specificity", ["named_action"]),
            "description_only": ("specificity", ["description_only"]), "future_target": ("time_frame", ["future_target"]),
            "company_acts": ("agency", ["company_acts"]), "external_forces_drive": ("agency", ["external_forces_drive"]),
            "policy_reference": ("policy_reference", ["!none"]), "claim_cue": ("claim_cues", ["!none"]), "recast_as_efficiency": ("recast_as_efficiency", ["True"])}


def get_frame(lines: list[dict[str, str]], order: pd.DataFrame, codes: pd.DataFrame, sectors: pd.DataFrame) -> pd.DataFrame:
    """Re-coded lines with passage details, first-pass values (``fp_`` prefix) and 0/1 outcomes
    for both. Raises when a line has no passage. Pure."""
    rc = pd.DataFrame(lines).merge(order[["rid", "id"]], on="rid", how="left")
    if bool(rc["id"].isna().any()):
        raise ValueError("a re-coded line has no passage")
    fp = pd.DataFrame(codes[["id", "group", "term", "owner", "year", "stratum", *rp.FIELDS]])
    fp.columns = [f"fp_{c}" if c in rp.FIELDS else c for c in fp.columns]
    fp["fp_recast_as_efficiency"] = fp["fp_recast_as_efficiency"].astype(str)
    d = rc.merge(fp, on="id", how="left").merge(sectors.rename(columns={"company_unit": "owner"})[["owner", "sector"]], on="owner", how="left")
    d["sector_group"] = ["utilities_energy" if s in ("Utilities", "Energy") else "other" for s in d["sector"]]
    d["venue"] = ["calls" if g in CALLS else "reports" for g in d["group"]]
    d["phase"] = ["late_census" if str(s).startswith("company_panel_census") else "panel" if str(s).startswith("company_panel") else "early_random"
                  for s in d["stratum"]]
    for name, (field, vals) in OUTCOMES.items():
        for pre in ("", "fp_"):
            col = d[pre + field].astype(str)
            d[pre + name] = (col != "none").astype(float) if vals == ["!none"] else col.isin(vals).astype(float)
    return d


def get_shares(d: pd.DataFrame, by: list[str], prefix: str = "") -> pd.DataFrame:
    """Passages and the share of every outcome by the ``by`` columns. Pure."""
    g = d.groupby(by)
    out = pd.DataFrame(g[[prefix + k for k in OUTCOMES]].mean()).round(3)
    out.insert(0, "passages", pd.Series(g.size()))
    return out.reset_index()


def main() -> None:
    """Side effects: reads the frozen copy given, the local order file and committed codes; writes
    tables and ``summary.json`` under ``recode_early/``; prints the headline comparison."""
    src = Path(sys.argv[1])
    order = pd.read_csv(Path(os.environ["REAP_DATA"]).expanduser() / "env_discourse" / "recode" / "order.csv")
    lines = [rp.get_line(x, set(order["rid"])) for x in src.read_text().splitlines() if x.strip()]
    d = get_frame(lines, order, pd.read_csv(INLINE / "codes.csv"), pd.read_csv(SECTORS))
    OUT.mkdir(exist_ok=True)
    t = pd.DataFrame(d.loc[~d["stratum"].isin(PLACEMENT_STRATA)])
    get_shares(t, ["venue", "term"]).to_csv(OUT / "by_venue_term.csv", index=False)
    get_shares(t, ["group"]).to_csv(OUT / "by_source.csv", index=False)
    get_shares(t, ["venue", "sector"]).to_csv(OUT / "by_venue_sector.csv", index=False)
    get_shares(t, ["venue", "sector_group", "term"]).to_csv(OUT / "by_venue_sector_group_term.csv", index=False)
    get_shares(t, ["venue", "year"]).to_csv(OUT / "by_venue_year.csv", index=False)
    pd.crosstab(t["term"], t["group"]).reset_index().to_csv(OUT / "source_mix_by_term.csv", index=False)
    both = pd.concat([get_shares(d, ["phase"]).assign(coding="re_code"),
                      get_shares(d, ["phase"], "fp_").rename(columns={f"fp_{k}": k for k in OUTCOMES}).assign(coding="first_pass")])
    both.to_csv(OUT / "first_pass_vs_recode_by_phase.csv", index=False)
    calls = pd.DataFrame(d.loc[d["venue"] == "calls"])
    agree = {f: {"agreement": round(get_agreement(list(d["fp_" + f].astype(str)), list(d[f].astype(str))), 3),
                 "kappa": get_kappa(list(d["fp_" + f].astype(str)), list(d[f].astype(str)))} for f in rp.FIELDS}
    shifts = {f: pd.crosstab(d["fp_" + f], d[f]).stack().loc[lambda s: s > 0].sort_values(ascending=False).head(6).to_dict() for f in ("env_role", "specificity")}
    summary = {"status": "EXPLORATORY, not citable: early re-code sample, small cells, no tests",
               "frozen_copy_sha256": hashlib.sha256(src.read_bytes()).hexdigest(), "lines": len(lines),
               "first_rid": lines[0]["rid"], "last_rid": lines[-1]["rid"], "codebook": "env-discourse-v1.2", "order_seed": rp.SEED,
               "passages_outside_placement_strata": int(len(t)), "calls": int((t["venue"] == "calls").sum()), "reports": int((t["venue"] == "reports").sum()),
               "first_pass_vs_recode_agreement": agree,
               "largest_changes": {f: {f"{a} -> {b}": int(n) for (a, b), n in v.items() if a != b} for f, v in shifts.items()},
               "calls_passing_share_by_phase": {ph: {"first_pass": round(float(g["fp_passing_or_boilerplate"].to_numpy().mean()), 3), "re_code": round(float(g["passing_or_boilerplate"].to_numpy().mean()), 3),
                                                     "passages": int(len(g))} for ph, g in calls.groupby("phase")}}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=str) + "\n")
    print(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    main()
