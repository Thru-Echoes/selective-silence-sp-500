"""Expand, validate and tabulate the inline (hand) coding of company passages with env-discourse-v1.1.

The coder read each passage blind to term, company and cluster, from
``$REAP_DATA/env_discourse/inline/blind_passages.txt``, and wrote one compact line per passage to
``codes_compact.txt`` (fields separated by ``|``, single-letter codes defined in ``LETTERS``).
This script validates every line against ``env_discourse.PassageCode``, joins the hidden key
(stratum, source, term, company), writes the committed codes without evidence, and prints
descriptive shares by cheap-talk stratum, presidential term and source. EXPLORATORY: one coder,
no reliability check, small cells.

Usage: python scripts/get_env_discourse_inline.py
Exports: ``LETTERS``, ``get_code``, ``get_shares``, ``main``.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import env_discourse as ed  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results" / "corporate_presidential" / "env_discourse" / "inline"
LETTERS: dict[str, dict[str, str]] = {
    "env_role": dict(C="central", V="one_value_among_several", P="passing", B="boilerplate", N="no_environmental_content"),
    "specificity": dict(Q="quantified", A="named_action", G="general_commitment", V="value_statement", D="description_only", N="none"),
    "time_frame": dict(P="past_result", C="current_action", F="future_target", U="aspiration_undated", N="none"),
    "verifiability": dict(E="external_standard_or_rating", S="assured_or_audited", M="own_metric", N="none"),
    "framing": dict(g="growth_opportunity", c="cost_or_savings", r="risk", l="regulation_compliance", d="customer_demand", i="investor_demand",
                    s="stewardship_moral", m="community", a="reliability_affordability", e="energy_security", n="none"),
    "hedging": {"0": "none", "1": "some", "2": "heavy"},
    "agency": dict(A="company_acts", O="company_enables_others", X="external_forces_drive", M="mixed", N="none"),
    "climate_vocabulary": dict(C="explicit_climate", T="technical_carbon", E="euphemistic", N="none"),
    "label": dict(E="esg", S="sustainability", B="both", N="neither"),
    "policy_reference": dict(L="named_law_or_rule", P="administration_or_president", G="generic_regulation", I="international_agreement", N="none"),
    "policy_stance": {"S": "supportive", "N": "neutral", "C": "critical", "A": "adaptive", "-": "none"},
    "fossil_framing": dict(T="transition_away", B="bridge_or_cleaner_fossil", R="continued_reliance", N="none"),
    "claim_cues": dict(s="superlative_or_leadership_claim", a="award_or_ranking", v="vague_unverifiable_claim", o="offsets_or_credits", n="none"),
    "tone": dict(P="promotional", I="informational", D="defensive", C="critical"),
    "analyst_move": {"C": "challenge", "L": "clarify", "O": "opportunity", "-": "not_a_question"},
}
ORDER = ["n", "env_role", "specificity", "time_frame", "target_year", "verifiability", "framing", "hedging", "agency", "climate_vocabulary",
         "label", "policy_reference", "policy_stance", "fossil_framing", "claim_cues", "tone", "tradeoff_acknowledged", "recast_as_efficiency",
         "analyst_move", "evidence"]


def get_code(line: str) -> ed.PassageCode:
    """One compact line as a validated code. Raises on a wrong field count or an unknown letter. Pure."""
    f = line.split("|")
    if len(f) != len(ORDER):
        raise ValueError(f"expected {len(ORDER)} fields: {line}")
    v = dict(zip(ORDER, f))
    out: dict[str, object] = {"n": int(v["n"]), "evidence": v["evidence"], "target_year": None if v["target_year"] == "-" else int(v["target_year"]),
                              "tradeoff_acknowledged": v["tradeoff_acknowledged"] == "1", "recast_as_efficiency": v["recast_as_efficiency"] == "1"}
    for k in ("framing", "claim_cues"):
        out[k] = [LETTERS[k][x] for x in v[k]]
    for k in LETTERS:
        if k not in out:
            out[k] = LETTERS[k][v[k]]
    return ed.PassageCode.model_validate(out)


def get_shares(g: pd.DataFrame) -> dict[str, float]:
    """Descriptive shares of one group of coded passages. Pure."""
    def share(mask: list[bool]) -> float:
        return round(sum(mask) / len(mask), 3) if mask else 0.0

    def has(col: str, val: str) -> float:
        return share([val in v for v in g[col]])

    def eq(col: str, val: str) -> float:
        return share([v == val for v in g[col]])

    def among(col: str, vals: list[str]) -> float:
        return share([v in vals for v in g[col]])
    return {"passages": float(len(g)), "central": eq("env_role", "central"), "one_value_among_several": eq("env_role", "one_value_among_several"),
            "passing_or_boilerplate": among("env_role", ["passing", "boilerplate"]),
            "quantified": eq("specificity", "quantified"), "value_or_general": among("specificity", ["value_statement", "general_commitment"]),
            "any_anchor": round(1 - eq("verifiability", "none"), 3), "explicit_climate": eq("climate_vocabulary", "explicit_climate"),
            "technical_carbon": eq("climate_vocabulary", "technical_carbon"), "euphemistic": eq("climate_vocabulary", "euphemistic"),
            "esg_or_sustainability_label": round(1 - eq("label", "neither"), 3), "policy_reference": round(1 - eq("policy_reference", "none"), 3),
            "growth_framing": has("framing", "growth_opportunity"), "recast_as_efficiency": share([bool(v) for v in g["recast_as_efficiency"]]),
            "promotional": eq("tone", "promotional"), "claim_cue": share([v != ["none"] for v in g["claim_cues"]])}


def main() -> None:
    """Side effects: reads the local compact codes and key; writes committed codes.csv, shares.json
    and record.json; prints the share tables."""
    local = Path(os.environ["REAP_DATA"]).expanduser() / "env_discourse" / "inline"
    codes = pd.DataFrame([get_code(l).model_dump() for l in (local / "codes_compact.txt").read_text().splitlines() if l.strip()])
    key = pd.read_csv(local / "key.csv")
    d = key.merge(codes, on="n")
    if len(d) != len(key) or len(d) != len(codes):
        raise SystemExit("codes and key do not match")
    q = d["group"] == "calls_questions"
    if (d.loc[q, "analyst_move"] == "not_a_question").any() or (d.loc[~q, "analyst_move"] != "not_a_question").any():
        raise SystemExit("analyst_move does not match the source")
    if ((d["policy_reference"] == "none") & (d["policy_stance"] != "none")).any():
        raise SystemExit("a policy stance is coded without a policy reference")
    if d["id"].duplicated().any():
        raise SystemExit("a passage is coded twice")
    d.to_json(local / "codes_full.jsonl", orient="records", lines=True)
    OUT.mkdir(parents=True, exist_ok=True)
    x = d.drop(columns=["evidence", "n"]).copy()
    x["framing"], x["claim_cues"] = x["framing"].map("|".join), x["claim_cues"].map("|".join)
    x.to_csv(OUT / "codes.csv", index=False)
    term_source = pd.DataFrame(d.loc[d["stratum"] == "term_source"])
    shares = {"cheap_talk_stratum": {str(s): get_shares(g) for s, g in d.loc[d["stratum"] != "term_source"].groupby("stratum")},
              "term": {str(s): get_shares(g) for s, g in term_source.groupby("term")},
              "source": {str(s): get_shares(g) for s, g in d.groupby("group")},
              "calls_biden_vs_trump_2": {f"{src}|{t}": get_shares(g) for (src, t), g in
                                         d.loc[d["group"].str.startswith("calls") & d["term"].isin(["biden", "trump_2"])].groupby(["group", "term"])},
              "passing_cluster_by_term": {f"{src}|{t}": get_shares(g) for (src, t), g in d.loc[d["stratum"] == "passing_cluster_by_term"].groupby(["group", "term"])},
              "reports_by_term_all_strata": {str(t): get_shares(g) for t, g in d.loc[d["group"] == "reports"].groupby("term")},
              "calls_by_term_all_strata": {str(t): get_shares(g) for t, g in d.loc[d["group"].str.startswith("calls")].groupby("term")},
              "source_by_term_all_strata": {f"{src}|{t}": get_shares(pd.DataFrame(d.loc[(d["group"] == src) & (d["term"] == t)]))
                                            for src, t in sorted(set(zip(d["group"], d["term"])))}}
    seen = set()
    for f in (REPO / "results" / "corporate_presidential" / "case3_rebuild" / "review").glob("*/reading_*_ids.csv"):
        seen |= set(pd.read_csv(f)["id"])
    seen_ids = sorted(seen)
    shares["seen_with_term_tags_in_committed_reading_packs"] = {str(s): {"passages": float(sum(i in seen for i in g["id"]))} for s, g in d.groupby("stratum")}
    unseen = d.loc[d["group"].str.startswith("calls") & ~d["id"].isin(seen_ids)]
    shares["calls_by_term_never_shown_with_term_tag"] = {str(t): get_shares(g) for t, g in unseen.groupby("term")}
    (OUT / "shares.json").write_text(json.dumps(shares, indent=1) + "\n")
    (OUT / "record.json").write_text(json.dumps({
        "codebook": ed.CODEBOOK, "coder": "Claude (AI model), inline, blind to term, company and cluster while coding", "passages": int(len(d)), "strata": {str(k): int(v) for k, v in d["stratum"].value_counts().items()},
        "draw": {"term_source": "6 per source and presidential term from the core map's placement pool, salt env-discourse-v1.1-inline",
                 "cheap_talk": "8 per stratum and source (reports, prepared remarks) placed in the all-units map's passing-mention two-level clusters "
                               "9, 10, 11, 16, 23, 27, or in its other clusters; salt env-discourse-v1.1-cheaptalk"},
        "words_shown": 100, "notes": ["two passages are filed under a management source but read as an analyst speaking (one answer, one prepared remarks); both are coded by their source label",
                  "batch 8 (65 call passages, Obama and Biden terms, 12 per source and term, fewer where the Obama question pool is short, salt env-discourse-v1.1-batch8) was coded after two blind re-code checks; in it analysts' questions keep the earlier convention of specificity none and agency none",
                  "Biden call census (stratum company_panel_census3, salt env-discourse-v1.1-panel-census3): every remaining uncoded out-of-sample Biden call passage",
                  "Obama and Trump I call census (stratum company_panel_census2, salt env-discourse-v1.1-panel-census2): every uncoded out-of-sample Obama and Trump I call passage",
                  "Trump II call census with matched Biden calls (stratum company_panel_census, salt env-discourse-v1.1-panel-census): every uncoded out-of-sample Trump II call passage, plus Biden call passages from the same companies, up to as many per company as it has Trump II passages in the draw",
                  "company panel of reports (salt env-discourse-v1.1-panel-reports): the 84 companies with report passages in all four terms, 1 uncoded report passage per company and term, coded in chunks",
                  "company panel of calls (salt env-discourse-v1.1-panel-calls): the 36 companies with out-of-sample call passages in all four terms, up to 2 uncoded call passages per company and term, coded in chunks",
                  "batch 10 (64 prepared-remarks passages, 16 per term, salt env-discourse-v1.1-batch10)",
                  "batch 9 (64 report passages, 16 per term, salt env-discourse-v1.1-batch9) is a third draw of reports by term",
                  "batch 2 (96 call passages, Biden and Trump II terms, 16 per source and term, salt env-discourse-v1.1-batch2) was coded after batch 1",
                  "some coded passages had been read earlier in cluster reading packs that showed their term; the count is in shares.json",
                  "time_frame future_target was applied to forward-looking plans and questions, not only stated targets (most carry no target year); read it as forward-looking and use target_year for stated targets",
                  "hedging (almost always none) and assured_or_audited (one passage) carry little information in this coding"],
        "status": "EXPLORATORY; one coder, no reliability check, small cells"}, indent=1) + "\n")
    keep = ["passages", "central", "one_value_among_several", "passing_or_boilerplate", "quantified", "any_anchor", "explicit_climate",
            "technical_carbon", "esg_or_sustainability_label", "policy_reference", "growth_framing", "recast_as_efficiency", "promotional"]
    for part, tab in shares.items():
        print(f"== {part}")
        t = pd.DataFrame(tab).T
        print(t[[c for c in keep if c in t.columns]].to_string())


if __name__ == "__main__":
    main()
