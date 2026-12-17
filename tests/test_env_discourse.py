"""Tests of codebook env-discourse-v1 (scripts/env_discourse.py) and its committed pilot codes."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import env_discourse as ed  # noqa: E402
import run_env_discourse_coding as rc  # noqa: E402

PILOT = Path(__file__).resolve().parents[1] / "results/corporate_presidential/env_discourse/pilot_env_pres_unit_core_centred_two_level"
GOOD = {"n": 1, "env_role": "central", "specificity": "quantified", "time_frame": "past_result", "target_year": None,
        "verifiability": "own_metric", "framing": ["cost_or_savings"], "hedging": "none", "agency": "company_acts",
        "climate_vocabulary": "technical_carbon", "label": "neither", "policy_reference": "none", "policy_stance": "none",
        "fossil_framing": "none", "claim_cues": ["none"], "tone": "informational", "tradeoff_acknowledged": False,
        "recast_as_efficiency": False, "analyst_move": "not_a_question", "evidence": "cut emissions by a fifth"}


def test_reply_checks_numbering_and_evidence():
    ok = json.dumps({"codes": [GOOD], "codebook_problems": ""})
    assert ed.get_reply(ok, 1).codes[0].env_role == "central"
    with pytest.raises(ValueError):
        ed.get_reply(ok, 2)
    long = json.dumps({"codes": [{**GOOD, "evidence": "one two three four five six seven eight nine"}], "codebook_problems": ""})
    with pytest.raises(ValueError):
        ed.get_reply(long, 1)
    with pytest.raises(ValidationError):
        ed.get_reply(json.dumps({"codes": [{**GOOD, "tone": "angry"}], "codebook_problems": ""}), 1)


def test_prompt_numbers_passages():
    p = ed.get_prompt([{"source": "sustainability report", "text": "a"}, {"source": "x", "text": "b"}])
    assert "[1] (sustainability report) a" in p and "[2] (x) b" in p


def test_order_is_fixed():
    assert rc.get_order(["a", "b"], "s") == rc.get_order(["a", "b"], "s") != rc.get_order(["a", "b"], "t")


def test_committed_pilot_has_no_evidence_and_valid_codes():
    c = pd.read_csv(PILOT / "codes.csv")
    assert "evidence" not in c.columns and len(c) == json.loads((PILOT / "record.json").read_text())["passages_coded"]
    assert set(c["env_role"]) <= {"central", "one_value_among_several", "passing", "boilerplate", "no_environmental_content"}
    f = pd.read_csv(PILOT / "fit.csv")
    assert "evidence" not in f.columns and set(f["shared"]) <= {"subject", "broad_subject", "register_or_form_only", "neither"}


def test_inline_compact_line_and_committed_codes():
    import get_env_discourse_inline as gi
    c = gi.get_code("1|C|Q|F|2030|E|gc|1|A|T|S|L|A|B|sa|P|1|0|-|cut emissions by half")
    assert c.framing == ["growth_opportunity", "cost_or_savings"] and c.target_year == 2030 and c.tradeoff_acknowledged
    with pytest.raises(KeyError):
        gi.get_code("1|Z|Q|F|-|E|g|1|A|T|S|L|A|B|s|P|1|0|-|x")
    codes = pd.read_csv(gi.OUT / "codes.csv")
    assert len(codes) == 2313 and "evidence" not in codes.columns


def test_recode_agreement_and_kappa_and_committed_check():
    import get_env_discourse_recode as gr
    assert gr.get_agreement(["a", "b", "a", "b"], ["a", "b", "b", "b"]) == 0.75
    assert gr.get_kappa(["a", "b", "a", "b"], ["a", "b", "a", "b"]) == 1.0
    assert gr.get_kappa(["a", "a"], ["a", "a"]) is None
    with pytest.raises(ValueError):
        gr.get_agreement(["a"], ["a", "b"])
    import get_env_discourse_inline as gi
    d = json.loads((gi.OUT / "self_check_c1b.json").read_text())
    assert d["passages"] == 32 and set(d["agreement_by_field"]) == set(gr.FIELDS)
    assert d["overall"] == round(sum(d["agreement_by_field"].values()) / len(gr.FIELDS), 3)


def test_stats_helpers_and_committed_tables():
    import get_env_discourse_stats as gs
    assert gs.get_holm([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]
    toy = pd.DataFrame({"owner": ["a", "a", "b", "b"], "group": ["calls_prepared", "calls_answers", "calls_prepared", "calls_prepared"],
                        "term": ["biden", "biden", "trump_2", "trump_2"], **{k: [1.0, 0.0, 1.0, 1.0] for k in gs.OUTCOMES}})
    assert gs.get_share(pd.DataFrame(toy.loc[toy["term"] == "biden"]), "label", "calls") == 0.5
    b1, b2 = gs.get_boot(toy, "calls", 50, 1), gs.get_boot(toy, "calls", 50, 1)
    assert b1.shape == (50, len(gs.TERMS), len(gs.OUTCOMES)) and np.array_equal(b1, b2, equal_nan=True)
    s = pd.read_csv(gs.OUT / "term_shares.csv")
    c = pd.read_csv(gs.OUT / "term_contrasts.csv")
    assert set(s["term"]) == set(gs.TERMS) and (s["low"] <= s["share"] + 1e-9).all() and (s["share"] <= s["high"] + 1e-9).all()
    assert (c["p_holm"] >= c["p_boot"] - 1e-9).all()
    st = json.loads((gs.OUT / "stats.json").read_text())
    codes = pd.read_csv(gs.IN / "codes.csv")
    assert st["passages_coded"] == len(codes) and st["passages_in_term_tables"] == sum(s not in gs.PLACEMENT_STRATA for s in codes["stratum"])


def test_calls_vs_reports_divergence_table():
    import get_env_discourse_stats as gs
    v = pd.read_csv(gs.OUT / "calls_vs_reports.csv")
    assert len(v) == len(gs.CONTRASTS) * len(gs.OUTCOMES) and (v["p_holm"] >= v["p_boot"] - 1e-9).all()
    assert ((v["low"] <= v["calls_minus_reports"] + 1e-9) & (v["calls_minus_reports"] <= v["high"] + 1e-9)).mean() > 0.9
    w = pd.read_csv(gs.OUT / "within_company.csv")
    assert set(w["family"]) == {"calls", "reports"}


def get_decimals(text: str) -> list[float]:
    """Every decimal number written in ``text`` as an absolute value, skipping version strings
    such as v1.1 and numbers inside identifiers. Pure."""
    import re
    return [abs(float(m)) for m in re.findall(r"(?<![\w.\-/])-?\d+\.\d+(?![\w.])", text.replace("−", "-"))]


def test_findings_numbers_trace_to_committed_files():
    """Each decimal in FINDINGS.md must appear in a file cited in its own section (a guard
    against numbers typed from memory or copied from the wrong table)."""
    import re
    inline = Path(__file__).resolve().parents[1] / "results/corporate_presidential/env_discourse/inline"
    text = (inline / "FINDINGS.md").read_text()
    sections = re.split(r"\n(?=#{2,3} )", text)
    checked = 0
    for sec in sections:
        numbers = get_decimals(sec)
        cited = sorted({f for pat in re.findall(r"`((?:\.\./\w+/)?(?:stats(?:_v12)?/)?[\w*]+\.(?:csv|json))`", sec)
                        for f in (inline.parent.glob(pat[3:]) if pat.startswith("../") else inline.glob(pat))})
        if not numbers:
            continue
        assert cited, f"section with numbers but no cited file: {sec[:60]}"
        found = [v for f in cited for v in get_decimals(f.read_text())]
        missing = sorted({v for v in numbers if not any(abs(v - s) < 5e-4 for s in found)})
        assert not missing, f"{sec[:40]!r}: decimals not in {[f.name for f in cited]}: {missing}"
        checked += len(numbers)
    assert checked > 50


def test_intercoder_sample_rows_and_agreement():
    import get_env_discourse_intercoder as ic
    codes = pd.read_csv(Path(__file__).resolve().parents[1] / "results/corporate_presidential/env_discourse/inline/codes.csv")
    s = ic.get_sample(codes, ic.PER_CELL, ic.SEED)
    assert len(s) == ic.PER_CELL * 16 and s["id"].is_unique
    assert (s.groupby(["group", "term"]).size() == ic.PER_CELL).all()
    assert not set(s["id"]) & set(codes.loc[codes["stratum"].isin(ic.PLACEMENT_STRATA), "id"])
    committed = pd.read_csv(ic.OUT / "sample_ids.csv")
    assert committed.equals(s)
    texts = {i: ("earnings call, prepared remarks", "text") for i in s["id"]}
    mine = ic.get_rows(s, texts, codes)
    blank = ic.get_rows(s, texts, None)
    assert (blank[ic.FIELDS] == "").all().all() and list(mine.columns) == list(blank.columns)
    for f in ic.FIELDS:
        for v in mine[f]:
            assert all(p in ic.VALUES[f] for p in v.split("; ")), (f, v)
    assert set(ic.DEFINITIONS) == set(ic.FIELDS) and all(set(ic.VALUES[f]) <= set(ic.DEFINITIONS[f]) for f in ic.FIELDS)
    back = ic.get_returned(mine)
    agree = ic.get_field_agreement(mine, back)
    assert all(a["agreement"] == 1.0 for a in agree.values())
    bad = mine.copy()
    bad.loc[0, "tone"] = "angry"
    with pytest.raises(ValueError):
        ic.get_returned(bad)
    empty = mine.copy()
    empty.loc[0, "label"] = ""
    with pytest.raises(ValueError):
        ic.get_returned(empty)


def test_recode_pass_lines_order_and_checks():
    import get_env_discourse_recode_pass as rp
    o = rp.get_order([f"id{i}" for i in range(1000)], rp.SEED)
    assert o["id"].is_unique and sorted(o["n"]) == list(range(1, 1001)) and list(o["rid"][:2]) == ["R0001", "R0002"]
    assert not o.equals(rp.get_order([f"id{i}" for i in range(1000)], rp.SEED + 1))
    known = set(o["rid"])
    c = rp.get_line("R0001|C|Q|P|gs|A|N|n|0", known)
    assert c["env_role"] == "central" and c["framing"] == "growth_opportunity|stewardship_moral" and c["recast_as_efficiency"] == "False"
    assert rp._letters("framing", c["framing"]) == "gs"
    for bad in ["R0001|C|Q|P|gs|A|N|n", "R9999|C|Q|P|gs|A|N|n|0", "R0001|Z|Q|P|gs|A|N|n|0", "R0001|C|Q|P|gg|A|N|n|0", "R0001|C|Q|P|gs|A|N|n|2"]:
        with pytest.raises(ValueError):
            rp.get_line(bad, known)
    coded = list(o["rid"][:450])
    ids = rp.get_monitor_ids(coded, 1, rp.SEED)
    assert len(ids) == rp.CHECK_SIZE and set(ids) <= set(coded[: rp.CHECK_FROM]) and ids != rp.get_monitor_ids(coded, 2, rp.SEED)
    st = rp.get_status(coded, {}, 1000)
    assert st["check_pending"] == 1 and not st["stop"]
    st = rp.get_status(coded, {1: {"env_role_kappa": 0.5}}, 1000)
    assert st["stop"] and st["check_pending"] is None
    lines = [rp.get_line(f"{r}|P|D|N|n|N|N|n|0", known) for r in o["rid"]]
    t = rp.get_recode_table(o, lines)
    assert len(t) == 1000 and t["block"].max() == 17 and set(t["id"]) == set(o["id"])
    with pytest.raises(ValueError):
        rp.get_recode_table(o, lines[:-1])
