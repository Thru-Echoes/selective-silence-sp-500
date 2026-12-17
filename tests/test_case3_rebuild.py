"""Tests of the rebuilt case-3 selection (scripts/case3_rebuild/, scripts/run_case3_rebuild.py).

Run against small made-up documents and against the committed counts, samples
and labels; no source text is read.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import run_case3_rebuild as drv  # noqa: E402
from case3_rebuild import candidates as cd  # noqa: E402
from case3_rebuild import counts as ct  # noqa: E402
from case3_rebuild import handcode as hc  # noqa: E402
from case3_rebuild import metrics as mt  # noqa: E402
from case3_rebuild import rule as rl  # noqa: E402
from case3_rebuild import speakers as sp  # noqa: E402
from case3_rebuild import speech_map as sm  # noqa: E402
from case3_rebuild import table as tb  # noqa: E402

OUT = REPO / "results/corporate_presidential/case3_rebuild"
WORDS = " ".join(["word"] * 30)


def _doc(paragraphs: list[tuple[str, str]]) -> dict:
    return {
        "package_id": "DCPD-209900001", "doc_date": "2022-03-01", "title": "Remarks at a Roundtable",
        "category_main": "Addresses and Remarks", "paragraphs": [p for p, _ in paragraphs],
        "speakers": [s for _, s in paragraphs], "headings": [False] * len(paragraphs),
    }


def test_unmarked_guest_label_closes_the_presidents_turn() -> None:
    doc = _doc([
        ("The President. We are here to talk about the grid.", "The President"),
        ("Acme Power Chief Executive Officer Jane R. Doe. Thank you, Mr. President. We build lines.", ""),
        ("And we will build more of them next year.", ""),
        ("The President. Good. That is what I like to hear.", "The President"),
        ("Ms. Doe. It is.", "Ms. Doe"),
    ])
    turns, counts = sp.get_president_turns(doc, "biden")
    kept = [p for _, paras in turns for p in paras]
    assert kept == ["We are here to talk about the grid.", "Good. That is what I like to hear."]
    assert counts["unmarked_labels"] == 1 and counts["paragraphs_dropped"] == 2
    assert turns[1][0] == "And we will build more of them next year."  # the lead-in is the guest's last paragraph


def test_acknowledging_a_guest_is_not_a_label_and_an_unmarked_own_label_reopens() -> None:
    doc = _doc([
        ("The President. Thank you all.", "The President"),
        ("Congressman Bob Smith. Bob, thank you for being here.", ""),
        ("Rep. Smith. Thank you.", "Rep. Smith"),
        ("The President. Now, about gas prices.", ""),
    ])
    turns, counts = sp.get_president_turns(doc, "biden")
    kept = [p for _, paras in turns for p in paras]
    assert kept == ["Thank you all.", "Congressman Bob Smith. Bob, thank you for being here.", "Now, about gas prices."]
    assert counts["unmarked_labels"] == 0 and counts["unmarked_own_labels"] == 1


def test_call_roles_split_inline_analyst_and_demote_busy_analyst() -> None:
    turns = [
        {"i": 0, "role": "management", "section": "prepared", "speaker": "Ann Lee", "text": "Welcome to the call."},
        {"i": 1, "role": "operator", "section": "qa", "speaker": "Operator", "text": "First question."},
        {"i": 2, "role": "management", "section": "qa", "speaker": "Ann Lee",
         "text": "Hello. Cal Roe - Roe Capital Markets : What about fuel costs? Ann Lee - Chief Executive Officer : They fell."},
    ]
    out, counts = sp.get_repaired_turns("sp500_transcripts", turns)
    assert [(t["role"], t["speaker"]) for t in out[2:]] == [("management", "Ann Lee"), ("analyst", "Cal Roe"), ("management", "Ann Lee")]
    assert counts["split_turns"] == 2
    same, none = sp.get_repaired_turns("sp500_call_turns", turns)
    assert len(same) == 3 and none["split_turns"] == 0
    busy = [{"i": 0, "role": "management", "section": "prepared", "speaker": "Ann Lee", "text": "Hi."}]
    for n in range(3):
        busy += [{"i": 2 * n + 1, "role": "operator", "section": "qa", "speaker": "Operator", "text": "Next question."},
                 {"i": 2 * n + 2, "role": "analyst", "section": "qa", "speaker": "Dan Poe", "text": "We think so."}]
    fixed, counts = sp.get_repaired_turns("fool_transcripts", busy)
    assert counts["analysts_made_management"] == 1 and all(t["role"] != "analyst" for t in fixed)
    assert sp.get_role_check([{"role": "management"}] * 10) == "no_analyst"
    assert sp.get_role_check([{"role": "management"}, {"role": "analyst"}]) == "ok"


def test_call_rows_link_answers_to_questions_and_keep_short_passages() -> None:
    call = {
        "dataset": "sp500_call_turns", "native_key": "ACME|2015|1", "group_id": "ACME|2015-02-01|0",
        "company_unit": "ACME", "call_date": "2015-02-01",
        "turns": [
            {"i": 0, "role": "management", "section": "prepared", "speaker": "Ann Lee", "text": f"Revenue grew. {WORDS}"},
            {"i": 1, "role": "operator", "section": "qa", "speaker": "Operator", "text": "First question."},
            {"i": 2, "role": "analyst", "section": "qa", "speaker": "Cal Roe", "text": "What is the emissions target?"},
            {"i": 3, "role": "management", "section": "qa", "speaker": "Ann Lee", "text": "Yes, by 2030."},
            {"i": 4, "role": "operator", "section": "qa", "speaker": "Operator", "text": "Next question."},
            {"i": 5, "role": "analyst", "section": "qa", "speaker": "Dan Poe", "text": "And margins?"},
        ],
    }
    rows, _, check = tb.get_call_rows(call, lambda t: t)
    assert check == "ok" and len({r.id for r in rows}) == len(rows) == 4
    assert [r.group for r in rows] == ["calls_prepared", "calls_questions", "calls_answers", "calls_questions"]
    answer = rows[2]
    assert answer.n_words == 3 and answer.answers_to == rows[1].unit and answer.context == "What is the emissions target?"
    assert [r.block for r in rows] == [-1, 0, 0, 1]
    frame = cd.get_routes(pd.DataFrame([r.model_dump() for r in rows]))
    by_id = frame.set_index("id")
    assert by_id.loc[rows[1].id, "route"] == "keyword"
    assert by_id.loc[answer.id, "route"] == "next_to_a_match"  # the answer has no keyword of its own
    assert by_id.loc[rows[3].id, "route"] == "no_route"


def test_holdout_only_takes_unread_documents_and_is_stable() -> None:
    from label_exploration.passages import RESERVE_SALT, get_reserve_value

    ids = [f"dcpd-DCPD-2020{n:05d}" for n in range(400)]
    held = [i for i in ids if tb.get_is_held_out(i, "2020-05-06", "salt")]
    assert all(get_reserve_value(RESERVE_SALT, i) < 0.5 for i in held)
    weeks = [f"2020-{m:02d}-{d:02d}" for m in range(1, 13) for d in (3, 10, 17, 24)]
    unread = next(i for i in ids if get_reserve_value(RESERVE_SALT, i) < 0.5)
    share = sum(tb.get_is_held_out(unread, w, "salt") for w in weeks) / len(weeks)
    assert 0.2 < share < 0.6
    assert tb.get_is_held_out(unread, "2020-05-06", "salt") == tb.get_is_held_out(unread, "2020-05-08", "salt")  # same week


def test_report_rows_dates_and_language() -> None:
    assert tb.get_pdf_date("D:20240315120000Z") == "2024-03-15" and tb.get_pdf_date("") == ""
    assert tb.get_printed_year(["2023 Sustainability Report, published 2024", "page two 2031"]) == 2031
    spanish = " ".join(["de la energía que los clientes en el país para una red con las"] * 3)
    assert tb.get_language_flag(spanish) == "non_english"
    assert tb.get_language_flag("We cut our emissions and we will cut them further in the years that are to come for our company.") == ""
    page = "We reduced the emissions of our plants by ten percent this year and we plan further cuts.\n\n" * 2
    rows = tb.get_report_rows("a" * 64, "ACME", 2023, "sustainability_report", "biden", "2024-03-15", [page])
    assert rows and rows[0].term == "biden" and rows[0].term_published == "biden" and rows[0].date == "2024-03-15"


def test_wide_list_and_interval() -> None:
    assert "e:fuel" in cd.get_wide_matches("Jet fuel was cheaper") and cd.get_wide_matches("Margins improved") == []
    low, high = cd.get_wilson(2, 100)
    assert 0 < low < 0.02 < high < 0.08


def test_labels_are_checked_against_the_passage() -> None:
    texts = {"p01": "We will reach net zero by 2040, and sales rose.", "p02": "Sales rose."}
    reply = json.dumps({"labels": [
        {"id": "p01", "climate": True, "energy": False, "other_environment": False, "extent": "passing", "kind": "commitment",
         "boilerplate": False, "evidence": "reach net zero by 2040"},
        {"id": "p02", "climate": False, "energy": False, "other_environment": False, "extent": "part", "kind": "none",
         "boilerplate": False, "evidence": ""},
    ]})
    labels, errors = rl.get_labels(reply, texts)
    assert not errors and labels["p01"].in_scope and labels["p01"].evidence_found and labels["p01"].consistent
    assert not labels["p02"].in_scope and not labels["p02"].consistent
    _, errors = rl.get_labels(json.dumps({"labels": []}), texts)
    assert errors == ["2 passages unlabelled"]
    _, errors = rl.get_labels("not json", texts)
    assert errors
    prompt = rl.get_prompt([{"id": "p01", "text": "Yes, by 2030.", "context": "What is the target?"}])
    assert "Context: What is the target?" in prompt and "Passage: Yes, by 2030." in prompt
    assert rl.get_format()["json_schema"]["strict"] is True


def test_agreement_of_two_coders() -> None:
    def lab(i: str, scope: bool) -> rl.Label:
        return rl.Label(id=i, climate=scope, energy=False, other_environment=False, extent="central" if scope else "none",
                        kind="claim" if scope else "none", boilerplate=False, evidence="", evidence_found=True, consistent=True)

    a = {str(i): lab(str(i), i < 5) for i in range(10)}
    b = {str(i): lab(str(i), i < 4) for i in range(10)}
    out = rl.get_agreement(a, b)
    assert out["n"] == 10 and out["in_scope_agreement"] == 0.9 and out["both_in_scope"] == 4
    assert out["in_scope_kappa"] == pytest.approx(0.8, abs=1e-4)  # observed 0.9, expected 0.5


def test_hand_coding_page_and_codes() -> None:
    page = hc.get_page([{"n": 1, "id": "x|s0", "group": "pres_speech", "date": "2020-01-01", "context": "", "text": "A </script> b"}],
                       "the rule")
    assert "A <\\/script> b" in page and page.count("</script>") == 1
    codes = pd.DataFrame([{"n": 1, "id": "x|s0", "climate": True, "energy": False, "other_environment": False,
                           "extent": "part", "kind": "claim", "boilerplate": False, "note": ""},
                          {"n": 2, "id": "y|s0", "climate": False, "energy": False, "other_environment": True,
                           "extent": "", "kind": "", "boilerplate": False, "note": ""}])
    labels = hc.get_hand_labels(codes)
    assert labels["x|s0"].in_scope and labels["y|s0"].extent == "none" and labels["y|s0"].consistent


def test_committed_table_summary() -> None:
    summary = drv.TableSummary.model_validate_json((OUT / "table/summary.json").read_text())
    assert set(summary.by_group) == set(drv.GROUPS)
    assert sum(summary.calls[k] for k in ("in_scope", "before_window")) == summary.calls["read"]
    for group, tiers in summary.tiers.items():
        assert sum(tiers.values()) == summary.by_group[group]["passages"]
    dates = pd.read_csv(OUT / "table/report_dates.csv")
    assert len(dates) == summary.reports["files"] and dates["sha256"].is_unique


def test_committed_audit_sample_and_codes() -> None:
    sample = pd.read_csv(OUT / "audit/sample.csv")
    info = json.loads((OUT / "audit/sample_summary.json").read_text())
    assert sample["id"].is_unique and len(sample) == info["passages"] == 2800
    assert len(sample.loc[sample["hand"]]) == 300 and len(sample.loc[sample["inline"]]) == 60
    sizes = sample.groupby(["group", "tier"]).size()
    assert len(sizes) == 30 and set(sizes) == {60, 100}
    inline = pd.read_csv(OUT / "audit/inline_codes.csv")
    assert set(inline["id"]) == set(sample.loc[sample["inline"], "id"])
    assert set(hc.get_hand_labels(inline)) == set(inline["id"])


def _labelled(rows: list[tuple[str, str, bool]]) -> pd.DataFrame:
    frame = pd.DataFrame([{"id": i, "stratum": s, "climate": c, "energy": False, "other_environment": False,
                           "extent": "central" if c else "none", "kind": "claim" if c else "none", "boilerplate": False}
                          for i, s, c in rows])
    return ct.get_flags(frame)


def test_estimates_weight_sampled_strata() -> None:
    rows = [(f"a{i}", "g|keyword", i < 4) for i in range(10)] + [(f"b{i}", "g|no_route", i < 2) for i in range(10)]
    out = ct.get_estimates(_labelled(rows), {"g|keyword": 10, "g|no_route": 100, "g|empty": 5}, {"g|keyword": 1.0, "g|no_route": 0.1})
    assert out["eligible"] == 115 and out["labelled"] == 20 and out["unlabelled_strata"] == ["g|empty"]
    assert out["in_scope"] == {"total": 24, "se": 13, "found": 6}  # 4 + 100 * 2/10; se from the sampled stratum only
    assert out["central"]["total"] == 24 and out["energy_only"]["total"] == 0


def test_question_counts_follow_answers() -> None:
    table = pd.DataFrame([
        {"id": "q1", "group": "calls_questions", "unit": "u1", "answers_to": "", "parent": "c"},
        {"id": "a1", "group": "calls_answers", "unit": "u2", "answers_to": "u1", "parent": "c"},
        {"id": "q2", "group": "calls_questions", "unit": "u3", "answers_to": "", "parent": "c"},
        {"id": "a2", "group": "calls_answers", "unit": "u4", "answers_to": "u3", "parent": "c"},
    ])
    lab = _labelled([("q1", "s", True), ("a1", "s", True), ("q2", "s", True), ("a2", "s", False)]).merge(table, on="id")
    out = ct.get_question_counts(table, lab)
    assert out["question_turns"] == 2 and out["on_subject"] == 2 and out["on_subject_answered_in_scope"] == 1
    assert out["on_climate"] == 2 and out["on_climate_answered_on_climate"] == 1 and out["on_subject_answer_fully_labelled"] == 2


def test_map_sample_takes_one_per_document_first_and_fills_a_short_subject() -> None:
    rows = [{"id": f"d{d}p{k}", "group": "calls_answers", "subject": "energy_only", "parent": f"d{d}", "owner": f"co{d % 2}",
             "term": "biden"} for d in range(4) for k in range(3)]
    rows += [{"id": "c0", "group": "calls_answers", "subject": "climate", "parent": "d9", "owner": "co0", "term": "obama"}]
    pool = pd.DataFrame(rows)
    hashes = pd.Series([drv.get_hash("salt", i) for i in pool["id"]], index=pool.index)
    sample = sm.get_map_sample(pool, 3, hashes)
    assert len(sample) == 6 and list(sample["subject"]).count("climate") == 1  # energy fills the climate gap
    energy = sample.loc[sample["subject"] == "energy_only"].sort_values("take")
    assert len(set(energy["parent"].head(4))) == 4  # every document once before any document twice


def test_placement_leaves_only_far_passages_unplaced() -> None:
    ref = np.eye(3)
    labels = np.array([0, 1, 2])
    probes = np.array([[1.0, 0.0, 0.0], [0.5774, 0.5774, 0.5774], [-1.0, 0.0, 0.0]])
    cluster, top1, share = sm.get_placement(probes, ref, labels, k=3, cutoff=0.5)
    assert list(cluster) == [0, 0, -1]  # a clear match; an even three-way vote still goes to a cluster; nothing close
    assert share[0] == 1.0 and round(float(share[1]), 2) == 0.33 and top1[2] < 0.5


def test_first_build_labels_match_by_position_and_word_count() -> None:
    table = pd.DataFrame([
        {"id": "x|t1|s0", "group": "calls_answers", "unit": "x|t1", "n_words": 10, "text": "a"},
        {"id": "x|t1|s1", "group": "calls_answers", "unit": "x|t1", "n_words": 45, "text": "b"},
        {"id": "x|t1|s2", "group": "calls_answers", "unit": "x|t1", "n_words": 50, "text": "c"},
        {"id": "dcpd-1|u0|s0", "group": "pres_speech", "unit": "dcpd-1|u0", "n_words": 60, "text": "speech"},
    ])
    first = pd.DataFrame([{"id": "x|t1|p0", "n_words": 45, "relevance": "both"}, {"id": "x|t1|p1", "n_words": 51, "relevance": "energy"}])
    pres = pd.DataFrame([{"text_sha256": "h-speech", "relevance": "energy"}])
    out = sm.get_first_build_subjects(table, first, pres, lambda t: f"h-{t}")
    assert list(out) == ["", "climate", "", "energy_only"]  # the 50-word passage does not match a 51-word label


def test_committed_design_and_agreement() -> None:
    design = json.loads((OUT / "labels/design.json").read_text())
    assert all(0 < v["rate"] <= 1 for v in design["strata"].values())
    assert design["expected_labelled"] == sum(v["expected_labelled"] for v in design["strata"].values())
    for key, v in design["strata"].items():
        group, route = key.split("|")
        if group in drv.SPEECH and route not in ("no_route",):
            assert (v["rate"] == 1.0) == (v["audit_share"] >= design["full_share"]), key
    agreement = json.loads((OUT / "audit/agreement.json").read_text())
    pair = agreement["pairs"]["production|reference"]
    assert pair["n"] == 2800 and pair["in_scope_agreement"] >= 0.9
    assert agreement["pairs"]["production|inline"]["n"] == 60
    assert sum(c["n"] for c in agreement["cells"].values()) == 2800


def test_k_choice_is_reaps_silhouette_rule_and_keeps_small_clusters() -> None:
    from reap.clustering import find_best_k

    rng = np.random.default_rng(0)
    centres = np.array([[50.0 * i, 0.0, 0.0] for i in range(6)])
    sizes = [100, 100, 100, 100, 100, 6]  # one cluster under 2% of the map is still a cluster
    consensus = np.vstack([c + rng.normal(size=(n, 3)) for c, n in zip(centres, sizes)])
    seed_maps = np.stack([consensus + rng.normal(scale=0.05, size=consensus.shape) for _ in range(3)])
    out = sm.get_k_choice(consensus, seed_maps, kmeans_seed=1)
    assert out["k"] == find_best_k(consensus, list(sm.K_CHOICES), random_state=1).best_k == 6
    assert not out["at_edge"] and len(out["per_k"]) == len(sm.K_CHOICES) and "smallest_allowed" not in out


def test_centring_removes_each_groups_average() -> None:
    rng = np.random.default_rng(1)
    x = np.vstack([rng.normal(size=(50, 4)) + [5, 0, 0, 0], rng.normal(size=(50, 4)) + [0, 5, 0, 0]])
    groups = np.array(["a"] * 50 + ["b"] * 50)
    means = sm.get_group_means(x, groups)
    centred = sm.get_centred(x, groups, means)
    assert np.allclose(np.linalg.norm(centred, axis=1), 1.0, atol=1e-5)
    before = float(np.linalg.norm(x[groups == "a"].mean(axis=0) - x[groups == "b"].mean(axis=0)))
    after = float(np.linalg.norm(centred[groups == "a"].mean(axis=0) - centred[groups == "b"].mean(axis=0)))
    assert before > 6 and after < 0.3
    with pytest.raises(KeyError):
        sm.get_centred(x, np.array(["c"] * 100), means)


def test_committed_counts_and_labels() -> None:
    counts = json.loads((OUT / "counts/counts.json").read_text())
    # counts made before the table was last rebuilt belong to the table of the first build
    table = json.loads((OUT / "table/summary.json").read_text())
    if counts["built_at_utc"] < table["built_at_utc"]:
        table = json.loads((OUT / "table/summary_first_build.json").read_text())
    assert counts["selected_not_yet_labelled"] == 0
    for group, c in counts["by_group"].items():
        assert c["eligible"] == table["by_group"][group]["passages"]
        assert c["in_scope"]["found"] <= c["labelled"] <= c["eligible"]
        assert c["in_scope"]["total"] == pytest.approx(c["climate"]["total"] + c["energy_only"]["total"], abs=2)
        assert c["in_scope"]["total"] >= c["in_scope"]["found"]
    q = counts["questions"]
    assert q["on_subject_answered_in_scope"] <= q["on_subject_with_answer"] <= q["on_subject"] <= q["question_turns"]
    labels = pd.read_csv(OUT / "labels/production_labels.csv.gz")
    assert labels["id"].is_unique and len(labels) >= counts["selected_by_design"]
    assert "evidence" not in labels.columns  # quotes of company text stay out of the repository
    assert set(labels["extent"]) <= set(rl.EXTENTS) and set(labels["kind"]) <= set(rl.KINDS)


def _blobs() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Two far-apart groups of 300 passages, each made of three tight islands of 100."""
    rng = np.random.default_rng(3)
    centres = [[0, 0], [6, 0], [3, 5], [100, 0], [106, 0], [103, 5]]
    x = np.vstack([np.array(c) + rng.normal(scale=0.4, size=(100, 2)) for c in centres])
    seeds = np.stack([x + rng.normal(scale=0.02, size=x.shape) for _ in range(3)])
    groups = np.array(["pres_speech"] * 300 + ["calls_answers"] * 300)
    return x, seeds, groups


def test_two_levels_find_the_islands_inside_each_group() -> None:
    x, seeds, groups = _blobs()
    flat = sm.get_k_choice(x, seeds, kmeans_seed=1)
    two = sm.get_two_level(x, seeds, k_first=2, kmeans_seed=1)
    assert len(set(two["labels"].tolist())) == 6 and two["seed_agreement"] > 0.95
    assert all(v["sub_clusters"] == 3 for v in two["splits"].values())
    assert flat["k"] in sm.K_CHOICES  # the flat rule cannot return fewer than five
    mixing = sm.get_mixing(two["labels"], groups)
    assert mixing["mixed_clusters"] == 0 and mixing["passages_in_one_kind_clusters"] == 1.0
    whole = sm.get_two_level(x, seeds, k_first=2, kmeans_seed=1, min_split=0.999)  # a bar no split clears
    assert len(set(whole["labels"].tolist())) == 2


def test_islands_leave_strays_unassigned_and_mixing_counts_shared_clusters() -> None:
    x, seeds, _ = _blobs()
    strays = np.array([[50.0, 50.0], [-40.0, 30.0], [150.0, -60.0]])
    x2 = np.vstack([x, strays])
    seeds2 = np.stack([np.vstack([m, strays]) for m in seeds])
    out = sm.get_islands(x2, seeds2, min_cluster_size=50)
    assert len(set(out["labels"][:600].tolist()) - {-1}) == 6 and (out["labels"][600:] == -1).all()
    assert 0 < out["unassigned"] < 0.05 and out["seed_agreement"] > 0.95
    shared = sm.get_mixing(np.array([0] * 10 + [1] * 10), np.array(["pres_speech"] * 5 + ["calls_answers"] * 15))
    assert shared["mixed_clusters"] == 1 and shared["presidential_passages_in_mixed"] == 1.0
    assert shared["call_passages_in_mixed"] == pytest.approx(1 / 3, abs=1e-3)


def test_hand_coding_sheet_round_trip(tmp_path: Path) -> None:
    from openpyxl import load_workbook

    rows = [{"n": 1, "group": "pres_speech", "date": "2020-01-01", "context": "", "text": "We will cut emissions."},
            {"n": 2, "group": "calls_answers", "date": "2021-02-02", "context": "And margins?", "text": "Margins were flat."},
            {"n": 3, "group": "reports", "date": "", "context": "", "text": "Not coded yet."}]
    path = tmp_path / "hand_coding.xlsx"
    hc.set_hand_sheet(rows, path)
    wb = load_workbook(path)
    assert wb.sheetnames == ["passages"]
    ws = wb["passages"]
    assert [c.value for c in ws[4]] == list(hc.SHEET_HEADERS) and ws["A5"].value == "example" and ws["A6"].value == 1
    ws["F6"], ws["H6"], ws["I6"] = "climate", "passing", "commitment"
    ws["F7"], ws["G7"] = "none", "y"
    wb.save(path)
    key = pd.DataFrame({"n": [1, 2, 3], "id": ["a|s0", "b|s0", "c|s0"]})
    labels = hc.get_sheet_labels(pd.read_excel(path, header=3), key)
    assert set(labels) == {"a|s0", "b|s0"}  # the example and the uncoded row are skipped
    assert labels["a|s0"].climate and labels["a|s0"].extent == "passing" and labels["a|s0"].kind == "commitment"
    assert not labels["b|s0"].in_scope and labels["b|s0"].other_environment and labels["b|s0"].extent == "none"
    ws["F8"] = "energy"  # in scope with extent and kind left blank: accepted, stored as not coded
    wb.save(path)
    labels = hc.get_sheet_labels(pd.read_excel(path, header=3), key)
    assert labels["c|s0"].energy and labels["c|s0"].extent == "" and labels["c|s0"].kind == ""
    both = {"a|s0": labels["a|s0"], "c|s0": labels["c|s0"]}
    model = {"a|s0": labels["a|s0"], "c|s0": labels["c|s0"].model_copy(update={"extent": "part", "kind": "claim"})}
    agreement = rl.get_agreement(both, model)
    assert agreement["in_scope_agreement"] == 1.0 and agreement["extent_agreement_among_both"] == 1.0  # the blank row is left out
    ws["H8"] = "mostly"  # an extent outside the allowed values
    wb.save(path)
    with pytest.raises(ValueError):
        hc.get_sheet_labels(pd.read_excel(path, header=3), key)


def test_review_sheet_round_trip(tmp_path: Path) -> None:
    from openpyxl import load_workbook

    def label(i: str, climate: bool, energy: bool, extent: str) -> rl.Label:
        return rl.Label(id=i, climate=climate, energy=energy, other_environment=False, extent=extent, kind="claim" if extent != "none" else "none",
                        boilerplate=False, evidence="cut emissions" if climate else "", evidence_found=True, consistent=True)

    rows = [{"n": 1, "id": "a|s0", "group": "pres_speech", "date": "2020-01-01", "context": "", "text": "We will cut emissions."},
            {"n": 2, "id": "b|s0", "group": "calls_answers", "date": "2021-02-02", "context": "And margins?", "text": "Fuel costs rose."},
            {"n": 3, "id": "c|s0", "group": "reports", "date": "", "context": "", "text": "Margins were flat."},
            {"n": 4, "id": "d|s0", "group": "reports", "date": "", "context": "", "text": "Not reviewed."}]
    model = {"a|s0": label("a|s0", True, False, "central"), "b|s0": label("b|s0", False, False, "none"),
             "c|s0": label("c|s0", False, True, "passing"), "d|s0": label("d|s0", False, False, "none")}
    path = tmp_path / "hand_review.xlsx"
    hc.set_review_sheet(rows, model, path)
    wb = load_workbook(path)
    ws = wb["review"]
    assert [c.value for c in ws[3]] == list(hc.REVIEW_HEADERS) and ws["F4"].value == "climate (central)" and ws["F5"].value == "none"
    ws["H4"], ws["H5"], ws["H6"] = "ok", "energy", "none"
    wb.save(path)
    key = pd.DataFrame({"n": [r["n"] for r in rows], "id": [r["id"] for r in rows]})
    got = hc.get_review_labels(pd.read_excel(path, header=2), key, model)
    assert set(got) == {"a|s0", "b|s0", "c|s0"}  # the row without a verdict is not reviewed
    assert got["a|s0"] == model["a|s0"] and got["b|s0"].energy and got["b|s0"].extent == ""
    assert not got["c|s0"].in_scope and got["c|s0"].extent == "none"
    agreement = rl.get_agreement(model, got)
    assert agreement["n"] == 3 and agreement["in_scope_agreement"] == pytest.approx(1 / 3, abs=1e-3)
    ws["H7"] = "maybe"
    wb.save(path)
    with pytest.raises(ValueError):
        hc.get_review_labels(pd.read_excel(path, header=2), key, model)


def test_narrow_search_follows_a_winner_on_the_edge() -> None:
    grid = sm.SEARCH_GRIDS["narrow"]
    scored = [(a, b, c) for a in grid["n_components"] for b in grid["n_neighbors"] for c in grid["min_dist"]]
    inside = {"n_components": 18, "n_neighbors": 15, "min_dist": 0.0}
    assert sm.get_edge_extension(inside, scored + [(11, 15, 0.0)]) == []  # 18 is no longer the smallest scored
    assert sm.get_edge_extension(inside, scored) == [(11, 15, 0.0)]  # 18 is the lower edge of the narrow grid
    corner = {"n_components": 25, "n_neighbors": 40, "min_dist": 0.01}
    assert sm.get_edge_extension(corner, scored) == [(38, 40, 0.01), (25, 60, 0.01)]
    assert sm.get_edge_extension(corner, scored + [(38, 40, 0.01), (25, 60, 0.01)]) == []  # followed once, the winner stayed
    assert sm.get_narrow_round2(inside, scored) == [(18, 12, 0.0), (18, 19, 0.0)]
    assert sm.get_narrow_round2({"n_components": 18, "n_neighbors": 5, "min_dist": 0.0}, scored) == [(18, 5, 0.0), (18, 6, 0.0)]


def test_documents_over_time_are_counted_once_each() -> None:
    table = pd.DataFrame({
        "parent": ["c1", "c1", "c1", "c2", "s1", "s1", "w1"],
        "group": ["calls_prepared", "calls_answers", "calls_questions", "calls_prepared", "pres_speech", "pres_speech", "pres_written"],
        "owner": ["AAA", "AAA", "AAA", "BBB", "president", "president", "president"],
        "term": ["biden", "biden", "biden", "obama", "biden", "biden", "obama"], "year": [2022, 2022, 2022, 2014, 2022, 2022, 2015]})
    labelled = pd.DataFrame({"parent": ["c1", "c1", "s1", "w1"], "in_scope": [True, True, True, False], "climate": [False, True, False, False]})
    docs = ct.get_parent_flags(table, labelled)
    assert len(docs) == 4 and set(docs["kind"]) == {"calls", "pres_speech", "pres_written"}
    by = ct.get_flag_counts(docs, ["kind", "term"])
    assert by["calls|biden"] == {"documents": 1, "with_in_scope": 1, "with_climate": 1}
    assert by["calls|obama"] == {"documents": 1, "with_in_scope": 0, "with_climate": 0}
    assert by["pres_speech|biden"]["with_in_scope"] == 1 and by["pres_speech|biden"]["with_climate"] == 0
    assert ct.get_flag_counts(docs, ["kind"])["calls"]["documents"] == 2


def test_topic_row_call_rows_and_phrases_on_made_up_data() -> None:
    table = pd.DataFrame({"parent": ["d1", "d1", "d2", "d3"], "stratum": ["pres_speech|keyword", "pres_speech|no_route"] * 2})
    flags = {f: [False] * 3 for f in mt.METRIC_FLAGS}
    labelled = pd.DataFrame({"parent": ["d1", "d1", "d3"], "stratum": ["pres_speech|keyword", "pres_speech|no_route", "pres_speech|no_route"], **flags})
    labelled.loc[0, ["in_scope", "climate", "climate_direct", "commitment", "climate_commitment"]] = True
    labelled.loc[2, ["in_scope", "energy_only", "energy_tangential", "claim"]] = True
    row = mt.get_topic_row("pres_speech", "term", "biden", table, labelled, {"pres_speech|keyword": 1.0, "pres_speech|no_route": 1.0})
    assert (row.author, row.mode, row.documents, row.documents_with_statement, row.documents_with_climate) == ("president", "spoken", 3, 2, 1)
    assert row.passages == 4 and row.labelled == 3 and row.climate.found == 1 and row.energy_tangential.found == 1
    assert row.share_commitment_of_climate == 1.0 and row.share_tangential_of_climate == 0.0 and row.share_documents_with_climate == pytest.approx(1 / 3, abs=1e-3)
    calls = pd.DataFrame({"parent": ["c1", "c1", "c2", "c3"], "group": ["calls_prepared", "calls_questions", "calls_prepared", "calls_answers"],
                          "term": ["biden"] * 4, "year": [2022, 2022, 2022, 2023]})
    lab = pd.DataFrame({"parent": ["c1", "c2", "c3"], "group": ["calls_questions", "calls_prepared", "calls_answers"],
                        "in_scope": [True, True, True], "climate": [True, True, False]})
    everything = next(r for r in mt.get_call_rows(calls, lab) if r.period_kind == "all")
    assert (everything.calls, everything.climate_anywhere, everything.climate_in_prepared, everything.climate_in_questions) == (3, 2, 1, 1)
    assert everything.climate_only_after_prepared == 1 and everything.energy_or_climate_anywhere == 3
    text = pd.DataFrame({"kind": ["calls", "calls", "pres_speech"], "parent": ["c1", "c2", "s1"], "term": ["biden"] * 3, "year": [2022] * 3,
                         "text": ["Our ESG report and net-zero target.", "The esg word in lower case.", "Clean energy and tariffs."]})
    got = {(p.phrase, p.kind): p for p in mt.get_phrase_rows(text, mt.PHRASES) if p.period_kind == "term"}
    assert got[("ESG", "calls")].documents_with_phrase == 1 and got[("net zero", "calls")].documents_with_phrase == 1
    assert got[("tariff", "pres_speech")].documents_with_phrase == 1 and got[("ESG", "calls")].documents == 2


def test_committed_topic_metrics_agree_with_the_counts() -> None:
    record = mt.TopicMetrics.model_validate_json((OUT / "counts/topic_metrics.json").read_text())
    counts = json.loads((OUT / "counts/counts.json").read_text())
    assert {r.source for r in record.rows} == set(mt.SOURCES) and set(record.phrase_patterns) == set(mt.PHRASES)
    for r in record.rows:
        assert r.climate.total == r.climate_direct.total + r.climate_tangential.total or abs(
            r.climate.total - r.climate_direct.total - r.climate_tangential.total) <= 2
        assert r.documents_with_climate <= r.documents_with_statement <= r.documents
        if r.period_kind == "term":
            c = counts["by_group_term"][f"{r.source}|{r.period}"]
            assert (r.passages, r.on_subject.total, r.climate.total) == (c["eligible"], c["in_scope"]["total"], c["climate"]["total"])
        if r.period_kind == "all":
            c = counts["by_group"][r.source]
            assert (r.passages, r.on_subject.total, r.climate.total) == (c["eligible"], c["in_scope"]["total"], c["climate"]["total"])
    whole = next(c for c in record.calls if c.period_kind == "all")
    assert whole.climate_only_after_prepared == whole.climate_anywhere - whole.climate_in_prepared
    assert sum(c.calls for c in record.calls if c.period_kind == "term") == whole.calls
    assert sum(q.documents for q in record.quarters if q.kind == "calls") == whole.calls
    assert sum(s.calls for s in record.sectors if s.period_kind == "all") == whole.calls
    assert all(c.rose + c.fell + c.unchanged == c.companies for c in record.changes) and len(record.changes) == 3
    assert {p.panel for p in record.panel} == {"calls in all four terms", "calls in every year 2013 to 2024"}


def test_quarters_sectors_panel_and_changes_on_made_up_calls() -> None:
    rows = []
    for owner, sector, shares in (("AAA", "Utilities", (0, 1, 2, 1)), ("BBB", "Technology", (0, 0, 1, 0)), ("CCC", "Technology", (0, 0, 0, None))):
        for term, year, hits in zip(mt.TERM_ORDER, (2014, 2018, 2022, 2025), shares):
            if hits is None:
                continue
            for k in range(2):
                rows.append({"parent": f"{owner}{year}{k}", "kind": "calls", "owner": owner, "sector": sector, "term": term, "year": year,
                             "date": f"{year}-0{1 + 3 * k}-15", "in_scope": True, "climate": k < hits})
    calls = pd.DataFrame(rows)
    quarters = {(q.kind, q.quarter): q for q in mt.get_quarter_rows(calls)}
    assert quarters[("calls", "2022Q1")].documents == 3 and quarters[("calls", "2022Q1")].with_climate == 2
    assert quarters[("calls", "2022Q2")].with_climate == 1
    sectors = {(s.sector, s.period): s for s in mt.get_sector_rows(calls)}
    assert sectors[("Technology", "biden")].calls == 4 and sectors[("Technology", "biden")].with_climate == 1 and sectors[("Technology", "all")].companies == 2
    panel = [p for p in mt.get_panel_rows(calls) if p.panel == "calls in all four terms"]
    assert {p.companies for p in panel} == {2} and next(p for p in panel if p.period == "biden").with_climate == 3  # CCC has no fourth term
    change = {(c.from_term, c.to_term): c for c in mt.get_change_rows(calls)}
    assert (change[("trump_1", "biden")].rose, change[("trump_1", "biden")].fell, change[("trump_1", "biden")].unchanged) == (2, 0, 1)
    assert (change[("biden", "trump_2")].companies, change[("biden", "trump_2")].fell) == (2, 2)

