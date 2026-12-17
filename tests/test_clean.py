"""Tests for the cleaning and speaker selection of the frozen REAP input, on made-up text."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from call_pilot import clean as cl  # noqa: E402


def test_clean_text_removes_markers_and_time_lines_only() -> None:
    text = (
        "12:40 P.M. EST\nWe will build clean energy jobs. (Applause.) Thank you.\n"
        "Our plants [inaudible] cut emissions. [Operator Instructions]\nEND\n1:05 P.M. EST"
    )
    out = cl.get_clean_text(text)
    assert out == "We will build clean energy jobs. Thank you.\nOur plants cut emissions."


def test_president_turns_keep_only_the_president() -> None:
    text = (
        "10:02 A.M. EDT\nTHE PRESIDENT: Good morning. Solar is booming. (Laughter.)\n"
        "Q: Mr. President, what about gas prices?\n"
        "PRIME MINISTER SMITH: We agree on climate.\n"
        "THE PRESIDENT: Gas prices are falling.\nNOTE: The President spoke at 10 a.m.\n"
    )
    kept, n = cl.get_president_turns(text, "biden")
    assert kept == ["Good morning. Solar is booming.", "Gas prices are falling."]
    assert (
        n["labelled_turns"] == 4 and n["kept_turns"] == 2 and n["chars_dropped"] > 0
    )  # NOTE is editorial


def test_interview_labels_use_the_presidents_surname() -> None:
    text = "WALLACE: What about coal?\nTRUMP: We love clean coal.\nWALLACE: And wind?\n"
    kept, _ = cl.get_president_turns(text, "trump_2")
    assert kept == ["We love clean coal."]
    kept_obama, _ = cl.get_president_turns(text, "obama")
    assert kept_obama == []


def test_unlabelled_remarks_are_kept_whole() -> None:
    kept, n = cl.get_president_turns("Thank you all. Clean energy matters.\nEND", "obama")
    assert kept == ["Thank you all. Clean energy matters."] and n["labelled_turns"] == 0


def test_pool_passages_stay_inside_eligible_turns() -> None:
    from call_pilot import relevance as rv
    from label_discovery.passages import ChunkingRule

    long = " ".join(["Our new solar farm cut emissions and lowered power costs for customers."] * 4)
    turns = [
        {"i": 0, "speaker": "Op", "role": "operator", "section": "prepared", "text": long},
        {"i": 1, "speaker": "Jane", "role": "management", "section": "prepared", "text": long},
        {"i": 2, "speaker": "Sam", "role": "analyst", "section": "qa", "text": long},
        {
            "i": 3,
            "speaker": "Jane",
            "role": "management",
            "section": "qa",
            "text": long + " (Laughter.)",
        },
    ]
    ps = rv.get_call_pool_passages("fool_transcripts", "k", "g", "ACME", turns, ChunkingRule())
    assert [p["stratum"] for p in ps] == [
        "management_prepared",
        "analyst_question",
        "management_answer",
    ]
    assert all("Laughter" not in p["text"] for p in ps)
    pres = rv.get_president_pool_passages("doc1", "biden", [long], ChunkingRule())
    assert pres[0]["passage_id"] == "white_house|doc1|t0|p0" and pres[0]["stratum"] == "biden"


def test_relevance_reply_checks_and_agreement() -> None:
    from call_pilot import relevance as rv

    ok, err = rv.get_relevance_labels(
        '{"labels": [{"id": "a", "relevance": "energy"}]}', ["a", "b"]
    )
    assert ok == {"a": "energy"} and err == ["1 passages unlabelled"]
    a = {"x": "energy", "y": "neither", "z": "both"}
    b = {"x": "climate", "y": "cannot_tell", "z": "neither"}
    agree = rv.get_agreement(a, b)
    assert agree["binary"] == pytest.approx(2 / 3, abs=1e-4) and agree["exact"] == 0.0


def test_label_styles_of_the_presidency_project_texts() -> None:
    text = (
        "Thank you all. We will cut emissions.\n\nQ. What about oil?\n\n"
        "The President. Oil prices are falling.\n\nBret Baier: And wind?\n\n"
        "The President: Wind is growing. Let me close with this: it matters.\n\n"
        "NOTE: The President spoke at noon.\n"
    )
    kept, n = cl.get_president_turns(text, "obama")
    assert kept == [
        "Thank you all. We will cut emissions.",
        "Oil prices are falling.",
        "Wind is growing. Let me close with this: it matters.",
    ]
    assert n["labelled_turns"] == 4


def test_documents_whose_only_label_is_a_note_are_kept_whole() -> None:
    kept, n = cl.get_president_turns(
        "Thank you. Solar matters.\n\nNOTE: The President spoke.", "biden"
    )
    assert kept == ["Thank you. Solar matters."] and n["labelled_turns"] == 0


def test_reap_sample_caps_presidential_and_spreads_companies() -> None:
    import pandas as pd

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import run_call_pilot as drv

    rows = [
        {"passage_id": f"p{i}", "source": "presidential", "company_unit": ""} for i in range(50)
    ]
    rows += [{"passage_id": f"a{i}", "source": "call", "company_unit": "A"} for i in range(200)]
    rows += [{"passage_id": f"b{i}", "source": "call", "company_unit": "B"} for i in range(20)]
    frozen = pd.DataFrame(rows)
    s = drv.get_reap_sample(frozen, 90, "salt")
    assert len(s) == 90 and (s["source"] == "presidential").sum() == 30
    calls = s.loc[s["source"] == "call", "company_unit"].value_counts()
    assert calls["B"] == 20 and calls["A"] == 40  # B gives all it has, A fills the rest
    assert list(drv.get_reap_sample(frozen, 90, "salt")["passage_id"]) == list(s["passage_id"])
    with pytest.raises(ValueError, match="needs 1000"):
        drv.get_reap_sample(frozen, 1000, "salt")


def test_relevance_batch_uses_short_ids_and_maps_back() -> None:
    from types import SimpleNamespace

    from call_pilot import relevance as rv
    from call_pilot.labels import get_codebook

    book = get_codebook(
        Path(__file__).resolve().parents[1]
        / "results/corporate_presidential/call_pilot/pl_labels/codebook_v0.json"
    )
    seen: list[str] = []

    def create(**req: object) -> SimpleNamespace:
        msgs = req["messages"]
        seen.append(msgs[1]["content"])  # type: ignore[index]
        content = (
            '{"labels": [{"id": "p01", "relevance": "energy"}, '
            '{"id": "p02", "relevance": "neither"}]}'
        )
        usage = SimpleNamespace(
            prompt_tokens=1,
            completion_tokens=1,
            completion_tokens_details=SimpleNamespace(reasoning_tokens=0),
        )
        return SimpleNamespace(
            id="r",
            model="m",
            usage=usage,
            choices=[
                SimpleNamespace(message=SimpleNamespace(content=content), finish_reason="stop")
            ],
        )

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    rows = [{"id": "sp500_call_turns|ROK|2020|2.0|t4|p4", "text": "a"}, {"id": "x|y", "text": "b"}]
    got, _ = rv.run_relevance_batch(client, "m", "low", book, rows)
    assert got == {"sp500_call_turns|ROK|2020|2.0|t4|p4": "energy", "x|y": "neither"}
    assert "[p01]" in seen[0] and "ROK" not in seen[0]


def test_clean_v2_removes_the_forms_v1_missed() -> None:
    text = (
        "God bless my parents. [ Laughter ] All told, these steps—[ applause ]. "
        "[ Several reporters spoke at once. ] To ensure clean energy [air; White House "
        "correction], we issued standards. (Overtalk) We were nick to nickel [ph] here (sic). "
        "[00:12:34] Margins rose (01:23). (Indiscernible) [ At this point, a cell phone rang. ]"
    )
    v1 = cl.get_clean_text(text)
    assert "[ Laughter ]" in v1  # the v1 defect, kept for reproducibility
    v2 = cl.get_clean_text_v2(text)
    for gone in (
        "aughter",
        "pplause",
        "reporters",
        "air;",
        "Overtalk",
        "[ph]",
        "sic",
        "00:12",
        "01:23",
        "ndiscernible",
        "cell phone",
    ):
        assert gone not in v2, gone
    for kept in (
        "God bless my parents.",
        "clean energy",
        "we issued standards",
        "nick to nickel",
        "Margins rose",
    ):
        assert kept in v2, kept
    counts = cl.get_marker_counts_v2(text)
    assert counts == {
        "stage_direction": 3,
        "transcription_note": 3,
        "room_description": 2,
        "inline_time_stamp": 2,
        "editorial_correction": 1,
    }


def test_clean_v2_keeps_brackets_that_hold_speech_or_insertions() -> None:
    text = "We are in (phase two) of the plan, (sick days) are down, and [LNG] demand is up."
    assert cl.get_clean_text_v2(text) == text
    assert sum(cl.get_marker_counts_v2(text).values()) == 0


def test_clean_v3_removes_the_call_notes_v2_missed() -> None:
    text = (
        "See our investor relations [Author ID1: at Tue Aug 4 21:26:00 2009 ]section. "
        "Sales of [Multiple Speakers] engines grew [technical difficultly] in India. "
        "[Video Presentation] (08:31-09:16) Okay. We sell [LNG] to Vioux(?) and Acme (sp)."
    )
    out = cl.get_clean_text_v3(text)
    assert out == (
        "See our investor relations section. Sales of engines grew in India. "
        "Okay. We sell [LNG] to Vioux and Acme."
    )
    assert sum(cl.get_marker_counts_v3(out).values()) == 0
    assert cl.get_marker_counts_v3(text)["edit_stamp"] == 1


_PAGE = (
    "About Search\n\n"
    "The President. Thank you all. Clean energy is growing.\n\n"
    "Prime Minister Smith. Thank you, Mr. President. We agree on solar.\n\n"
    "[ Prime Minister Smith continued in French, and his remarks were translated by an "
    "interpreter as follows. ] Our wind farms are growing.\n\n"
    "The President . We will cut emissions. [ Laughter ]\n\n"
    "Clean Energy Investment\n\n"
    "Q. What about coal?\n\n"
    "The President. Coal plants are closing. Alice Roe [Example News]. Go ahead.\n\n"
    "Interior Secretary Jane Doe. Where's Jane? She runs our parks.\n\n"
    "Audience members. Four more years!\n\n"
    "NOTE: The President spoke at noon.\n\n"
    "Barack Obama, Remarks on Energy Online by Gerhard Peters and John T. Woolley, "
    "The American Presidency Project https://example.org/node/1\n\n"
    "Twitter Facebook\n"
)


def test_president_turns_v3_end_at_other_speakers_and_drop_page_text() -> None:
    kept, n = cl.get_president_turns_v3(_PAGE, "obama")
    assert kept == [
        "Thank you all. Clean energy is growing.",
        "We will cut emissions.",
        "Coal plants are closing. Alice Roe. Go ahead.\n\n"
        "Interior Secretary Jane Doe. Where's Jane? She runs our parks.",
    ]
    assert n["floor_notes"] == 1
    # v1 keeps the other speaker, the heading and the page text as presidential speech.
    v1, _ = cl.get_president_turns(_PAGE, "obama")
    assert any("We agree on solar" in t for t in v1)
    assert not any("About Search" in t or "Clean Energy Investment" in t for t in kept)


def test_president_turns_v3_need_evidence_for_a_label() -> None:
    doc = (
        "The President. Welcome to the White House.\n\n"
        "Prime Minister Ito. Our two nations share values on clean energy.\n\n"
        "Q. And trade?\n\n"
        "The President. We agree.\n"
    )
    # Without evidence the line is the president naming someone; the title names the guest.
    kept, _ = cl.get_president_turns_v3(doc, "biden")
    assert any("Our two nations" in t for t in kept)
    title = "20240101_news_conferences_the_presidents_news_conference_with_prime_minister_ito"
    kept, _ = cl.get_president_turns_v3(doc, "biden", title)
    assert kept == ["Welcome to the White House.", "We agree."]


def test_president_turns_v3_ignore_colon_words_that_start_sentences() -> None:
    doc = (
        "THE PRESIDENT: We love wind.\nRemember: we cut emissions.\nFEMA: 33 grants went out.\n"
        "WALLACE: And coal?\nTHE PRESIDENT: Coal is fine.\nWALLACE: Thanks.\n"
    )
    kept, _ = cl.get_president_turns_v3(doc, "trump_1")
    assert kept == [
        "We love wind.\nRemember: we cut emissions.\nFEMA: 33 grants went out.",
        "Coal is fine.",
    ]
    v1, _ = cl.get_president_turns(doc, "trump_1")
    assert v1 == ["We love wind.", "Coal is fine."]  # v1 drops speech after a colon word


def test_leftover_notes_gate_counts_what_v3_removes() -> None:
    import run_call_pilot as rcp

    clean = ["We cut emissions.", "Solar grew."]
    assert rcp.get_leftover_notes(clean, ["call", "presidential"]) == {}
    left = rcp.get_leftover_notes(
        ["Sales grew [ Laughter ] fast.", "Wind [CBS News] grew. About Search"],
        ["call", "presidential"],
    )
    assert left == {"stage_direction": 1, "square_bracket": 1, "page_text": 1}
