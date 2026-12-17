"""Tests for the call parsers of step P1 (``scripts/call_pilot/parsers.py``), on made-up text."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from call_pilot import parsers as ps  # noqa: E402

FLAT = (
    "﻿ Operator : Good morning and welcome. Jane Roe : Thanks. Solar sales rose. "
    "Max Doe : Margins held. Operator : We will now take questions. Our first question comes "
    "from Sam Poe with Big Bank. Sam Poe : What about gas prices? Jane Roe : They fell. "
    "Operator : Next question from Ann Lee. Ann Lee : And oil? Max Doe : Flat."
)


def test_flat_turns_get_sections_and_roles() -> None:
    turns = ps.get_flat_turns(FLAT)
    got = [(t["speaker"], t["role"], t["section"]) for t in turns]
    assert got == [
        ("Operator", "operator", "prepared"),
        ("Jane Roe", "management", "prepared"),
        ("Max Doe", "management", "prepared"),
        ("Operator", "operator", "qa"),
        ("Sam Poe", "analyst", "qa"),
        ("Jane Roe", "management", "qa"),
        ("Operator", "operator", "qa"),
        ("Ann Lee", "analyst", "qa"),
        ("Max Doe", "management", "qa"),
    ]
    assert [t["i"] for t in turns] == list(range(9))


def test_new_fool_layout_gets_roles_by_rule() -> None:
    text = (
        '{"datePublished":"x"}\nJane Roe:\nWelcome. Our emissions fell.\nOperator:\n'
        "We will now begin the question session. Our first question comes from Sam Poe.\n"
        "Sam Poe:\nHow fast is solar growing?\nJane Roe:\nQuickly.\n"
    )
    got = [(t["speaker"], t["role"], t["section"]) for t in ps.get_fool_turns(text)]
    assert got == [
        ("Jane Roe", "management", "prepared"),
        ("Operator", "operator", "qa"),
        ("Sam Poe", "analyst", "qa"),
        ("Jane Roe", "management", "qa"),
    ]


def test_legacy_fool_layout_takes_roles_from_titles() -> None:
    text = (
        "Contents:\nPrepared Remarks:\n\nOperator\nWelcome.\n\nJane Roe\n--\n"
        "Chief Executive Officer\n\nOur emissions fell.\nQuestions & Answers:\n\nOperator\n"
        "First question.\nSam Poe\n--\nBig Bank -- Analyst\n\nWhat about gas?\nJane Roe\n--\n"
        "Chief Executive Officer\n\nIt fell.\n\nCall participants:\nJane Roe\n--\n"
        "Chief Executive Officer\nSam Poe\n--\nBig Bank -- Analyst\n"
    )
    got = [(t["speaker"], t["role"], t["section"]) for t in ps.get_fool_turns(text)]
    assert got == [
        ("Operator", "operator", "prepared"),
        ("Jane Roe", "management", "prepared"),
        ("Operator", "operator", "qa"),
        ("Sam Poe", "analyst", "qa"),
        ("Jane Roe", "management", "qa"),
    ]


def test_name_keys_match_across_providers() -> None:
    assert ps.get_name_key("Joseph D. Vruwink") == ps.get_name_key("Joseph Vruwink") == "j vruwink"
    assert ps.get_name_key("Robert Smith Jr.") == "r smith"
    assert ps.get_name_key("Operator") == "operator"


def test_role_agreement_counts() -> None:
    ref = [
        {"speaker": "Jane Roe", "role": "management"},
        {"speaker": "Sam Poe", "role": "analyst"},
        {"speaker": "Operator", "role": "operator"},
    ]
    parsed = [
        {"speaker": "Jane Roe", "role": "management"},
        {"speaker": "Sam Poe", "role": "management"},
        {"speaker": "Operator", "role": "operator"},
        {"speaker": "Nobody Known", "role": "analyst"},
    ]
    a = ps.get_role_agreement(ref, parsed)
    assert a["compared"] == 2 and a["agree"] == 1
    assert a["ref_analyst"] == 1 and a["ref_analyst_agree"] == 0


def test_company_aliases_from_names() -> None:
    assert ps.get_company_aliases(["Dominion Energy, Inc."]) == ("dominion energy", "dominion")
    assert ps.get_company_aliases(["Deere & Company"]) == ("deere",)
    assert ps.get_company_aliases(["General Mills, Inc."]) == ("general mills",)
    assert ps.get_company_aliases(["Illinois Tool Works Inc."])[0] == "illinois tool works"


def test_call_check_plain_names_and_ticker() -> None:
    from call_pilot import pl_sets

    turns = [{"role": "management", "section": "prepared", "text": "x" * 100}] * 10
    content = "Welcome to the D.R. Horton call." + "x" * 1000
    off = pl_sets.get_call_check("k", "DHI", content, turns, ("d r horton",))
    on = pl_sets.get_call_check("k", "DHI", content, turns, ("dr horton",), plain=True)
    assert not off.name_in_opening and on.name_in_opening
    t = pl_sets.get_call_check(
        "k", "AEP", "Welcome to AEP's call." + "x" * 1000, turns, ("zzz",), "AEP"
    )
    assert t.name_in_opening
    lower = pl_sets.get_call_check("k", "GE", "the age of ge" + "x" * 1000, turns, ("zzz",), "GE")
    assert not lower.name_in_opening  # the ticker counts only in capitals
    assert pl_sets.get_plain("McDonald’s  Corp.") == "mcdonalds corp"
    assert pl_sets.get_plain("Mondelēz") == "mondelez"
    assert ps.get_company_aliases(["U.S. Bancorp"]) == ("us bancorp",)


def test_call_check_opening_can_start_after_metadata() -> None:
    from call_pilot import pl_sets

    turns = [{"role": "management", "section": "prepared", "text": "x" * 100}] * 10
    content = '{"meta": "' + "m" * 3000 + '"} Welcome to the Acme call.' + "x" * 1000
    assert not pl_sets.get_call_check("k", "A", content, turns, ("acme",)).name_in_opening
    at = content.find("Welcome")
    assert pl_sets.get_call_check(
        "k", "A", content, turns, ("acme",), opening_at=at
    ).name_in_opening
