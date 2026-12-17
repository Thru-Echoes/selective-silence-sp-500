"""Tests for the environmental vocabulary pilot (scripts/run_env_lexicon_pilot.py).

The matcher and the coverage count decide every number the pilot reports, so they are tested
on small inputs whose answers are known. The committed lists are checked against the list model,
and the committed GPT lists are matched against phrases they were written to find. Tests that
need the local passage table skip, with a reason, when it is absent.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from run_env_lexicon_pilot import (  # noqa: E402
    OUT,
    TermList,
    get_coverage,
    get_family_regex,
    get_list_terms,
    get_lists,
    get_match_frame,
    get_term_regex,
)


@pytest.mark.parametrize(
    ("term", "text", "expected"),
    [
        ("carbon", "Carbon emissions fell", True),
        ("net zero", "a net-zero target", True),
        ("sustainab*", "our Sustainability report", True),
        ("50 percent* electric", "50 percent electric by 2030", True),
        ("111(d)", "rules under 111(d) and", True),
        ("RIN*", "RINs prices rose", True),
        ("RIN*", "a ring road", False),
        ("EV", "EV/EBITDA multiple", True),
        ("EV", "every quarter", False),
        ("mercury", "mercury emissions", True),
        ("pfas | pfoa | pfos", "PFOA in drinking water", True),
        ("pfas | pfoa | pfos", "nothing here", False),
        ("(windmill* | wind turbine*) near/35 (kill* | bird*)", "the windmills kill all the birds", True),
        ("(windmill* | wind turbine*) near/3 (kill* | bird*)", "windmills are costly and later on we saw some birds", False),
        ("(coal | coal fired) near/15 (retir* | closure)", "we retired six gigawatts of coal", True),
        ("温室气体排放 | 净零排放", "直接温室气体排放总量", True),
        ("cleanup", "the clean-up crew", False),
    ],
)
def test_term_regex(term: str, text: str, expected: bool) -> None:
    """Each term form matches what it should and nothing else."""
    assert bool(get_term_regex(term).search(text)) is expected


def test_family_regex_keeps_each_case_rule() -> None:
    """In one alternation an acronym stays case-sensitive and a word stays case-insensitive."""
    rx = get_family_regex(["RIN*", "wildfire*"])
    assert rx.search("Wildfires spread")
    assert not rx.search("a ring")


def test_match_frame_matches_serial() -> None:
    """Parallel matching gives the same answer as matching one text at a time."""
    texts = pd.Series(["coal ash ponds", "pricing environment", "", "Net-zero by 2050"])
    pats = {"a": get_term_regex("coal ash").pattern, "b": get_term_regex("net zero").pattern}
    fm = get_match_frame(texts, pats, 2)
    assert fm["a"].tolist() == [True, False, False, False]
    assert fm["b"].tolist() == [False, False, False, True]


def test_coverage_counts() -> None:
    """Coverage counts current routes, the new list, new-only hits and the union per cell."""
    p = pd.DataFrame({
        "group": ["calls_prepared"] * 4, "term": ["obama"] * 4, "year": [2014] * 4,
        "kw": [True, False, False, False], "route": ["keyword", "wider_energy", "no_route", "no_route"],
    })
    hit = pd.Series([True, False, True, False])
    row = get_coverage(p, hit).iloc[0]
    assert (row.passages, row.current_keyword, row.current_candidates) == (4, 1, 2)
    assert (row.new_list, row.new_only, row.union) == (2, 1, 3)
    assert row.share_new_only == 0.25


def test_committed_lists_are_valid() -> None:
    """Every committed list loads under the list model and has terms."""
    paths = sorted((OUT / "lists").glob("*.json"))
    assert len(paths) >= 4
    for name, lst in get_lists(paths).items():
        assert isinstance(lst, TermList), name
        assert get_list_terms(lst), name


def test_gpt_terms_match_their_own_wording() -> None:
    """A sample of GPT list terms written as expressions match a phrase they name."""
    lists = get_lists(sorted((OUT / "lists").glob("gpt_*.json")))
    terms = {t for lst in lists.values() for t in get_list_terms(lst)}
    probes = {
        "pfas | pfoa | pfos | forever chemicals": "forever chemicals",
        "produced water | flowback water | saltwater gathering | salt water disposal | saltwater disposal | swd wells": "salt water disposal",
    }
    for term, phrase in probes.items():
        if term in terms:
            assert get_term_regex(term).search(phrase), term


@pytest.mark.skipif(not os.environ.get("REAP_DATA") or not (Path(os.environ.get("REAP_DATA", "")) / "case3_rebuild" / "table" / "passages.parquet").exists(),
                    reason="needs the local case-3 passage table under $REAP_DATA")
def test_known_passage_is_found() -> None:
    """A wording from the pilot sample (coal ash closure) is found in the real table."""
    p = pd.read_parquet(Path(os.environ["REAP_DATA"]) / "case3_rebuild" / "table" / "passages.parquet", columns=["text"])
    sample = p.text.head(200000)
    assert sample.str.contains(get_term_regex("coal ash")).sum() > 0
