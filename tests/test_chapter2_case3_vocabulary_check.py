"""Tests of the comparison of the lists that steered the sampling of passages with the terms
other studies use (scripts/get_chapter2_case3_vocabulary_check.py): each function on a made-up
case, and every committed table against the saved sample, its codes, the saved draw, and a
second computation written here."""

from __future__ import annotations

import hashlib
import json
import re
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import get_chapter2_case3_vocabulary_check as vc  # noqa: E402

OUT = vc.OUT
FLOOR = REPO / "results/corporate_presidential/env_coding/floor"


def _read(name: str) -> pd.DataFrame:
    return pd.read_csv(OUT / name, keep_default_na=False)


def _col(frame: pd.DataFrame, name: str) -> np.ndarray:
    return frame[name].to_numpy()


def _rows(frame: pd.DataFrame, **where: object) -> pd.DataFrame:
    keep = np.ones(len(frame), bool)
    for column, value in where.items():
        keep &= frame[column].to_numpy() == value
    return pd.DataFrame(frame.loc[keep]).reset_index(drop=True)


def _one(frame: pd.DataFrame, column: str, **where: object) -> float:
    rows = _rows(frame, **where)
    assert len(rows) == 1, where
    return float(_col(rows, column)[0])


def _sample() -> pd.DataFrame:
    """The saved sample with its codes, read here without the script's loader."""
    sample = pd.read_csv(FLOOR / "sample_ids.csv")
    codes = pd.read_csv(FLOOR / "codes.csv")
    return pd.DataFrame(sample.merge(codes, on="id", validate="one_to_one"))


# ---------------------------------------------------------------- functions on made-up cases

PATTERN_CASES: list[tuple[str, bool, list[str], list[str]]] = [
    ("net-zero", False, ["net zero by 2050", "Net-Zero"], ["internet zero", "net of zero"]),
    ("greenhouse gas(es)", False, ["greenhouse gases", "Greenhouse gas"], ["greenhouse gasoline"]),
    (
        "physical (climate) risk",
        False,
        ["physical risk", "physical climate risks"],
        ["physical and risk"],
    ),
    (
        "greenhouse gas (GHG) emissions",
        False,
        ["greenhouse gas (GHG) emissions", "greenhouse gas emissions"],
        [],
    ),
    ("environmental, social, and governance", False, ["environmental, social and governance"], []),
    ("Climate Change & Carbon Emissions", False, ["climate change and carbon emissions"], []),
    ("1.5°C", False, ["limit warming to 1.5°C", "1.5 °C"], ["11.5°C", "1.5 C"]),
    ("ESG", False, ["our ESG report"], ["esg", "ESGs"]),
    ("tcfd", False, ["the TCFD framework"], []),
    ("sustainability goals", False, ["sustainability goals"], ["sustainability goal"]),
    ("transition risk", False, ["transition risks"], ["transition risked"]),
    ("global warm", True, ["global warming", "globally warmer"], ["global swarm"]),
    ("unite nation", True, ["the United Nations"], ["a unit of the nation's"]),
    ("help state", True, ["helping the states"], ["help with the status"]),
    ("battery power", True, ["batteries power", "battery-powered"], ["battered power"]),
    (
        "charge station",
        True,
        ["charging stations", "charge at the station"],
        ["charge at one of four other stations"],
    ),
    (
        "energy efficient",
        True,
        ["energy-efficient", "energies efficiently"],
        ["energy is not efficient"],
    ),
]


def test_term_patterns_find_the_term_as_printed_and_its_plain_variants() -> None:
    for term, reduced, yes, no in PATTERN_CASES:
        rx = re.compile(vc.get_term_pattern(term, reduced))
        for text in yes:
            assert rx.search(text), (term, text)
        for text in no:
            assert not rx.search(text), (term, text)
    with pytest.raises(ValueError):
        vc.get_term_pattern("  ", False)


def test_needles_never_skip_a_passage_that_the_pattern_finds() -> None:
    for term, reduced, yes, _ in PATTERN_CASES:
        needles, cased = vc.get_needles(term, reduced)
        for text in yes:
            pool = text if cased else text.lower()
            assert all(n in pool for n in needles), (term, text)


def test_every_outside_term_is_found_in_its_own_wording() -> None:
    terms = vc.get_outside_terms()
    assert len(terms) == 329 and len(set(_col(terms, "term").tolist())) == 300
    assert len({str(t).lower() for t in _col(terms, "term")}) == 297
    assert len(set(_col(terms, "source").tolist())) == 11
    assert len(set(_col(terms, "outside_list").tolist())) == 26
    assert _col(terms, "row").tolist() == list(range(1, 330))
    assert int(_col(terms, "reduced").sum()) == 118
    for term, reduced, pattern in zip(
        _col(terms, "term"), _col(terms, "reduced"), _col(terms, "pattern")
    ):
        plain = re.sub(r"[()]", "", term)
        assert re.search(pattern, plain), term
        needles, cased = vc.get_needles(term, bool(reduced))
        pool = plain if cased else plain.lower()
        assert needles and all(n in pool for n in needles), term


def test_outside_terms_stop_on_a_missing_column(tmp_path: Path) -> None:
    bad = tmp_path / "terms.csv"
    pd.DataFrame({"term": ["net zero"], "list": ["a"]}).to_csv(bad, index=False)
    with pytest.raises(ValueError):
        vc.get_outside_terms(bad)


def test_how_found_puts_every_passage_in_one_way() -> None:
    four = np.array([1, 1, 1, 0, 0, 0], bool)
    earlier = np.array([1, 0, 0, 1, 0, 0], bool)
    routed = np.array([1, 0, 1, 1, 1, 0], bool)
    assert vc.get_how_found(four, earlier, routed).tolist() == vc.WAYS
    with pytest.raises(ValueError):
        vc.get_how_found(np.array([False]), np.array([True]), np.array([False]))


def test_upper_bound_of_none_in_n_is_the_exact_binomial_bound() -> None:
    assert vc.get_upper_bound(0, 736) == pytest.approx(1 - 0.05 ** (1 / 736), abs=1e-12)
    assert vc.get_upper_bound(5, 5) == 1.0
    assert vc.get_upper_bound(0, 10) < vc.get_upper_bound(1, 10) < vc.get_upper_bound(2, 10)
    with pytest.raises(ValueError):
        vc.get_upper_bound(0, 0)


def test_weighted_interval_resamples_whole_documents() -> None:
    num = np.array([1.0, 0.0, 2.0, 0.0, 1.0, 1.0])
    den = np.array([2.0, 2.0, 4.0, 4.0, 1.0, 1.0])
    doc = np.array(["a", "a", "b", "b", "c", "c"])
    share, low, high = vc.get_weighted_interval(num, den, doc, seed=3, resamples=500)
    assert share == pytest.approx(5 / 14)
    assert low <= share <= high
    # A document is drawn whole: with one document every draw is that document.
    one = vc.get_weighted_interval(num[:2], den[:2], doc[:2], seed=3, resamples=50)
    assert one == (0.25, 0.25, 0.25)
    assert vc.get_weighted_interval(num, den, doc, 3, 500) == (share, low, high)
    with pytest.raises(ValueError):
        vc.get_weighted_interval(num, np.zeros(6), doc, seed=3)


def test_term_table_on_a_small_case() -> None:
    terms = pd.DataFrame(
        {
            "row": [1, 2, 3],
            "term": ["net zero", "pass house", "nature positive"],
            "list": ["a", "b", "a"],
            "kind": ["word list term"] * 3,
            "source": ["S (2026)"] * 3,
            "reduced": [False, True, False],
            "pattern": ["p1", "p2", "p3"],
            "outside_list": ["S: a", "S: b", "S: a"],
        }
    )
    zeros = {c: [0, 0, 0] for c in vc.LIST_COLUMNS}
    counts = pd.DataFrame(
        {
            "row": [1, 1, 2],
            "part": ["calls", "reports", "calls"],
            "term": ["biden"] * 3,
            "passages": [4, 6, 5],
            "found": [4, 6, 2],
            "four_lists": [4, 5, 1],
            **zeros,
        }
    )
    coded = pd.DataFrame(
        {
            "outside_rows": ["1", "1;2", "2", ""],
            "environmental": [True, False, True, True],
            "matched": [True, True, False, False],
        }
    )
    t = vc.get_term_table(terms, counts, coded, ["first_keyword_list", "", ""])
    assert _col(t, "reading").tolist() == [vc.READINGS[1], vc.READINGS[2], vc.READINGS[0]]
    assert _col(t, "passages").tolist() == [10, 5, 0] and _col(t, "nothing_found").tolist() == [
        0,
        3,
        0,
    ]
    assert _col(t, "calls").tolist() == [4, 5, 0] and _col(t, "reports").tolist() == [6, 0, 0]
    assert _col(t, "sampled").tolist() == [2, 2, 0] and _col(t, "coded_environmental").tolist() == [
        1,
        1,
        0,
    ]
    assert _col(t, "nothing_found_coded_environmental").tolist() == [0, 1, 0]
    assert _col(t, "on_a_list_as_printed").tolist() == [
        "first_keyword_list",
        vc.REDUCED_NOTE,
        "none",
    ]


def test_lists_matching_names_the_lists_that_find_a_wording() -> None:
    matchers = vc.get_matchers(vc.lex.get_lists(sorted(vc.LISTS.glob("*.json"))))
    assert list(matchers) == list(vc.FOUR_LISTS.values())
    found = vc.get_lists_matching("our net zero target", matchers).split("; ")
    assert "first_keyword_list" in found and "list_from_knowledge_1" in found
    assert "wider_list" in vc.get_lists_matching("sustainability", matchers).split("; ")
    assert vc.get_lists_matching("the quarterly dividend", matchers) == ""


def test_eligible_table_on_a_small_case() -> None:
    coded = pd.DataFrame({"id": ["a", "b", "c"], "way": [vc.WAYS[0], vc.NOTHING, vc.WAYS[0]]})
    voted = pd.DataFrame(
        {
            "id": ["a", "b", "c"],
            "source": ["calls", "reports", "reports"],
            "passes": [True, True, False],
        }
    )
    t = vc.get_eligible_table(coded, voted)
    assert len(t) == 2 * len(vc.WAYS)
    assert _one(t, "eligible", source="reports", found_by=vc.NOTHING) == 1
    assert _one(t, "projected", source="reports", found_by=vc.WAYS[0]) == 0
    assert _one(t, "projected", source="calls", found_by=vc.WAYS[0]) == 1
    with pytest.raises(ValueError):
        vc.get_eligible_table(
            coded, pd.DataFrame({"id": ["z"], "source": ["calls"], "passes": [True]})
        )


def test_reference_table_on_a_small_case() -> None:
    coded = pd.DataFrame({"id": ["a", "b"], "way": [vc.WAYS[1], vc.NOTHING]})
    units = pd.DataFrame({"id": ["a", "b"], "group": ["pres_speech", "pres_speech"]})
    t = vc.get_reference_table(coded, units)
    assert len(t) == len(vc.WAYS) and int(_col(t, "units").sum()) == 2
    assert _one(t, "units", group="pres_speech", found_by=vc.NOTHING) == 1
    with pytest.raises(ValueError):
        vc.get_reference_table(coded, pd.DataFrame({"id": ["z"], "group": ["pres_written"]}))


def test_change_table_compares_the_same_companies_in_two_terms() -> None:
    terms = pd.DataFrame({"outside_list": ["S: a"], "term": ["net zero"], "row": [1]})
    rows = []
    for part in vc.COMPANY_PARTS:
        for k, term in enumerate(vc.TERMS):
            for owner, with_term in (("acme", 10 + 10 * k), ("clientco", 20)):
                rows.append(
                    {
                        "parent": f"{part}-{owner}-{term}",
                        "part": part,
                        "owner": owner,
                        "term": term,
                        "doc_p": 0.5,
                        "passages": 100,
                        "S: a": with_term,
                    }
                )
            # A company seen in one term only is left out of every comparison.
            rows.append(
                {
                    "parent": f"{part}-once-{term}-{k}",
                    "part": part,
                    "owner": f"once-{term}",
                    "term": term,
                    "doc_p": 1.0,
                    "passages": 100,
                    "S: a": 100,
                }
            )
    docs = pd.DataFrame(rows)
    t = vc.get_change_table(terms, docs, seed=5)
    assert len(t) == len(vc.COMPANY_PARTS) * (len(vc.TERMS) - 1)
    assert set(_col(t, "companies_in_both_terms").tolist()) == {2}
    first = _rows(t, part="calls", from_term="obama", to_term="trump_1")
    assert _one(first, "share_from") == pytest.approx(0.15) and _one(
        first, "share_to"
    ) == pytest.approx(0.20)
    assert _one(first, "change") == pytest.approx(0.05)
    assert _one(first, "lo95") <= 0.05 <= _one(first, "hi95")
    assert vc.get_change_table(terms, docs, seed=5).equals(t)
    alone = pd.DataFrame(docs.loc[[o.startswith("once") for o in _col(docs, "owner")]])
    with pytest.raises(ValueError):
        vc.get_change_table(terms, alone, seed=5)


# ------------------------------------------------- committed files against the saved draw


def test_flags_of_the_sampled_passages_reproduce_the_saved_draw() -> None:
    flags = _read(vc.SAMPLED_FLAGS)
    m = pd.DataFrame(_sample().merge(flags, on="id", validate="one_to_one"))
    assert len(m) == len(flags) == 83402
    four = np.logical_or.reduce([_col(m, c).astype(bool) for c in vc.FOUR_LISTS.values()])
    route = _col(m, "route")
    kw, wide, other = (_col(m, c).astype(bool) for c in vc.EARLIER_LISTS.values())
    # Found in the draw means a route in the passage table or one of the four lists.
    assert np.array_equal((route != "no_route") | four, _col(m, "matched").astype(bool))
    # The route names the first earlier list that matched, in the order keyword list, wider
    # list, next to a keyword match, other-environment list.
    assert np.array_equal(route == "keyword", kw)
    assert np.array_equal(np.isin(route, ["wider_energy", "wider_other"]), wide & ~kw)
    assert not (
        other & ~kw & ~wide & ~np.isin(route, ["other_environment", "next_to_a_match"])
    ).any()
    assert not ((route == "other_environment") & ~other).any()
    assert not ((route == "no_route") & (kw | wide | other)).any()
    coded = vc.get_coded()
    assert len(coded) == 83402 and set(_col(coded, "way").tolist()) == set(vc.WAYS)
    assert np.array_equal(_col(coded, "way") == vc.NOTHING, ~_col(coded, "matched").astype(bool))


def test_document_counts_reproduce_the_saved_draw() -> None:
    docs = _read(vc.DOCUMENT_COUNTS)
    saved = pd.read_csv(FLOOR / "documents.csv")
    assert len(docs) == len(saved) == 7772
    assert _col(docs, "parent").tolist() == _col(saved, "parent").tolist()
    assert np.array_equal(_col(docs, "doc_p").astype(float), _col(saved, "doc_p").astype(float))
    frame = pd.read_csv(FLOOR / "frame_selected_documents.csv")
    assert len(frame) == 16 and int(_col(frame, "passages").sum()) == 353416
    for r in frame.to_dict("records"):
        cell = _rows(docs, part=r["part"], term=r["term"])
        assert int(_col(cell, "passages").astype(int).sum()) == r["passages"], r
        assert int(_col(cell, "found").astype(int).sum()) == r["matched"], r
    ways = np.column_stack([_col(docs, w).astype(int) for w in vc.WAYS])
    assert np.array_equal(ways.sum(axis=1), _col(docs, "passages").astype(int))
    nothing = _col(docs, vc.NOTHING).astype(int)
    assert np.array_equal(
        _col(docs, "passages").astype(int) - nothing, _col(docs, "found").astype(int)
    )
    for key in dict.fromkeys(_col(vc.get_outside_terms(), "outside_list").tolist()):
        with_term = _col(docs, key).astype(int)
        found = _col(docs, key + vc.FOUND_SUFFIX).astype(int)
        assert (found <= with_term).all() and (
            with_term <= _col(docs, "passages").astype(int)
        ).all()


def _sampled_counts(found_only: bool) -> dict[tuple[int, str, str], int]:
    """Sampled passages that contain each outside term, by term row, source and presidential
    term, counted here from the flags of the sampled passages."""
    coded = vc.get_coded()
    keep = _col(coded, "matched").astype(bool) if found_only else np.ones(len(coded), bool)
    out: dict[tuple[int, str, str], int] = {}
    cells = zip(vc.get_rows_of_passages(coded), _col(coded, "part"), _col(coded, "term"), keep)
    for rows, part, term, use in cells:
        if use:
            for r in rows:
                out[(r, part, term)] = out.get((r, part, term), 0) + 1
    return out


def test_term_counts_agree_with_the_sampled_passages() -> None:
    counts = _read(vc.TERM_COUNTS)
    assert not counts.duplicated(["row", "part", "term"]).any()
    passages = dict(
        zip(
            zip(_col(counts, "row"), _col(counts, "part"), _col(counts, "term")),
            _col(counts, "passages"),
        )
    )
    found = dict(zip(passages, _col(counts, "found")))
    assert all(found[k] <= passages[k] for k in passages)
    for c in ["four_lists", *vc.LIST_COLUMNS]:
        assert (_col(counts, c) <= _col(counts, "found")).all(), c
    lists = np.column_stack([_col(counts, c) for c in vc.FOUR_LISTS.values()])
    assert (lists.max(axis=1) <= _col(counts, "four_lists")).all()
    assert (_col(counts, "four_lists") <= lists.sum(axis=1)).all()
    sampled_found, sampled = _sampled_counts(True), _sampled_counts(False)
    # Every found passage of a call or a presidential document was taken into the sample, so
    # the found passages with a term counted in the documents are the sampled ones.
    whole = ("calls", "pres_speech", "pres_written")
    for key, n in found.items():
        if key[1] in whole:
            assert sampled_found.get(key, 0) == n, key
    assert all(k in found for k in sampled_found if k[1] in whole)
    # Nowhere can the sample hold more passages with a term than the documents do.
    for key, n in sampled.items():
        assert n <= passages[key], key
        assert n - sampled_found.get(key, 0) <= passages[key] - found[key], key
    # In reports a fifth of the found passages was taken: the sampled count stays within five
    # standard deviations of a fifth of the count in the documents.
    for key, n in found.items():
        if key[1] == "reports":
            assert abs(sampled_found.get(key, 0) - 0.2 * n) <= 5 * np.sqrt(0.16 * n) + 1, key


def test_tables_are_regenerated_from_the_committed_files(tmp_path: Path) -> None:
    terms = vc.get_outside_terms()
    counts = pd.read_csv(OUT / vc.TERM_COUNTS)
    docs = pd.read_csv(OUT / vc.DOCUMENT_COUNTS)
    coded = vc.get_coded()
    matchers = vc.get_matchers(vc.lex.get_lists(sorted(vc.LISTS.glob("*.json"))))
    on_a_list = [vc.get_lists_matching(t, matchers) for t in _col(terms, "term").tolist()]
    seed = json.loads(vc.SEED_MANIFEST.read_text())["seeds"][vc.SEED_POSITION]
    again = {
        vc.TERM_TABLE: vc.get_term_table(terms, counts, coded, on_a_list),
        vc.TERM_CELLS: vc.get_term_cell_table(terms, counts, coded, docs),
        vc.NOTHING_FOUND: vc.get_nothing_found_table(coded, docs),
        vc.ENV_NOTHING_FOUND: vc.get_environmental_nothing_found(coded, terms),
        vc.HOW_FOUND: vc.get_how_found_table(coded, docs),
        vc.OUTSIDE_LISTS: vc.get_outside_list_table(terms, coded, docs, seed),
        vc.OUTSIDE_LIST_CHANGES: vc.get_change_table(terms, docs, seed),
        vc.ELIGIBLE_BY_WAY: vc.get_eligible_table(coded, pd.read_csv(vc.ELIGIBLE)),
        vc.REFERENCE_BY_WAY: vc.get_reference_table(coded, pd.read_csv(vc.REFERENCE)),
        vc.TWO_READERS: vc.get_two_reader_table(
            pd.read_csv(vc.CHECK_SAMPLE), pd.read_csv(vc.CODES), pd.read_csv(vc.CHECK_SECOND_READER)
        ),
    }
    for name, frame in again.items():
        frame.to_csv(tmp_path / name, index=False)
        assert (tmp_path / name).read_bytes() == (OUT / name).read_bytes(), name


# ------------------------------------------ committed tables against counts made here


def test_nothing_found_agrees_with_a_count_made_here() -> None:
    s, t, docs = _sample(), _read(vc.NOTHING_FOUND), _read(vc.DOCUMENT_COUNTS)
    assert len(t) == len(vc.PARTS) * (len(vc.TERMS) + 1)
    missed, env = ~_col(s, "matched").astype(bool), _col(s, "environmental").astype(bool)
    weight = 1 / _col(s, "incl_p").astype(float)
    for part in vc.PARTS:
        for term in [*vc.TERMS, vc.ALL_TERMS]:
            key = {"part": part, "term": term}
            here = (_col(s, "part") == part) & ((_col(s, "term") == term) | (term == vc.ALL_TERMS))
            n, k = int((here & missed).sum()), int((here & missed & env).sum())
            assert _one(t, "nothing_found_sampled", **key) == n
            assert _one(t, "coded_environmental", **key) == k
            assert _one(t, "environmental_sampled", **key) == int((here & env).sum())
            assert _one(t, "environmental_rate", **key) == pytest.approx(k / n, abs=6e-6)
            upper = vc.get_upper_bound(k, n)
            assert _one(t, "environmental_rate_upper95", **key) == pytest.approx(upper, abs=6e-6)
            share = weight[here & env & missed].sum() / weight[here & env].sum()
            got = _one(t, "share_of_environmental_passages_nothing_found", **key)
            assert got == pytest.approx(share, abs=6e-6)
            d = (
                _rows(docs, part=part)
                if term == vc.ALL_TERMS
                else _rows(docs, part=part, term=term)
            )
            w = 1 / _col(d, "doc_p").astype(float)
            passages, nothing = _col(d, "passages").astype(float), _col(d, vc.NOTHING).astype(float)
            of_all = float((w * nothing).sum() / (w * passages).sum())
            assert _one(t, "nothing_found_share_of_all_passages", **key) == pytest.approx(
                of_all, abs=6e-6
            )
            assert _one(t, "documents", **key) == len(d)
            assert _one(t, "passages", **key) == passages.sum()
            assert _one(t, "nothing_found", **key) == nothing.sum()
            assert _one(t, "points_of_all_passages", **key) == pytest.approx(
                100 * of_all * k / n, abs=6e-4
            )
            assert _one(t, "points_of_all_passages_upper95", **key) == pytest.approx(
                100 * of_all * upper, abs=6e-4
            )
    # The counts the text quotes.
    quoted = {
        "calls": (3525, 2),
        "reports": (1625, 28),
        "pres_speech": (2648, 11),
        "pres_written": (339, 5),
    }
    for part, (n, k) in quoted.items():
        assert _one(t, "nothing_found_sampled", part=part, term=vc.ALL_TERMS) == n
        assert _one(t, "coded_environmental", part=part, term=vc.ALL_TERMS) == k
    assert sum(n for n, _ in quoted.values()) == 8137 and sum(k for _, k in quoted.values()) == 46
    by_term = [_one(t, "nothing_found_sampled", part="calls", term=x) for x in vc.TERMS]
    assert by_term == [1037, 963, 789, 736]
    assert [_one(t, "coded_environmental", part="calls", term=x) for x in vc.TERMS] == [0, 1, 1, 0]
    last = _one(t, "environmental_rate_upper95", part="calls", term="trump_2")
    assert last == pytest.approx(1 - 0.05 ** (1 / 736), abs=6e-6)


def test_how_found_counts_every_passage_once() -> None:
    h, s = _read(vc.HOW_FOUND), _sample()
    assert len(h) == (len(vc.PARTS) + 1) * len(vc.WAYS)
    env = _col(s, "environmental").astype(bool)
    total = _rows(h, part=vc.ALL_SOURCES)
    assert int(_col(total, "passages").sum()) == 353416
    assert int(_col(total, "sampled").sum()) == 83402
    assert int(_col(total, "coded_environmental").sum()) == int(env.sum()) == 22137
    assert _one(total, "sampled", found_by=vc.NOTHING) == 8137
    assert _one(total, "coded_environmental", found_by=vc.NOTHING) == 46
    # Found by one of the four lists and by nothing else: counted here from the saved sample.
    only = _col(s, "matched").astype(bool) & (_col(s, "route") == "no_route")
    assert _one(total, "sampled", found_by=vc.WAYS[1]) == int(only.sum()) == 12786
    assert _one(total, "coded_environmental", found_by=vc.WAYS[1]) == int((only & env).sum()) == 396
    for part in [*vc.PARTS, vc.ALL_SOURCES]:
        rows = _rows(h, part=part)
        assert float(_col(rows, "share_of_passages").sum()) == pytest.approx(1, abs=5e-5)
        assert float(_col(rows, "share_of_environmental_passages").sum()) == pytest.approx(
            1, abs=5e-5
        )
    for w in vc.WAYS:
        for column in ("passages", "sampled", "coded_environmental"):
            parts = sum(_one(h, column, part=part, found_by=w) for part in vc.PARTS)
            assert parts == _one(total, column, found_by=w), (w, column)


def test_environmental_passages_nothing_found_are_those_of_the_sample() -> None:
    e, s = _read(vc.ENV_NOTHING_FOUND), _sample()
    want = ~_col(s, "matched").astype(bool) & _col(s, "environmental").astype(bool)
    assert sorted(_col(e, "id").tolist()) == sorted(_col(s, "id")[want].tolist()) and len(e) == 46
    assert list(e.columns) == ["id", "part", "term", "year", "subtopics", "outside_terms"]
    known = set(_col(vc.get_outside_terms(), "term").tolist())
    for words in _col(e, "outside_terms").tolist():
        assert all(w in known for w in words.split("; ") if w)


def test_term_table_lists_every_outside_term_once() -> None:
    t, terms = _read(vc.TERM_TABLE), vc.get_outside_terms()
    assert _col(t, "row").tolist() == list(range(1, 330))
    assert _col(t, "term").tolist() == _col(terms, "term").tolist()
    assert set(_col(t, "reading").tolist()) <= set(vc.READINGS)
    by_part = np.column_stack([_col(t, part) for part in vc.PARTS]).sum(axis=1)
    assert np.array_equal(by_part, _col(t, "passages"))
    assert np.array_equal(_col(t, "found") + _col(t, "nothing_found"), _col(t, "passages"))
    assert (_col(t, "nothing_found_sampled") <= _col(t, "nothing_found")).all()
    assert (_col(t, "coded_environmental") <= _col(t, "sampled")).all()
    assert (_col(t, "nothing_found_coded_environmental") <= _col(t, "nothing_found_sampled")).all()
    assert int((_col(t, "on_a_list_as_printed") == vc.REDUCED_NOTE).sum()) == 118
    reading = _col(t, "reading")
    assert np.array_equal(reading == vc.READINGS[0], _col(t, "passages") == 0)
    assert np.array_equal(reading == vc.READINGS[2], _col(t, "nothing_found") > 0)
    # A wording that two sources share has one pattern and therefore one set of counts.
    numbers = ["passages", "found", "sampled", "coded_environmental", *vc.LIST_COLUMNS]
    seen: dict[str, list[int]] = {}
    for pattern, values in zip(_col(t, "pattern"), t[numbers].to_numpy().tolist()):
        assert seen.setdefault(pattern, values) == values, pattern


def test_outside_list_table_agrees_with_a_share_made_here() -> None:
    o, docs = _read(vc.OUTSIDE_LISTS), _read(vc.DOCUMENT_COUNTS)
    keys = list(dict.fromkeys(_col(vc.get_outside_terms(), "outside_list").tolist()))
    assert len(o) == len(keys) * len(vc.PARTS) * len(vc.TERMS) and len(keys) == 26
    share = _col(o, "share_of_all_passages").astype(float)
    assert (_col(o, "lo95").astype(float) <= share + 1e-9).all()
    assert (share <= _col(o, "hi95").astype(float) + 1e-9).all()
    assert (_col(o, "found") <= _col(o, "passages_with_a_term")).all()
    assert (_col(o, "coded_environmental") <= _col(o, "sampled")).all()
    for key in keys:
        for part in vc.PARTS:
            for term in vc.TERMS:
                d = _rows(docs, part=part, term=term)
                w = 1 / _col(d, "doc_p").astype(float)
                made = float(
                    (w * _col(d, key).astype(float)).sum()
                    / (w * _col(d, "passages").astype(float)).sum()
                )
                where = {"outside_list": key, "part": part, "term": term}
                assert _one(o, "share_of_all_passages", **where) == pytest.approx(made, abs=6e-6)
                assert _one(o, "passages_with_a_term", **where) == _col(d, key).astype(int).sum()
    # The share coded environmental, made here for every cell from the flags of the sample.
    coded, terms = vc.get_coded(), vc.get_outside_terms()
    key_of = dict(zip(_col(terms, "row").tolist(), _col(terms, "outside_list").tolist()))
    lists_of = [{key_of[r] for r in rows} for rows in vc.get_rows_of_passages(coded)]
    env, weight = _col(coded, "environmental").astype(float), _col(coded, "weight").astype(float)
    part_of, term_of = _col(coded, "part"), _col(coded, "term")
    for r in o.to_dict("records"):
        has = np.array([r["outside_list"] in found for found in lists_of])
        here = has & (part_of == r["part"]) & (term_of == r["term"])
        assert int(here.sum()) == r["sampled"]
        if r["sampled"]:
            made = float((weight * env)[here].sum() / weight[here].sum())
            assert float(r["share_coded_environmental"]) == pytest.approx(made, abs=6e-6)


def test_changes_among_the_same_companies_agree_with_shares_made_here() -> None:
    c, docs = _read(vc.OUTSIDE_LIST_CHANGES), _read(vc.DOCUMENT_COUNTS)
    keys = list(dict.fromkeys(_col(vc.get_outside_terms(), "outside_list").tolist()))
    assert len(c) == len(keys) * len(vc.COMPANY_PARTS) * (len(vc.TERMS) - 1)
    change = _col(c, "share_to").astype(float) - _col(c, "share_from").astype(float)
    assert np.allclose(_col(c, "change").astype(float), change, atol=2e-5)
    assert (_col(c, "lo95").astype(float) <= _col(c, "hi95").astype(float)).all()
    for r in c.to_dict("records"):
        if not r["outside_list"].startswith("Bochkay"):
            continue
        a = _rows(docs, part=r["part"], term=r["from_term"])
        b = _rows(docs, part=r["part"], term=r["to_term"])
        both = set(_col(a, "owner").tolist()) & set(_col(b, "owner").tolist())
        assert len(both) == r["companies_in_both_terms"]
        made = []
        for frame in (a, b):
            keep = np.array([o in both for o in _col(frame, "owner")])
            w = 1 / _col(frame, "doc_p").astype(float)[keep]
            with_term = _col(frame, r["outside_list"]).astype(float)[keep]
            made.append(
                float(
                    (w * with_term).sum() / (w * _col(frame, "passages").astype(float)[keep]).sum()
                )
            )
        assert float(r["share_from"]) == pytest.approx(made[0], abs=6e-6)
        assert float(r["share_to"]) == pytest.approx(made[1], abs=6e-6)
        assert float(r["change"]) == pytest.approx(made[1] - made[0], abs=6e-6)


def test_passages_on_the_map_by_how_found_agree_with_counts_made_here() -> None:
    e, s = _read(vc.ELIGIBLE_BY_WAY), _sample()
    voted = pd.read_csv(vc.ELIGIBLE)
    m = pd.DataFrame(voted.merge(s[["id", "matched"]], on="id", validate="one_to_one"))
    assert len(m) == len(voted) == 14847
    for source, eligible, projected in (("calls", 1713, 1365), ("reports", 13134, 9853)):
        rows = _rows(e, source=source)
        assert int(_col(rows, "eligible").sum()) == eligible
        assert int(_col(rows, "projected").sum()) == projected
        here = (_col(m, "source") == source) & ~_col(m, "matched").astype(bool)
        assert _one(rows, "eligible", found_by=vc.NOTHING) == int(here.sum())
        assert _one(rows, "projected", found_by=vc.NOTHING) == int(
            (here & _col(m, "passes").astype(bool)).sum()
        )
    assert _one(e, "eligible", source="calls", found_by=vc.NOTHING) == 0
    assert _one(e, "eligible", source="reports", found_by=vc.NOTHING) == 5
    assert _one(e, "projected", source="reports", found_by=vc.NOTHING) == 3
    r = _read(vc.REFERENCE_BY_WAY)
    units = pd.DataFrame(
        pd.read_csv(vc.REFERENCE).merge(s[["id", "matched"]], on="id", validate="one_to_one")
    )
    assert int(_col(r, "units").sum()) == len(units) == 2174
    assert int(_col(_rows(r, group="pres_speech"), "units").sum()) == 1459
    assert int(_col(_rows(r, group="pres_written"), "units").sum()) == 715
    assert (
        int(_col(_rows(r, found_by=vc.NOTHING), "units").sum())
        == int((~_col(units, "matched").astype(bool)).sum())
        == 2
    )


def test_two_readers_on_passages_nothing_found_agree_with_a_count_made_here() -> None:
    t = _read(vc.TWO_READERS)
    check = pd.read_csv(vc.CHECK_SAMPLE)
    first = pd.read_csv(vc.CODES)[["id", "environmental"]]
    second = pd.read_csv(vc.CHECK_SECOND_READER)[["id", "environmental"]]
    m = pd.DataFrame(check.merge(first, on="id", validate="one_to_one"))
    m = pd.DataFrame(
        m.merge(second, on="id", suffixes=("_first", "_second"), validate="one_to_one")
    )
    assert len(m) == len(check) == 2000
    missed = ~_col(m, "matched").astype(bool)
    one, two = (
        _col(m, "environmental_first").astype(bool),
        _col(m, "environmental_second").astype(bool),
    )
    for part in vc.PARTS:
        here = missed & (_col(m, "part") == part)
        assert _one(t, "passages_nothing_found_checked", part=part) == int(here.sum()) == 100
        assert _one(t, "environmental_first_reader", part=part) == int((here & one).sum())
        assert _one(t, "environmental_second_reader", part=part) == int((here & two).sum())
        assert _one(t, "environmental_both_readers", part=part) == int((here & one & two).sum())
    total = {c: _one(t, c, part=vc.ALL_SOURCES) for c in t.columns if c != "part"}
    assert list(total.values()) == [400, 4, 8, 4]
    assert _one(t, "environmental_second_reader", part="calls") == 0
    assert _one(t, "environmental_second_reader", part="reports") == 5


def test_two_reader_table_stops_on_a_passage_without_a_code() -> None:
    check = pd.DataFrame({"id": ["a"], "part": ["calls"], "matched": [False]})
    codes = pd.DataFrame({"id": ["a"], "environmental": [True]})
    none = pd.DataFrame({"id": ["b"], "environmental": [True]})
    assert (
        _one(
            vc.get_two_reader_table(check, codes, codes), "environmental_both_readers", part="calls"
        )
        == 1
    )
    with pytest.raises(ValueError):
        vc.get_two_reader_table(check, codes, none)


def test_record_lists_every_output_with_its_hash() -> None:
    r = json.loads((OUT / "record.json").read_text())
    assert r["code_dirty"] is False and r["citability"].startswith("final for Chapter 2")
    assert r["script"] == "scripts/get_chapter2_case3_vocabulary_check.py"
    listed = {Path(o["path"]).name: o["sha256"] for o in r["outputs"]}
    on_disk = {
        p.name for p in OUT.glob("*") if p.is_file() and p.name not in ("record.json", "README.md")
    }
    assert set(listed) == on_disk and len(on_disk) == 13
    for name, digest in listed.items():
        assert hashlib.sha256((OUT / name).read_bytes()).hexdigest() == digest, name
    paths = [i["path"] for i in r["inputs"]]
    assert "results/chapter2_case3_vocabulary_check/inputs/terms_from_other_studies.csv" in paths
    assert (
        sum(p.startswith("results/corporate_presidential/env_lexicon/pilot/lists/") for p in paths)
        == 4
    )
    for i in r["inputs"]:
        if i["path"].startswith("$REAP_DATA"):
            continue
        assert hashlib.sha256((REPO / i["path"]).read_bytes()).hexdigest() == i["sha256"], i["path"]
    manifest = json.loads(vc.SEED_MANIFEST.read_text())["seeds"]
    assert r["seeds"]["positions"] == {"resampling of documents": vc.SEED_POSITION}
    assert r["seeds"]["values"] == {"resampling of documents": manifest[vc.SEED_POSITION]}
    assert r["parameters"]["resamples_of_documents"] == 2000


def test_term_cells_add_up_to_the_term_table() -> None:
    cells, t = _read(vc.TERM_CELLS), _read(vc.TERM_TABLE)
    assert not cells.duplicated(["row", "part", "presidential_term"]).any()
    assert (_col(cells, "passages") > 0).all()
    columns = ["passages", "found", "sampled", "coded_environmental", "nothing_found_sampled"]
    for column in [*columns, "nothing_found_coded_environmental"]:
        summed = np.bincount(_col(cells, "row") - 1, weights=_col(cells, column), minlength=len(t))
        assert np.array_equal(summed.astype(int), _col(t, column)), column
    frame = pd.read_csv(FLOOR / "frame_selected_documents.csv")
    size = {(r["part"], r["term"]): r["passages"] for r in frame.to_dict("records")}
    made = [
        round(1000 * n / size[(a, b)], 3)
        for n, a, b in zip(
            _col(cells, "passages"), _col(cells, "part"), _col(cells, "presidential_term")
        )
    ]
    assert np.allclose(_col(cells, "per_1000_passages").astype(float), made, atol=1e-9)


# --------------------------------------------------------- the README against the tables


def _half_up(value: Decimal, digits: int) -> str:
    return str(value.quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP))


def _pct(share: float, digits: int = 1) -> str:
    """A share from a table (five decimals) as a percentage, rounded half up."""
    return _half_up(Decimal(str(share)) * 100, digits)


def _ratio(a: float, b: float, digits: int = 1) -> str:
    """a of b as a percentage, rounded half up."""
    return _half_up(Decimal(int(a)) * 100 / Decimal(int(b)), digits)


def test_statements_of_the_readme_follow_from_the_tables() -> None:
    text = " ".join((OUT / "README.md").read_text().split())

    def has(*pieces: str) -> None:
        fragment = " ".join(" ".join(pieces).split())
        assert fragment in text, fragment

    # The outside terms and our lists.
    terms = vc.get_outside_terms()
    wordings = _col(terms, "term").tolist()
    kind = _col(terms, "kind")
    kinds = {k: int((kind == k).sum()) for k in set(kind.tolist())}
    has(
        f"holds {len(terms)} terms ({len(set(wordings))} distinct wordings,",
        f"{len({str(w).lower() for w in wordings})} when upper and lower case are not told apart)",
        f"from {len(set(_col(terms, 'source').tolist()))} sources",
    )
    has(
        f"terms on a word list ({kinds['word list term']}) from categories given to a model",
        f"({kinds['model category']}), search terms ({kinds['search term']}) and terms flagged",
        f"in the press ({kinds['flagged in press']})",
    )
    has(f"the counts for those {int(_col(terms, 'reduced').sum())} terms are approximate")
    lists = vc.lex.get_lists(sorted(vc.LISTS.glob("*.json")))
    held = {term for lst in lists.values() for term in vc.lex.get_list_terms(lst)}
    has(f"The four vocabulary lists hold {len(held):,} distinct terms together")
    pilot = pd.read_csv(REPO / "results/corporate_presidential/env_lexicon/pilot/sample_ids.csv")
    has(f"working back from {len(pilot)} passages drawn from every source and term")
    has(f"probability sample of {len(pd.read_csv(FLOOR / 'sample_ids.csv')):,} passages")
    has(
        f"over {vc.RESAMPLES:,} resamples of whole documents (seed at position",
        f"{vc.SEED_POSITION} of",
    )

    # 1. How the passages were found.
    h, docs = _read(vc.HOW_FOUND), _read(vc.DOCUMENT_COUNTS)
    everywhere = vc.ALL_SOURCES

    def ways(part: str, column: str, names: list[str]) -> int:
        return int(sum(_one(h, column, part=part, found_by=w) for w in names))

    every = ways(everywhere, "passages", vc.WAYS)
    nothing = ways(everywhere, "passages", [vc.NOTHING])
    found = every - nothing
    four = ways(everywhere, "passages", vc.WAYS[:3])
    other = ways(everywhere, "passages", vc.WAYS[3:5])
    has(f"({every:,} passages in {len(docs):,} documents)")
    has(
        f"hold {every:,} passages. The rule found {found:,} of them ({_ratio(found, every)}%)",
        f"and found nothing in {nothing:,} ({_ratio(nothing, every)}%)",
    )
    has(
        f"matched {four:,} of the found passages. The other {other:,}",
        f"({_ratio(other, found)}% of the found passages) were found only by an earlier list",
        "or by sitting next to a keyword match",
    )
    alone = {}
    for part in vc.PARTS:
        f = ways(part, "passages", vc.WAYS[:5])
        o = ways(part, "passages", vc.WAYS[3:5])
        alone[part] = f"{o:,} of {f:,}", f"({_ratio(o, f)}%)"
    has(
        f"{alone['calls'][0]} found passages in calls {alone['calls'][1]},",
        f"{alone['pres_speech'][0]} in presidential speech {alone['pres_speech'][1]},",
        f"{alone['pres_written'][0]} in presidential written documents",
        f"{alone['pres_written'][1]} and {alone['reports'][0]} in reports {alone['reports'][1]}",
    )
    has(
        f"In the sample these are {ways(everywhere, 'sampled', vc.WAYS[3:5]):,} passages,",
        f"of which the codebook coded {ways(everywhere, 'coded_environmental', vc.WAYS[3:5])}",
        "environmental",
    )
    has(f"which found {_ratio(other, found)}% of the identified passages on their own")
    found_sampled = ways(everywhere, "sampled", vc.WAYS[:5])
    found_coded = ways(everywhere, "coded_environmental", vc.WAYS[:5])
    has(
        f"of the {found_sampled:,} sampled passages that it found, the codebook coded",
        f"{found_coded:,} environmental",
    )

    # 2 and 3. What nothing found.
    n = _read(vc.NOTHING_FOUND)

    def cell(part: str, term: str = vc.ALL_TERMS) -> str:
        k = int(_one(n, "coded_environmental", part=part, term=term))
        return f"{k} of {int(_one(n, 'nothing_found_sampled', part=part, term=term)):,}"

    def over_parts(column: str) -> int:
        return int(sum(_one(n, column, part=p, term=vc.ALL_TERMS) for p in vc.PARTS))

    sampled, coded = over_parts("nothing_found_sampled"), over_parts("coded_environmental")
    has(
        f"Of the {sampled:,} sampled passages that nothing found, the codebook coded {coded}",
        f"environmental: {cell('calls')} in calls, {cell('reports')} in reports,",
        f"{cell('pres_speech')} in presidential speech and {cell('pres_written')} in",
        "presidential written documents",
    )
    column = "share_of_environmental_passages_nothing_found"
    share = {p: _pct(_one(n, column, part=p, term=vc.ALL_TERMS)) for p in vc.PARTS}
    has(
        f"hold {share['calls']}% of the environmental passages of calls,",
        f"{share['reports']}% of reports, {share['pres_speech']}% of presidential speech and",
        f"{share['pres_written']}% of presidential written documents",
    )
    has(
        f"number {cell('calls', 'obama')} in Obama's second term,",
        f"{cell('calls', 'trump_1')} in Trump's first, {cell('calls', 'biden')} in Biden's and",
        f"{cell('calls', 'trump_2')} in Trump's second",
    )
    last = {"part": "calls", "term": "trump_2"}
    upper = _pct(_one(n, "environmental_rate_upper95", **last), 2)
    has(f"environmental rate of such passages is {upper}%")
    points = _half_up(Decimal(str(_one(n, "points_of_all_passages_upper95", **last))), 2)
    of_all = _pct(_one(n, "nothing_found_share_of_all_passages", **last))
    has(
        f"They are {of_all}% of all call passages, so they could hide at most {points}",
        "percentage points of environmental share",
    )
    has(f"could hide at most {points} points")
    estimates = pd.read_csv(FLOOR / "estimates/by_part_term.csv")
    quoted = {}
    for term in ("trump_2", "biden"):
        e = _rows(estimates, part="calls", term=term, measure="environmental")
        low, high = _pct(_one(e, "lo95"), 2), _pct(_one(e, "hi95"), 2)
        quoted[term] = f"{_pct(_one(e, 'share'), 2)}% ({low} to {high})"
    has(f"is {quoted['trump_2']} for that term and {quoted['biden']} for Biden's")
    in_calls = cell("calls").split()[0]
    has(
        f"In practice the rule missed little: {coded} of {sampled:,} sampled passages,",
        f"{in_calls} of them in calls",
    )

    # 4. Two readers.
    two = _read(vc.TWO_READERS)

    def readers(part: str) -> str:
        first = int(_one(two, "environmental_first_reader", part=part))
        return f"{first} and {int(_one(two, 'environmental_second_reader', part=part))}"

    total = int(_one(two, "passages_nothing_found_checked", part=everywhere))
    first = int(_one(two, "environmental_first_reader", part=everywhere))
    second = int(_one(two, "environmental_second_reader", part=everywhere))
    checked = len(pd.read_csv(vc.CHECK_SAMPLE))
    has(
        f"{total} of the {checked:,} checked passages were passages that nothing found,",
        "100 from each source",
    )
    has(
        f"coded {first} of them environmental and a second, stronger reader coded {second}:",
        f"{readers('calls')} in calls, {readers('pres_speech')} in presidential speech,",
        f"{readers('reports')} in reports, {readers('pres_written')} in presidential written",
        "documents",
    )
    has(f"({second} against {first} of {total})")

    # 5. The outside terms.
    t = _read(vc.TERM_TABLE)
    reading = _col(t, "reading")
    absent, whole, part_found = (int((reading == r).sum()) for r in vc.READINGS)
    has(
        f"Of the {len(t)} outside terms, {len(t) - absent} occur in the sampled documents.",
        f"For {whole} the rule found every passage that contains the term, for {part_found}",
        f"it missed some, and {absent} do not occur",
    )

    def of_list(source: str, name: str) -> pd.DataFrame:
        from_source = np.array([s.startswith(source) for s in _col(t, "source")])
        return pd.DataFrame(t.loc[from_source & (_col(t, "list") == name)]).reset_index(drop=True)

    def whole_of(frame: pd.DataFrame) -> int:
        return int((_col(frame, "reading") == vc.READINGS[1]).sum())

    def partly_of(frame: pd.DataFrame) -> list[str]:
        return _col(frame, "term")[_col(frame, "reading") == vc.READINGS[2]].tolist()

    def occurring(frame: pd.DataFrame) -> int:
        return int((_col(frame, "passages") > 0).sum())

    def gap(term: str, frame: pd.DataFrame) -> str:
        row = _rows(frame, term=term)
        return f"{int(_col(row, 'nothing_found')[0]):,} of {int(_col(row, 'passages')[0]):,}"

    loaded = of_list("Bochkay", "loaded environmental terms")
    frameworks = of_list("Bochkay", "sustainability frameworks and approaches")
    assert whole_of(loaded) == len(loaded) and whole_of(frameworks) == len(frameworks)
    has(
        f"for all {len(loaded)} loaded environmental terms and all {len(frameworks)}",
        "framework terms",
    )
    for source in ("Clapham", "Bloomberg Green", "S&P Global", "Grist"):
        rows = pd.DataFrame(t.loc[[s.startswith(source) for s in _col(t, "source")]])
        assert whole_of(rows) == len(rows) > 0, source
    baz = of_list("Baz", "climate terms in the worked example")
    assert whole_of(baz) == len(baz) == 5
    neutral = of_list("Bochkay", "neutral environmental terms")
    has(
        f"Of the {len(neutral)} neutral environmental terms of Bochkay, Sellhorn and Weiß,",
        f"{occurring(neutral)} occur and {whole_of(neutral)} are found in every passage",
    )
    assert sorted(partly_of(neutral)) == ["business continuity", "operational excellence"]
    has(
        f'"operational excellence" ({gap("operational excellence", neutral)} passages not',
        f'found) and "business continuity" ({gap("business continuity", neutral)})',
    )
    artiga = of_list("Artiga", "environmental keywords")
    has(
        f"Of the {len(artiga)} environmental keywords of Artiga González, Calluzzo and Gopal",
        f"(2025), {whole_of(artiga)} are found in every passage",
    )
    assert partly_of(artiga) == ["environment"]
    has(f'the bare word "environment" ({gap("environment", artiga)} passages not found)')
    sautner = of_list("Sautner", "top-100 bigrams of climate change exposure")
    has(
        f"Of the {len(sautner)} bigrams of Sautner et al. (2023), {occurring(sautner)} occur,",
        f"{whole_of(sautner)} are found in every passage and {len(partly_of(sautner))} in part",
    )
    has(
        f'"unite nation" ({gap("unite nation", sautner)} passages not found),',
        f'"obama administration" ({gap("obama administration", sautner)}) and',
        f'"help state" ({gap("help state", sautner)})',
    )
    worst = pd.DataFrame(t.sort_values("nothing_found", ascending=False).head(5))
    government = ["federal", "regulation", "Congress", "regulations", "legislation"]
    assert _col(worst, "term").tolist() == government
    has(
        ", ".join(f'"{w}" ({gap(w, t)})' for w in government[:4]),
        f'and "legislation" ({gap("legislation", t)})',
    )
    assert absent == 6 and "greenhushing" in _col(t, "term")[reading == vc.READINGS[0]].tolist()

    # 6. Would the outside terms have found what the rule missed?
    sample = vc.get_coded()
    missed = ~_col(sample, "matched").astype(bool)
    with_term = missed & (_col(sample, "outside_rows") != "")
    env = _col(sample, "environmental").astype(bool)
    by_part = {p: int((with_term & (_col(sample, "part") == p)).sum()) for p in vc.PARTS}
    has(
        f"{int(with_term.sum())} of the {int(missed.sum()):,} sampled passages that nothing",
        f"found contain an outside term: {by_part['calls']} in calls, {by_part['reports']} in",
        f"reports, {by_part['pres_speech']} in presidential speech and",
        f"{by_part['pres_written']} in presidential written documents",
    )
    hit = with_term & env
    assert int((hit & (_col(sample, "part") == "calls")).sum()) == 0
    has(
        f"coded {int(hit.sum())} of the {int(with_term.sum())} environmental,",
        "none of them in calls",
    )
    e = _read(vc.ENV_NOTHING_FOUND)
    words = {w for held_ in _col(e, "outside_terms").tolist() for w in held_.split("; ") if w}
    assert words == {"legislation", "federal", "Congress", "social responsibility"}
    assert int((_col(e, "outside_terms") != "").sum()) == int(hit.sum()) == 5
    has(
        f"None of the {len(e)} environmental passages that nothing found contains an",
        "environmental term of any outside list",
    )
    has(f"none of the {len(e)} contains an environmental term of any outside list")
    lists_table = _read(vc.OUTSIDE_LISTS)
    for key, quoted_as in (
        ("Bochkay: neutral environmental terms", "0 of 12 for the neutral terms"),
        ("Artiga González: environmental keywords", "0 of 16 for the keywords"),
        ("Sautner: top-100 bigrams of climate change exposure", "0 of 27 for the 100 bigrams"),
    ):
        rows = _rows(lists_table, outside_list=key)
        coded_env = int(_col(rows, "nothing_found_coded_environmental").sum())
        assert quoted_as.startswith(
            f"{coded_env} of {int(_col(rows, 'nothing_found_sampled').sum())}"
        )
        has(quoted_as)

    # 7. Wording as printed.
    printed = _col(t, "on_a_list_as_printed")
    full = printed != vc.REDUCED_NOTE
    none = full & (printed == "none")
    has(
        f"Of the {int(full.sum())} terms that are not printed in reduced form, at least one of",
        f"our seven lists matches {int((full & ~none).sum())} as printed and none matches",
        f"{int(none.sum())}",
    )
    still, in_part, gone = (
        int((none & (reading == r)).sum()) for r in vc.READINGS[1:] + vc.READINGS[:1]
    )
    has(f"Of those {int(none.sum())}, {still} are still found in every passage that contains them")
    has(f"{in_part} are found in part and {gone} does not occur")
    for example in ("1.5°C", "SB 253", "CH4", "tcfd"):
        row = _rows(t, term=example)
        assert _col(row, "on_a_list_as_printed")[0] == "none", example
        assert _col(row, "reading")[0] == vc.READINGS[1], example

    # 8. The tables by source and the reference map.
    eligible, units = _read(vc.ELIGIBLE_BY_WAY), _read(vc.REFERENCE_BY_WAY)

    def from_nothing(source: str, column: str) -> int:
        return int(_one(eligible, column, source=source, found_by=vc.NOTHING))

    def total_of(source: str) -> int:
        return int(_col(_rows(eligible, source=source), "eligible").sum())

    assert from_nothing("calls", "eligible") == 0
    has(
        f"None of the {total_of('calls'):,} call passages eligible for projection onto the",
        "presidential reference map came from text that nothing found, and",
        f"{from_nothing('reports', 'eligible')} of the {total_of('reports'):,} report passages",
        f"did ({from_nothing('reports', 'projected')} of the {from_nothing('reports', 'eligible')}",
        "were projected)",
    )
    calls_missed = int(_one(n, "nothing_found_sampled", part="calls", term=vc.ALL_TERMS))
    bound = _half_up(Decimal(str(vc.get_upper_bound(0, calls_missed))) * 100, 3)
    has(
        f"None of the {calls_missed:,} sampled call passages that nothing found was eligible,",
        f"which puts the eligible share of such passages below {bound}%",
    )
    from_missed = int(_col(_rows(units, found_by=vc.NOTHING), "units").sum())
    has(
        f"Of the {int(_col(units, 'units').sum()):,} presidential units of the reference map,",
        f"{from_missed} came from text that nothing found",
    )
    has(
        f"hold no call passage and {from_nothing('reports', 'eligible')} report passages from",
        "such text",
    )

    # 9. The by-product: loaded and neutral terms over the presidential terms.
    def of_bochkay(key: str, part: str, term: str) -> pd.DataFrame:
        name = f"Bochkay: {key} environmental terms"
        return _rows(lists_table, outside_list=name, part=part, term=term)

    for part, name, digits in (("reports", "Reports", 1), ("calls", "Calls", 2)):
        for key in ("loaded", "neutral"):
            cells = []
            for term in vc.TERMS:
                r = of_bochkay(key, part, term)
                low, high = _pct(_one(r, "lo95"), digits), _pct(_one(r, "hi95"), digits)
                cells.append(f"{_pct(_one(r, 'share_of_all_passages'), digits)}% ({low} to {high})")
            has(f"| {name} | {key} | " + " | ".join(cells) + " |")

    def interval(key: str, part: str, term: str) -> tuple[float, float]:
        r = of_bochkay(key, part, term)
        return _one(r, "lo95"), _one(r, "hi95")

    # In reports the intervals of Biden's term and of Trump's second do not overlap, for either
    # list; on calls they do not overlap for the loaded terms and overlap for the neutral ones.
    assert interval("loaded", "reports", "trump_2")[1] < interval("loaded", "reports", "biden")[0]
    assert interval("neutral", "reports", "biden")[1] < interval("neutral", "reports", "trump_2")[0]
    assert interval("loaded", "calls", "trump_2")[1] < interval("loaded", "calls", "biden")[0]
    assert interval("neutral", "calls", "trump_2")[1] > interval("neutral", "calls", "biden")[0]
    changes = _read(vc.OUTSIDE_LIST_CHANGES)

    def moved(key: str, part: str, digits: int) -> tuple[int, str]:
        """Companies in both terms, and the size of the change with its interval."""
        name = f"Bochkay: {key} environmental terms"
        r = _rows(changes, outside_list=name, part=part, from_term="biden", to_term="trump_2")
        sizes = sorted(abs(_one(r, x)) for x in ("lo95", "hi95"))
        assert _one(r, "lo95") * _one(r, "hi95") > 0  # the interval excludes zero
        size = _pct(abs(_one(r, "change")), digits)
        return int(_one(r, "companies_in_both_terms")), (
            f"{size} points ({_pct(sizes[0], digits)} to {_pct(sizes[1], digits)})"
        )

    n_reports, loaded_reports = moved("loaded", "reports", 1)
    has(
        f"Among the {n_reports} companies with a sampled report in both terms, the share of",
        f"passages with a loaded term fell by {loaded_reports} from Biden's term to Trump's",
        f"second and the share with a neutral term rose by {moved('neutral', 'reports', 1)[1]}",
    )
    n_calls, loaded_calls = moved("loaded", "calls", 2)
    neutral_calls = moved("neutral", "calls", 2)[1]
    has(
        f"Among the {n_calls} companies with a sampled call in both terms, the loaded share fell",
        f"by {loaded_calls} and the neutral share by {neutral_calls}",
    )
    cells_table = _read(vc.TERM_CELLS)

    def count(term: str, part: str, when: str, column: str = "passages") -> float:
        """One count for a term as Bochkay, Sellhorn and Weiß print it."""
        rows = _rows(cells_table, term=term, part=part, presidential_term=when)
        rows = pd.DataFrame(rows.loc[[k.startswith("Bochkay") for k in _col(rows, "outside_list")]])
        assert len(rows) <= 1, (term, part, when)
        return float(_col(rows, column)[0]) if len(rows) else 0.0

    def pair(term: str, part: str) -> str:
        return f"{int(count(term, part, 'biden')):,} then {int(count(term, part, 'trump_2')):,}"

    def rates(term: str) -> str:
        per = [count(term, "reports", when, "per_1000_passages") for when in ("biden", "trump_2")]
        return " then ".join(_half_up(Decimal(str(x)), 1) for x in per)

    has(
        f'in reports "ESG" {pair("ESG", "reports")} ({rates("ESG")} per 1,000 passages) and',
        f'"sustainability" {pair("sustainability", "reports")} ({rates("sustainability")} per',
        "1,000)",
    )
    has(
        f'on calls "ESG" {pair("ESG", "calls")}, "climate change"',
        f'{pair("climate change", "calls")}, "sustainability" {pair("sustainability", "calls")},',
        f'"clean energy" {pair("clean energy", "calls")} and "energy transition"',
        f"{pair('energy transition', 'calls')}",
    )
    word = {}
    for when in vc.TERMS:
        coded_env = int(count("sustainability", "calls", when, "coded_environmental"))
        word[when] = coded_env, int(count("sustainability", "calls", when, "sampled"))
        # Every call passage with the word was found and therefore sampled.
        assert word[when][1] == int(count("sustainability", "calls", when))
    has(
        f"coded {word['biden'][0]} of the {word['biden'][1]} passages with",
        f'"sustainability" environmental in Biden\'s term and {word["trump_2"][0]} of the',
        f"{word['trump_2'][1]} in Trump's second",
    )
    rest = [word[when][1] - word[when][0] for when in vc.TERMS]
    has(f"number {rest[0]}, {rest[1]}, {rest[2]} and {rest[3]} over the four terms")

    # What this means for the chapter: how much of the neutral wording the rule found.
    def found_shares(part: str) -> list[Decimal]:
        out = []
        for when in vc.TERMS:
            r = of_bochkay("neutral", part, when)
            out.append(
                Decimal(int(_one(r, "found"))) * 100 / Decimal(int(_one(r, "passages_with_a_term")))
            )
        return out

    calls_found, reports_found = found_shares("calls"), found_shares("reports")
    neutral_rows = _rows(lists_table, outside_list="Bochkay: neutral environmental terms")
    has(
        f"found {_half_up(min(calls_found), 1)}% to {_half_up(max(calls_found), 1)}% of the call",
        "passages with a neutral term in each presidential term and at least",
        f"{_half_up(min(reports_found), 1)}% of the report passages, and none of the",
        f"{int(_col(neutral_rows, 'nothing_found_sampled').sum())} sampled passages with a neutral",
        "term that it did not find was coded environmental",
    )
    assert int(_col(neutral_rows, "nothing_found_coded_environmental").sum()) == 0
    last_reports = _rows(pd.read_csv(FLOOR / "documents.csv"), part="reports", term="trump_2")
    drawn = _rows(pd.read_csv(FLOOR / "sample_ids.csv"), part="reports", term="trump_2")
    assert set(_col(drawn, "year").tolist()) == {2025}
    has(f"Trump's second term holds the {len(last_reports)} sampled reports that cover 2025")
