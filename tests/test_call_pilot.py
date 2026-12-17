"""Tests for the call pilot, step P0 (``scripts/call_pilot``, ``run_call_pilot.py``).

Pure functions are checked on small built inputs with known answers. The
committed P0 artifacts are checked against the committed collection review,
which counts calls with different code, and against their own record file.
When the call datasets are on this machine (``REAP_EXTERNAL_DATA``), P0 is
rerun into a temporary folder and must reproduce the committed outputs.
"""

from __future__ import annotations

import gzip
import json
import os
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import run_call_pilot as drv  # noqa: E402
from call_pilot import registry as rg  # noqa: E402
from call_pilot.records import get_pilot_record  # noqa: E402
from label_discovery.files import get_file_sha256  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
P0 = ROOT / "results" / "corporate_presidential" / "call_pilot" / "p0_registry"
REVIEW = (
    ROOT / "results" / "corporate_presidential" / "source_updates" / "report_collection" / "review"
)


def _meta(rows: list[dict]) -> pd.DataFrame:
    base = {
        "source_file": "f",
        "source_row": 0,
        "raw_ticker": "",
        "cik": None,
        "sector": None,
        "company_check": None,
        "flags": "",
        "native_id": None,
        "period_year": 2020.0,
        "period_quarter": 1.0,
        "date_text": "",
    }
    out = []
    for i, r in enumerate(rows):
        row = {**base, **r}
        row["source_row"] = i
        row.setdefault("native_key", f"{row['dataset']}-{i}")
        out.append(row)
    return pd.DataFrame(out)


def test_read_call_metadata_refuses_text_columns(tmp_path: Path) -> None:
    bad = rg.CallSource(
        label="x",
        folder="x",
        columns={"ticker": "t", "date": "transcript", "period_year": "y", "period_quarter": "q"},
        key_fields=("raw_ticker",),
    )
    with pytest.raises(ValueError, match="text columns"):
        rg.read_call_metadata(tmp_path, bad)


def test_company_units_merge_shared_calls_and_shared_reports() -> None:
    companies = pd.DataFrame(
        {
            "company_id": ["GOOG", "GOOGL", "OLD", "NEW", "SOLO"],
            "name": ["Alphabet Inc.", "Alphabet Inc.", "Old Co", "New Co", "Solo"],
        }
    )
    d = date(2020, 1, 30)
    turns = _meta(
        [
            {"dataset": "sp500_call_turns", "ticker": "GOOG", "call_date": d, "cik": 1.0},
            {"dataset": "sp500_call_turns", "ticker": "GOOGL", "call_date": d, "cik": 1.0},
            # another company's call filed under SOLO with GOOG's filer id: must not merge
            {
                "dataset": "sp500_call_turns",
                "ticker": "SOLO",
                "call_date": d,
                "cik": 1.0,
                "company_check": "not_this_company",
            },
        ]
    )
    reports = pd.DataFrame(
        {
            "company_id": ["OLD", "NEW", "SOLO"],
            "sha256": ["a" * 64, "a" * 64, "b" * 64],
            "preferred": [1, 1, 1],
        }
    )
    units, pairs = rg.get_company_units(turns, companies, reports)
    unit = dict(zip(units["company_id"], units["company_unit"]))
    assert unit["GOOG"] == unit["GOOGL"] == "GOOG+GOOGL"
    assert unit["OLD"] == unit["NEW"] == "NEW+OLD"
    assert unit["SOLO"] == "SOLO"
    assert set(zip(pairs["ticker_a"], pairs["ticker_b"])) == {("GOOG", "GOOGL"), ("NEW", "OLD")}
    assert bool(pairs.loc[pairs["ticker_a"] == "GOOG", "same_name"].iloc[0])


def test_registry_exclusions_and_candidate_groups() -> None:
    units = pd.DataFrame({"company_id": ["A", "B1", "B2"], "company_unit": ["A", "B1+B2", "B1+B2"]})
    d = date(2021, 2, 1)
    meta = _meta(
        [
            {"dataset": "sp500_call_turns", "ticker": "A", "call_date": d},
            {
                "dataset": "sp500_transcripts",
                "ticker": "A",
                "call_date": date(2021, 2, 3),
            },  # within 3 days
            {
                "dataset": "fool_transcripts",
                "ticker": "A",
                "call_date": date(2021, 2, 7),
            },  # 6 days: own group
            {"dataset": "sp500_call_turns", "ticker": "A", "call_date": None},
            {
                "dataset": "sp500_call_turns",
                "ticker": "A",
                "call_date": date(2021, 5, 1),
                "company_check": "not_this_company",
            },
            {
                "dataset": "sp500_call_turns",
                "ticker": "A",
                "call_date": date(2021, 8, 1),
                "flags": "tiny_content",
            },
            {"dataset": "sp500_call_turns", "ticker": "B1", "call_date": d},
            {"dataset": "sp500_call_turns", "ticker": "B2", "call_date": d},  # share-class copy
            {"dataset": "fool_transcripts", "ticker": "ZZZ", "call_date": d},  # outside the sample
        ]
    )
    reg = rg.get_candidate_groups(rg.get_registry(meta, units), window_days=3)
    reasons = sorted(r for r in reg["excluded_reason"] if r)
    assert reasons == ["no_date", "not_this_company", "same_date_copy", "tiny_content"]
    assert "ZZZ" not in set(reg["ticker"])
    kept_b2 = reg.loc[reg["ticker"] == "B2", "excluded_reason"].iloc[0]
    assert kept_b2 == "same_date_copy"
    live = reg.loc[reg["excluded_reason"] == ""]
    a = live.loc[live["company_unit"] == "A"]
    assert a["group_id"].nunique() == 2
    first = a.loc[a["dataset"] != "fool_transcripts", "group_id"]
    assert first.nunique() == 1 and first.iloc[0] == "A|2021-02-01|0"
    assert rg.check_registry(reg) == []
    ev = rg.get_event_table(reg)
    assert set(ev["term"]) == {"biden"}
    assert max(ev["size"]) == 2


def test_copies_of_another_companys_call_are_excluded() -> None:
    units = pd.DataFrame(
        {"company_id": ["A", "EXC", "POM"], "company_unit": ["A", "EXC+POM", "EXC+POM"]}
    )
    d1, d2, d3 = date(2015, 1, 10), date(2015, 4, 10), date(2015, 7, 10)
    meta = _meta(
        [
            # another company's call under A, with a copy in a second dataset: both out
            {
                "dataset": "sp500_call_turns",
                "ticker": "A",
                "call_date": d1,
                "cik": 9.0,
                "company_check": "not_this_company",
            },
            {"dataset": "sp500_transcripts", "ticker": "A", "call_date": d1},
            # A's own call on a day another company's call is also filed under A: set aside
            {"dataset": "sp500_call_turns", "ticker": "A", "call_date": d2, "cik": 1.0},
            {
                "dataset": "sp500_call_turns",
                "ticker": "A",
                "call_date": date(2015, 4, 11),
                "cik": 9.0,
                "company_check": "not_this_company",
            },
            {"dataset": "sp500_transcripts", "ticker": "A", "call_date": d2},
            # the merged unit's own call filed under both tickers: kept once
            {"dataset": "sp500_call_turns", "ticker": "EXC", "call_date": d3, "cik": 5.0},
            {
                "dataset": "sp500_call_turns",
                "ticker": "POM",
                "call_date": date(2015, 7, 11),
                "cik": 5.0,
                "company_check": "not_this_company",
            },
            {"dataset": "sp500_transcripts", "ticker": "EXC", "call_date": d3},
        ]
    )
    reg = rg.get_candidate_groups(rg.get_registry(meta, units), window_days=3)
    why = dict(zip(zip(reg["ticker"], reg["dataset"], reg["call_date"]), reg["excluded_reason"]))
    assert why[("A", "sp500_call_turns", d1)] == "not_this_company"
    assert why[("A", "sp500_transcripts", d1)] == "other_company_call"
    assert why[("A", "sp500_call_turns", d2)] == "mixed_company_group"
    assert why[("A", "sp500_transcripts", d2)] == "mixed_company_group"
    assert why[("POM", "sp500_call_turns", date(2015, 7, 11))] == "same_call_copy"
    assert why[("EXC", "sp500_call_turns", d3)] == ""
    assert why[("EXC", "sp500_transcripts", d3)] == ""
    assert rg.check_registry(reg) == []
    assert len(rg.get_event_table(reg)) == 1


def test_reused_ticker_rows_are_held_back_before_the_first_own_call() -> None:
    units = pd.DataFrame({"company_id": ["DOC", "CMI"], "company_unit": ["DOC", "CMI"]})
    meta = _meta(
        [
            # DOC: another company's calls until 2023, own calls from 2024
            {"dataset": "sp500_transcripts", "ticker": "DOC", "call_date": date(2016, 5, 1)},
            {
                "dataset": "sp500_call_turns",
                "ticker": "DOC",
                "call_date": date(2021, 5, 1),
                "cik": 9.0,
                "company_check": "not_this_company",
            },
            {
                "dataset": "sp500_call_turns",
                "ticker": "DOC",
                "call_date": date(2024, 5, 1),
                "cik": 1.0,
            },
            {"dataset": "sp500_transcripts", "ticker": "DOC", "call_date": date(2024, 8, 1)},
            # CMI: own calls first, another company's later: nothing held back
            {
                "dataset": "sp500_call_turns",
                "ticker": "CMI",
                "call_date": date(2009, 2, 1),
                "cik": 2.0,
            },
            {
                "dataset": "sp500_call_turns",
                "ticker": "CMI",
                "call_date": date(2015, 2, 20),
                "cik": 8.0,
                "company_check": "not_this_company",
            },
            {"dataset": "sp500_transcripts", "ticker": "CMI", "call_date": date(2014, 2, 1)},
        ]
    )
    reg = rg.get_candidate_groups(rg.get_registry(meta, units), window_days=3)
    why = dict(zip(zip(reg["ticker"], reg["call_date"]), reg["excluded_reason"]))
    assert why[("DOC", date(2016, 5, 1))] == "identity_unverified"
    assert why[("DOC", date(2024, 8, 1))] == ""
    assert why[("CMI", date(2014, 2, 1))] == ""


def test_ambiguous_group_is_flagged_and_kept_whole() -> None:
    units = pd.DataFrame({"company_id": ["A"], "company_unit": ["A"]})
    meta = _meta(
        [
            {"dataset": "sp500_call_turns", "ticker": "A", "call_date": date(2022, 1, 1)},
            {"dataset": "fool_transcripts", "ticker": "A", "call_date": date(2022, 1, 2)},
            {"dataset": "sp500_call_turns", "ticker": "A", "call_date": date(2022, 1, 4)},
        ]
    )
    reg = rg.get_candidate_groups(rg.get_registry(meta, units), window_days=3)
    assert reg["group_id"].nunique() == 1
    assert bool(reg["group_ambiguous"].all())


def test_sides_forced_and_conflict_and_whole_groups() -> None:
    rule = rg.SplitRule(option="company", rule_id="test-salt", reserve_fraction=0.5)
    ids = pd.Series([f"U{i}" for i in range(200)])
    sides = rg.get_sides(ids, rule, forced_explore={"U1", "U2"}, forced_reserve={"U2", "U3"})
    s = dict(zip(sides["unit"], zip(sides["side"], sides["reason"])))
    assert s["U1"] == ("explore", "forced_explore")
    assert s["U2"] == ("explore", "conflict")
    assert s["U3"] == ("reserve", "forced_reserve")
    hashed = sides.loc[sides["reason"] == "hash"]
    assert 0.35 < (hashed["side"] == "reserve").mean() < 0.65
    assert rg.get_sides(ids, rule, set(), set()).equals(rg.get_sides(ids, rule, set(), set()))
    reg = pd.DataFrame({"excluded_reason": ["", "", ""], "group_id": ["g1", "g1", "g2"]})
    assert rg.check_groups_whole(reg, pd.Series(["explore", "reserve", "explore"])) == 1
    assert rg.check_groups_whole(reg, pd.Series(["explore", "explore", "reserve"])) == 0


def _eligibility(n_high: int, n_other: int, overlap: set[str]) -> pd.DataFrame:
    rows = []
    for i in range(n_high + n_other):
        u = f"C{i:03d}"
        rows.append(
            {
                "company_unit": u,
                "high_exposure": i < n_high,
                "eligible_company_option": True,
                "eligible_sample": True,
                "events_fool_overlap": 1 if u in overlap else 0,
            }
        )
    return pd.DataFrame(rows)


def test_pilot_sample_is_nested_seeded_and_meets_overlap() -> None:
    elig = _eligibility(30, 40, overlap={"C001", "C050", "C060", "C065"})
    a = rg.get_pilot_sample(elig, "company", seed=7)
    b = rg.get_pilot_sample(elig, "company", seed=7)
    assert a.equals(b)
    ten = a.loc[a["stage"] == 10]
    assert len(ten) == 10 and len(a) == 50
    assert (ten["stratum"] == "high_exposure").sum() == 5
    overlap = dict(zip(elig["company_unit"], elig["events_fool_overlap"] > 0))
    assert sum(overlap[u] for u in ten["company_unit"]) >= 3
    assert set(ten["company_unit"]) <= set(a["company_unit"])
    with pytest.raises(ValueError):
        rg.get_pilot_sample(_eligibility(10, 40, set()), "company", seed=7)
    # Dropping a unit that was not drawn leaves the drawn 10 unchanged.
    spare = sorted(set(elig["company_unit"]) - set(a["company_unit"]))[0]
    c = rg.get_pilot_sample(elig.loc[elig["company_unit"] != spare], "company", seed=7)
    assert set(c.loc[c["stage"] == 10, "company_unit"]) == set(ten["company_unit"])


def test_sample_rule_needs_calls_per_term_reports_and_a_late_call() -> None:
    def row(u: str, per_term: tuple[int, int, int, int], reports: int, late: int) -> dict:
        r = {
            "company_unit": u,
            "eligible_company_option": True,
            "reports": reports,
            "events_after_15_may_2025": late,
        }
        r.update({f"events_{t}": n for t, n in zip(rg.TERMS, per_term)})
        return r

    elig = pd.DataFrame(
        [
            row("OK", (4, 4, 4, 1), 3, 1),
            row("THIN_TERM", (4, 1, 0, 4), 3, 1),  # only two terms reach 4 events
            row("NO_REPORTS", (4, 4, 4, 4), 0, 1),
            row("NO_LATE_CALL", (4, 4, 4, 4), 3, 0),
        ]
    )
    ok = rg.get_sample_eligible(elig, "company", rg.SAMPLE_RULE)
    assert list(elig.loc[ok, "company_unit"]) == ["OK"]


def test_calendar_year_overlap() -> None:
    df = pd.DataFrame(
        {
            "company_id": ["A"] * 3 + ["B"] * 2,
            "year": [2018, 2022, 2025, 2018, 2022],
            "reports_published": [1, 1, 1, 1, 1],
            "fool_transcripts": [0, 0, 1, 0, 0],
            "sp500_call_turns": [2, 3, 0, 1, 1],
            "sp500_transcripts": [0, 0, 0, 0, 0],
        }
    )
    assert rg.get_calendar_year_overlap(df) == 1


def test_committed_p0_matches_its_record_and_the_collection_review() -> None:
    if not (P0 / "bundle.json").is_file():
        pytest.skip("committed P0 artifacts not present")
    record = get_pilot_record(P0 / "bundle.json")
    assert record.step == "P0" and record.citability == "exploratory" and not record.models
    for out in record.outputs:
        assert get_file_sha256(ROOT / out.path) == out.sha256, out.path
    with gzip.open(P0 / "registry.csv.gz", "rt") as handle:
        reg = pd.read_csv(
            handle, dtype={"group_id": str, "side_event_option": str}, keep_default_na=False
        )
    live = reg.loc[reg["excluded_reason"] == ""]
    for col in ("side_company_option", "side_event_option"):
        assert (live.groupby("group_id")[col].nunique() == 1).all(), col
    assert set(live["side_event_option"]) == {"explore", "reserve"}
    # The review counts distinct ticker-date pairs per dataset with its own code.
    review = json.loads((REVIEW / "review_sp500.json").read_text())["earnings_calls"]["datasets"]
    dated = reg.loc[reg["call_date"] != ""]
    for ds, info in review.items():
        n = dated.loc[dated["dataset"] == ds].drop_duplicates(["ticker", "call_date"]).shape[0]
        assert n == info["calls"], ds
    summary = json.loads((P0 / "summary.json").read_text())
    assert summary["checks"]["passed"] is True
    assert summary["no_call_text_read"] is True
    elig = pd.read_csv(P0 / "eligibility.csv")
    assert not elig.loc[elig["eligible_company_option"], "side_company_option"].ne("explore").any()


def test_p0_rerun_reproduces_committed_outputs(tmp_path: Path) -> None:
    external = os.environ.get("REAP_EXTERNAL_DATA")
    if not external or not Path(external).is_dir() or not (P0 / "summary.json").is_file():
        pytest.skip("call datasets or committed P0 artifacts not present")
    assert drv.main(["p0", "--out", str(tmp_path / "p0")]) == 0
    for name in (
        "registry.csv.gz",
        "company_units.csv",
        "eligibility.csv",
        "reports.csv",
        "sides_company_option.csv",
        "sides_event_option.csv",
        "prior_exposure.json",
        "summary.json",
    ):
        assert get_file_sha256(tmp_path / "p0" / name) == get_file_sha256(P0 / name), name


def test_frozen_codebook_is_valid_renders_and_has_its_hash_recorded() -> None:
    from call_pilot.labels import get_codebook, get_review_sheet

    path = P0.parent / "pl_labels" / "codebook_v0.json"
    if not path.is_file():
        pytest.skip("codebook not present")
    readme = (path.parent / "README.md").read_text()
    assert get_file_sha256(path) in readme, "frozen codebook hash not recorded"
    book = get_codebook(path)
    sets = {s.set_id: s for s in book.sets}
    assert set(sets) == {
        "relevance",
        "topic",
        "climate_action",
        "fossil_supply",
        "political_conflict",
        "policy_exposure",
    }
    assert all("cannot_tell" in {v.value_id for v in s.values} for s in book.sets)
    assert all(v.family for v in sets["topic"].values)
    sheet = get_review_sheet(book)
    topic_ids = [v.value_id for v in sets["topic"].values if v.value_id.startswith("T")]
    assert sheet.count("**T") == len(topic_ids)
    assert (path.parent / "codebook_v0.md").read_text() == sheet


def _words(seed: int, n: int = 60) -> str:
    import random

    rng = random.Random(seed)
    vocab = [f"w{i}" for i in range(5000)]
    return " ".join(rng.choice(vocab) for _ in range(n))


def test_call_check_and_call_passages() -> None:
    from call_pilot import pl_sets
    from label_discovery.passages import ChunkingRule

    body = "Welcome to the Deere earnings call. " + _words(1, 400)
    turns = [{"i": 0, "role": "operator", "section": "prepared", "text": "Welcome."}]
    for i in range(1, 13):
        role, section = (
            ("management", "prepared")
            if i < 6
            else (("analyst", "qa") if i % 2 else ("management", "qa"))
        )
        turns.append(
            {
                "i": i,
                "role": role,
                "section": section,
                "text": f"Our energy costs rose. {_words(i, 50)}",
            }
        )
    content = body[:100] + " ".join(t["text"] for t in turns)
    chk = pl_sets.get_call_check("DE|2020|1", "DE", content, turns)
    assert chk.name_in_opening and chk.qa_found and chk.n_turns == 13
    wrong = pl_sets.get_call_check("DE|2020|1", "XRX", content, turns)
    assert not wrong.name_in_opening and not wrong.passed
    ps = pl_sets.get_call_passages("DE|2020|1", "DE|2020-01-01|0", "DE", turns, ChunkingRule())
    assert {p["stratum"] for p in ps} == set(pl_sets.ROLE_SECTIONS)
    assert all("energy" in p["keywords"] for p in ps)
    assert not any(p["passage_id"].endswith("|t0|p0") for p in ps)  # operator turns are left out


def test_set_draw_meets_quotas_separates_parents_and_shares_no_8_word_run() -> None:
    from call_pilot import pl_sets
    from label_discovery.passages import get_normalized_words, get_word_ngrams

    rows = []
    k = 0
    for term in pl_sets.PRES_TERMS:
        for d in range(60):
            for j in range(3):
                k += 1
                rows.append(
                    {
                        "passage_id": f"p{k}",
                        "source": "presidential",
                        "stratum": term,
                        "parent": f"doc-{term}-{d}",
                        "company_unit": "",
                        "text": _words(k),
                    }
                )
    for unit in ("H1", "O1"):
        for e in range(120):
            for rs in pl_sets.ROLE_SECTIONS:
                k += 1
                rows.append(
                    {
                        "passage_id": f"c{k}",
                        "source": "call",
                        "stratum": rs,
                        "parent": f"{unit}-ev{e}",
                        "company_unit": unit,
                        "text": _words(k),
                    }
                )
    # a near-copy of an earlier passage must never be taken with it
    rows.append(
        {
            "passage_id": "dup",
            "source": "call",
            "stratum": "analyst_question",
            "parent": "O1-evX",
            "company_unit": "O1",
            "text": rows[-1]["text"],
        }
    )
    sets = pl_sets.get_set_draw(pd.DataFrame(rows), high_units={"H1"})
    assert (sets["set"] == "generation").sum() == 240 and (sets["set"] == "labelling").sum() == 200
    assert (sets.groupby("parent")["set"].nunique() == 1).all()
    assert (sets.groupby(["set", "parent"]).size() <= pl_sets.MAX_PER_PARENT).all()
    grams = [get_word_ngrams(get_normalized_words(t), pl_sets.NGRAM) for t in sets["text"]]
    for i in range(len(grams)):
        for j in range(i + 1, len(grams)):
            assert not grams[i] & grams[j]
    author = pl_sets.get_author_reference(sets)
    assert len(author) == 60 and author <= set(sets.loc[sets["set"] == "labelling", "passage_id"])


def test_reader_refuses_rows_outside_the_allowlist(tmp_path: Path) -> None:
    from call_pilot import access

    reg = pd.DataFrame(
        {
            "dataset": ["sp500_call_turns"] * 3,
            "native_key": ["A|1", "B|1", "C|1"],
            "company_unit": ["A", "B", "A"],
            "excluded_reason": ["", "", "identity_unverified"],
            "side_company_option": ["explore", "reserve", "explore"],
            "source_file": ["f"] * 3,
            "source_row": ["0", "1", "2"],
        }
    )
    sample = pd.DataFrame({"company_unit": ["A", "B"], "stage": [10, 10]})
    allowed = access.get_allowed_calls(reg, sample, stage=10)
    assert list(allowed["native_key"]) == ["A|1"]
    for bad in ("B|1", "C|1"):
        with pytest.raises(ValueError, match="outside the allowlist"):
            access.read_call_turns(tmp_path, reg.loc[reg["native_key"] == bad], allowed)


def test_committed_pl_files_carry_no_passage_text() -> None:
    folder = P0.parent / "pl_sets"
    if not (folder / "sets.csv").is_file():
        pytest.skip("PL sets not present")
    sets = pd.read_csv(folder / "sets.csv")
    assert "text" not in sets.columns
    data = os.environ.get("REAP_DATA")
    passages = Path(data or "") / "call_pilot" / "pl_v0" / "passages.jsonl"
    if not data or not passages.is_file():
        return
    committed = "".join(
        f.read_text(errors="ignore")
        for f in P0.parent.rglob("*")
        if f.is_file() and f.suffix != ".gz"
    )
    for line in passages.read_text().splitlines():
        text = json.loads(line)["text"]
        snippet = " ".join(text.split()[:12])
        assert snippet not in committed, "passage text found in a committed file"


def test_author_sheet_embeds_passages_safely() -> None:
    from call_pilot.author_sheet import get_author_sheet_html
    from call_pilot.labels import get_codebook

    book = get_codebook(P0.parent / "pl_labels" / "codebook_v0.json")
    tricky = "Prices </script><b>rose</b> & fell"
    page = get_author_sheet_html(book, [{"neutral_id": "x1", "text": tricky}], "test-sheet")
    assert page.count("</script>") == 2  # only the page's own two script tags close
    start = page.index('type="application/json">') + len('type="application/json">')
    data = json.loads(page[start : page.index("</script>", start)])
    assert data["passages"][0]["text"] == tricky
    assert {s["set_id"] for s in data["sets"]} == {s.set_id for s in book.sets}


class _FakeClient:
    """Scripted stand-in for the OpenAI client (the one paid external service)."""

    def __init__(self, replies: list[str]) -> None:
        from types import SimpleNamespace

        self.replies = list(replies)
        self.requests: list[dict] = []

        def create(**req):
            self.requests.append(req)
            usage = SimpleNamespace(
                prompt_tokens=10,
                completion_tokens=5,
                completion_tokens_details=SimpleNamespace(reasoning_tokens=2),
            )
            msg = SimpleNamespace(content=self.replies.pop(0))
            return SimpleNamespace(
                id="r",
                model="fake-model",
                usage=usage,
                choices=[SimpleNamespace(message=msg, finish_reason="stop")],
            )

        self.chat = SimpleNamespace(completions=SimpleNamespace(create=create))


def test_codebook_batch_validates_and_retries() -> None:
    from call_pilot import pl_runs
    from call_pilot.labels import get_codebook

    book = get_codebook(P0.parent / "pl_labels" / "codebook_v0.json")
    rows = [{"id": "x1", "text": "Gas prices rose."}, {"id": "x2", "text": "Thank you all."}]
    good = {
        "labels": [
            {
                "id": "x1",
                "relevance": "energy",
                "topic_main": "T08",
                "topic_second": "none",
                "climate_action": "neutral",
                "fossil_supply": "neutral",
                "political_conflict": "no",
                "policy_exposure": "none",
                "note": "",
            },
            {
                "id": "x2",
                "relevance": "neither",
                "topic_main": "not_applicable",
                "topic_second": "none",
                "climate_action": "neutral",
                "fossil_supply": "neutral",
                "political_conflict": "no",
                "policy_exposure": "none",
                "note": "",
            },
        ]
    }
    bad = {"labels": good["labels"][:1]}  # one passage missing
    client = _FakeClient([json.dumps(bad), json.dumps(good)])
    labels, logs = pl_runs.run_codebook_batch(client, "m", "high", 1000, book, rows)
    assert labels is not None and set(labels) == {"x1", "x2"} and len(logs) == 2
    assert logs[0]["validation_errors"] and not logs[1]["validation_errors"]
    fmt = client.requests[0]["response_format"]["json_schema"]["schema"]
    item = fmt["properties"]["labels"]["items"]["properties"]
    assert "not_applicable" in item["topic_main"]["enum"] and "none" in item["topic_second"]["enum"]
    # topic given although relevance rules it out is an error
    wrong = json.loads(json.dumps(good))
    wrong["labels"][1]["topic_main"] = "T08"
    _, errs = pl_runs.get_codebook_labels(json.dumps(wrong), ["x1", "x2"])
    assert any("topic_main" in e for e in errs)


def test_apply_own_system_keeps_the_frozen_dimensions() -> None:
    from call_pilot import pl_runs
    from label_exploration.schemas import CategorySystem

    system = CategorySystem.model_validate(
        {
            "system_id": "s",
            "coder": "m:taxonomy",
            "lens": "taxonomy",
            "set_id": "generation",
            "primary_dimension": "topic",
            "dimensions": [
                {
                    "name": "topic",
                    "description": "d",
                    "kind": "categorical",
                    "values": [
                        {"value": "energy", "definition": "d", "sign": None},
                        {"value": "other", "definition": "d", "sign": None},
                    ],
                }
            ],
            "labels": {"g1": {"values": {"topic": "energy"}, "edge_case": False, "note": ""}},
            "findings": [],
            "approaches": [],
        }
    )
    reply = {
        "labels": [
            {
                "id": "x1",
                "values": [{"dimension": "topic", "value": "other"}],
                "edge_case": False,
                "note": "",
            }
        ]
    }
    applied, _ = pl_runs.run_apply_system(
        _FakeClient([json.dumps(reply)]),
        "m",
        "high",
        1000,
        system,
        [{"id": "x1", "text": "t"}],
        "labelling",
    )
    assert applied is not None and applied.labels["x1"].values == {"topic": "other"}
    assert [d.name for d in applied.dimensions] == ["topic"]
    rows = pl_runs.get_blind_rows([{"neutral_id": f"x{i}", "text": "t"} for i in range(9)], "s1")
    assert rows == pl_runs.get_blind_rows(
        [{"neutral_id": f"x{i}", "text": "t"} for i in range(9)], "s1"
    )
    assert rows != pl_runs.get_blind_rows(
        [{"neutral_id": f"x{i}", "text": "t"} for i in range(9)], "s2"
    )


def test_claude_packets_hold_no_codebook_in_generation_and_match_gpt_prompts() -> None:
    from call_pilot import claude_packets
    from call_pilot.labels import get_codebook

    book = get_codebook(P0.parent / "pl_labels" / "codebook_v0.json")
    rows = [{"id": "x1", "text": "Gas prices rose."}]
    gen = claude_packets.get_generation_packet("taxonomy", rows)
    assert set(gen) == {"INSTRUCTIONS.md", "passages.jsonl", "schema.json"}
    assert "T08" not in gen["INSTRUCTIONS.md"] and book.codebook_id not in gen["INSTRUCTIONS.md"]
    lab = claude_packets.get_labelling_packet(book, rows)
    assert book.codebook_id in lab["INSTRUCTIONS.md"] and "labels.json" in lab["INSTRUCTIONS.md"]
    assert json.loads(lab["passages.jsonl"]) == rows[0]
    dummy = claude_packets.get_dummy_packet()
    assert (
        "reach.md" in dummy["INSTRUCTIONS.md"] and len(dummy["passages.jsonl"].splitlines()) == 10
    )


def test_third_sample_stage_keeps_the_first_two_unchanged() -> None:
    elig = pd.DataFrame(
        {
            "company_unit": [f"U{i:02d}" for i in range(40)],
            "high_exposure": [i % 2 == 0 for i in range(40)],
            "eligible_sample": [True] * 40,
            "events_fool_overlap": [1] * 40,
        }
    )
    two = rg.get_pilot_sample(elig, "company", 7, n_per_stratum=2, n_per_stratum_stage2=5)
    three = rg.get_pilot_sample(
        elig, "company", 7, n_per_stratum=2, n_per_stratum_stage2=5, n_per_stratum_stage3=9
    )
    kept = three.loc[three["stage"] <= 50].reset_index(drop=True)
    assert kept.equals(two)
    assert (three["stage"] == 100).sum() == 8 and len(three) == 18
    with pytest.raises(ValueError, match="needs 30"):
        rg.get_pilot_sample(elig, "company", 7, n_per_stratum_stage3=30)


def test_committed_100_stage_contains_the_committed_50() -> None:
    f50 = P0.parent / "p0_sample_company" / "sample.csv"
    f100 = P0.parent / "p0_sample_company_100" / "sample.csv"
    if not f100.is_file():
        pytest.skip("100-company stage not drawn")
    a, b = pd.read_csv(f50), pd.read_csv(f100)
    b50 = b.loc[b["stage"] <= 50, ["company_unit", "stratum", "order", "stage"]]
    a50 = a[["company_unit", "stratum", "order", "stage"]]
    assert b50.reset_index(drop=True).equals(a50.reset_index(drop=True))
    assert len(b) == 100 and (b["stage"] == 100).sum() == 50


MARKER = ROOT / "results/corporate_presidential/call_pilot/marker_check"


@pytest.mark.skipif(not (MARKER / "summary.json").is_file(), reason="marker check not present")
def test_marker_section_reports_the_committed_check() -> None:
    summary = json.loads((MARKER / "summary.json").read_text())
    page = drv.get_marker_section(summary)
    pres = summary["by_source"]["presidential"]
    assert f"{pres['changed']:,} of {pres['passages']:,} passages" in page
    for enc, e in summary["encoders"].items():
        assert f"Embedding shift ({enc})" in page
        assert f"{e['cosine_as_is_vs_v2']['median']:.3f}" in page
    # The control (re-embedding unchanged text) must keep nearly every neighbour.
    for e in summary["encoders"].values():
        for g in e["changed_passages"].values():
            assert g["neighbour_overlap_with_snapshot"]["as_is"] >= 0.99


def test_fixed_k_section_counts_where_reap_repeats_least() -> None:
    fixed = [
        {"encoder": "e5", "method": m, "k": k, "between_set_ari": v}
        for m, vals in {
            "reap": (0.5, 0.9),
            "procrustes": (0.8, 0.85),
            "bertopic": (0.7, 0.8),
        }.items()
        for k, v in zip((5, 7), vals)
    ]
    summary = {
        "fixed_k": fixed,
        "chosen_k": {"e5": {"reap": [6, 8, 7]}},
        "reap_distance_matrix_frobenius_relative": {"e5": [0.01, 0.02]},
    }
    page = drv.get_fixed_k_section(summary)
    assert "repeat less than every baseline's at 1 of 2 K values" in page
    assert "more than every baseline's at 1;" in page
    assert "chose 6, 8, 7" in page
    assert "1.0% to 2.0%" in page
