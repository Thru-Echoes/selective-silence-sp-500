"""Tests of the extended company set of case 3 (scripts/case3_rebuild/extension.py,
scripts/run_case3_extension.py): the draw of the sealed companies, the read guard, and the
committed company set, call checks and access log. No call text is read.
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
from case3_rebuild import extension as ex  # noqa: E402

CP = REPO / "results/corporate_presidential"
OUT = CP / "case3_rebuild/extension"


def _eligibility() -> pd.DataFrame:
    """Sixty made-up companies: 30 readable, 30 held back; a third energy-exposed; two not eligible."""
    rows = []
    for i in range(60):
        rows.append({"company_unit": f"C{i:02d}", "sector": "Energy" if i % 3 == 0 else "Technology", "high_exposure": i % 3 == 0,
                     "side_company_option": "explore" if i < 30 else "reserve", "terms_with_calls": 4, "events": 40})
    frame = pd.DataFrame(rows)
    frame.loc[5, "terms_with_calls"] = 2
    frame.loc[40, "sector"] = "unknown"
    return frame


def test_sealed_companies_come_from_the_held_back_side_at_one_rate() -> None:
    frame = _eligibility()
    hashes = pd.Series(np.random.default_rng(1).random(len(frame)))
    cs = ex.get_company_set(frame, {"C00", "C01", "C02"}, hashes)
    status = dict(zip(cs["company_unit"], cs["status"]))
    assert status["C05"] == ex.OUT and status["C40"] == ex.OUT and status["C00"] == ex.FIRST
    sealed = cs.loc[cs["status"] == ex.SEALED]
    eligible = int((cs["status"] != ex.OUT).sum())
    assert len(sealed) == round(ex.SEALED_SHARE * eligible) == 12 and set(sealed["side_company_option"]) == {"reserve"}
    held = cs.loc[(cs["side_company_option"] == "reserve") & (cs["status"] != ex.OUT)]
    rate = len(sealed) / len(held)
    for flag in (True, False):
        assert abs(int(sealed["high_exposure"].eq(flag).sum()) - rate * int(held["high_exposure"].eq(flag).sum())) < 1
    assert set(cs.loc[cs["side_company_option"] == "explore", "status"]) == {ex.FIRST, ex.READABLE, ex.OUT}
    again = ex.get_company_set(frame, {"C00", "C01", "C02"}, hashes)
    assert list(again["status"]) == list(cs["status"])
    lowest = held.assign(h=hashes[held.index]).sort_values("h")
    assert set(sealed["company_unit"]) <= set(lowest["company_unit"])


def test_company_set_fails_closed() -> None:
    frame = _eligibility()
    hashes = pd.Series(np.linspace(0, 0.99, len(frame)))
    with pytest.raises(ValueError):
        ex.get_company_set(frame, {"C05"}, hashes)  # a first-build company that is not eligible
    with pytest.raises(ValueError):
        ex.get_company_set(frame, {"C31"}, hashes)  # a first-build company on the held-back side
    small = pd.DataFrame(frame.loc[frame["side_company_option"] == "explore"])
    with pytest.raises(ValueError):
        ex.get_company_set(small, {"C00"}, pd.Series(np.linspace(0, 0.99, len(small))))  # nothing held back to seal


def test_read_guard_refuses_companies_that_are_not_in_use() -> None:
    cs = pd.DataFrame({"company_unit": ["A", "B", "C", "D"], "status": [ex.FIRST, ex.OPENED, ex.SEALED, ex.OUT]})
    registry = pd.DataFrame({"company_unit": ["A", "B", "B", "C", "D"], "excluded_reason": ["", "", "same_date_copy", "", ""],
                             "native_key": ["a1", "b1", "b2", "c1", "d1"]})
    allowed = ex.get_allowed_rows(registry, cs, ex.ADDED)
    assert list(allowed["native_key"]) == ["b1"]
    assert list(ex.get_allowed_rows(registry, cs, ex.IN_USE)["native_key"]) == ["a1", "b1"]
    for bad in ((ex.SEALED,), (ex.OPENED, ex.SEALED), (ex.OUT,), ()):
        with pytest.raises(ValueError):
            ex.get_allowed_rows(registry, cs, bad)
    assert ex.get_sealed_owners({"A", "B", "C", "Z"}, cs) == ["C", "Z"] and ex.get_sealed_owners({"A", "B"}, cs) == []
    reports = pd.DataFrame({"company_unit": ["A", "B", "B", "C", "D"], "sha256": ["r1", "r2", "r3", "r4", "r5"],
                            "reserve_veto": [False, False, True, False, False], "read_allowed_company_option": [True, False, False, False, True]})
    assert list(ex.get_allowed_reports(reports, cs)["sha256"]) == ["r1", "r2"]  # the opened company's report is read; sealed and vetoed are not


def test_committed_company_set_and_calls() -> None:
    cs = pd.read_csv(OUT / "company_set.csv")
    summary = json.loads((OUT / "company_set_summary.json").read_text())
    counts = {str(k): int(v) for k, v in cs["status"].value_counts().items()}
    assert counts == summary["by_status"] and summary["in_use"] == sum(counts[s] for s in ex.IN_USE)
    assert summary["sealed"] == counts[ex.SEALED] == round(ex.SEALED_SHARE * summary["eligible"])
    assert set(cs.loc[cs["status"] == ex.SEALED, "side_company_option"]) == {"reserve"}
    first = set(pd.read_csv(CP / "call_pilot/p0_sample_company_100/sample.csv")["company_unit"])
    assert set(cs.loc[cs["status"] == ex.FIRST, "company_unit"]) == first
    added = set(cs.loc[cs["status"].isin(list(ex.ADDED)), "company_unit"])
    checks = pd.read_csv(OUT / "call_checks.csv.gz")
    parse = json.loads((OUT / "parse_summary.json").read_text())
    assert set(checks["company_unit"]) <= added and "text" not in list(checks.columns)
    assert parse["companies"] == len(added) and parse["call_events_chosen"] == int(np.asarray(checks["chosen"]).sum())
    assert json.loads((OUT / "parser_check.json").read_text())["identical"] is True


def test_no_sealed_company_was_read() -> None:
    cs = pd.read_csv(OUT / "company_set.csv")
    in_use = set(cs.loc[cs["status"].isin(list(ex.IN_USE)), "company_unit"])
    read: set[str] = set()
    with open(CP / "call_pilot/access_log.jsonl", encoding="utf-8") as handle:
        for line in handle:
            entry = json.loads(line)
            if entry["step"].startswith("case3-extension"):
                read.add(entry["company_unit"])
    assert read and read <= in_use
    table = drv.TableSummary.model_validate_json((CP / "case3_rebuild/table/summary.json").read_text())
    assert table.companies["with_calls"] <= len(in_use) and table.companies["first_build"] == 100
