"""Tests of the company boilerplate screen (scripts/case3_rebuild/screen.py)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from case3_rebuild import screen as sc  # noqa: E402


def test_screen_flags_boilerplate_and_keeps_environmental_language() -> None:
    texts = [
        "Certain statements in this report are forward-looking statements, and the company undertakes no obligation to update them.",
        "The terms material and materiality as used in this report are different from such terms as used in filings with the SEC.",
        "Apex was engaged to provide limited assurance of select greenhouse gas data reported by the company.",
        "GRI Content Index: 102-1 name; 102-2 activities; 102-3 location; 102-4 operations; 102-5 ownership; 102-6 markets.",
        "Los retiros de agua nueva incluyen el agua que se recibe por centro y se usa por primera vez para la planta.",
        "Scope 1 2019 1,234,567 2020 1,198,765 2021 1,054,321 2022 987,654 2023 912,345 tCO2e",
        "We cut water use at our plants by a fifth and restored two wetlands near our largest refinery with local partners.",
    ]
    f = sc.get_screen_flags(texts)
    assert list(f["screened"]) == [True, True, True, True, True, True, False]
    assert f.loc[0, "forward_looking"] and f.loc[2, "assurance"] and f.loc[4, "not_english"] and f.loc[5, "data_table"]
