"""Report tables for the environmental-language measure, built from committed estimate files.

Reads ``results/corporate_presidential/env_coding/<tranche>/estimates/by_part_term.csv`` (written by
``run_env_checks.py estimate``) and writes ``estimates/tables.md``: one table per measure, parts by
presidential term, each cell the weighted share in percent with its 95% bootstrap interval, plus the
full-precision values the cells are rounded from. Nothing is computed beyond formatting, so every
cell traces to the estimate file.

Usage: ``python scripts/get_env_tables.py --tranche floor``

Exports: ``MEASURES``, ``TERMS``, ``get_cell``, ``get_table``, ``get_tables``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "corporate_presidential" / "env_coding"
TERMS = ["obama", "trump_1", "biden", "trump_2"]
PARTS = ["calls", "pres_speech", "pres_written", "reports"]
MEASURES = {
    "environmental": "Environmental",
    "sub_climate": "Climate",
    "energy": "Energy",
    "stance_anti_environmental": "Anti-environmental stance",
    "stance_non_environmental_framing": "Non-environmental framing",
}


def get_cell(share: float, lo: float, hi: float) -> str:
    """A share and its interval as 'pct (lo-hi)', one decimal, in percent. Pure."""
    return f"{100 * share:.1f} ({100 * lo:.1f}-{100 * hi:.1f})"


def get_table(est: pd.DataFrame, measure: str) -> pd.DataFrame:
    """Parts by terms for one measure. Pure. Raises KeyError when a part or term is missing,
    so an incomplete estimate file never yields a table with blank cells."""
    d = est[est.measure == measure]
    if d.empty:
        raise KeyError(f"measure {measure} not in the estimates")
    cells = {(str(p), str(t)): get_cell(float(s), float(lo), float(hi))
             for p, t, s, lo, hi in zip(d["part"], d["term"], d["share"], d["lo95"], d["hi95"])}
    return pd.DataFrame([[cells[(p, t)] for t in TERMS] for p in PARTS], index=pd.Index(PARTS), columns=pd.Index(TERMS))


def get_tables(est: pd.DataFrame, source: str) -> str:
    """All report tables as markdown, with the source file named. Pure."""
    out = [f"# Environmental-language shares by part and term\n\nSource: `{source}`. Cells: weighted "
           "share in percent (95% bootstrap interval over documents). Full-precision values are in "
           "the source file.\n"]
    for m, title in MEASURES.items():
        t = get_table(est, m)
        out.append(f"## {title}\n\n| part | " + " | ".join(TERMS) + " |\n|---|" + "---|" * len(TERMS))
        out += [f"| {p} | " + " | ".join(t.loc[p]) + " |" for p in PARTS]
        out.append("")
    return "\n".join(out) + "\n"


def main() -> None:
    """Command line entry point. Side effect: writes ``estimates/tables.md`` of the tranche."""
    p = argparse.ArgumentParser(description="Report tables for the environmental-language measure.")
    p.add_argument("--tranche", required=True)
    a = p.parse_args()
    f = RESULTS / a.tranche / "estimates" / "by_part_term.csv"
    text = get_tables(pd.read_csv(f), str(f.relative_to(ROOT)))
    (f.parent / "tables.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
