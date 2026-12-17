"""Passage codes, second coder: the reliability check of the case-3 passage codes.

Three steps, one command each:

- ``draw``: draws a stratified random sample of coded passages (term by venue cells, from the
  strata used in the term tables) and writes the committed list of sample ids. No text.
- ``build``: writes two Excel workbooks on that sample to the local data folder. One shows
  Claude's codes next to each passage (for Oliver). The other is blank (for the co-author). Both
  carry the passage text, so they stay local and are never committed.
- ``compare``: reads the co-author's filled workbook, checks every value against the codebook,
  and writes the committed agreement table (agreement and Cohen's kappa per field).

The co-author sees only the sample id, the source type and the first 100 words, the same view
the first coder had: no term, company, year or cluster.

The coder guide is ``env_discourse.DEFINITIONS``, codebook ``env-discourse-v1.2`` (approved by
Oliver on 2026-11-24): the same categories as v1.1, with definitions and decision tests.

Usage:
  python scripts/get_env_discourse_intercoder.py draw
  python scripts/get_env_discourse_intercoder.py build --codes <codes csv>
  python scripts/get_env_discourse_intercoder.py compare <filled xlsx> --codes <codes csv>

Exports: ``FIELDS``, ``get_sample``, ``get_texts``, ``get_rows``, ``get_returned``,
``get_field_agreement``, ``set_workbooks``, ``main``.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from env_discourse import CODEBOOK_V12, DEFINITIONS  # noqa: E402
from get_env_discourse_inline import LETTERS  # noqa: E402
from get_env_discourse_recode import get_agreement, get_kappa  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
INLINE = REPO / "results" / "corporate_presidential" / "env_discourse" / "inline"
OUT = REPO / "results" / "corporate_presidential" / "env_discourse" / "intercoder"
SEED = 20261125
PER_CELL = 13
PLACEMENT_STRATA = ["passing_cluster", "substantive_cluster", "passing_cluster_by_term"]
GROUPS = ["calls_prepared", "calls_answers", "calls_questions", "reports"]
TERMS = ["obama", "trump_1", "biden", "trump_2"]
FIELDS = ["env_role", "specificity", "verifiability", "agency", "climate_vocabulary", "label", "policy_reference", "tone", "claim_cues",
          "recast_as_efficiency"]
MULTI = {"claim_cues"}
VALUES: dict[str, list[str]] = {f: list(LETTERS[f].values()) for f in FIELDS if f in LETTERS}
VALUES["recast_as_efficiency"] = ["True", "False"]


def get_sample(codes: pd.DataFrame, per_cell: int, seed: int) -> pd.DataFrame:
    """Stratified random sample: ``per_cell`` passages from each term by venue cell of the term-table
    strata, in a random order with neutral sample ids. Raises when a cell is too small. Pure."""
    pool = codes.loc[~codes["stratum"].isin(PLACEMENT_STRATA)]
    rng = np.random.default_rng(seed)
    parts = []
    for g in GROUPS:
        for t in TERMS:
            cell = pool.loc[(pool["group"] == g) & (pool["term"] == t)].sort_values("id")
            if len(cell) < per_cell:
                raise ValueError(f"cell {g}|{t} has {len(cell)} passages, fewer than {per_cell}")
            parts.append(cell.iloc[rng.choice(len(cell), per_cell, replace=False)])
    s = pd.concat(parts).iloc[rng.permutation(per_cell * len(GROUPS) * len(TERMS))]
    return pd.DataFrame({"sample_id": [f"S{i:03d}" for i in range(1, len(s) + 1)], "id": list(s["id"]),
                         "group": list(s["group"]), "term": list(s["term"])})


def get_texts(key: pd.DataFrame, blind: str) -> dict[str, tuple[str, str]]:
    """Passage id to (source label, first 100 words) from the local key and blind passage file. Pure."""
    by_n: dict[int, tuple[str, str]] = {}
    for line in blind.splitlines():
        m = re.match(r"^\[(\d+)\] \(([^)]*)\) (.*)$", line)
        if m:
            by_n[int(m.group(1))] = (m.group(2), m.group(3))
    return {str(i): by_n[int(n)] for i, n in zip(key["id"], key["n"])}


def get_rows(sample: pd.DataFrame, texts: dict[str, tuple[str, str]], codes: pd.DataFrame | None) -> pd.DataFrame:
    """One workbook row per sampled passage: sample id, source, text, then one column per field,
    filled from ``codes`` or left empty. Raises when a sampled passage has no text. Pure."""
    missing = [i for i in sample["id"] if i not in texts]
    if missing:
        raise ValueError(f"{len(missing)} sampled passages have no text, for example {missing[0]}")
    rows = pd.DataFrame({"sample_id": sample["sample_id"], "source": [texts[i][0] for i in sample["id"]],
                         "passage_first_100_words": [texts[i][1] for i in sample["id"]]})
    if codes is None:
        for f in FIELDS:
            rows[f] = ""
        return rows
    c = codes.set_index("id").loc[list(sample["id"])]
    for f in FIELDS:
        vals = [str(v) for v in c[f]]
        rows[f] = ["; ".join(sorted(v.split("|"))) if f in MULTI else v for v in vals]
    return rows


def get_returned(filled: pd.DataFrame) -> pd.DataFrame:
    """The co-author's codes, checked against the codebook values. Raises on a blank or unknown
    value, naming the sample id and field. Pure."""
    out = pd.DataFrame(filled[["sample_id", *FIELDS]]).copy()
    for f in FIELDS:
        clean = []
        for sid, v in zip(out["sample_id"], out[f]):
            s = "" if pd.isna(v) else str(v).strip()
            if s in ("TRUE", "FALSE", "true", "false"):
                s = s.capitalize()
            parts = [p.strip() for p in s.split(";")] if f in MULTI else [s]
            bad = [p for p in parts if p not in VALUES[f]]
            if bad:
                raise ValueError(f"{sid} {f}: value {bad[0]!r} is blank or not in the codebook")
            clean.append("; ".join(sorted(parts)))
        out[f] = clean
    return out


def get_field_agreement(mine: pd.DataFrame, theirs: pd.DataFrame) -> dict[str, dict[str, float | int | None]]:
    """Agreement and Cohen's kappa per field between two workbook tables keyed by sample id. Pure."""
    m = mine.set_index("sample_id").loc[list(theirs["sample_id"])]
    out: dict[str, dict[str, float | int | None]] = {}
    for f in FIELDS:
        a, b = [str(x) for x in m[f]], [str(x) for x in theirs[f]]
        out[f] = {"passages": len(a), "agreement": round(get_agreement(a, b), 3), "kappa": get_kappa(a, b)}
    return out


def set_workbooks(rows_labelled: pd.DataFrame, rows_blank: pd.DataFrame, out_dir: Path, codes_note: str) -> list[Path]:
    """Side effect: writes the labelled and blank workbooks (instructions, codebook and passage
    sheets, with drop-down lists) to ``out_dir``. Control characters Excel cannot store become
    spaces. Returns the two paths."""
    from openpyxl import Workbook
    from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
    from openpyxl.styles import Alignment, Font
    from openpyxl.worksheet.datavalidation import DataValidation
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, rows, labelled in (("passage_codes_208_claude.xlsx", rows_labelled, True), ("passage_codes_208.xlsx", rows_blank, False)):
        wb = Workbook()
        ins = wb.active
        assert ins is not None
        ins.title = "Instructions"
        lines = [f"Passage codes (second coder): environmental language in company passages, codebook {CODEBOOK_V12}",
                 "",
                 "Each row is the first 100 words of one passage from a company earnings call or sustainability report.",
                 "Code each passage on its own, from the text shown. Do not look up the company or the year.",
                 "Fill every coloured column on the Passages sheet with one value from its drop-down list.",
                 "claim_cues may take several values separated by '; ' (type them). Use none when nothing applies.",
                 "The Codebook sheet defines every field and value. When unsure, choose the closest value and note it in the comment column.",
                 f"{len(rows)} passages."]
        if labelled:
            lines += ["", f"This copy shows Claude's codes ({codes_note}). Do not send it to the second coder."]
        for i, t in enumerate(lines, 1):
            ins.cell(row=i, column=1, value=t)
        ins["A1"].font = Font(bold=True, size=13)
        ins.column_dimensions["A"].width = 120
        cb = wb.create_sheet("Codebook")
        cb.append(["field", "value", "definition"])
        for f in FIELDS:
            cb.append([f, "(field)", DEFINITIONS[f]["_field"]])
            for v in VALUES[f]:
                cb.append([f, v, DEFINITIONS[f].get(v, "")])
        for col, w in zip("ABC", (22, 32, 120)):
            cb.column_dimensions[col].width = w
        ps = wb.create_sheet("Passages")
        cols = list(rows.columns) + ["comment"]
        ps.append(cols)
        for r in rows.itertuples(index=False):
            ps.append([ILLEGAL_CHARACTERS_RE.sub(" ", v) if isinstance(v, str) else v for v in r] + [""])
        ps.freeze_panes = "D2"
        ps.column_dimensions["C"].width = 90
        for j, c in enumerate(cols, 1):
            ps.cell(row=1, column=j).font = Font(bold=True)
            if c in FIELDS:
                letter = ps.cell(row=1, column=j).column_letter
                ps.column_dimensions[letter].width = 22
                dv = DataValidation(type="list", formula1='"' + ",".join(VALUES[c]) + '"', allow_blank=True,
                                    errorStyle="warning" if c in MULTI else "stop")
                ps.add_data_validation(dv)
                dv.add(f"{letter}2:{letter}{len(rows) + 1}")
        for row in ps.iter_rows(min_row=2, min_col=3, max_col=3):
            for cell in row:
                cell.alignment = Alignment(wrap_text=True, vertical="top")
        wb.move_sheet("Passages", offset=-1)
        path = out_dir / name
        tmp = out_dir / (name + ".tmp")
        wb.save(tmp)
        tmp.replace(path)
        paths.append(path)
    return paths


def main() -> None:
    """Side effects: ``draw`` writes the committed sample ids; ``build`` writes two local workbooks;
    ``compare`` writes the committed agreement JSON. Each prints what it wrote."""
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["draw", "build", "compare"])
    p.add_argument("filled", nargs="?", help="filled workbook, for compare")
    p.add_argument("--codes", help="codes CSV with Claude's codes (repository-relative), for build and compare")
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.step == "draw":
        s = get_sample(pd.read_csv(INLINE / "codes.csv"), PER_CELL, SEED)
        s.to_csv(OUT / "sample_ids.csv", index=False)
        print(f"wrote {len(s)} sample ids")
        return
    if not a.codes:
        raise SystemExit("--codes is required for build and compare")
    sample = pd.read_csv(OUT / "sample_ids.csv")
    codes = pd.read_csv(REPO / a.codes)
    local = Path(os.environ["REAP_DATA"]).expanduser() / "env_discourse"
    texts = get_texts(pd.read_csv(local / "inline" / "key.csv"), (local / "inline" / "blind_passages.txt").read_text())
    mine = get_rows(sample, texts, codes)
    if a.step == "build":
        for path in set_workbooks(mine, get_rows(sample, texts, None), local / "intercoder", a.codes):
            print(f"wrote {path.name}")
        return
    theirs = get_returned(pd.read_excel(a.filled, sheet_name="Passages"))
    result = {"codes_compared": a.codes, "sample": "results/corporate_presidential/env_discourse/intercoder/sample_ids.csv",
              "by_field": get_field_agreement(mine, theirs)}
    (OUT / "agreement.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["by_field"], indent=1))


if __name__ == "__main__":
    main()
