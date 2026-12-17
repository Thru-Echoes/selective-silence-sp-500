"""A local page for hand-coding the audit sample. EXPLORATORY.

``get_page`` returns one self-contained HTML file that shows the passages one
at a time with the coding rule, keeps the codes in the browser's local storage
and saves them as a CSV. The file holds passage text, so it is written under
$REAP_DATA only and never committed or published.

A spreadsheet version (``set_hand_sheet``, read back by ``get_sheet_labels``) holds the same
passages on one sheet for coding in Excel.

Exports: ``CODE_COLUMNS``, ``SOURCE_NAMES``, ``SUBJECTS``, ``REVIEW_HEADERS``, ``get_page``, ``get_hand_labels``,
``set_review_sheet``, ``get_review_labels``, ``set_hand_sheet``,
``get_sheet_labels``.
"""

from __future__ import annotations

import html
import json
from typing import Any

import pandas as pd

from case3_rebuild.rule import EXTENTS, KINDS, Label

CODE_COLUMNS = ("n", "id", "climate", "energy", "other_environment", "extent", "kind", "boilerplate", "note")
SOURCE_NAMES = {"pres_speech": "Presidential speech", "pres_written": "Presidential written", "calls_prepared": "Call: prepared remarks",
                "calls_answers": "Call: answer", "calls_questions": "Call: analyst question", "reports": "Report"}
SUBJECTS = {"none": (False, False), "climate": (True, False), "energy": (False, True), "climate and energy": (True, True)}
SHEET_HEADERS = ("n", "source", "date", "just before (context, not to be coded)", "passage", "subject", "other environment",
                 "extent", "kind", "boilerplate", "note")
SHEET_FIRST_ROW = 6  # rows 1-3 legend, row 4 headers, row 5 the example

_PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Hand coding: audit sample</title>
<style>
:root { --bg:#fbfaf7; --fg:#1d1d1b; --mute:#6b6a65; --line:#d9d6cd; --card:#ffffff; --accent:#1f5f8b; }
@media (prefers-color-scheme: dark) { :root { --bg:#17181a; --fg:#e9e7e1; --mute:#a09e97; --line:#3a3b3f; --card:#202226; --accent:#7fb8e0; } }
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--fg); font:16px/1.55 Georgia, 'Times New Roman', serif; }
main { max-width:860px; margin:0 auto; padding:20px 16px 80px; }
h1 { font-size:20px; margin:0 0 4px; } .mute { color:var(--mute); font-size:14px; }
.card { background:var(--card); border:1px solid var(--line); border-radius:6px; padding:16px; margin:14px 0; }
.context { color:var(--mute); font-size:15px; border-left:3px solid var(--line); padding-left:10px; margin-bottom:10px; }
.passage { white-space:pre-wrap; }
fieldset { border:1px solid var(--line); border-radius:6px; margin:10px 0; padding:8px 12px; }
legend { font:600 13px system-ui, sans-serif; color:var(--mute); padding:0 6px; }
label { font:15px system-ui, sans-serif; margin-right:16px; white-space:nowrap; }
button { font:600 14px system-ui, sans-serif; padding:8px 14px; border-radius:6px; border:1px solid var(--line); background:var(--card); color:var(--fg); cursor:pointer; }
button.primary { background:var(--accent); color:#fff; border-color:var(--accent); }
.bar { display:flex; gap:10px; align-items:center; flex-wrap:wrap; }
input[type=text] { width:100%; padding:8px; font:15px system-ui, sans-serif; border:1px solid var(--line); border-radius:6px; background:var(--card); color:var(--fg); }
details { margin:10px 0; } summary { cursor:pointer; font:600 14px system-ui, sans-serif; }
pre.rule { white-space:pre-wrap; font:14px/1.5 system-ui, sans-serif; }
</style></head><body><main>
<h1>Hand coding: audit sample</h1>
<div class="mute">Codes are kept in this browser as you go. Save the CSV when you stop; you can come back and continue. Keys: left and right arrows move between passages.</div>
<details><summary>The coding rule</summary><pre class="rule">__RULE__</pre></details>
<div class="bar"><button id="prev">Back</button><button id="next" class="primary">Next</button>
<span id="pos" class="mute"></span><span style="flex:1"></span><button id="save">Save codes as CSV</button></div>
<div class="card"><div class="mute" id="meta"></div><div class="context" id="context"></div><div class="passage" id="text"></div></div>
<fieldset><legend>Does any part make a statement about (tick all that apply)</legend>
<label><input type="checkbox" id="climate"> climate</label><label><input type="checkbox" id="energy"> energy</label>
<label><input type="checkbox" id="other_environment"> other environment</label></fieldset>
<fieldset><legend>How much of the passage is the climate or energy statement</legend>__EXTENTS__</fieldset>
<fieldset><legend>What the main climate or energy statement does</legend>__KINDS__</fieldset>
<fieldset><legend>Other</legend><label><input type="checkbox" id="boilerplate"> standard legal or procedural text</label>
<label><input type="checkbox" id="done"> coded</label></fieldset>
<input type="text" id="note" placeholder="Note (optional)">
</main><script>
const ROWS = __ROWS__;
const KEY = "c3-hand-coding-v1";
let codes = JSON.parse(localStorage.getItem(KEY) || "{}");
let at = Math.min(Object.values(codes).filter(c => c.done).length, ROWS.length - 1);
const $ = id => document.getElementById(id);
function radio(name) { const r = document.querySelector(`input[name=${name}]:checked`); return r ? r.value : ""; }
function store() {
  const r = ROWS[at];
  codes[r.id] = { n: r.n, climate: $("climate").checked, energy: $("energy").checked, other_environment: $("other_environment").checked,
    extent: radio("extent"), kind: radio("kind"), boilerplate: $("boilerplate").checked, note: $("note").value, done: $("done").checked };
  localStorage.setItem(KEY, JSON.stringify(codes));
}
function show() {
  const r = ROWS[at], c = codes[r.id] || {};
  $("meta").textContent = `Passage ${r.n} of ${ROWS.length} · ${r.group.replace("_", " ")} · ${r.date || "no date"}`;
  $("context").textContent = r.context ? "Just before: " + r.context : "";
  $("context").style.display = r.context ? "block" : "none";
  $("text").textContent = r.text;
  for (const k of ["climate", "energy", "other_environment", "boilerplate", "done"]) $(k).checked = !!c[k];
  for (const name of ["extent", "kind"]) document.querySelectorAll(`input[name=${name}]`).forEach(x => x.checked = x.value === (c[name] || ""));
  $("note").value = c.note || "";
  $("pos").textContent = `${Object.values(codes).filter(c => c.done).length} coded`;
}
function move(d) { $("done").checked = true; store(); at = Math.max(0, Math.min(ROWS.length - 1, at + d)); show(); window.scrollTo(0, 0); }
$("next").onclick = () => move(1); $("prev").onclick = () => { store(); at = Math.max(0, at - 1); show(); };
document.addEventListener("keydown", e => { if (e.target.id === "note") return; if (e.key === "ArrowRight") move(1); if (e.key === "ArrowLeft") $("prev").onclick(); });
$("save").onclick = () => { store();
  const cols = __COLUMNS__;
  const esc = v => `"${String(v ?? "").replaceAll('"', '""')}"`;
  const lines = [cols.join(",")].concat(ROWS.filter(r => codes[r.id] && codes[r.id].done).map(r => cols.map(k => esc(k === "id" ? r.id : codes[r.id][k])).join(",")));
  const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([lines.join("\\n")], {type: "text/csv"}));
  a.download = "hand_codes.csv"; a.click(); };
show();
</script></body></html>
"""


def _radios(name: str, values: tuple[str, ...]) -> str:
    return "".join(f'<label><input type="radio" name="{name}" value="{v}"> {v}</label>' for v in values)


def get_page(rows: list[dict[str, Any]], rule_text: str) -> str:
    """The coding page for ``rows`` (dicts with n, id, group, date, context, text). Pure."""
    shown = [{k: r[k] for k in ("n", "id", "group", "date", "context", "text")} for r in rows]
    return (
        _PAGE.replace("__RULE__", html.escape(rule_text))
        .replace("__EXTENTS__", _radios("extent", EXTENTS))
        .replace("__KINDS__", _radios("kind", KINDS))
        .replace("__COLUMNS__", json.dumps(list(CODE_COLUMNS)))
        .replace("__ROWS__", json.dumps(shown, ensure_ascii=False).replace("</", "<\\/"))
    )


def get_hand_labels(codes: pd.DataFrame) -> dict[str, Label]:
    """Labels from a saved hand-coding CSV (columns ``CODE_COLUMNS``). Pure.

    A row without an extent gets 'none' when neither climate nor energy is ticked; evidence is
    not coded by hand. Raises ValueError on an unknown extent or kind.
    """
    out: dict[str, Label] = {}
    for r in codes.to_dict(orient="records"):
        flags = {k: str(r[k]).strip().lower() in ("true", "1", "yes", "y") for k in ("climate", "energy", "other_environment", "boilerplate")}
        scope = flags["climate"] or flags["energy"]
        extent = str(r.get("extent") or "").strip() or ("none" if not scope else "")
        kind = str(r.get("kind") or "").strip() or ("none" if not scope else "")
        if extent == "nan":
            extent = "none" if not scope else ""
        if kind == "nan":
            kind = "none" if not scope else ""
        if extent not in EXTENTS or kind not in KINDS:
            raise ValueError(f"{r['id']}: extent {extent!r} or kind {kind!r} is not a known value")
        out[str(r["id"])] = Label(
            id=str(r["id"]), evidence="", evidence_found=True,
            consistent=(extent != "none") == scope and (kind != "none") == scope, extent=extent, kind=kind, **flags,
        )
    return out


def set_hand_sheet(rows: list[dict[str, Any]], path: Any) -> None:
    """Write the passages to one Excel sheet for hand coding. Side effect: writes ``path``.

    ``rows`` are dicts with n, group, date, context and text. The sheet has a three-line legend,
    a header row, one made-up example row and one row per passage; the cells to fill are yellow
    and offer their allowed values as a list. The file holds passage text and stays outside the
    repository.
    """
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation

    wb = Workbook()
    ws = wb.active
    if ws is None:
        raise RuntimeError("no worksheet")
    ws.title = "passages"
    base, bold = Font(name="Arial", size=10), Font(name="Arial", size=10, bold=True)
    fill, head = PatternFill("solid", fgColor="FFF2CC"), PatternFill("solid", fgColor="D9E1F2")
    legend = [
        "Hand coding of the audit passages. Fill the yellow columns only. Full rule: hand_coding_rule.txt in this folder. Row 5 is a made-up example.",
        "SUBJECT is the only required column: does any part of the passage make a statement (claim, commitment, decision or question) about climate, about energy, about both, "
        "or about neither (none)? A brief clause is enough. Everything else is optional and can be left blank.",
        "Worth filling when subject is not none: EXTENT = how much of the passage the statement takes up (central: most of it; part: a sentence or more; passing: a clause or list item). "
        "Optional: KIND = commitment (own future action), action (done or under way), claim (description, opinion, forecast), question. OTHER ENVIRONMENT: y for water, waste, "
        "pollution, nature or weather with no stated tie to climate. BOILERPLATE: y for legal or procedural text.",
    ]
    for i, text in enumerate(legend, 1):
        ws.cell(row=i, column=1, value=text).font = bold if i == 1 else base
        ws.merge_cells(start_row=i, start_column=1, end_row=i, end_column=len(SHEET_HEADERS))
        ws.cell(row=i, column=1).alignment = Alignment(wrap_text=True, vertical="top")
        ws.row_dimensions[i].height = 18 if i == 1 else 46 if i == 3 else 32
    for j, name in enumerate(SHEET_HEADERS, 1):
        c = ws.cell(row=4, column=j, value=name)
        c.font, c.fill, c.alignment = bold, head, Alignment(wrap_text=True, vertical="top")
    example = ["example", "Call: answer", "2020-01-01", "... and what is your target for emissions by the end of the decade?",
               "Yes. We expect to cut them by half by 2030, and we will say more at the investor day. On margins, the quarter was in line.",
               "climate", "", "part", "commitment", "", "made-up row showing the format"]
    from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE

    def clean(value: Any) -> str:
        """Text without the control characters a worksheet cannot hold (PDF text carries some)."""
        return "" if value is None or value != value else ILLEGAL_CHARACTERS_RE.sub(" ", str(value))

    body = [example] + [[r["n"], SOURCE_NAMES.get(str(r["group"]), str(r["group"])), clean(r.get("date")), clean(r.get("context")),
                         clean(r["text"]), "", "", "", "", "", ""] for r in rows]
    for i, values in enumerate(body, 5):
        for j, value in enumerate(values, 1):
            c = ws.cell(row=i, column=j, value=value)
            c.font = base
            c.alignment = Alignment(wrap_text=True, vertical="top")
            if j >= 6:
                c.fill = fill
    last = 4 + len(body)
    for col, values in (("F", list(SUBJECTS)), ("G", ["y"]), ("H", [e for e in EXTENTS if e != "none"]),
                        ("I", [k for k in KINDS if k != "none"]), ("J", ["y"])):
        dv = DataValidation(type="list", formula1='"' + ",".join(values) + '"', allow_blank=True)
        ws.add_data_validation(dv)
        dv.add(f"{col}5:{col}{last}")
    for col, width in zip("ABCDEFGHIJK", (8, 22, 12, 42, 95, 18, 13, 11, 13, 12, 30)):
        ws.column_dimensions[col].width = width
    ws.freeze_panes = "A5"
    wb.save(path)


def get_sheet_labels(sheet: pd.DataFrame, key: pd.DataFrame) -> dict[str, Label]:
    """Labels from a filled hand-coding sheet. Pure.

    ``sheet`` is the sheet read with its header row (columns ``SHEET_HEADERS``); ``key`` maps n to
    the passage id (the hand_coding.csv written with the sheet). A row counts as coded when its
    subject is filled; the example row is skipped. Extent and kind may be left blank on an
    in-scope row: they are then stored as '' (not coded) and left out when agreement on them is
    computed. Raises ValueError for an unknown subject, or for an extent or kind that is filled
    with something other than its allowed values, naming the rows.
    """
    ids = dict(zip(key["n"].astype(int), key["id"].astype(str)))
    out: dict[str, Label] = {}
    bad: list[str] = []
    for r in sheet.to_dict(orient="records"):
        subject = str(r.get("subject") or "").strip().lower()
        if str(r.get("n")).strip().lower() == "example" or subject in ("", "nan"):
            continue
        n = int(float(str(r["n"])))
        if subject not in SUBJECTS or n not in ids:
            bad.append(f"row n={r['n']}: subject {subject!r}")
            continue
        climate, energy = SUBJECTS[subject]
        scope = climate or energy

        def cell(name: str) -> str:
            v = str(r.get(name) or "").strip().lower()
            return "" if v == "nan" else v

        extent, kind = (cell("extent"), cell("kind")) if scope else ("none", "none")
        if extent not in (*EXTENTS, "") or kind not in (*KINDS, "") or (scope and "none" in (extent, kind)):
            bad.append(f"row n={n}: extent {extent!r}, kind {kind!r}")
            continue
        out[ids[n]] = Label(id=ids[n], climate=climate, energy=energy, other_environment=cell("other environment") in ("y", "yes", "true", "1"),
                            extent=extent, kind=kind, boilerplate=cell("boilerplate") in ("y", "yes", "true", "1"), evidence="",
                            evidence_found=True, consistent=True)
    if bad:
        raise ValueError("fix these rows of the hand-coding sheet: " + "; ".join(bad[:20]))
    return out


REVIEW_HEADERS = ("n", "source", "date", "just before (context)", "passage", "the model says", "words the model points to", "your verdict", "note")
VERDICTS = ("ok", *SUBJECTS)


def get_subject(label: Label) -> str:
    """The subject of a label in the words of the sheets: none, climate, energy, or climate and energy. Pure."""
    return next(name for name, flags in SUBJECTS.items() if flags == (label.climate, label.energy))


def set_review_sheet(rows: list[dict[str, Any]], labels: dict[str, Label], path: Any) -> None:
    """Write the audit passages with a model's label next to each, for a quick review. Side effect:
    writes ``path``.

    ``rows`` are dicts with n, id, group, date, context and text; ``labels`` holds the model's label
    of every row. The reviewer fills one yellow cell per passage: 'ok' when the model's subject is
    right, else the right subject. The review is not blind, so it shows whether the reviewer
    accepts the model's labels, not what the reviewer would have chosen unprompted. The file holds
    passage text and stays outside the repository.
    """
    from openpyxl import Workbook
    from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation

    def clean(value: Any) -> str:
        return "" if value is None or value != value else ILLEGAL_CHARACTERS_RE.sub(" ", str(value))

    wb = Workbook()
    ws = wb.active
    if ws is None:
        raise RuntimeError("no worksheet")
    ws.title = "review"
    base, bold = Font(name="Arial", size=10), Font(name="Arial", size=10, bold=True)
    fill, head = PatternFill("solid", fgColor="FFF2CC"), PatternFill("solid", fgColor="D9E1F2")
    legend = [
        "Quick review of the model's labels. For each passage, fill the yellow cell: ok when the model's subject is right, else the right subject.",
        "The model's subject says whether any part of the passage makes a statement about climate, about energy, about both, or about neither (none). "
        "A brief clause is enough. In brackets: how much of the passage the statement takes up. Rows you leave blank count as not reviewed.",
    ]
    for i, text in enumerate(legend, 1):
        ws.cell(row=i, column=1, value=text).font = bold if i == 1 else base
        ws.merge_cells(start_row=i, start_column=1, end_row=i, end_column=len(REVIEW_HEADERS))
        ws.cell(row=i, column=1).alignment = Alignment(wrap_text=True, vertical="top")
        ws.row_dimensions[i].height = 18 if i == 1 else 32
    for j, name in enumerate(REVIEW_HEADERS, 1):
        c = ws.cell(row=3, column=j, value=name)
        c.font, c.fill, c.alignment = bold, head, Alignment(wrap_text=True, vertical="top")
    for i, r in enumerate(rows, 4):
        lab = labels[str(r["id"])]
        says = get_subject(lab) + (f" ({lab.extent})" if lab.in_scope else "")
        values = [r["n"], SOURCE_NAMES.get(str(r["group"]), str(r["group"])), clean(r.get("date")), clean(r.get("context")), clean(r["text"]),
                  says, clean(lab.evidence), "", ""]
        for j, value in enumerate(values, 1):
            c = ws.cell(row=i, column=j, value=value)
            c.font = bold if j == 6 else base
            c.alignment = Alignment(wrap_text=True, vertical="top")
            if j >= 8:
                c.fill = fill
    dv = DataValidation(type="list", formula1='"' + ",".join(VERDICTS) + '"', allow_blank=True)
    ws.add_data_validation(dv)
    dv.add(f"H4:H{3 + len(rows)}")
    for col, width in zip("ABCDEFGHI", (8, 22, 12, 38, 90, 20, 34, 18, 30)):
        ws.column_dimensions[col].width = width
    ws.freeze_panes = "A4"
    wb.save(path)


def get_review_labels(sheet: pd.DataFrame, key: pd.DataFrame, labels: dict[str, Label]) -> dict[str, Label]:
    """Labels from a filled review sheet: the model's label where the verdict is 'ok', the reviewer's
    subject otherwise (its extent and kind then count as not coded). Pure.

    ``sheet`` is the sheet read with its header row (columns ``REVIEW_HEADERS``); ``key`` maps n to
    the passage id; ``labels`` are the model's labels the sheet showed. Rows without a verdict are
    left out. Raises ValueError for a verdict outside ``VERDICTS``, naming the rows.
    """
    ids = dict(zip(key["n"].astype(int), key["id"].astype(str)))
    out: dict[str, Label] = {}
    bad: list[str] = []
    for r in sheet.to_dict(orient="records"):
        verdict = str(r.get("your verdict") or "").strip().lower()
        if verdict in ("", "nan"):
            continue
        n = int(float(str(r["n"])))
        if verdict not in VERDICTS or n not in ids:
            bad.append(f"row n={r['n']}: verdict {verdict!r}")
            continue
        model = labels[ids[n]]
        if verdict == "ok" or SUBJECTS[verdict] == (model.climate, model.energy):
            out[ids[n]] = model
            continue
        climate, energy = SUBJECTS[verdict]
        blank = "" if climate or energy else "none"
        out[ids[n]] = model.model_copy(update={"climate": climate, "energy": energy, "extent": blank, "kind": blank, "evidence": "",
                                               "evidence_found": True, "consistent": True})
    if bad:
        raise ValueError("fix these rows of the review sheet: " + "; ".join(bad[:20]))
    return out
