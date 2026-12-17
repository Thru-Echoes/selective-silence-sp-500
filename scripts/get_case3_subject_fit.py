"""Placement check (code name subject_fit): does the neighbour rule or REAP's projection head put a company
passage in the cluster that fits its subject?

The sample is drawn on the 12-cluster k-means cut of the core map. It takes company passages
that pass the background comparison and that the two rules place in different clusters: 50 from
each source (prepared remarks, management answers, analysts' questions, reports), seed 20261128.

Each item shows the passage (first 100 words) and its two candidate clusters as A and B, in a
random order per item, so the coder cannot tell which rule chose which. Clusters appear under
neutral names (G01 to G12, in a random order) on a Cluster cards sheet. Each card holds the
cluster's ten most distinctive words and five presidential passages drawn at random, with no
description written by an analyst.

For each item the coder grades how well each option fits the passage, using the codebook's
subject-fit scale:
- subject: the same specific subject;
- broad_subject: only the same broad area;
- form_only: only the same kind of language or document form;
- neither.

The coder then says which option fits better: A, B or same.

Commands:
  draw                         committed sample ids and the hidden key (which letter is which rule); control
                               passages in the seeded draw are replaced (replaced_control_items.csv)
  build [--claude <codes txt>] local workbooks: blank, and (with --claude) Claude's answers
  compare <filled xlsx> [...]  committed results: share preferring each rule, by source; agreement between coders

Claude's codes file: one line per item, ``item|fit_A|fit_B|better``, with fits as
s/b/f/n (subject, broad, form only, neither) and better as A/B/S.

EXPLORATORY. Exports: ``FITS``, ``get_sample``, ``get_cards``, ``get_items``, ``get_answers``,
``get_result``, ``main``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from get_env_discourse_recode import get_agreement, get_kappa  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
NAME = "env_pres_unit_core_centred"
EXPL = REPO / "results" / "corporate_presidential" / "case3_rebuild" / "cut_exploration"
OUT = REPO / "results" / "corporate_presidential" / "case3_rebuild" / "subject_fit"
CUT = "kmeans_12"
SEED, PER_SOURCE, CARD_EXAMPLES, WORDS = 20261128, 50, 5, 10
SOURCES = ["calls_prepared", "calls_answers", "calls_questions", "reports"]
FITS = {"s": "subject", "b": "broad_subject", "f": "form_only", "n": "neither"}
BETTER = {"A": "A", "B": "B", "S": "same"}
SOURCE_LABEL = {"calls_prepared": "earnings call, prepared remarks", "calls_answers": "earnings call, management answer",
                "calls_questions": "earnings call, analyst question", "reports": "sustainability report"}


def get_sample(placed: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Items: ``PER_SOURCE`` disagreeing passages per source, a random A/B order and neutral item
    ids, in a random overall order. Columns: item, id, group, neighbour, head, a_is. Pure."""
    nb, hd = f"{CUT}__neighbour", f"{CUT}__head"
    pool = placed.loc[placed["group"].isin(SOURCES) & placed["passes"] & (placed[nb] >= 0) & (placed[hd] >= 0) & (placed[nb] != placed[hd])]
    rng = np.random.default_rng(seed)
    parts = []
    for g in SOURCES:
        cell = pool.loc[pool["group"] == g].sort_values("id")
        if len(cell) < PER_SOURCE:
            raise ValueError(f"{g}: only {len(cell)} disagreeing passages")
        parts.append(cell.iloc[rng.choice(len(cell), PER_SOURCE, replace=False)])
    s = pd.concat(parts).iloc[rng.permutation(PER_SOURCE * len(SOURCES))]
    return pd.DataFrame({"item": [f"F{i:03d}" for i in range(1, len(s) + 1)], "id": list(s["id"]), "group": list(s["group"]),
                         "neighbour": [int(v) for v in s[nb]], "head": [int(v) for v in s[hd]],
                         "a_is": list(rng.choice(["neighbour", "head"], len(s)))})


def get_replacements(sample: pd.DataFrame, placed: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Replace items whose passage is a company control passage (threshold-setting near-miss or
    unrelated text, not company environmental language) by a passage drawn at random from the same
    source's out-of-sample disagreements not already in the sample. Each replacement keeps the item
    id and its A/B order. Returns the corrected sample and a log of the replacements. Pure."""
    nb, hd = f"{CUT}__neighbour", f"{CUT}__head"
    kind = dict(zip(placed["id"], placed["kind"]))
    pool = placed.loc[placed["group"].isin(SOURCES) & placed["passes"] & placed["kind"].eq("out_of_sample") & (placed[nb] >= 0) & (placed[hd] >= 0)
                      & (placed[nb] != placed[hd])].sort_values("id")
    rng = np.random.default_rng(seed)
    out = sample.copy()
    used = set(out["id"])
    log = []
    for i in out.index[[kind[x] != "out_of_sample" for x in out["id"]]]:
        g = out.at[i, "group"]
        cand = pool.loc[(pool["group"] == g) & ~pool["id"].isin(used)]
        r = cand.iloc[int(rng.integers(len(cand)))]
        log.append({"item": out.at[i, "item"], "group": g, "old_id": out.at[i, "id"], "old_kind": kind[out.at[i, "id"]], "new_id": r["id"]})
        out.loc[i, ["id", "neighbour", "head"]] = [r["id"], int(r[nb]), int(r[hd])]
        used.add(r["id"])
    return out, pd.DataFrame(log)


def get_cards(clusters: list[int], words: dict[int, list[str]], examples: dict[int, list[str]], seed: int) -> pd.DataFrame:
    """Cluster cards under neutral names in a random order. Columns: card, cluster, words, example_1..n. Pure."""
    order = np.random.default_rng(seed + 1).permutation(len(clusters))
    rows = []
    for i, j in enumerate(order):
        c = clusters[int(j)]
        rows.append({"card": f"G{i + 1:02d}", "cluster": c, "words": ", ".join(words[c][:WORDS]),
                     **{f"example_{k + 1}": t for k, t in enumerate(examples[c][:CARD_EXAMPLES])}})
    return pd.DataFrame(rows)


def get_items(sample: pd.DataFrame, cards: pd.DataFrame, texts: dict[str, str]) -> pd.DataFrame:
    """Workbook rows: item, source, passage, option A card, option B card. Pure."""
    card_of = dict(zip(cards["cluster"], cards["card"]))
    a = [card_of[n if s == "neighbour" else h] for n, h, s in zip(sample["neighbour"], sample["head"], sample["a_is"])]
    b = [card_of[h if s == "neighbour" else n] for n, h, s in zip(sample["neighbour"], sample["head"], sample["a_is"])]
    return pd.DataFrame({"item": sample["item"], "source": [SOURCE_LABEL[g] for g in sample["group"]],
                         "passage_first_100_words": [" ".join(texts[i].split()[:100]) for i in sample["id"]], "option_A": a, "option_B": b,
                         "fit_A": "", "fit_B": "", "better": ""})


def get_answers(table: pd.DataFrame) -> pd.DataFrame:
    """Coder answers checked against the allowed values. Raises on a blank or unknown value. Pure."""
    out = pd.DataFrame(table[["item", "fit_A", "fit_B", "better"]]).copy()
    for col, allowed in (("fit_A", set(FITS.values())), ("fit_B", set(FITS.values())), ("better", set(BETTER.values()))):
        vals = ["" if pd.isna(v) else str(v).strip() for v in out[col]]
        bad = [(i, v) for i, v in zip(out["item"], vals) if v not in allowed]
        if bad:
            raise ValueError(f"{bad[0][0]} {col}: {bad[0][1]!r} is blank or not allowed")
        out[col] = vals
    return out


def get_result(sample: pd.DataFrame, answers: pd.DataFrame) -> dict[str, Any]:
    """Shares preferring each rule overall and by source, and the fit grades by rule. Pure."""
    if set(answers["item"]) != set(sample["item"]) or len(answers) != len(sample):
        missing, extra = sorted(set(sample["item"]) - set(answers["item"])), sorted(set(answers["item"]) - set(sample["item"]))
        raise ValueError(f"answers must cover every item exactly once; missing {missing[:5]}, extra {extra[:5]}, rows {len(answers)}")
    d = sample.merge(answers, on="item", validate="one_to_one")
    d["prefers"] = [("neighbour" if a == "neighbour" else "head") if b == "A" else ("head" if a == "neighbour" else "neighbour") if b == "B" else "same"
                    for a, b in zip(d["a_is"], d["better"])]
    d["fit_neighbour"] = np.where(d["a_is"] == "neighbour", d["fit_A"], d["fit_B"])
    d["fit_head"] = np.where(d["a_is"] == "neighbour", d["fit_B"], d["fit_A"])

    def shares(g: pd.DataFrame) -> dict[str, Any]:
        return {"items": int(len(g)), **{k: round(float((g["prefers"] == k).mean()), 3) for k in ("neighbour", "head", "same")},
                "fit_neighbour": {v: round(float((g["fit_neighbour"] == v).mean()), 3) for v in FITS.values()},
                "fit_head": {v: round(float((g["fit_head"] == v).mean()), 3) for v in FITS.values()}}
    return {"overall": shares(d), "by_source": {str(g): shares(sub) for g, sub in d.groupby("group")}}


def _local() -> Path:
    return Path(os.environ["REAP_DATA"]).expanduser() / "case3_rebuild" / "subject_fit"


def main() -> None:
    """Side effects: ``draw`` writes committed sample ids and key; ``build`` writes local workbooks
    holding text; ``compare`` writes the committed result JSON."""
    import run_case3_head as hd
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["draw", "build", "compare"])
    ap.add_argument("files", nargs="*")
    ap.add_argument("--claude")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.step == "draw":
        placed = pd.read_csv(EXPL / "placed.csv.gz")
        placed["passes"] = placed["passes"].astype(str).str.lower().eq("true")
        s, log = get_replacements(get_sample(placed, SEED), placed, SEED + 3)  # the first draw let 24 control passages in
        log.to_csv(OUT / "replaced_control_items.csv", index=False)
        s[["item", "id", "group"]].to_csv(OUT / "sample_ids.csv", index=False)
        s[["item", "neighbour", "head", "a_is"]].to_csv(OUT / "key.csv", index=False)
        print(f"drew {len(s)} items")
        return
    sample = pd.read_csv(OUT / "sample_ids.csv").merge(pd.read_csv(OUT / "key.csv"), on="item")
    local_map, out_map = hd.rb._map_dirs(NAME)
    ms = pd.read_parquet(local_map / "sample.parquet")
    lab = pd.read_csv(out_map / "clusters_by_rule.csv")["rule_now"].to_numpy()
    import ast
    mc = pd.read_csv(EXPL / f"map_clusters__{CUT}.csv")
    words = {int(c): list(ast.literal_eval(str(w))) for c, w in zip(mc["cluster"], mc["words"])}
    rng = np.random.default_rng(SEED + 2)
    examples = {}
    for c in sorted(set(lab.tolist())):
        t = list(ms.loc[lab == c, "text"])
        examples[c] = [" ".join(str(t[i]).split()[:60]) for i in rng.permutation(len(t))[:CARD_EXAMPLES]]
    cards = get_cards(sorted(words), words, examples, SEED)
    if a.step == "build":
        pool = pd.read_parquet(hd.rb._dd("placement", NAME) / "passages.parquet", columns=["id", "text"])
        texts = {str(i): str(t) for i, t in zip(pool["id"], pool["text"])}
        items = get_items(sample, cards, texts)
        cards[["card", "cluster"]].to_csv(OUT / "card_key.csv", index=False)
        mine = None
        if a.claude:
            got = {}
            for line in Path(a.claude).read_text().splitlines():
                if line.strip():
                    i, fa, fb, b = line.strip().split("|")
                    got[i] = (FITS[fa], FITS[fb], BETTER[b])
            if set(got) != set(items["item"]):
                raise SystemExit(f"Claude's codes cover {len(got)} of {len(items)} items")
            mine = items.assign(fit_A=[got[i][0] for i in items["item"]], fit_B=[got[i][1] for i in items["item"]],
                                better=[got[i][2] for i in items["item"]])
            get_answers(mine)
        _write_books(items, mine, cards.drop(columns=["cluster"]), _local())
        print("wrote workbooks to", _local())
        return
    results: dict[str, Any] = {"status": "EXPLORATORY", "cut": CUT, "map": NAME, "seed": SEED, "coders": {}}
    answers = {}
    for f in a.files:
        ans = get_answers(pd.read_excel(f, sheet_name="Items"))
        name = Path(f).stem
        answers[name] = ans
        results["coders"][name] = get_result(sample, ans)
    if len(answers) == 2:
        x, y = list(answers.values())
        m = x.merge(y, on="item", suffixes=("_1", "_2"))
        results["between_coders"] = {c: {"agreement": round(get_agreement(list(m[f"{c}_1"]), list(m[f"{c}_2"])), 3),
                                         "kappa": get_kappa(list(m[f"{c}_1"]), list(m[f"{c}_2"]))} for c in ("fit_A", "fit_B", "better")}
    (OUT / "result.json").write_text(json.dumps(results, indent=1) + "\n")
    print(json.dumps(results, indent=1))


def _write_books(items: pd.DataFrame, mine: pd.DataFrame | None, cards: pd.DataFrame, out: Path) -> None:
    """Side effect: writes placement_check_200.xlsx and, when ``mine`` is given,
    placement_check_200_claude.xlsx (temporary file, then rename)."""
    from openpyxl import Workbook
    from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
    from openpyxl.styles import Alignment, Font
    from openpyxl.worksheet.datavalidation import DataValidation
    out.mkdir(parents=True, exist_ok=True)
    books = [("placement_check_200.xlsx", items)] + ([("placement_check_200_claude.xlsx", mine)] if mine is not None else [])
    for name, rows in books:
        wb = Workbook()
        ins = wb.active
        assert ins is not None
        ins.title = "Instructions"
        lines = ["Placement check: which group of presidential passages does each company passage belong with?", "",
                 "Each item is the first 100 words of a company passage (earnings call or sustainability report) and two candidate groups, A and B.",
                 "Each group is described on the 'Cluster cards' sheet by its distinctive words and five example presidential passages.",
                 "For each item, grade how well each group fits the passage's SUBJECT:",
                 "  subject = same specific subject; broad_subject = only the same broad area (e.g. climate in general);",
                 "  form_only = only the same kind of language or document form (lists, legal wording, values talk); neither.",
                 "Then say which group fits better: A, B, or same.",
                 "Judge from the text alone. Do not guess the company, year or president. The order of A and B is random.",
                 f"{len(rows)} items."]
        if name.endswith("claude.xlsx"):
            lines += ["", "This copy holds Claude's answers. Do not send it to the second coder."]
        for i, t in enumerate(lines, 1):
            ins.cell(row=i, column=1, value=t)
        ins["A1"].font = Font(bold=True, size=13)
        ins.column_dimensions["A"].width = 130
        it = wb.create_sheet("Items")
        cols = list(rows.columns) + ["comment"]
        it.append(cols)
        for r in rows.itertuples(index=False):
            it.append([ILLEGAL_CHARACTERS_RE.sub(" ", v) if isinstance(v, str) else v for v in r] + [""])
        it.freeze_panes = "D2"
        it.column_dimensions["C"].width = 90
        for j, c in enumerate(cols, 1):
            it.cell(row=1, column=j).font = Font(bold=True)
            letter = it.cell(row=1, column=j).column_letter
            allowed = list(FITS.values()) if c in ("fit_A", "fit_B") else list(BETTER.values()) if c == "better" else None
            if allowed:
                dv = DataValidation(type="list", formula1='"' + ",".join(allowed) + '"', allow_blank=True)
                it.add_data_validation(dv)
                dv.add(f"{letter}2:{letter}{len(rows) + 1}")
                it.column_dimensions[letter].width = 16
        for row in it.iter_rows(min_row=2, min_col=3, max_col=3):
            for cell in row:
                cell.alignment = Alignment(wrap_text=True, vertical="top")
        cs = wb.create_sheet("Cluster cards")
        cs.append(list(cards.columns))
        for r in cards.itertuples(index=False):
            cs.append([ILLEGAL_CHARACTERS_RE.sub(" ", v) if isinstance(v, str) else v for v in r])
        for j in range(1, len(cards.columns) + 1):
            cs.column_dimensions[cs.cell(row=1, column=j).column_letter].width = 12 if j == 1 else 60
        for row in cs.iter_rows(min_row=2):
            for cell in row:
                cell.alignment = Alignment(wrap_text=True, vertical="top")
        tmp = out / (name + ".tmp")
        wb.save(tmp)
        tmp.replace(out / name)


if __name__ == "__main__":
    main()
