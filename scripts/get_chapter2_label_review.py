"""Cluster label review: a workbook in which an expert in the domain reads the 12 clusters of the
third case's reference map and judges the labels the chapter prints (item C of
``docs/2026-11-25-chapter2-additions-plan.md``).

Two steps, so the reader is not led by the chapter's wording. Sheet 1 shows each cluster under a
neutral name (G01 to G12, in a random order) with its distinctive terms and ten reference units,
seven drawn at random and three from near the cluster's edge; the reader writes an own label and
says whether the cluster reads as one subject, one kind of document, one speaker, or mixed.
Sheet 2 shows the chapter's label for each card; the reader says whether it fits (yes, partly,
no) and gives a better label when it does not.

Subcommands:
- ``build``: draw the sample, write the committed files (labels, cards, sample, record; no text)
  and the local workbook ``$REAP_DATA/case3_rebuild/label_review/5_cluster_label_review_12.xlsx``.
- ``count <filled workbook> [--labels <step 2 file>]``: check every answer and write
  ``answers.csv`` and ``result.json``. ``--labels`` names the step 2 file when the two steps are
  in separate workbooks.
- ``count-step1 <workbook>``: check and write the blind own labels alone (``answers_step1.csv``,
  ``result_step1.json``), for when step 2 is not yet filled.

Answers count only when a person filled the workbook. Seeds: positions 70 (sample) and 71 (card
order) of ``seeds/analysis_seed_manifest_v2.json``.
Side effects: reads the committed map files and the local map; writes the files named above.
Exports: ``CHAPTER_LABELS``, ``get_review_sample``, ``get_cards``, ``set_workbook``,
``get_reader``, ``get_step1_answers``, ``get_answers``, ``get_counts``, ``main``.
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
from chapter2_additions import reference as rf  # noqa: E402
from source_combinations import records as rc  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results/corporate_presidential/case3_rebuild/label_review"
BOOK = "5_cluster_label_review_12.xlsx"
SAMPLE_POSITION, CARD_POSITION = 70, 71
PER_CLUSTER, NEAR_EDGE, EDGE_QUANTILE, MAX_WORDS = 10, 3, 0.2, 120
FITS = ["yes", "partly", "no"]
READS_AS = ["one subject", "one kind of document", "one speaker", "mixed"]
# Table 2.6 of Chapter 2, draft version 13.
CHAPTER_LABELS = {
    0: "Clean-energy investment and jobs: tax credits, electric vehicles, solar",
    1: "Unscripted talk on the environment: forests, water, campaign asides",
    2: "Climate change as a global problem: Paris, Glasgow, carbon, other countries",
    3: "Landscapes described in monument proclamations",
    4: "Conservation and public lands: parks, forests, stewardship",
    5: "Executive-order and regulatory language",
    6: "Management clauses of monument proclamations",
    7: "Lead pipes and drinking-water infrastructure",
    8: "Climate disasters and extreme weather",
    9: "Burn pits and the toxic exposure of veterans",
    10: "International wildlife trade",
    11: "The Flint water crisis",
}


def _take(rng: np.random.Generator, pool: pd.DataFrame, n: int, seen: set[str]) -> pd.DataFrame:
    """``n`` rows of ``pool`` at random, units from documents not yet seen first. Pure given rng."""
    order = pool.iloc[rng.permutation(len(pool))]
    fresh = order[~order["parent"].isin(seen)].drop_duplicates("parent")
    picked = fresh.head(n)
    if len(picked) < n:
        rest = order[~order["id"].isin(picked["id"])]
        picked = pd.concat([picked, rest.head(n - len(picked))])
    seen.update(picked["parent"])
    return picked


def get_review_sample(frame: pd.DataFrame, silhouettes: np.ndarray, seed: int) -> pd.DataFrame:
    """Ten units per cluster, three from the lowest fifth of the cluster's silhouette values.

    ``frame`` holds id, chapter_cluster, parent and n_words in row order; ``silhouettes`` the
    silhouette value of each row on the map. Output columns: cluster, position (1 to 10, in a
    random order), id, near_edge, silhouette, n_words. Pure given the seed."""
    rng = np.random.default_rng(seed)
    d = frame.assign(silhouette=silhouettes)
    parts = []
    for c in sorted(d["chapter_cluster"].unique()):
        sub = pd.DataFrame(d[d["chapter_cluster"] == c])
        cut = float(np.quantile(sub["silhouette"], EDGE_QUANTILE))
        seen: set[str] = set()
        edge = _take(rng, pd.DataFrame(sub[sub["silhouette"] <= cut]), NEAR_EDGE, seen).assign(
            near_edge=True
        )
        rest = _take(
            rng, pd.DataFrame(sub[~sub["id"].isin(edge["id"])]), PER_CLUSTER - NEAR_EDGE, seen
        ).assign(near_edge=False)
        both = pd.concat([edge, rest])
        both["position"] = rng.permutation(len(both)) + 1
        parts.append(both.sort_values("position"))
    out = pd.concat(parts, ignore_index=True).rename(columns={"chapter_cluster": "cluster"})
    return pd.DataFrame(out[["cluster", "position", "id", "near_edge", "silhouette", "n_words"]])


def get_cards(
    sample: pd.DataFrame, words: dict[int, list[str]], labels: dict[int, str], seed: int
) -> pd.DataFrame:
    """Neutral card names G01, G02, ... in a random order of clusters, with each cluster's terms
    and the chapter's label. Pure given the seed."""
    clusters = sorted(sample["cluster"].unique())
    order = np.random.default_rng(seed).permutation(len(clusters))
    rows = [
        {
            "card": f"G{i + 1:02d}",
            "cluster": int(clusters[j]),
            "terms": ", ".join(words[int(clusters[j])]),
            "chapter_label": labels[int(clusters[j])],
        }
        for i, j in enumerate(order)
    ]
    return pd.DataFrame(rows)


def _clip(text: str) -> str:
    words = str(text).split()
    return " ".join(words[:MAX_WORDS]) + (" ..." if len(words) > MAX_WORDS else "")


def set_workbook(
    cards: pd.DataFrame, sample: pd.DataFrame, texts: dict[str, str], out: Path
) -> Path:
    """Write the two-step workbook. ``sample`` holds cluster, position and id; ``texts`` maps id to
    text. Side effect: writes one file (temporary file, then rename)."""
    from openpyxl import Workbook
    from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
    from openpyxl.styles import Alignment, Font
    from openpyxl.worksheet.datavalidation import DataValidation

    def clean(v: Any) -> Any:
        return ILLEGAL_CHARACTERS_RE.sub(" ", v) if isinstance(v, str) else v

    wb = Workbook()
    me = wb.active
    assert me is not None
    me.title = "Read me"
    lines = [
        "Cluster label review: twelve groups of presidential passages about the environment",
        "",
        "Each group (G01 to G12) is shown by its distinctive terms and ten of its passages. "
        "Three of the ten come from near the group's edge, so they may fit it less well. "
        "The order of groups is random.",
        "Step 1. Read sheet '1 Passages'. Then, on sheet '1 Answers', for every group write "
        "your own short label and say whether the group reads as one subject, "
        "one kind of document, one speaker, or mixed.",
        "Step 2. Only after step 1 is done for all twelve groups, open sheet '2 Labels'. "
        "For each group, say whether the label shown fits (yes, partly, no). "
        "If partly or no, write a better label.",
        "Judge from the text alone. It should take about an hour.",
        "",
        "Reader:",
        "Date:",
    ]
    for i, t in enumerate(lines, 1):
        me.cell(row=i, column=1, value=t)
    me["A1"].font = Font(bold=True, size=13)
    me.column_dimensions["A"].width = 120
    ps = wb.create_sheet("1 Passages")
    ps.append(["group", "terms", "passage number", "passage"])
    by_card = cards.set_index("cluster")
    for card in cards.to_dict("records"):
        rows = pd.DataFrame(sample[sample["cluster"] == card["cluster"]]).sort_values(by="position")
        for j, r in enumerate(rows.to_dict("records")):
            ps.append(
                [
                    card["card"],
                    clean(card["terms"]) if j == 0 else "",
                    int(r["position"]),
                    clean(_clip(texts[str(r["id"])])),
                ]
            )
    ps.column_dimensions["B"].width = 30
    ps.column_dimensions["D"].width = 110
    for row in ps.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
    one = wb.create_sheet("1 Answers")
    one.append(["group", "own_label", "reads_as"])
    for card in cards.to_dict("records"):
        one.append([card["card"], "", ""])
    two = wb.create_sheet("2 Labels")
    two.append(["group", "label shown", "label_fits", "better_label"])
    for card in cards.to_dict("records"):
        two.append(
            [card["card"], clean(str(by_card.loc[card["cluster"], "chapter_label"])), "", ""]
        )
    for sheet, col, allowed in ((one, "C", READS_AS), (two, "C", FITS)):
        dv = DataValidation(type="list", formula1='"' + ",".join(allowed) + '"', allow_blank=True)
        sheet.add_data_validation(dv)
        dv.add(f"{col}2:{col}{len(cards) + 1}")
        sheet.column_dimensions["B"].width = 70
        sheet.column_dimensions["C"].width = 22
        sheet.column_dimensions["D"].width = 50
        for c in sheet[1]:
            c.font = Font(bold=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    wb.save(tmp)
    tmp.replace(out)
    return out


def _rows(workbook: Path, sheet: str) -> dict[str, list[Any]]:
    """Rows of one sheet keyed by the first column, header skipped. Reads one file."""
    from openpyxl import load_workbook

    wb = load_workbook(workbook, read_only=True)
    if sheet not in wb.sheetnames:
        raise ValueError(f"{workbook.name} has no sheet {sheet!r}")
    return {
        str(r[0]): list(r[1:]) for r in wb[sheet].iter_rows(min_row=2, values_only=True) if r[0]
    }


def _text(v: Any) -> str:
    return str(v).strip() if v is not None else ""


def get_reader(workbook: Path) -> dict[str, str]:
    """The 'Reader:' and 'Date:' entries of the Read me sheet. Raises ValueError when either is
    blank. Reads one file."""
    from openpyxl import load_workbook

    wb = load_workbook(workbook, read_only=True)
    found = {}
    for r in wb["Read me"].iter_rows(values_only=True):
        cell = _text(r[0]) if r else ""
        for key in ("Reader:", "Date:"):
            if cell.startswith(key):
                found[key[:-1].lower()] = cell[len(key):].strip()
    if not found.get("reader") or not found.get("date"):
        raise ValueError(f"reader or date blank on the Read me sheet: {found}")
    return found


def get_step1_answers(workbook: Path, cards: pd.DataFrame) -> pd.DataFrame:
    """The reader's own labels, one row per card. Raises ValueError naming every card whose own
    label is blank or whose reads_as is not a listed value. Reads one file."""
    one = _rows(workbook, "1 Answers")
    problems, out = [], []
    for card in cards.to_dict("records"):
        own, reads = (_text(v) for v in (one.get(card["card"]) or ["", ""])[:2])
        if not own:
            problems.append(f"{card['card']} own_label blank")
        if reads not in READS_AS:
            problems.append(f"{card['card']} reads_as {reads!r}")
        out.append({"card": card["card"], "cluster": card["cluster"], "own_label": own, "reads_as": reads})
    if problems:
        raise ValueError("; ".join(problems))
    return pd.DataFrame(out)


def get_answers(workbook: Path, cards: pd.DataFrame, labels_workbook: Path | None = None) -> pd.DataFrame:
    """The reader's answers, one row per card. Sheet '2 Labels' is read from ``labels_workbook``
    when given (the two steps in separate files), else from ``workbook``. Raises ValueError naming
    every card and field that is blank, holds an unlisted value, or lacks a better label after
    'partly' or 'no'. Reads one or two files."""
    first = get_step1_answers(workbook, cards)
    two = _rows(labels_workbook or workbook, "2 Labels")
    problems, out = [], []
    for row in first.to_dict("records"):
        _, fits, better = (_text(v) for v in (two.get(row["card"]) or ["", "", ""])[:3])
        if fits not in FITS:
            problems.append(f"{row['card']} label_fits {fits!r}")
        elif fits in ("partly", "no") and not better:
            problems.append(f"{row['card']} better_label blank")
        out.append({**row, "label_fits": fits, "better_label": better})
    if problems:
        raise ValueError("; ".join(problems))
    return pd.DataFrame(out)


def get_counts(answers: pd.DataFrame) -> dict[str, Any]:
    """Counts of the answers and the better labels by cluster. Pure."""
    return {
        "label_fits": {f: int((answers["label_fits"] == f).sum()) for f in FITS},
        "reads_as": {r: int((answers["reads_as"] == r).sum()) for r in READS_AS},
        "better_labels": {
            str(r["cluster"]): r["better_label"]
            for r in answers.to_dict("records")
            if r["better_label"]
        },
        "clusters": int(len(answers)),
    }


def _write_frame(frame: pd.DataFrame, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    frame.to_csv(tmp, index=False)
    tmp.replace(path)


def run_build() -> None:
    """Draw the sample and write the committed files and the local workbook. Side effects: see the
    module docstring."""
    from sklearn.metrics import silhouette_samples

    data = Path(os.environ["REAP_DATA"]).expanduser()
    local = data / "case3_rebuild/speech_map" / rf.NAME
    committed = rf.get_committed_reference(REPO)
    sample_csv = pd.read_csv(REPO / rf.MAP_REL / "sample.csv")
    frame = committed.assign(n_words=sample_csv["n_words"].to_numpy())
    consensus = np.load(local / "maps_draw1/nc18_nn30_md0.0.npz")["consensus"]
    sil = np.asarray(silhouette_samples(consensus, committed["chapter_cluster"].to_numpy()))
    seeds = rf.get_research_seeds(REPO)
    sample = get_review_sample(frame, sil, seeds[SAMPLE_POSITION])
    words = {
        int(k): list(v)
        for k, v in json.loads((REPO / rf.MAP_REL / "cluster_words.json").read_text())[
            "words"
        ].items()
    }
    cards = get_cards(sample, words, CHAPTER_LABELS, seeds[CARD_POSITION])
    sample = sample.merge(cards[["card", "cluster"]], on="cluster")
    texts_frame = pd.read_parquet(local / "sample.parquet", columns=["id", "text"])
    texts = {str(i): str(t) for i, t in zip(texts_frame["id"], texts_frame["text"])}
    book = set_workbook(cards, sample, texts, data / "case3_rebuild/label_review" / BOOK)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "chapter_labels.json").write_text(
        json.dumps(
            {
                "source": "Chapter 2, draft version 13, Table 2.6",
                "labels": {str(k): v for k, v in CHAPTER_LABELS.items()},
            },
            indent=1,
        )
        + "\n"
    )
    _write_frame(cards, OUT / "cards.csv")
    _write_frame(
        pd.DataFrame(
            sample.loc[
                :, ["card", "cluster", "position", "id", "near_edge", "silhouette", "n_words"]
            ]
        ),
        OUT / "sample.csv",
    )
    commit, dirty = rc.get_code_state(REPO)
    words_total = int(sum(min(int(n), MAX_WORDS) for n in sample["n_words"]))
    record = rc.StepRecord(
        step="chapter2_cluster_label_review_build",
        script="scripts/get_chapter2_label_review.py",
        code_commit=commit,
        code_dirty=dirty,
        inputs=[
            rc.get_file_ref("map", local / "maps_draw1/nc18_nn30_md0.0.npz", REPO, data),
            rc.get_file_ref("texts", local / "sample.parquet", REPO, data),
            rc.get_file_ref("clusters", REPO / rf.MAP_REL / "clusters_by_rule.csv", REPO, data),
            rc.get_file_ref("terms", REPO / rf.MAP_REL / "cluster_words.json", REPO, data),
        ],
        outputs=[
            *(
                rc.get_file_ref("committed", OUT / n, REPO, data)
                for n in ("chapter_labels.json", "cards.csv", "sample.csv")
            ),
            rc.get_file_ref("workbook", book, REPO, data),
        ],
        seeds={
            "manifest": "seeds/analysis_seed_manifest_v2.json",
            "positions": {"sample": SAMPLE_POSITION, "card_order": CARD_POSITION},
            "values": {"sample": seeds[SAMPLE_POSITION], "card_order": seeds[CARD_POSITION]},
        },
        parameters={
            "per_cluster": PER_CLUSTER,
            "near_edge": NEAR_EDGE,
            "edge_quantile": EDGE_QUANTILE,
            "max_words_shown": MAX_WORDS,
            "words_to_read": words_total,
            "silhouette_map": "consensus of the first ten-seed draw, the chapter's 12 clusters",
        },
        environment=rc.get_versions(),
        created_at_utc=rc.get_now(),
        notes=["The workbook holds passage text and stays in the local data folder."],
    )
    rc.set_record(OUT, record)
    print("workbook:", book, "units:", len(sample), "words to read:", words_total)


def run_count(workbook: Path, labels_workbook: Path | None = None) -> None:
    """Count a filled workbook (and its labels file when the steps are separate). Side effect:
    writes answers.csv and result.json."""
    cards = pd.read_csv(OUT / "cards.csv")
    answers = get_answers(workbook, cards, labels_workbook)
    _write_frame(answers, OUT / "answers.csv")
    result = get_counts(answers) | get_reader(workbook) | {
        "workbook_sha256": rc.get_sha256(workbook),
        "labels_workbook_sha256": rc.get_sha256(labels_workbook) if labels_workbook else None,
        "counted_at_utc": rc.get_now(),
    }
    (OUT / "result.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))


def run_count_step1(workbook: Path) -> None:
    """Count step 1 alone (own labels and reads_as). Side effect: writes answers_step1.csv and
    result_step1.json."""
    cards = pd.read_csv(OUT / "cards.csv")
    answers = get_step1_answers(workbook, cards)
    _write_frame(answers, OUT / "answers_step1.csv")
    result = {
        "step": "1 (blind own labels); step 2 not yet filled",
        "reads_as": {r: int((answers["reads_as"] == r).sum()) for r in READS_AS},
        "clusters": int(len(answers)),
        **get_reader(workbook),
        "workbook_sha256": rc.get_sha256(workbook),
        "counted_at_utc": rc.get_now(),
    }
    (OUT / "result_step1.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))


def main() -> None:
    """Command line; see the module docstring."""
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    c = sub.add_parser("count")
    c.add_argument("workbook", type=Path)
    c.add_argument("--labels", type=Path, default=None, help="the step 2 file, when separate")
    c1 = sub.add_parser("count-step1")
    c1.add_argument("workbook", type=Path)
    a = ap.parse_args()
    if a.cmd == "build":
        run_build()
    elif a.cmd == "count-step1":
        run_count_step1(a.workbook)
    else:
        run_count(a.workbook, a.labels)


if __name__ == "__main__":
    main()
