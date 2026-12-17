"""Rebuild of the case-3 text selection. EXPLORATORY.

Plan: docs/2026-11-21-case3-rebuild-plan.md. Subcommands, in order:
    table         every eligible passage of the three sources, with context, question-answer
                  links, repaired speakers and roles, report dates, and the candidate routes
                  (--extended: with the calls of the companies added by run_case3_extension.py)
    audit-sample  the draw from every pile that models and a person code by the new rule
    hand-sheet    the hand-coding sheet written again from the passages already drawn
    review-sheet  the same passages with the production model's labels, to mark right or wrong
    label         the claim-level relevance label (the audit sample, or the labelling design)
    agreement     how far the coders of the audit sample agree
    design        which passages the production model labels, decided from the audit
    counts        how often the subject comes up, over everything eligible
    metrics       the same labels as one record by source, year and term, with who brings climate
                  up on calls and how often marker phrases occur
    map-sample    the passages that form the speech map
    map-embed     their vectors
    map-centre    a second map of the same sample with each source group's average vector removed
    map-search    UMAP settings scored on the sample (rounds and seed draws)
    map-select    the ranking, the round-2 grid, the second-draw settings and the chosen setting
    map-final     clusters of the chosen setting
    map-auto      map-search, map-select and map-final in the planned order
    map-figure    a picture of the map and the words that set its clusters apart
    cluster-rules finished maps cut by the rule in use, in two levels, and into islands, side by side
    cluster-finer  finer cuts of one finished map (a lower bar for splitting, smaller clusters), side by side
    cluster-profile  placement and make-up of every cluster under the two-level and island versions
    place         placement of the other eligible speech passages, with abstention

Text-bearing files go to $REAP_DATA/case3_rebuild/; committed outputs (counts only) to
results/corporate_presidential/case3_rebuild/. Seeds are taken by position from
seeds/analysis_seed_manifest_v2.json (set rr-analysis-v2): 33 the held-back weeks, 34 the audit
draw, 35 the order of passages in label batches, 36 the map sample, 37 the hand-coding order,
38 the random shares of the labelling design, 39 k-means of the chosen map; 0-9 and 10-19 the two
seed draws of the map search.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

sys.path.insert(0, str(Path(__file__).resolve().parent))

from case3_rebuild import candidates as cd  # noqa: E402
from case3_rebuild import speakers as sp  # noqa: E402
from case3_rebuild import table as tb  # noqa: E402
from source_combinations import records as rc  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
CP = REPO / "results/corporate_presidential"
OUT = CP / "case3_rebuild"
GROUPS = ("pres_speech", "pres_written", "calls_prepared", "calls_answers", "calls_questions", "calls_other", "reports")
SPEECH = ("pres_speech", "calls_prepared", "calls_answers", "calls_questions")


def get_seeds() -> list[int]:
    """Seeds of manifest rr-analysis-v2. Reads a file."""
    m = json.loads((REPO / "seeds/analysis_seed_manifest_v2.json").read_text())
    if m["set_id"] != "rr-analysis-v2":
        raise ValueError("unexpected seed set")
    return list(m["seeds"])


def get_data() -> Path:
    """$REAP_DATA. Raises when unset."""
    v = os.environ.get("REAP_DATA")
    if not v:
        raise SystemExit("REAP_DATA is not set")
    return Path(v).expanduser()


def _dd(*parts: str) -> Path:
    d = get_data().joinpath("case3_rebuild", *parts)
    d.mkdir(parents=True, exist_ok=True)
    return d


def _write_json(path: Path, obj: Any) -> None:
    """Write JSON through a temporary file. Side effect: writes ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text((obj if isinstance(obj, str) else json.dumps(obj, indent=1, ensure_ascii=False)) + "\n")
    tmp.replace(path)


def _write_frame(path: Path, df: pd.DataFrame) -> None:
    """Write a parquet or CSV file through a temporary file. Side effect: writes ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    if path.suffix == ".parquet":
        df.to_parquet(tmp, index=False)
    else:
        df.to_csv(tmp, index=False, compression="gzip" if path.name.endswith(".gz") else None)
    tmp.replace(path)


def _n(values: Any) -> int:
    """Sum of a column of counts or flags as a plain int."""
    return int(np.asarray(values).sum())


def get_hash(salt: str, key: str) -> float:
    """Position of ``key`` in [0, 1) from SHA-256 of ``salt:key``. Pure."""
    return int(hashlib.sha256(f"{salt}:{key}".encode()).hexdigest()[:12], 16) / 16**12


class TableSummary(BaseModel):
    """Counts of the rebuilt passage table."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = Field(..., description="Version of this record.")
    rules: dict[str, str] = Field(..., description="Ids of the rules applied.")
    scope: str = Field(..., description="Which documents are in scope.")
    presidential_documents_by_reason: dict[str, int] = Field(
        ..., description="DCPD documents by the reason they gave no passage ('kept' when they gave some)."
    )
    presidential_documents_not_on_disk: int = Field(
        ..., description="Documents listed by GovInfo for the window whose page had not been downloaded when the table was built."
    )
    presidential_speaker_repairs: dict[str, int] = Field(..., description="Counts of rule c3-pres-speakers-v2 over kept spoken documents.")
    calls: dict[str, int] = Field(..., description="Calls read, in scope, before the window, and by role check.")
    companies: dict[str, int] = Field(
        ..., description="Companies with calls in the table: of the first build, added by the extension, and in all."
    )
    call_role_repairs: dict[str, int] = Field(..., description="Counts of rule c3-call-roles-v1.")
    reports: dict[str, int] = Field(..., description="Report files read; with a file date; printed year later than the year covered.")
    by_group: dict[str, dict[str, int]] = Field(..., description="Per group: passages, words, parents, passages under 40 words.")
    by_group_term: dict[str, dict[str, int]] = Field(..., description="Passages and parents per 'group|term'.")
    tiers: dict[str, dict[str, int]] = Field(..., description="Per group: passages by candidate tier name.")
    flags: dict[str, int] = Field(..., description="Passages by flag.")
    inputs: dict[str, str] = Field(..., description="SHA-256 of the source files read.")
    seed_positions: dict[str, int] = Field(..., description="Seed-manifest positions used.")
    built_at_utc: str = Field(..., description="When the table was built.")
    code_commit: str = Field(..., description="Commit of the code that built it.")


def get_report_dates(rep: pd.DataFrame, data: Path) -> pd.DataFrame:
    """File dates and printed years of the reports. Reads each PDF's metadata and page text.

    Output columns: sha256, reporting_year, pdf_created, pdf_modified, printed_year.
    """
    import fitz

    rows = []
    for sha, year in zip(rep["sha256"].astype(str), rep["reporting_year"].astype(int)):
        created = modified = ""
        pdf = data / "corporate_reports/pdf" / sha[:2] / f"{sha}.pdf"
        if pdf.exists():
            try:
                with fitz.open(pdf) as doc:
                    meta = doc.metadata or {}
                created, modified = tb.get_pdf_date(meta.get("creationDate") or ""), tb.get_pdf_date(meta.get("modDate") or "")
            except Exception:  # an unreadable file has no date; the report stays in the table
                created = modified = ""
        with gzip.open(data / "corporate_reports/text" / sha[:2] / f"{sha}.json.gz") as handle:
            pages = json.load(handle)["pages"]
        rows.append({"sha256": sha, "reporting_year": year, "pdf_created": created, "pdf_modified": modified,
                     "printed_year": tb.get_printed_year(pages)})
    return pd.DataFrame(rows)


def run_table(args: argparse.Namespace) -> None:
    """Build the passage table. Side effects: reads the DCPD documents, the chosen call turns, the
    report registry, page text and PDF metadata; writes table/summary.json and report_dates.csv
    (no text) and, under $REAP_DATA, the table with text.

    With ``--extended`` the calls of the companies added by the extension
    (``run_case3_extension.py parse``) are read next to the first build's, and the build stops if
    any call belongs to a company that is not in use in the committed company set. Reports stay
    those of the first build's companies unless ``--all-reports`` is given: then the reports of
    every company in use are read (never those of sealed companies, nor files vetoed by the
    earlier file-level hold-out)."""
    import re

    from call_pilot.clean import get_clean_text_v3
    from case3_rebuild import extension as ex

    data, seeds = get_data(), get_seeds()
    week_salt = f"{tb.HOLDOUT_RULE_ID}-{seeds[33]}"
    dcpd = data / "source/govinfo_dcpd/documents.jsonl"
    turns_path = data / "call_pilot/p1_parse/chosen_turns.jsonl"
    registry = CP / "call_pilot/p0_registry/reports.csv"
    rows: list[dict[str, Any]] = []
    reasons: Counter[str] = Counter()
    pres_repairs: Counter[str] = Counter()
    on_disk: set[str] = set()
    with open(dcpd, encoding="utf-8") as handle:
        for line in handle:
            doc = json.loads(line)
            on_disk.add(doc["package_id"])
            passages, reason, counts = tb.get_president_rows(doc, week_salt)
            reasons[reason or "kept"] += 1
            pres_repairs.update(counts)
            if any(counts.get(k) for k in ("unmarked_labels", "unmarked_own_labels")):
                pres_repairs["documents_repaired"] += 1
            rows.extend(p.model_dump() for p in passages)
    listed = set()
    for year in range(int(tb.WINDOW_START[:4]), 2027):
        listed |= set(re.findall(r"DCPD-\d+", (data / f"source/govinfo_dcpd/sitemaps/DCPD_{year}_sitemap.xml").read_text()))
    calls: Counter[str] = Counter()
    call_repairs: Counter[str] = Counter()
    owners: dict[str, set[str]] = {"first_build": set(), "added": set()}
    turn_files = {"first_build": turns_path}
    if args.extended:
        turn_files["added"] = data / "case3_rebuild/extension/chosen_turns_added.jsonl"
    for part, path in turn_files.items():
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                call = json.loads(line)
                calls["read"] += 1
                if str(call["call_date"])[:10] < tb.WINDOW_START:
                    calls["before_window"] += 1
                    continue
                passages, counts, check = tb.get_call_rows(call, get_clean_text_v3)
                calls["in_scope"] += 1
                calls[f"roles_{check}"] += 1
                call_repairs.update(counts)
                if counts["split_turns"] or counts["analysts_made_management"]:
                    call_repairs["calls_repaired"] += 1
                owners[part].add(str(call["company_unit"]))
                rows.extend(p.model_dump() for p in passages)
    if args.extended:
        strays = ex.get_sealed_owners(owners["first_build"] | owners["added"], pd.read_csv(OUT / "extension/company_set.csv"))
        if strays or owners["first_build"] & owners["added"]:
            raise SystemExit(f"calls of companies that are not in use, or read twice: {strays[:5]}")
    rep = pd.read_csv(registry)
    if args.all_reports:  # reports of every company in use; the company set is the guard
        rep = ex.get_allowed_reports(rep, pd.read_csv(OUT / "extension/company_set.csv"))
    else:
        rep = pd.DataFrame(rep.loc[rep["read_allowed_company_option"] & rep["company_unit"].isin(sorted(owners["first_build"]))])
    rep = rep.drop_duplicates(["company_unit", "reporting_year", "sha256"]).drop_duplicates("sha256")
    dates = get_report_dates(rep, data)
    made = dict(zip(dates["sha256"], dates["pdf_created"]))
    for r in rep.to_dict(orient="records"):
        sha, year = str(r["sha256"]), int(r["reporting_year"])
        with gzip.open(data / "corporate_reports/text" / sha[:2] / f"{sha}.json.gz") as handle:
            pages = json.load(handle)["pages"]
        from source_combinations.corners import get_term

        rows.extend(p.model_dump() for p in tb.get_report_rows(
            sha, str(r["company_unit"]), year, str(r["document_type"]), get_term(f"{year}-07-01"), made.get(sha, ""), pages))
    df = pd.DataFrame(rows)
    if bool(df["id"].duplicated().any()):
        raise SystemExit("passage ids are not unique")
    df = cd.get_routes(df)

    def per(keys: list[str]) -> dict[str, dict[str, int]]:
        out: dict[str, dict[str, int]] = {}
        frame = df.assign(_k=keys, _short=df["n_words"] < 40)
        for k, sub in frame.groupby("_k"):
            out[str(k)] = {"passages": int(len(sub)), "words": _n(sub["n_words"]), "parents": len(set(sub["parent"])),
                           "under_40_words": _n(sub["_short"])}
        return out

    flags: Counter[str] = Counter()
    for f in df.loc[df["flags"] != "", "flags"]:
        flags.update(f.split(";"))
    late = _n((dates["printed_year"] > dates["reporting_year"]) & (dates["printed_year"] > 0))
    summary = TableSummary(
        schema_version="1.0",
        rules={"chunking": tb.CHUNK_RULE_ID, "held_back": tb.HOLDOUT_RULE_ID, "presidential_speakers": sp.PRES_RULE_ID,
               "call_roles": sp.CALL_RULE_ID, "keyword_list": "cp-keywords-v1", "wider_list": cd.WIDE_LIST_ID,
               "cleaning": "cp-clean-v3"},
        scope=f"presidential documents and calls from {tb.WINDOW_START}; reports of the call companies",
        presidential_documents_by_reason=dict(sorted(reasons.items())),
        presidential_documents_not_on_disk=len(listed - on_disk),
        presidential_speaker_repairs=dict(sorted(pres_repairs.items())),
        calls=dict(sorted(calls.items())), call_role_repairs=dict(sorted(call_repairs.items())),
        companies={"first_build": len(owners["first_build"]), "added": len(owners["added"]),
                   "with_calls": len(owners["first_build"] | owners["added"])},
        reports={"files": int(len(rep)), "companies": len(set(rep["company_unit"])),
                 "with_file_date": _n(dates["pdf_created"] != ""), "printed_year_after_year_covered": late},
        by_group=per(list(df["group"])), by_group_term=per([f"{g}|{t}" for g, t in zip(df["group"], df["term"])]),
        tiers={str(g): {cd.TIER_NAMES[t]: _n(sub["tier"] == t) for t in sorted(set(sub["tier"].astype(int)))}
               for g, sub in df.groupby("group")},
        flags=dict(sorted(flags.items())),
        inputs={"dcpd_documents": rc.get_sha256(dcpd), "report_registry": rc.get_sha256(registry)}
        | {"chosen_turns" if part == "first_build" else "chosen_turns_added": rc.get_sha256(path) for part, path in turn_files.items()},
        seed_positions={"held_back_weeks": 33}, built_at_utc=rc.get_now(), code_commit=rc.get_code_state(REPO)[0])
    _write_frame(_dd("table") / "passages.parquet", df)
    _write_frame(OUT / "table" / "report_dates.csv", dates)
    _write_json(OUT / "table" / "summary.json", summary.model_dump_json(indent=1))
    print(json.dumps({"by_group": summary.by_group, "tiers": summary.tiers, "reasons": summary.presidential_documents_by_reason,
                      "calls": summary.calls, "companies": summary.companies,
                      "repairs": [summary.presidential_speaker_repairs, summary.call_role_repairs],
                      "reports": summary.reports, "flags": summary.flags}, indent=1))


AUDIT_PER_CELL = {"pres_speech": 100, "calls_prepared": 100, "calls_answers": 100, "calls_questions": 100,
                  "pres_written": 60, "reports": 100}
HAND_PER_CELL, INLINE_PER_CELL = 10, 2


def get_table() -> pd.DataFrame:
    """The passage table with text. Reads a local file."""
    path = _dd("table") / "passages.parquet"
    if not path.exists():
        raise SystemExit("run the table step first")
    df = pd.read_parquet(path)
    return cd.get_routes(df.drop(columns=[c for c in ("kw", "wide_ce", "wide_env", "near", "tier", "route") if c in df]))


def get_guarded(df: pd.DataFrame, sets_csv: Path) -> pd.Series:
    """Rows to keep out of every sample a person or a model reads for checking: passages of the
    call-pilot label sets (matched by text) and every passage of a call event that holds an author
    reference row there. Reads a file."""
    sets = pd.read_csv(sets_csv)
    shas = set(sets["text_sha256"].astype(str))
    ref = sets.loc[(sets["author_reference"].astype(str) == "True") & (sets["source"] == "call")]
    parents = set(ref["parent"].astype(str))
    sha = df["text"].map(lambda t: hashlib.sha256(t.encode()).hexdigest())
    return sha.isin(list(shas)) | df["parent"].isin(list(parents))


def run_audit_sample(args: argparse.Namespace) -> None:
    """Draw the audit sample: per source group and candidate tier, passages in salted-hash order,
    including passages no route found. Side effects: reads the table and the call-pilot label sets;
    writes audit/sample.csv (ids only) and, under $REAP_DATA, the sample with text, a hand-coding
    sheet and a coding page. Refuses to draw again once the table has been rebuilt, since models
    and a person have coded the passages already drawn."""
    drawn = OUT / "audit" / "sample_summary.json"
    built = json.loads((OUT / "table/summary.json").read_text())["built_at_utc"]
    if drawn.exists() and json.loads(drawn.read_text())["table_built_at_utc"] != built:
        raise SystemExit("the table was rebuilt after the audit sample was drawn; the sample is kept as drawn (use hand-sheet to rewrite the sheet)")
    df, seeds = get_table(), get_seeds()
    salt = f"c3-audit-{seeds[34]}"
    df = pd.DataFrame(df.loc[df["group"].isin(list(AUDIT_PER_CELL)) & ~df["flags"].str.contains("non_english")])
    guarded = get_guarded(df, Path(args.call_pilot_sets))
    df = pd.DataFrame(df.loc[~guarded])
    df["h"] = [get_hash(salt, i) for i in df["id"]]
    parts = []
    for key, sub in df.groupby(["group", "tier"]):
        take = sub.sort_values("h").head(AUDIT_PER_CELL[str(cast(tuple[Any, Any], key)[0])]).copy()
        take["cell_rank"] = range(len(take))
        take["cell_size"] = len(sub)
        parts.append(take)
    sample = pd.concat(parts, ignore_index=True)
    sample["hand"] = sample["cell_rank"] < HAND_PER_CELL
    sample["inline"] = sample["cell_rank"] < INLINE_PER_CELL
    _write_frame(_dd("audit") / "sample.parquet", sample)
    keep = ["id", "group", "tier", "cell_rank", "cell_size", "hand", "inline", "n_words"]
    _write_frame(OUT / "audit" / "sample.csv", pd.DataFrame(sample[keep]))
    hand = pd.DataFrame(sample.loc[sample["hand"]])
    hand["order"] = [get_hash(f"c3-hand-{seeds[37]}", i) for i in hand["id"]]
    hand = hand.sort_values("order").reset_index(drop=True)
    hand.insert(0, "n", range(1, len(hand) + 1))
    sheet = pd.DataFrame(hand[["n", "id", "group", "date", "context", "text"]])
    for col in ("climate", "energy", "other_environment", "extent", "kind", "boilerplate", "note"):
        sheet[col] = ""
    _write_frame(_dd("audit") / "hand_coding.csv", sheet)
    from case3_rebuild import handcode as hc
    from case3_rebuild import rule as rl

    _write_json(_dd("audit") / "hand_coding.html", hc.get_page(sheet.to_dict(orient="records"), rl.RULE_TEXT))
    _write_json(_dd("audit") / "hand_coding_rule.txt", rl.RULE_TEXT)
    xlsx = _dd("audit") / "hand_coding.xlsx"
    if xlsx.exists() and not args.replace_sheet:
        print("hand_coding.xlsx is left as it is (it may hold codes); pass --replace-sheet to write a new one")
    else:
        hc.set_hand_sheet(sheet.to_dict(orient="records"), xlsx)
    _write_json(OUT / "audit" / "sample_summary.json", {
        "schema_version": "1.0", "salt_position": 34, "hand_order_position": 37, "per_cell": AUDIT_PER_CELL,
        "hand_per_cell": HAND_PER_CELL, "inline_per_cell": INLINE_PER_CELL, "passages": int(len(sample)),
        "hand_passages": _n(sample["hand"]), "inline_passages": _n(sample["inline"]),
        "kept_out_by_label_sets": _n(guarded),
        "cells": {f"{g}|{cd.TIER_NAMES[int(t)]}": {"drawn": int(len(sub)), "of": int(list(sub["cell_size"])[0])}
                  for (g, t), sub in ((cast(tuple[Any, Any], k), v) for k, v in sample.groupby(["group", "tier"]))},
        "table_built_at_utc": json.loads((OUT / "table/summary.json").read_text())["built_at_utc"],
        "built_at_utc": rc.get_now(), "code_commit": rc.get_code_state(REPO)[0]})
    print(len(sample), "audit passages;", _n(sample["hand"]), "for hand coding;", _n(guarded), "kept out by the label sets")


def run_hand_sheet(args: argparse.Namespace) -> None:
    """Write the hand-coding sheet again from the passages already drawn, in the same order. Side
    effects: reads hand_coding.csv and writes hand_coding.xlsx under $REAP_DATA. Refuses to
    overwrite a sheet that holds codes."""
    from case3_rebuild import handcode as hc

    rows = pd.read_csv(_dd("audit") / "hand_coding.csv")
    xlsx = _dd("audit") / "hand_coding.xlsx"
    if xlsx.exists():
        if not args.replace:
            raise SystemExit("hand_coding.xlsx exists; pass --replace to write it again")
        if hc.get_sheet_labels(pd.read_excel(xlsx, header=3), rows):
            raise SystemExit("hand_coding.xlsx holds codes; it is left as it is")
    hc.set_hand_sheet(rows.to_dict(orient="records"), xlsx)
    print(xlsx, len(rows), "passages")


def run_review_sheet(args: argparse.Namespace) -> None:
    """Write the review sheet: the audit passages already drawn for hand coding, each with the
    production model's label, for the researcher to mark right or wrong. Side effects: reads
    hand_coding.csv and the stored labels; writes hand_review.xlsx under $REAP_DATA. Refuses to
    overwrite a sheet that holds verdicts."""
    from case3_rebuild import handcode as hc
    from case3_rebuild import rule as rl

    rows = pd.read_csv(_dd("audit") / "hand_coding.csv")
    stored = get_stored_labels(*PRODUCTION)
    labels = {i: rl.Label(**{k: v for k, v in stored[i].items() if k != "rule"}) for i in rows["id"]}
    xlsx = _dd("audit") / "hand_review.xlsx"
    if xlsx.exists():
        if not args.replace:
            raise SystemExit("hand_review.xlsx exists; pass --replace to write it again")
        if hc.get_review_labels(pd.read_excel(xlsx, header=2), rows, labels):
            raise SystemExit("hand_review.xlsx holds verdicts; it is left as it is")
    hc.set_review_sheet(rows.to_dict(orient="records"), labels, xlsx)
    print(xlsx, len(rows), "passages;", sum(v.in_scope for v in labels.values()), "labelled in scope by the model")


def get_store(model: str, effort: str) -> Path:
    """The local label store of one model and effort (JSON lines, with evidence)."""
    return _dd("labels") / f"{model}_{effort}.jsonl"


def get_stored_labels(model: str, effort: str, rule: str = "") -> dict[str, dict[str, Any]]:
    """Labels stored for one model and effort under one version of the rule (the current one unless
    ``rule`` names another), by passage id. Reads a local file."""
    from case3_rebuild import rule as rl

    path = get_store(model, effort)
    out: dict[str, dict[str, Any]] = {}
    if path.exists():
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                if row.get("rule") == (rule or rl.RULE_ID):
                    out[row["id"]] = row
    return out


def get_selection(args: argparse.Namespace) -> pd.DataFrame:
    """The passages a label run covers: the audit sample, or whole groups and tiers of the table."""
    if args.select == "audit":
        return pd.read_parquet(_dd("audit") / "sample.parquet")
    if args.select == "design":
        return get_design_selection(get_table())
    df = get_table()
    keep = df["group"].isin(args.groups) & df["tier"].isin(args.tiers) & ~df["flags"].str.contains("non_english")
    return pd.DataFrame(df.loc[keep])


def run_label(args: argparse.Namespace) -> None:
    """Label a selection of passages with ``c3-relevance-v2``. Side effects: calls the OpenAI API;
    appends labels (with evidence) to the local store and writes a run record (tokens, time; no text).
    Passages already in the store are skipped, so a run can stop and resume."""
    import time
    from concurrent.futures import ThreadPoolExecutor, as_completed

    from case3_rebuild import rule as rl
    from source_combinations.gpt_passes import get_client

    sel, seeds = get_selection(args), get_seeds()
    done = get_stored_labels(args.model, args.effort)
    todo = pd.DataFrame(sel.loc[~sel["id"].isin(list(done))])
    todo["h"] = [get_hash(f"c3-batches-{seeds[35]}", i) for i in todo["id"]]
    todo = todo.sort_values("h")
    if args.limit:
        todo = todo.head(args.limit)
    rows = [{"id": i, "text": t, "context": c} for i, t, c in zip(todo["id"], todo["text"], todo["context"])]
    batches = [rows[i: i + args.batch] for i in range(0, len(rows), args.batch)]
    print(f"{len(sel)} selected, {len(done)} stored, {len(rows)} to label in {len(batches)} requests", flush=True)
    if not batches:
        return
    client = get_client(Path(os.environ["REAP_ENV_FILE"]))
    store, log_path = get_store(args.model, args.effort), _dd("labels") / f"{args.model}_{args.effort}.log.jsonl"
    tokens: Counter[str] = Counter()
    failed, labelled, started = 0, 0, time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool, open(store, "a", encoding="utf-8") as out, open(
        log_path, "a", encoding="utf-8"
    ) as log:
        futures = {pool.submit(rl.run_batch, client, args.model, args.effort, b): b for b in batches}
        for n, fut in enumerate(as_completed(futures), 1):
            batch = futures[fut]
            try:
                labels, logs = fut.result()
            except Exception as exc:  # a failed request leaves its passages unlabelled for the next run
                labels, logs = None, [{"error": f"{type(exc).__name__}: {str(exc)[:200]}"}]
            for entry in logs:
                tokens.update({k: v for k, v in entry.items() if k.endswith("_tokens")})
                log.write(json.dumps(entry | {"n_passages": len(batch), "select": args.select, "at": rc.get_now()}) + "\n")
            if labels is None:
                failed += len(batch)
            else:
                for lab in labels.values():
                    out.write(json.dumps(lab.model_dump() | {"rule": rl.RULE_ID}, ensure_ascii=False) + "\n")
                labelled += len(labels)
            out.flush()
            log.flush()
            if n % 25 == 0 or n == len(batches):
                print(f"{n}/{len(batches)} requests, {labelled} labelled, {failed} failed, {time.time() - started:.0f}s", flush=True)
    record = {"schema_version": "1.0", "rule": rl.RULE_ID, "model": args.model, "reasoning_effort": args.effort,
              "select": args.select, "groups": args.groups, "tiers": args.tiers, "batch_size": args.batch,
              "workers": args.workers, "selected": int(len(sel)), "already_stored": int(len(done)), "labelled": labelled,
              "failed": failed, "requests": len(batches), "seconds": round(time.time() - started, 1),
              "tokens": dict(tokens), "batch_order_position": 35, "finished_at_utc": rc.get_now(),
              "code_commit": rc.get_code_state(REPO)[0]}
    name = f"run_{args.select}_{args.model}_{args.effort}_{rc.get_now().replace(':', '').replace('-', '')[:15]}.json"
    _write_json(OUT / "labels" / name, record)
    print(json.dumps(record, indent=1))


FULL_SHARE, SAMPLE_RATE, NO_ROUTE_RATE = 0.15, 0.10, 0.02
REPORT_RATES = {"keyword": 0.10}
REPORT_OTHER_RATE = 0.03
PRODUCTION = ("gpt-6.1-terra", "low")
REFERENCE = ("gpt-6.2-sol", "high")


def get_labels_frame(model: str, effort: str, rule: str = "") -> pd.DataFrame:
    """Stored labels of one model and effort as a frame with ``in_scope``. Reads a local file."""
    rows = get_stored_labels(model, effort, rule)
    if not rows:
        raise SystemExit(f"no labels stored for {model} {effort}")
    lab = pd.DataFrame(list(rows.values()))
    lab["in_scope"] = lab["climate"] | lab["energy"]
    return lab


def get_audit_sample(table: pd.DataFrame) -> pd.DataFrame:
    """The audit sample with each passage's route as it stands in the full table (a passage is next
    to a match only in the table, never within the sample). Reads a local file. Raises when an
    audit passage is no longer in the table."""
    sample = pd.read_parquet(_dd("audit") / "sample.parquet")
    sample = sample.drop(columns=[c for c in ("route",) if c in sample])
    out = sample.merge(table[["id", "route"]], on="id", how="left")
    if bool(out["route"].isna().any()):
        raise SystemExit("audit passages are missing from the table")
    return out


def run_design(args: argparse.Namespace) -> None:
    """Decide, from the audit, which passages the production model labels: every passage of a source
    group and route whose audit share in scope reaches ``FULL_SHARE``, a ``SAMPLE_RATE`` random share
    of the other routes, and a ``NO_ROUTE_RATE`` random share of the passages no route found. Reports
    are sampled at stated rates. Side effects: reads the table, the audit sample and the production
    labels; writes labels/design.json."""
    from case3_rebuild import rule as rl

    df = get_table()
    sample = get_audit_sample(df)
    m = sample.merge(get_labels_frame(*PRODUCTION, rule=args.rule)[["id", "in_scope"]], on="id")
    strata: dict[str, dict[str, Any]] = {}
    sizes = {(str(g), str(r)): int(len(sub)) for (g, r), sub in ((cast(tuple[Any, Any], k), v) for k, v in df.groupby(["group", "route"]))}
    for (group, route), size in sizes.items():
        if group == "calls_other":
            continue
        sub = m.loc[(m["group"] == group) & (m["route"] == route)]
        k, n = _n(sub["in_scope"]), int(len(sub))
        share = k / n if n else 0.0
        if group == "reports":
            rate = REPORT_RATES.get(str(route), REPORT_OTHER_RATE)
        elif group == "pres_written":
            rate = 1.0 if route != "no_route" else SAMPLE_RATE
        elif route == "no_route":
            rate = NO_ROUTE_RATE
        else:
            rate = 1.0 if share >= FULL_SHARE else SAMPLE_RATE
        low, high = cd.get_wilson(k, n)
        strata[f"{group}|{route}"] = {"passages": int(size), "audit_n": n, "audit_in_scope": k, "audit_share": round(share, 4),
                                      "audit_share_low": round(low, 4), "audit_share_high": round(high, 4), "rate": rate,
                                      "expected_labelled": int(round(float(size) * rate))}
    design = {"schema_version": "1.0", "rule": "every passage where the audit share in scope is at least FULL_SHARE; "
              "else a random SAMPLE_RATE share; NO_ROUTE_RATE of passages no route found; presidential written text in "
              "full except no-route; reports at REPORT_RATES and REPORT_OTHER_RATE",
              "full_share": FULL_SHARE, "sample_rate": SAMPLE_RATE, "no_route_rate": NO_ROUTE_RATE,
              "report_rates": REPORT_RATES, "report_other_rate": REPORT_OTHER_RATE, "audit_coder": list(PRODUCTION),
              "audit_rule": args.rule or rl.RULE_ID, "sample_salt_position": 38, "strata": strata,
              "expected_labelled": sum(v["expected_labelled"] for v in strata.values()),
              "built_at_utc": rc.get_now(), "code_commit": rc.get_code_state(REPO)[0]}
    _write_json(OUT / "labels" / "design.json", design)
    print(pd.DataFrame(strata).T.to_string())
    print("expected labelled:", design["expected_labelled"])


def get_design_selection(df: pd.DataFrame) -> pd.DataFrame:
    """The passages of the labelling design: per stratum, those whose salted hash falls under the
    stratum's rate. Reads labels/design.json. Adds ``rate``."""
    design = json.loads((OUT / "labels" / "design.json").read_text())
    salt = f"c3-design-{get_seeds()[design['sample_salt_position']]}"
    rate = pd.Series([design["strata"].get(f"{g}|{r}", {"rate": 0.0})["rate"] for g, r in zip(df["group"], df["route"])],
                     index=df.index)
    h = pd.Series([get_hash(salt, i) for i in df["id"]], index=df.index)
    out = pd.DataFrame(df.loc[(h < rate) & ~df["flags"].str.contains("non_english")])
    out["rate"] = rate[out.index]
    return out


def run_agreement(args: argparse.Namespace) -> None:
    """How far the coders of the audit sample agree, and what each route finds. Side effects: reads
    the audit sample and every coder's labels; writes audit/agreement.json (counts only)."""
    from case3_rebuild import handcode as hc
    from case3_rebuild import rule as rl

    table = get_table()
    sample = get_audit_sample(table)
    sizes = {(str(g), str(r)): int(len(v)) for (g, r), v in ((cast(tuple[Any, Any], k), v) for k, v in table.groupby(["group", "route"]))}
    ids = set(sample["id"])
    coders: dict[str, dict[str, rl.Label]] = {}
    for name, (model, effort) in (("production", PRODUCTION), ("reference", REFERENCE)):
        rows = get_stored_labels(model, effort, args.rule)
        coders[name] = {i: rl.Label(**{k: v for k, v in r.items() if k != "rule"}) for i, r in rows.items() if i in ids}
    stronger = get_stored_labels(PRODUCTION[0], "medium", args.rule)
    if any(i in ids for i in stronger):
        coders["production_medium_effort"] = {i: rl.Label(**{k: v for k, v in r.items() if k != "rule"})
                                              for i, r in stronger.items() if i in ids}
    coders["inline"] = hc.get_hand_labels(pd.read_csv(OUT / "audit" / "inline_codes.csv"))
    hand, sheet = _dd("audit") / "hand_codes.csv", _dd("audit") / "hand_coding.xlsx"
    if sheet.exists():
        filled = hc.get_sheet_labels(pd.read_excel(sheet, header=3), pd.read_csv(_dd("audit") / "hand_coding.csv"))
        if filled:
            coders["hand"] = filled
    if "hand" not in coders and hand.exists():
        coders["hand"] = hc.get_hand_labels(pd.read_csv(hand))
    review = _dd("audit") / "hand_review.xlsx"
    if review.exists():
        key = pd.read_csv(_dd("audit") / "hand_coding.csv")
        verdicts = hc.get_review_labels(pd.read_excel(review, header=2), key, {i: coders["production"][i] for i in key["id"]})
        if verdicts:
            coders["review"] = verdicts
    names = list(coders)
    pairs = {f"{a}|{b}": rl.get_agreement(coders[a], coders[b]) for i, a in enumerate(names) for b in names[i + 1:]}
    by_group = {g: rl.get_agreement({i: v for i, v in coders["production"].items() if i in set(sub["id"])},
                                    {i: v for i, v in coders["reference"].items() if i in set(sub["id"])})
                for g, sub in sample.groupby("group")}
    cells: dict[str, dict[str, Any]] = {}
    for key, sub in sample.groupby(["group", "route"]):
        group, route = cast(tuple[Any, Any], key)
        cell: dict[str, Any] = {"n": int(len(sub))}
        for name in ("production", "reference"):
            labs = [coders[name][i] for i in sub["id"] if i in coders[name]]
            k = sum(x.in_scope for x in labs)
            low, high = cd.get_wilson(k, len(labs))
            cell[name] = {"n": len(labs), "in_scope": k, "climate": sum(x.climate for x in labs),
                          "other_environment": sum(x.other_environment for x in labs),
                          "share_low": round(low, 4), "share_high": round(high, 4)}
        cell["passages_in_table"] = sizes[(str(group), str(route))]
        cells[f"{group}|{route}"] = cell
    estimates: dict[str, dict[str, Any]] = {}
    for group in sorted({k.split("|")[0] for k in cells}):
        estimates[group] = {}
        for name in ("production", "reference"):
            scope = {r: cells[f"{group}|{r}"]["passages_in_table"] * cells[f"{group}|{r}"][name]["in_scope"] / cells[f"{group}|{r}"][name]["n"]
                     for r in cd.ROUTES if f"{group}|{r}" in cells}
            climate = {r: cells[f"{group}|{r}"]["passages_in_table"] * cells[f"{group}|{r}"][name]["climate"] / cells[f"{group}|{r}"][name]["n"]
                       for r in cd.ROUTES if f"{group}|{r}" in cells}
            total, ctotal = sum(scope.values()), sum(climate.values())
            estimates[group][name] = {
                "in_scope": round(total), "in_scope_by_route": {r: round(v) for r, v in scope.items()},
                "share_found_by_keyword_list": round(scope.get("keyword", 0.0) / total, 4) if total else 0.0,
                "share_found_by_any_route": round(1 - scope.get("no_route", 0.0) / total, 4) if total else 0.0,
                "climate": round(ctotal),
                "climate_share_found_by_keyword_list": round(climate.get("keyword", 0.0) / ctotal, 4) if ctotal else 0.0,
            }
    checks = {name: {"n": len(labs), "in_scope": sum(x.in_scope for x in labs.values()),
                     "evidence_not_found": sum(x.in_scope and not x.evidence_found for x in labs.values()),
                     "inconsistent": sum(not x.consistent for x in labs.values()),
                     "boilerplate": sum(x.boilerplate for x in labs.values())} for name, labs in coders.items()}
    out = {"schema_version": "1.0", "rule": args.rule or rl.RULE_ID, "coders": {"production": list(PRODUCTION), "reference": list(REFERENCE),
           "inline": "blind codes by the assistant on two passages per group and tier, written before the model runs",
           "hand": "the researcher's codes, when present",
           "review": "the researcher's verdicts on the production model's labels, given with those labels in view (not blind), when present",
           "production_medium_effort": "the production model at medium reasoning effort, when run as a check"}, "checks": checks, "pairs": pairs,
           "production_vs_reference_by_group": by_group, "cells": cells,
           "estimates_note": "audit share of each route times the passages of that route in the table; rough, from 100 or fewer passages per cell",
           "estimates": estimates, "built_at_utc": rc.get_now(),
           "code_commit": rc.get_code_state(REPO)[0]}
    _write_json(OUT / "audit" / "agreement.json", out)
    print(json.dumps({"checks": checks, "pairs": pairs, "by_group": by_group}, indent=1))


def run_counts(args: argparse.Namespace) -> None:
    """Estimate how often the subject comes up over everything eligible. Side effects: reads the
    table, the labelling design and the production labels; writes counts/counts.json and the
    production labels without evidence (labels/production_labels.csv.gz)."""
    from case3_rebuild import counts as ct

    table = get_table()
    design = json.loads((OUT / "labels" / "design.json").read_text())
    selected = get_design_selection(table)
    lab = ct.get_flags(get_labels_frame(*PRODUCTION, rule=args.rule))
    keep = ["id", *ct.FLAGS, "extent", "kind", "evidence_found"]
    labelled = selected.merge(pd.DataFrame(lab[[c for c in dict.fromkeys(keep)]]), on="id", how="inner")
    labelled["stratum"] = labelled["group"].astype(str) + "|" + labelled["route"].astype(str)
    table["stratum"] = table["group"].astype(str) + "|" + table["route"].astype(str)
    table = pd.DataFrame(table.loc[table["group"] != "calls_other"])
    rates = {k: float(v["rate"]) for k, v in design["strata"].items()}
    missing = len(selected) - len(labelled)

    def estimate(mask_table: pd.Series, mask_lab: pd.Series) -> dict[str, Any]:
        sub = table.loc[mask_table]
        sizes = {str(k): int(len(v)) for k, v in sub.groupby("stratum")}
        return ct.get_estimates(pd.DataFrame(labelled.loc[mask_lab]), sizes, rates)

    by_group = {g: estimate(table["group"] == g, labelled["group"] == g) for g in GROUPS if g != "calls_other"}
    by_group_term = {f"{g}|{t}": estimate((table["group"] == g) & (table["term"] == t), (labelled["group"] == g) & (labelled["term"] == t))
                     for g in GROUPS if g != "calls_other" for t in sorted(set(table.loc[table["group"] == g, "term"]))}
    by_route = {str(k): {"eligible": int(len(table.loc[table["stratum"] == k])), "labelled": int(len(v)),
                         "in_scope": _n(v["in_scope"]), "climate": _n(v["climate"]), "rate": rates.get(str(k), 0.0)}
                for k, v in labelled.groupby("stratum")}
    calls = table["group"].isin(["calls_prepared", "calls_answers", "calls_questions"])
    lab_calls = labelled["group"].isin(["calls_prepared", "calls_answers", "calls_questions"])
    parents = {
        "calls": ct.get_parent_counts(pd.DataFrame(table.loc[calls]), pd.DataFrame(labelled.loc[lab_calls])),
        "pres_speech": ct.get_parent_counts(pd.DataFrame(table.loc[table["group"] == "pres_speech"]),
                                            pd.DataFrame(labelled.loc[labelled["group"] == "pres_speech"])),
        "pres_written": ct.get_parent_counts(pd.DataFrame(table.loc[table["group"] == "pres_written"]),
                                             pd.DataFrame(labelled.loc[labelled["group"] == "pres_written"])),
    }
    docs = ct.get_parent_flags(table, labelled)
    company_set = OUT / "extension/company_set.csv"
    sectors = dict(zip(*[pd.read_csv(company_set)[k] for k in ("company_unit", "sector")])) if company_set.exists() else {}
    call_docs = pd.DataFrame(docs.loc[docs["kind"] == "calls"]).assign(sector=lambda f: [sectors.get(o, "unknown") for o in f["owner"]])
    over_time = {"note": "documents or calls with at least one labelled in-scope (or climate) passage; lower bounds, since unlabelled "
                         "passages can only add documents",
                 "by_kind_and_term": ct.get_flag_counts(docs, ["kind", "term"]), "by_kind_and_year": ct.get_flag_counts(docs, ["kind", "year"]),
                 "calls_by_sector_and_term": ct.get_flag_counts(call_docs, ["sector", "term"]),
                 "calls_by_sector": ct.get_flag_counts(call_docs, ["sector"]),
                 "companies_with_calls": len(set(call_docs["owner"]))}
    out = {"schema_version": "1.0", "rule": design["rule"], "coder": list(PRODUCTION), "selected_by_design": int(len(selected)),
           "selected_not_yet_labelled": int(missing), "by_group": by_group, "by_group_term": by_group_term, "by_route": by_route,
           "documents": parents, "documents_over_time": over_time,
           "questions": ct.get_question_counts(table, labelled), "companies": ct.get_concentration(labelled),
           "built_at_utc": rc.get_now(), "code_commit": rc.get_code_state(REPO)[0]}
    _write_json(OUT / "counts" / "counts.json", out)
    export = pd.DataFrame(lab[["id", "climate", "energy_only", "other_environment", "in_scope", "extent", "kind", "boilerplate",
                               "evidence_found"]]).sort_values("id")
    _write_frame(OUT / "labels" / "production_labels.csv.gz", export)
    print(json.dumps({"missing": missing, "by_group": {g: {k: v[k] for k in ("eligible", "labelled", "in_scope", "climate")}
                                                       for g, v in by_group.items()}, "questions": out["questions"],
                      "companies": out["companies"]}, indent=1))


def run_metrics(_: argparse.Namespace) -> None:
    """Lay the labels out as one record of how often climate and energy come up, by source and
    period, with who brings climate up on calls and how often marker phrases occur. Side effects:
    reads the table, the labelling design and the production labels; writes
    counts/topic_metrics.json and three flat tables beside it (no text)."""
    from case3_rebuild import counts as ct
    from case3_rebuild import metrics as mt
    from case3_rebuild import rule as rl

    table = get_table()
    design = json.loads((OUT / "labels" / "design.json").read_text())
    selected = get_design_selection(table)
    lab = mt.get_metric_flags(ct.get_flags(get_labels_frame(*PRODUCTION)))
    keep = list(dict.fromkeys(["id", *ct.FLAGS, *mt.METRIC_FLAGS]))
    labelled = selected.merge(pd.DataFrame(lab[keep]), on="id", how="inner")
    if len(labelled) != len(selected):
        raise SystemExit("passages selected for labelling are not labelled yet")
    labelled["stratum"] = labelled["group"].astype(str) + "|" + labelled["route"].astype(str)
    table["stratum"] = table["group"].astype(str) + "|" + table["route"].astype(str)
    rates = {k: float(v["rate"]) for k, v in design["strata"].items()}
    rows: list[mt.TopicRow] = []
    for source in mt.SOURCES:
        t, lb = pd.DataFrame(table.loc[table["group"] == source]), pd.DataFrame(labelled.loc[labelled["group"] == source])
        rows.append(mt.get_topic_row(source, "all", "all", t, lb, rates))
        for kind in ("term", "year"):
            for period, sub in t.groupby(kind):
                rows.append(mt.get_topic_row(source, kind, str(period), pd.DataFrame(sub), pd.DataFrame(lb.loc[lb[kind] == period]), rates))
    parts = ["calls_prepared", "calls_answers", "calls_questions"]
    calls = mt.get_call_rows(pd.DataFrame(table.loc[table["group"].isin(parts)]), pd.DataFrame(labelled.loc[labelled["group"].isin(parts)]))
    texts = pd.DataFrame(table.loc[table["group"].isin([*parts, "pres_speech", "pres_written", "reports"]), ["group", "parent", "term", "year", "text"]])
    texts["kind"] = ["calls" if g.startswith("calls_") else g for g in texts["group"]]
    phrases = mt.get_phrase_rows(texts, mt.PHRASES)
    docs = ct.get_parent_flags(pd.DataFrame(table.loc[table["group"] != "calls_other"]), labelled)
    sectors = dict(zip(*[pd.read_csv(OUT / "extension/company_set.csv")[k] for k in ("company_unit", "sector")]))
    call_docs = pd.DataFrame(docs.loc[docs["kind"] == "calls"]).assign(sector=lambda f: [sectors.get(o, "unknown") for o in f["owner"]])
    quarters, by_sector = mt.get_quarter_rows(docs), mt.get_sector_rows(call_docs)
    panel, changes = mt.get_panel_rows(call_docs), mt.get_change_rows(call_docs)
    record = mt.TopicMetrics(
        schema_version="1.1", rule=rl.RULE_ID,
        status="EXPLORATORY. Calls of the companies in use; presidential documents in the table; reports of the first build's companies.",
        definitions={
            "direct": "the climate or energy statement takes a sentence or more of the passage (extent central or part)",
            "tangential": "the statement is a passing mention: a clause, a list item or one short sentence",
            "other_environment": "environmental matters other than climate and energy; adjacent to the subject, not part of it",
            "estimate": "passages labelled as part of a random share stand for one over that share passages of their stratum",
            "documents_with_...": "lower bounds: passages that were not labelled can only add documents",
            "year": "the year of the call or document; for a report, the year it covers",
            "term": "obama: from 20 January 2013; trump_1; biden; trump_2: still under way"},
        rows=rows, calls=calls, phrases=phrases, phrase_patterns=mt.PHRASES, quarters=quarters, sectors=by_sector, panel=panel,
        changes=changes,
        inputs={"table_built_at_utc": json.loads((OUT / "table/summary.json").read_text())["built_at_utc"],
                "counts_built_at_utc": json.loads((OUT / "counts/counts.json").read_text())["built_at_utc"]},
        built_at_utc=rc.get_now(), code_commit=rc.get_code_state(REPO)[0])
    _write_json(OUT / "counts" / "topic_metrics.json", record.model_dump_json(indent=1))
    flat = []
    for r in rows:
        d = r.model_dump()
        flat.append({k: v for k, v in d.items() if not isinstance(v, dict)} | {f"{k}_{x}": v[x] for k, v in d.items() if isinstance(v, dict)
                                                                              for x in ("total", "se")})
    _write_frame(OUT / "counts" / "topic_metrics_rows.csv", pd.DataFrame(flat))
    _write_frame(OUT / "counts" / "calls_who_raises_climate.csv", pd.DataFrame([c.model_dump() for c in calls]))
    _write_frame(OUT / "counts" / "marker_phrases.csv", pd.DataFrame([p.model_dump() for p in phrases]))
    _write_frame(OUT / "counts" / "by_quarter.csv", pd.DataFrame([q.model_dump() for q in quarters]))
    _write_frame(OUT / "counts" / "calls_by_sector_and_term.csv", pd.DataFrame([x.model_dump() for x in by_sector]))
    _write_frame(OUT / "counts" / "same_companies_over_time.csv", pd.DataFrame([x.model_dump() for x in panel]))
    _write_frame(OUT / "counts" / "company_change_between_terms.csv", pd.DataFrame([x.model_dump() for x in changes]))
    print(len(rows), "rows;", len(calls), "call rows;", len(phrases), "phrase rows")


GRID1 = {"n_components": [5, 10, 18], "n_neighbors": [10, 15, 30, 50], "min_dist": [0.0, 0.01, 0.1]}
K_RANGE = list(range(3, 41))
MAP_PER_CELL = 400


def _map_dirs(name: str) -> tuple[Path, Path]:
    """(local folder with text and vectors, committed folder) of one speech map."""
    out = OUT / "speech_map" / name
    out.mkdir(parents=True, exist_ok=True)
    return _dd("speech_map", name), out


ENV_TRANCHE = "floor"  # the tranche of the environmental-language sample whose codes the 'env' source reads


ENV_SCOPES = ("env", "env_only", "env_pres", "env_pres_only", "env_pres_unit", "env_pres_unit_core")  # label sources read
# from the environmental-language sample; 'env_pres' and 'env_pres_only' are 'env' and 'env_only' for a reference map formed
# from presidential speech and written text; 'env_pres_unit' is 'env_pres_only' with every passage cut to its environmental
# unit (codebook env-unit-v1, scripts/run_env_unit_coding.py), boilerplate and passages with no environmental sentence
# left out; 'env_pres_unit_core' forms its map from central and partial units only (passing mentions are still placed)
UNIT_SCOPES = ("env_pres_unit", "env_pres_unit_core")


def get_units() -> pd.DataFrame:
    """The environmental units of the sample: id, unit (text), words_after, centrality, kept. Reads
    $REAP_DATA/case3_rebuild/env_unit/units.parquet; raises when it is missing."""
    path = _dd("env_unit") / "units.parquet"
    if not path.exists():
        raise SystemExit("no environmental units yet: run scripts/run_env_unit_coding.py units")
    return pd.read_parquet(path, columns=["id", "group", "unit", "words_after", "centrality", "kept"])


def set_unit_text(df: pd.DataFrame, units: pd.DataFrame) -> pd.DataFrame:
    """``df`` with the text and word count of every passage that has a kept unit replaced by its unit. Pure."""
    u = units.loc[units["kept"].astype(bool)].set_index("id")
    has = df["id"].isin(u.index)
    out = df.copy()
    out.loc[has, "text"] = u.loc[out.loc[has, "id"], "unit"].to_numpy()
    out.loc[has, "n_words"] = u.loc[out.loc[has, "id"], "words_after"].to_numpy()
    return out


def get_env_labels(scope: str = "env") -> pd.DataFrame:
    """Codes of the environmental-language sample (codebook env-concepts-v3.1, tranche
    ``ENV_TRANCHE``), one row per drawn passage: id, environmental, energy, climate, reference_only,
    matched (the vocabulary lists or a case-3 route found it), in_scope, eligible (in scope and not
    only naming an item) and subject. ``scope`` 'env': in scope is environmental or energy, subject
    'environmental' or 'energy_only'. 'env_only': in scope is environmental, subject 'climate' or
    'environmental_other'. Reads the local code store and the committed draw; raises when a drawn
    passage has no code or the scope is unknown."""
    if scope not in ENV_SCOPES:
        raise ValueError(f"unknown scope {scope}; one of {ENV_SCOPES}")
    base = REPO / "results" / "corporate_presidential" / "env_coding" / ENV_TRANCHE
    drawn = pd.read_csv(base / "sample_ids.csv", usecols=["id", "matched"])
    codes = pd.read_json(get_data() / "env_coding" / ENV_TRANCHE / "codes_full.jsonl", lines=True)
    lab = drawn.merge(codes[["id", "environmental", "energy", "subtopics", "reference_only"]], on="id", how="left")
    if bool(lab["environmental"].isna().any()) or len(codes) != len(drawn):
        raise SystemExit(f"the {ENV_TRANCHE} tranche is not fully coded")
    lab = lab.assign(environmental=lab["environmental"].astype(bool), energy=lab["energy"].astype(bool),
                     reference_only=lab["reference_only"].astype(bool), matched=lab["matched"].astype(bool),
                     climate=lab["subtopics"].fillna("").str.split(";").map(lambda s: "climate" in s))
    if scope in ("env", "env_pres"):  # environmental or energy
        lab["in_scope"] = lab["environmental"] | lab["energy"]
        lab["subject"] = np.where(lab["environmental"], "environmental", np.where(lab["energy"], "energy_only", ""))
    else:
        lab["in_scope"] = lab["environmental"]
        lab["subject"] = np.where(lab["environmental"], np.where(lab["climate"], "climate", "environmental_other"), "")
    lab["eligible"] = lab["in_scope"] & ~lab["reference_only"]
    if scope in UNIT_SCOPES:  # only passages with a kept environmental unit
        units = get_units()
        kept = sorted(set(units.loc[units["kept"].astype(bool), "id"]))
        lab["unit_coded"] = lab["id"].isin(sorted(set(units["id"])))
        lab["eligible"] = lab["eligible"] & lab["id"].isin(kept)
        centrality = dict(zip(units["id"], units["centrality"]))
        lab["centrality"] = [centrality.get(i, "") for i in lab["id"]]
    return pd.DataFrame(lab.drop(columns=["subtopics"]))


def get_map_pool(labels: str) -> pd.DataFrame:
    """Speech passages eligible to form or to be placed on the map, with ``subject``. Reads local files.

    ``labels`` 'production': in scope by the production label, extent central or part, not
    boilerplate. 'first-build': the first build's relevance label, matched to the table (an
    interim source for use before the production labels exist). 'env': the environmental-language
    sample (``get_env_labels``): environmental or energy, not only naming an item; subject
    'environmental' or 'energy_only'; only passages of that sample are eligible. 'env_only': the
    same sample, environmental only; subject 'climate' or 'environmental_other'. 'env_pres': as
    'env', from presidential speech and written text (``sm.get_reference_groups``).
    """
    from case3_rebuild import speech_map as sm

    table = get_table()
    if labels in UNIT_SCOPES:
        table = set_unit_text(table, get_units())
    table = pd.DataFrame(table.loc[table["group"].isin(list(sm.get_reference_groups(labels))) & (table["n_words"] >= sm.MIN_WORDS)])
    if labels in ENV_SCOPES:
        lab = get_env_labels(labels)
        forms = lab["eligible"] & (lab["centrality"].isin(["central", "partial"]) if labels == "env_pres_unit_core" else True)
        subject = dict(zip(lab.loc[forms, "id"], lab.loc[forms, "subject"]))
        table["subject"] = [subject.get(i, "") for i in table["id"]]
    elif labels == "production":
        lab = get_labels_frame(*PRODUCTION)
        lab = lab.loc[lab["in_scope"] & lab["extent"].isin(["central", "part"]) & ~lab["boilerplate"].astype(bool)]
        subject = dict(zip(lab["id"], np.where(lab["climate"].astype(bool), "climate", "energy_only")))
        table["subject"] = [subject.get(i, "") for i in table["id"]]
    else:
        data = get_data()
        first = pd.read_csv(data / "param_search/case3_written/filter_funnel/passages.csv.gz")
        first = first.loc[first["relevance"].isin(["climate", "energy", "both"])]
        pres = pd.read_json(data / "presidential_reference/dcpd_reference_v2/labels.jsonl", lines=True)
        table["subject"] = sm.get_first_build_subjects(table, first, pres, lambda t: hashlib.sha256(t.encode()).hexdigest())
    return pd.DataFrame(table.loc[table["subject"] != ""])


def run_map_sample(args: argparse.Namespace) -> None:
    """Draw the passages that form a speech map. Side effects: reads the table and labels; writes
    speech_map/<name>/sample.csv and sample_summary.json (no text) and the sample with text under
    $REAP_DATA."""
    from case3_rebuild import speech_map as sm

    local, out = _map_dirs(args.name)
    pool, seeds = get_map_pool(args.labels), get_seeds()
    hashes = pd.Series([get_hash(f"c3-map-{seeds[36]}", i) for i in pool["id"]], index=pool.index)
    sample = sm.get_map_sample(pool, args.per_cell, hashes)
    _write_frame(local / "sample.parquet", sample)
    _write_frame(local / "pool.parquet", pool)
    keep = ["id", "group", "subject", "parent", "owner", "term", "year", "n_words", "take"]
    _write_frame(out / "sample.csv", pd.DataFrame(sample[keep]))

    def table_of(frame: pd.DataFrame, cols: list[str]) -> dict[str, int]:
        return {"|".join(map(str, cast(tuple[Any, ...], k) if isinstance(k, tuple) else (k,))): int(len(v)) for k, v in frame.groupby(cols)}

    _write_json(out / "sample_summary.json", {
        "schema_version": "1.0", "name": args.name, "label_source": args.labels, "per_group_and_subject": args.per_cell,
        "min_words": sm.MIN_WORDS, "salt_position": 36, "pool": table_of(pool, ["group", "subject"]),
        "sample": table_of(sample, ["group", "subject"]), "sample_by_term": table_of(sample, ["group", "term"]),
        "documents": {str(g): len(set(v["parent"])) for g, v in sample.groupby("group")},
        "companies": {str(g): len(set(v["owner"])) for g, v in sample.groupby("group")},
        "table_built_at_utc": json.loads((OUT / "table/summary.json").read_text())["built_at_utc"],
        "built_at_utc": rc.get_now(), "code_commit": rc.get_code_state(REPO)[0]})
    print(json.dumps(json.loads((out / "sample_summary.json").read_text()), indent=1)[:1800])


def _text_key(pid: str, text: str) -> str:
    return f"{pid}#{hashlib.sha256(text.encode()).hexdigest()[:16]}"


def get_vectors(local: Path, name: str, ids: list[str], texts: list[str]) -> tuple[np.ndarray, dict[str, Any]]:
    """e5-large-v2 vectors of ``texts`` (one cache for all maps, since a passage's vector does not
    depend on the map). The first cache, ``local/<name>.npz``, is keyed by passage id and holds the
    vectors of the table's own text; a vector there is used only when the text asked for has the
    hash recorded for it in ``<name>__hashes.json`` (the table text). Any other text, such as a
    passage cut to its environmental unit, is cached in ``<name>__by_text.npz`` under the passage
    id and the text's hash, so a cut passage never reuses the vector of its full text. Side
    effects: runs the encoder for texts not cached; rewrites the caches; writes the hash record
    once from the table."""
    from call_pilot.embed import ENCODER_SPECS, get_local_embeddings

    spec = next(e for e in ENCODER_SPECS if e.key == "e5_large_v2")
    path, tpath, hpath = local / f"{name}.npz", local / f"{name}__by_text.npz", local / f"{name}__hashes.json"
    cached: dict[str, np.ndarray] = {}
    if path.exists():
        z = np.load(path, allow_pickle=False)
        cached = dict(zip(z["ids"].tolist(), z["vectors"]))
    by_text: dict[str, np.ndarray] = {}
    if tpath.exists():
        z = np.load(tpath, allow_pickle=False)
        by_text = dict(zip(z["ids"].tolist(), z["vectors"]))
    hashes: dict[str, str] = json.loads(hpath.read_text()) if hpath.exists() else {}
    missing = [i for i in ids if i in cached and i not in hashes]
    if missing:  # record, once, the hash of the table text each id-keyed vector stands for
        table = pd.DataFrame(get_table()[["id", "text"]])
        table = pd.DataFrame(table.loc[table["id"].isin(sorted(set(missing) | set(cached) - set(hashes)))])
        hashes |= {str(a): _text_key(str(a), str(b)) for a, b in zip(table["id"], table["text"])}
        hpath.write_text(json.dumps(hashes))
    keys = [_text_key(i, t) for i, t in zip(ids, texts)]
    out: dict[str, np.ndarray] = {}
    todo: list[tuple[str, str, str]] = []
    for i, t, k in zip(ids, texts, keys):
        if k in by_text:
            out[k] = by_text[k]
        elif i in cached and hashes.get(i) == k:
            out[k] = cached[i]
        else:
            todo.append((i, t, k))
    todo = list({k: (i, t, k) for i, t, k in todo}.values())
    facts: dict[str, Any] = {"encoder": spec.model, "revision": spec.revision, "prefix": spec.prefix, "cached": len(ids) - len(todo),
                             "encoded": len(todo)}
    if todo:
        emb, run = get_local_embeddings(spec, [t for _, t, _ in todo])
        facts |= {k: run[k] for k in ("device", "seconds") if k in run}
        for (_, _, k), v in zip(todo, emb):
            by_text[k] = out[k] = v
        tmp = local / f"{name}__by_text.tmp.npz"
        np.savez(tmp, ids=np.array(list(by_text)), vectors=np.stack(list(by_text.values())).astype(np.float32))
        tmp.replace(tpath)
    if not keys:
        return np.zeros((0, 1024), dtype=np.float32), facts
    return np.stack([out[k] for k in keys]).astype(np.float32), facts


def run_map_embed(args: argparse.Namespace) -> None:
    """Embed the map sample; with ``--pool``, embed every passage eligible for placement ahead of
    the ``place`` step instead. Side effects: runs the encoder; writes vectors under $REAP_DATA and,
    for the sample, speech_map/<name>/embedding.json."""
    local, out = _map_dirs(args.name)
    if args.pool:
        pool = pd.read_parquet(local / "pool.parquet")
        _, facts = get_vectors(_dd("speech_map", "_vectors"), "e5_large_v2", list(pool["id"]), list(pool["text"]))
        print("pool vectors ready for placement:", facts)
        return
    sample = pd.read_parquet(local / "sample.parquet")
    x, facts = get_vectors(_dd("speech_map", "_vectors"), "e5_large_v2", list(sample["id"]), list(sample["text"]))
    np.save(local / "x.npy", x)
    _write_json(out / "embedding.json", facts | {"passages": int(len(sample)), "dimensions": int(x.shape[1]),
                                                 "ids_sha256": hashlib.sha256("\n".join(sample["id"]).encode()).hexdigest(),
                                                 "built_at_utc": rc.get_now()})
    print(facts, x.shape)


def run_map_centre(args: argparse.Namespace) -> None:
    """Make the centred variant of a map: the same sample, with each source group's average vector
    removed. Side effects: reads the source map's sample and vectors; writes the variant's sample
    files, its centred vectors and the group averages under $REAP_DATA, and
    speech_map/<name>/centring.json."""
    import shutil

    from case3_rebuild import speech_map as sm

    src_local, src_out = _map_dirs(args.source)
    local, out = _map_dirs(args.name)
    for f in ("sample.parquet", "pool.parquet"):
        shutil.copyfile(src_local / f, local / f)
    for f in ("sample.csv", "sample_summary.json", "embedding.json"):
        shutil.copyfile(src_out / f, out / f)
    sample = pd.read_parquet(local / "sample.parquet")
    x = np.load(src_local / "x.npy")
    groups = sample["group"].to_numpy()
    means = sm.get_group_means(x, groups)
    np.savez(local / "group_means.npz", **cast(dict[str, Any], means))
    np.save(local / "x.npy", sm.get_centred(x, groups, means))
    names = sorted(means)
    _write_json(out / "centring.json", {
        "schema_version": "1.0", "name": args.name, "source_map": args.source,
        "rule": "each source group's average vector over the map sample is removed from every passage of that group, "
                "map-forming or placed, and the result is rescaled to unit length",
        "groups": names, "length_of_average": {g: round(float(np.linalg.norm(means[g])), 4) for g in names},
        "cosine_between_averages": {f"{a}|{b}": round(float(means[a] @ means[b] / (np.linalg.norm(means[a]) * np.linalg.norm(means[b]))), 4)
                                    for i, a in enumerate(names) for b in names[i + 1:]},
        "built_at_utc": rc.get_now(), "code_commit": rc.get_code_state(REPO)[0]})
    print(json.loads((out / "centring.json").read_text())["length_of_average"])


def _eval_setting(job: tuple[str, int, int, float, list[int]]) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    from source_combinations import param_search as ps

    path, nc, nn, md, seeds = job
    res, cons, maps = ps.get_setting_result(np.load(path), seeds, nc, nn, md, K_RANGE)
    return res.model_dump(), {"consensus": cons, "seed_maps": np.stack(maps)}


def run_map_search(args: argparse.Namespace) -> None:
    """Score UMAP settings on the map sample. Side effects: model fits; appends to
    speech_map/<name>/search_<round>.jsonl and writes each setting's maps under $REAP_DATA."""
    from concurrent.futures import ProcessPoolExecutor

    local, out = _map_dirs(args.name)
    seeds = get_seeds()
    draw = seeds[0:10] if args.draw == 1 else seeds[10:20]
    from case3_rebuild import speech_map as sm

    if args.settings:
        settings = [tuple(x) for x in json.loads(args.settings)]
    else:
        grid = sm.SEARCH_GRIDS[getattr(args, "grid", "full")]
        settings = [(a, b, c) for a in grid["n_components"] for b in grid["n_neighbors"] for c in grid["min_dist"]]
    if args.limit:
        settings = settings[: args.limit]
    maps_dir = local / f"maps_draw{args.draw}"
    maps_dir.mkdir(exist_ok=True)
    out_path = out / f"search_{args.round}.jsonl"
    done = {(r["n_components"], r["n_neighbors"], r["min_dist"]) for f in sorted(out.glob("search_*.jsonl"))
            for r in map(json.loads, f.read_text().splitlines()) if r["draw"] == args.draw}
    jobs = [(str(local / "x.npy"), int(a), int(b), float(c), draw) for a, b, c in settings if (int(a), int(b), float(c)) not in done]
    with ProcessPoolExecutor(max_workers=args.workers) as ex, open(out_path, "a") as fh:
        for (res, maps), job in zip(ex.map(_eval_setting, jobs), jobs):
            np.savez(maps_dir / f"nc{job[1]}_nn{job[2]}_md{job[3]}.npz", consensus=maps["consensus"], seed_maps=maps["seed_maps"])
            fh.write(json.dumps(res | {"draw": args.draw}) + "\n")
            fh.flush()
            print(json.dumps({k: res[k] for k in ("n_components", "n_neighbors", "min_dist", "best_k", "score_a", "baseline_score",
                                                  "seconds")}), flush=True)


def get_search_rows(out: Path) -> pd.DataFrame:
    """Every scored setting of one map, all rounds and draws. Reads committed files."""
    rows = [json.loads(line) for f in sorted(out.glob("search_*.jsonl")) for line in f.read_text().splitlines()]
    if not rows:
        raise SystemExit("no search results")
    return pd.DataFrame(rows).drop_duplicates(["n_components", "n_neighbors", "min_dist", "draw"], keep="last")


def run_map_select(args: argparse.Namespace) -> None:
    """Rank the scored settings and name the next step: the round-2 grid, the settings for the
    second draw, or the chosen setting. Side effects: reads the search files; writes
    speech_map/<name>/selection.json."""
    from case3_rebuild import speech_map as sm
    from source_combinations import param_search as ps

    _, out = _map_dirs(args.name)
    df = get_search_rows(out)
    key = ["n_components", "n_neighbors", "min_dist"]
    grid_name = getattr(args, "grid", "full")
    d1 = df.loc[(df["draw"] == 1) & ~df["k_at_edge"].astype(bool)].sort_values("score_a", ascending=False)
    if not len(d1):
        raise SystemExit("no eligible setting in draw 1")
    winner = d1.iloc[0]
    first = df.loc[df["draw"] == 1]
    scored = [(int(a), int(b), float(c)) for a, b, c in zip(first["n_components"], first["n_neighbors"], first["min_dist"])]
    top_n = sm.SECOND_DRAW_TOP[grid_name]
    if grid_name == "narrow":
        round2 = sm.get_narrow_round2({k: winner[k] for k in key}, scored)
        extension = sm.get_edge_extension({k: winner[k] for k in key}, scored)
    else:  # the full grid's winner is also followed past the grid's edge (an untested setting next to it is not left out)
        round2 = ps.get_round2_grid({k: winner[k] for k in key}, GRID1["min_dist"])
        extension = sm.get_edge_extension({k: winner[k] for k in key}, scored)
    top5 = [[int(a), int(b), float(c)] for a, b, c in zip(d1["n_components"].head(top_n), d1["n_neighbors"].head(top_n), d1["min_dist"].head(top_n))]
    both = df.pivot_table(index=key, columns="draw", values="score_a").dropna()
    result: dict[str, Any] = {"schema_version": "1.0", "name": args.name, "settings_scored_draw1": int((df["draw"] == 1).sum()),
                              "eligible_draw1": int(len(d1)),
                              "draw1_top5": [{**{k: (float(r[k]) if k == "min_dist" else int(r[k])) for k in key},
                                              "score": round(float(r["score_a"]), 4), "best_k": int(r["best_k"]),
                                              "trustworthiness": round(float(r["trustworthiness"]), 4),
                                              "silhouette": round(float(r["best_silhouette"]), 4),
                                              "stability": round(float(r["mean_ari_seeds"]), 4)} for _, r in d1.head(5).iterrows()],
                              "round2_grid": [list(x) for x in round2], "second_draw_settings": top5,
                              "grid": grid_name, "edge_extension": [list(x) for x in extension]}
    if len(both.columns) == 2 and len(both):
        both["mean"] = both.mean(axis=1)
        best = both.sort_values("mean", ascending=False)
        nc, nn, md = cast(tuple[Any, Any, Any], best.index[0])
        row1 = df.loc[(df["draw"] == 1) & (df["n_components"] == nc) & (df["n_neighbors"] == nn) & (df["min_dist"] == md)].iloc[0]
        result["two_draws"] = [{"n_components": int(i[0]), "n_neighbors": int(i[1]), "min_dist": float(i[2]),
                                "draw1": round(float(a), 4), "draw2": round(float(b), 4), "mean": round(float(m), 4)}
                               for i, a, b, m in zip(cast(list[tuple[Any, Any, Any]], list(best.index)), best[1].tolist(),
                                                     best[2].tolist(), best["mean"].tolist())]
        result["chosen"] = {"n_components": int(nc), "n_neighbors": int(nn), "min_dist": float(md), "best_k": int(row1["best_k"]),
                            "rule": "best mean score over both seed draws among the settings scored in both"}
        b1 = df.loc[df["draw"] == 1].sort_values("baseline_score", ascending=False).iloc[0]
        result["single_umap_baseline"] = {"n_components": int(b1["n_components"]), "n_neighbors": int(b1["n_neighbors"]),
                                          "min_dist": float(b1["min_dist"]), "score": round(float(b1["baseline_score"]), 4)}
    _write_json(out / "selection.json", result | {"built_at_utc": rc.get_now(), "code_commit": rc.get_code_state(REPO)[0]})
    print(json.dumps(result, indent=1)[:2500])


def run_map_auto(args: argparse.Namespace) -> None:
    """The whole search of one map in the planned order: round 1, round 2 around its winner, the
    second seed draw of the top five, the choice, and the clusters. Side effects: those of
    ``run_map_search``, ``run_map_select`` and ``run_map_final``."""
    _, out = _map_dirs(args.name)

    from case3_rebuild import speech_map as sm

    def search(round_name: str, draw: int, settings: str) -> None:
        run_map_search(argparse.Namespace(name=args.name, round=round_name, draw=draw, settings=settings, limit=0,
                                          workers=args.workers, grid=args.grid))
        run_map_select(argparse.Namespace(name=args.name, grid=args.grid))

    def selection() -> dict[str, Any]:
        return json.loads((out / "selection.json").read_text())

    search("round1", 1, "")
    for step in range(sm.MAX_EXTENSIONS):  # a winner on an edge of the grid is followed outward
        if not selection()["edge_extension"]:
            break
        search(f"edge{step + 1}", 1, json.dumps(selection()["edge_extension"]))
    if selection()["round2_grid"]:
        search("round2", 1, json.dumps(selection()["round2_grid"]))
    search("draw2", 2, json.dumps(selection()["second_draw_settings"]))
    run_map_final(argparse.Namespace(name=args.name, k=0))


def run_map_final(args: argparse.Namespace) -> None:
    """Clusters of the chosen setting's consensus map, with K by ``speech_map.get_k_choice`` unless
    ``--k`` is given. Side effects: reads the saved consensus and seed maps of the first seed draw;
    writes speech_map/<name>/clusters.csv and map_summary.json."""
    from sklearn.cluster import KMeans

    from case3_rebuild import speech_map as sm

    local, out = _map_dirs(args.name)
    chosen = json.loads((out / "selection.json").read_text())["chosen"]
    z = np.load(local / "maps_draw1" / f"nc{chosen['n_components']}_nn{chosen['n_neighbors']}_md{chosen['min_dist']}.npz")
    choice = sm.get_k_choice(z["consensus"], z["seed_maps"], get_seeds()[39])
    if not args.k and choice["k"] is None:
        raise SystemExit("no K is admissible under the cluster-size floor")
    k = int(args.k or choice["k"])
    labels = KMeans(n_clusters=k, random_state=get_seeds()[39], n_init="auto").fit_predict(z["consensus"])
    sample = pd.read_parquet(local / "sample.parquet")
    sample["cluster"] = labels
    np.save(local / "clusters.npy", labels)
    _write_frame(out / "clusters.csv", pd.DataFrame(sample[["id", "group", "subject", "term", "owner", "cluster"]]))
    comp = {}
    for c, sub in sample.groupby("cluster"):
        comp[str(c)] = {"passages": int(len(sub)), "groups": {str(a): int(b) for a, b in sub["group"].value_counts().items()},
                        "subjects": {str(a): int(b) for a, b in sub["subject"].value_counts().items()},
                        "terms": {str(a): int(b) for a, b in sub["term"].value_counts().items()},
                        "companies": len(set(sub.loc[sub["owner"] != "president", "owner"]))}
    _write_json(out / "map_summary.json", {"schema_version": "1.0", "name": args.name, "setting": chosen, "k": k,
                                           "k_rule": "given on the command line" if args.k else "speech_map.get_k_choice",
                                           "k_at_edge": bool(choice["at_edge"]), "per_k": choice["per_k"],
                                           "kmeans_seed_position": 39, "clusters": comp, "built_at_utc": rc.get_now(),
                                           "code_commit": rc.get_code_state(REPO)[0]})
    print(json.dumps(comp, indent=1)[:3000])


def run_map_figure(args: argparse.Namespace) -> None:
    """Draw a map and list the words that set its clusters apart. Side effects: reads the chosen
    setting's consensus map, the clusters and the sample; writes speech_map/<name>/map.png,
    layout.csv (the flat layout, for viewing only) and cluster_words.json."""
    from case3_rebuild import figures as fg

    local, out = _map_dirs(args.name)
    chosen = json.loads((out / "selection.json").read_text())["chosen"]
    z = np.load(local / "maps_draw1" / f"nc{chosen['n_components']}_nn{chosen['n_neighbors']}_md{chosen['min_dist']}.npz")
    labels = np.load(local / "clusters.npy")
    sample = pd.read_parquet(local / "sample.parquet")
    coords = fg.get_display_layout(z["seed_maps"], get_seeds()[39])
    layout = pd.DataFrame({"id": sample["id"], "x": np.round(coords[:, 0], 4), "y": np.round(coords[:, 1], 4), "cluster": labels})
    _write_frame(out / "layout.csv", layout)
    words = fg.get_cluster_words(list(sample["text"]), labels)
    groups = sample["group"].to_numpy()
    mixed = []
    for c in sorted(set(labels.tolist())):
        inside = groups[labels == c]
        pres = float((inside == "pres_speech").mean())
        if 0.1 <= pres <= 0.9:
            mixed.append(int(c))
    in_mixed = float(np.isin(labels[groups == "pres_speech"], mixed).mean())
    centred = (out / "centring.json").exists()
    title = f"Speech map '{args.name}': {len(sample):,} passages, " + ("each group's average removed" if centred else "vectors as they are")
    fg.set_map_figure(coords, sample, labels, out / "map.png", title)
    _write_json(out / "cluster_words.json", {
        "schema_version": "1.0", "name": args.name, "note": "terms that set each cluster apart (class-based tf-idf on the map-forming passages)",
        "words": {str(c): w for c, w in words.items()},
        "clusters_with_presidential_and_company_speech": mixed,
        "mixed_rule": "a cluster where presidential speech is between 10% and 90% of the passages",
        "share_of_presidential_passages_in_those_clusters": round(in_mixed, 4),
        "layout_seed_position": 39, "built_at_utc": rc.get_now(), "code_commit": rc.get_code_state(REPO)[0]})
    summary = json.loads((out / "map_summary.json").read_text())
    for c, v in summary["clusters"].items():
        g = v["groups"]
        print(f"{c:>2} n={v['passages']:4d} pres={g.get('pres_speech', 0):3d} prep={g.get('calls_prepared', 0):3d} ans={g.get('calls_answers', 0):3d} "
              f"q={g.get('calls_questions', 0):3d} climate={v['subjects'].get('climate', 0):3d} | {', '.join(words[int(c)][:9])}")
    print("mixed clusters:", mixed, "share of presidential passages in them:", round(in_mixed, 3))


def run_cluster_rules(args: argparse.Namespace) -> None:
    """Compare ways of cutting finished maps into clusters: the rule in use, two levels, and islands
    found by density. Side effects: reads each map's chosen consensus and seed maps, its sample and
    its flat layout; writes speech_map/<name>/clusters_by_rule.csv per map and
    speech_map/cluster_rules.json and cluster_rules.png."""
    from case3_rebuild import figures as fg
    from case3_rebuild import speech_map as sm

    seed = get_seeds()[39]
    summary: dict[str, Any] = {}
    rows = []
    for name in args.names:
        local, out = _map_dirs(name)
        chosen = json.loads((out / "selection.json").read_text())["chosen"]
        z = np.load(local / "maps_draw1" / f"nc{chosen['n_components']}_nn{chosen['n_neighbors']}_md{chosen['min_dist']}.npz")
        consensus, seed_maps = z["consensus"], z["seed_maps"]
        sample = pd.read_parquet(local / "sample.parquet")
        groups = sample["group"].to_numpy()
        layout = pd.read_csv(out / "layout.csv")
        if list(layout["id"]) != list(sample["id"]):
            raise SystemExit(f"{name}: the layout does not match the sample; run map-figure first")
        now = np.load(local / "clusters.npy")
        per_k = {r["k"]: r for r in json.loads((out / "map_summary.json").read_text())["per_k"]}
        two = sm.get_two_level(consensus, seed_maps, int(chosen["best_k"]), seed)
        floor = int(sm.MIN_CLUSTER_SHARE * len(sample))
        islands = sm.get_islands(consensus, seed_maps, floor)
        small = sm.get_islands(consensus, seed_maps, floor // 2)
        frame = pd.DataFrame({"id": sample["id"], "rule_now": now, "two_level": two["labels"], "islands": islands["labels"],
                              "islands_smaller": small["labels"]})
        _write_frame(out / "clusters_by_rule.csv", frame)
        k_now = len(set(now.tolist()))
        summary[name] = {
            "setting": chosen,
            "rule_now": sm.get_mixing(now, groups) | {"seed_agreement": per_k.get(k_now, {}).get("seed_agreement"), "unassigned": 0.0},
            "two_level": sm.get_mixing(two["labels"], groups) | {"seed_agreement": two["seed_agreement"],
                                                                 "seed_agreement_first_level_fixed": two["seed_agreement_first_level_fixed"], "unassigned": 0.0,
                                                                 "first_level_clusters": int(chosen["best_k"]), "splits": two["splits"]},
            "islands": sm.get_mixing(islands["labels"], groups) | {"seed_agreement": islands["seed_agreement"],
                                                                   "unassigned": islands["unassigned"], "smallest_island": floor},
            "islands_smaller": sm.get_mixing(small["labels"], groups) | {"seed_agreement": small["seed_agreement"],
                                                                         "unassigned": small["unassigned"], "smallest_island": floor // 2},
        }
        kind = "each group's average removed" if (out / "centring.json").exists() else "vectors as they are"
        rows.append({"title": f"'{name}' ({kind})", "coords": layout[["x", "y"]].to_numpy(), "groups": list(groups), "panels": [
            (f"Rule in use: {k_now} clusters", now),
            (f"Two levels: {summary[name]['two_level']['clusters']} clusters", two["labels"]),
            (f"Islands: {summary[name]['islands']['clusters']} clusters, {islands['unassigned']:.0%} unassigned", islands["labels"]),
        ]})
    fg.set_rules_figure(rows, OUT / "speech_map" / "cluster_rules.png")
    _write_json(OUT / "speech_map" / "cluster_rules.json", {
        "schema_version": "1.0", "maps": summary, "kmeans_seed_position": 39,
        "rules": {"rule_now": "speech_map.get_k_choice", "two_level": "speech_map.get_two_level", "islands": "speech_map.get_islands "
                  "with the smallest island at 2% of the map", "islands_smaller": "the same with the smallest island at 1%"},
        "built_at_utc": rc.get_now(), "code_commit": rc.get_code_state(REPO)[0]})
    for name, v in summary.items():
        for rule in ("rule_now", "two_level", "islands", "islands_smaller"):
            r = v[rule]
            print(f"{name:15s} {rule:16s} clusters={r['clusters']:3d} mixed={r['mixed_clusters']:2d} pres_in_mixed={r['presidential_passages_in_mixed']:.2f} "
                  f"calls_in_mixed={r['call_passages_in_mixed']:.2f} one_kind={r['passages_in_one_kind_clusters']:.2f} "
                  f"seed_agreement={r['seed_agreement']} unassigned={r['unassigned']}")


FINER = {  # name -> (rule, bar a split must clear, smallest cluster as a share of the map)
    "two_level": ("two_level", 0.5, 0.02), "two_level_bar_0.4": ("two_level", 0.4, 0.02), "two_level_bar_0.3": ("two_level", 0.3, 0.02),
    "two_level_bar_0.3_small": ("two_level", 0.3, 0.01), "islands": ("islands", None, 0.02), "islands_1pct": ("islands", None, 0.01),
    "islands_0.5pct": ("islands", None, 0.005),
}


def run_cluster_finer(args: argparse.Namespace) -> None:
    """Cut one finished map more finely, several ways, for comparison: the two-level rule with a
    lower bar for splitting and a smaller smallest cluster, and islands of smaller least size.
    Side effects: reads the map's chosen consensus and seed maps, its sample and its flat layout;
    writes speech_map/<name>/finer_clusters.csv, finer_clusters.json and finer_clusters.png."""
    from case3_rebuild import figures as fg
    from case3_rebuild import speech_map as sm

    local, out = _map_dirs(args.name)
    seed = get_seeds()[39]
    chosen = json.loads((out / "selection.json").read_text())["chosen"]
    z = np.load(local / "maps_draw1" / f"nc{chosen['n_components']}_nn{chosen['n_neighbors']}_md{chosen['min_dist']}.npz")
    consensus, seed_maps = z["consensus"], z["seed_maps"]
    sample = pd.read_parquet(local / "sample.parquet")
    groups = sample["group"].to_numpy()
    layout = pd.read_csv(out / "layout.csv")
    frame = pd.DataFrame({"id": sample["id"]})
    summary: dict[str, Any] = {}
    for name, (rule, bar, share) in FINER.items():
        if rule == "two_level":
            cut = sm.get_two_level(consensus, seed_maps, int(chosen["best_k"]), seed, min_split=cast(float, bar), min_share=share)
            labels, unassigned = cut["labels"], 0.0
        else:
            cut = sm.get_islands(consensus, seed_maps, max(int(share * len(sample)), 2))
            labels, unassigned = cut["labels"], cut["unassigned"]
        frame[name] = labels
        keep = labels >= 0
        words = fg.get_cluster_words(list(sample["text"][keep]), labels[keep], top=8)
        clusters = {}
        for c in sorted(set(labels[keep].tolist())):
            inside = sample.loc[labels == c]
            pres = inside.loc[inside["group"] == "pres_speech"]
            clusters[str(c)] = {"passages": int(len(inside)), "words": words[int(c)],
                                "by_group": {str(k): int(v) for k, v in inside["group"].value_counts().items()},
                                "presidential_by_term": {str(k): int(v) for k, v in pres["term"].value_counts().items()},
                                "by_subject": {str(k): int(v) for k, v in inside["subject"].value_counts().items()}}
        summary[name] = sm.get_mixing(labels, groups) | {
            "rule": rule, "bar_for_a_split": bar, "smallest_cluster_share": share, "seed_agreement": cut["seed_agreement"],
            "seed_agreement_first_level_fixed": cut.get("seed_agreement_first_level_fixed"),
            "unassigned": unassigned, "clusters_detail": clusters}
        print(f"{name:26s} clusters={summary[name]['clusters']:3d} seed_agreement={cut['seed_agreement']} unassigned={unassigned} "
              f"mixed={summary[name]['mixed_clusters']}", flush=True)
    _write_frame(out / "finer_clusters.csv", frame)
    _write_json(out / "finer_clusters.json", {"schema_version": "1.0", "name": args.name, "kmeans_seed_position": 39, "versions": summary,
                                              "built_at_utc": rc.get_now(), "code_commit": rc.get_code_state(REPO)[0]})
    show = ["two_level", "two_level_bar_0.3", "two_level_bar_0.3_small", "islands_1pct", "islands_0.5pct"]
    titles = {"two_level": "Two levels", "two_level_bar_0.3": "Two levels, lower bar", "two_level_bar_0.3_small": "Two levels, lower bar, smaller clusters",
              "islands_1pct": "Islands, at least 1%", "islands_0.5pct": "Islands, at least 0.5%"}
    panels = [(f"{titles[k]}: {summary[k]['clusters']} clusters" + (f", {summary[k]['unassigned']:.0%} unassigned" if summary[k]["unassigned"] else ""),
               frame[k].to_numpy()) for k in show]
    fg.set_rules_figure([{"title": f"'{args.name}'", "coords": layout[["x", "y"]].to_numpy(), "groups": list(groups), "panels": panels}],
                        out / "finer_clusters.png")


def run_cluster_profile(args: argparse.Namespace) -> None:
    """For each map and each cluster version carried forward (two levels, islands): place the other
    eligible passages and describe every cluster by where its passages come from. Side effects:
    reads each map's sample, pool, vectors and clusters_by_rule.csv; writes
    speech_map/<name>/placement_by_rule.csv.gz and cluster_profile.json."""
    from case3_rebuild import figures as fg
    from case3_rebuild import speech_map as sm
    from source_combinations import placement as pl

    for name in args.names:
        local, out = _map_dirs(name)
        sample = pd.read_parquet(local / "sample.parquet")
        pool = pd.read_parquet(local / "pool.parquet")
        probes = pd.DataFrame(pool.loc[~pool["id"].isin(list(sample["id"]))]).reset_index(drop=True)
        x_ref = np.load(local / "x.npy")
        x_probe, _ = get_vectors(_dd("speech_map", "_vectors"), "e5_large_v2", list(probes["id"]), list(probes["text"]))
        if (out / "centring.json").exists():
            z = np.load(local / "group_means.npz")
            x_probe = sm.get_centred(x_probe, probes["group"].to_numpy(), {g: z[g] for g in z.files})
        rules = pd.read_csv(out / "clusters_by_rule.csv")
        if list(rules["id"]) != list(sample["id"]):
            raise SystemExit(f"{name}: clusters_by_rule.csv does not match the sample")
        placed = pd.DataFrame(probes[["id", "group", "subject", "term", "owner"]])
        profile: dict[str, Any] = {"schema_version": "1.0", "name": name, "map_passages": int(len(sample)),
                                   "other_eligible_passages": int(len(probes)), "rules": {}}
        for rule in ("two_level", "islands", "rule_now", "islands_smaller"):
            labels = rules[rule].to_numpy()
            keep = labels >= 0
            cal = pl.get_calibration(x_ref[keep], sample["parent"].to_numpy()[keep], labels[keep])
            cluster, _, _ = sm.get_placement(x_probe, x_ref[keep], labels[keep], cal.k, cal.inside_cutoff)
            placed[rule] = cluster
            words = fg.get_cluster_words(list(sample["text"][keep]), labels[keep], top=10)
            clusters: dict[str, Any] = {}
            for c in sorted(set(labels[keep].tolist())):
                in_map = sample.loc[labels == c]
                in_placed = probes.loc[cluster == c]
                both = pd.concat([in_map[["group", "subject", "term", "owner"]], in_placed[["group", "subject", "term", "owner"]]])
                pres = both.loc[both["group"] == "pres_speech"]
                clusters[str(c)] = {
                    "map_passages": int(len(in_map)), "placed_passages": int(len(in_placed)),
                    "map_by_group": {str(k): int(v) for k, v in in_map["group"].value_counts().items()},
                    "all_by_group": {str(k): int(v) for k, v in both["group"].value_counts().items()},
                    "by_subject": {str(k): int(v) for k, v in both["subject"].value_counts().items()},
                    "presidential_by_term": {str(k): int(v) for k, v in pres["term"].value_counts().items()},
                    "companies": len(set(both.loc[both["owner"] != "president", "owner"])),
                    "words": words[int(c)],
                }
            unplaced = {str(g): _n(cluster[probes["group"].to_numpy() == g] < 0) for g in sorted(set(sample["group"]))}
            profile["rules"][rule] = {
                "clusters": clusters, "map_passages_unassigned": int((~keep).sum()),
                "placement": {"vote_size": cal.k, "similarity_cutoff": round(cal.inside_cutoff, 4),
                              "placed": _n(cluster >= 0), "unplaced_by_group": unplaced},
            }
        _write_frame(out / "placement_by_rule.csv.gz", placed)
        _write_json(out / "cluster_profile.json", profile | {"built_at_utc": rc.get_now(), "code_commit": rc.get_code_state(REPO)[0]})
        for rule, v in profile["rules"].items():
            print(name, rule, "clusters", len(v["clusters"]), "placed", v["placement"]["placed"], "of", len(probes),
                  "unplaced", v["placement"]["unplaced_by_group"])


def run_place(args: argparse.Namespace) -> None:
    """Place every other eligible speech passage on the map, leaving a passage unplaced when it has
    no close match or no clear cluster. Side effects: runs the encoder on passages not yet
    embedded; writes speech_map/<name>/placement.csv and placement_summary.json."""
    from case3_rebuild import speech_map as sm
    from source_combinations import placement as pl

    local, out = _map_dirs(args.name)
    sample = pd.read_parquet(local / "sample.parquet")
    pool = pd.read_parquet(local / "pool.parquet")
    probes = pd.DataFrame(pool.loc[~pool["id"].isin(list(sample["id"]))]).reset_index(drop=True)
    x_ref, labels = np.load(local / "x.npy"), np.load(local / "clusters.npy")
    x_probe, facts = get_vectors(_dd("speech_map", "_vectors"), "e5_large_v2", list(probes["id"]), list(probes["text"]))
    if (out / "centring.json").exists():
        z = np.load(local / "group_means.npz")
        x_probe = sm.get_centred(x_probe, probes["group"].to_numpy(), {g: z[g] for g in z.files})
    cal = pl.get_calibration(x_ref, sample["parent"].to_numpy(), labels)
    cluster, top1, share = sm.get_placement(x_probe, x_ref, labels, cal.k, cal.inside_cutoff)
    probes["cluster"], probes["nearest_similarity"], probes["vote_share"] = cluster, np.round(top1, 4), np.round(share, 4)
    _write_frame(out / "placement.csv.gz", pd.DataFrame(probes[["id", "group", "subject", "term", "owner", "cluster",
                                                                "nearest_similarity", "vote_share"]]))
    by_group = {}
    for g, sub in probes.groupby("group"):
        far = sub["nearest_similarity"] < cal.inside_cutoff
        by_group[str(g)] = {"passages": int(len(sub)), "placed": _n(sub["cluster"] >= 0), "unplaced_no_close_match": _n(far),
                            "unplaced_other_test": _n(~far & (sub["cluster"] < 0))}
    placed = probes.loc[probes["cluster"] >= 0]
    by_cluster = {str(c): {str(a): int(b) for a, b in sub["group"].value_counts().items()} for c, sub in placed.groupby("cluster")}
    _write_json(out / "placement_summary.json", {
        "schema_version": "1.0", "name": args.name, "vote_size": cal.k, "leave_one_document_out_ari_by_vote_size": cal.loo_ari_by_k,
        "similarity_cutoff": round(cal.inside_cutoff, 4), "min_vote_share": None, "by_group": by_group,
        "placed_by_cluster": by_cluster, "embedding": facts, "built_at_utc": rc.get_now(), "code_commit": rc.get_code_state(REPO)[0]})
    print(json.dumps({"calibration": cal.model_dump(), "by_group": by_group}, indent=1))


def main() -> None:
    """Command-line entry point."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    tp = sub.add_parser("table")
    tp.add_argument("--extended", action="store_true", help="Also read the calls of the companies added by the extension.")
    tp.add_argument("--all-reports", action="store_true", help="Read the reports of every company in use, not only the first build's.")
    au = sub.add_parser("audit-sample")
    au.add_argument("--call-pilot-sets", required=True)
    au.add_argument("--replace-sheet", action="store_true", help="Write a new hand_coding.xlsx even if one exists.")
    hs = sub.add_parser("hand-sheet", help="Write hand_coding.xlsx again from the passages already drawn (no new draw).")
    hs.add_argument("--replace", action="store_true", help="Overwrite an existing sheet; refused when it holds codes.")
    rs = sub.add_parser("review-sheet", help="Write hand_review.xlsx: the same passages with the production model's labels to mark right or wrong.")
    rs.add_argument("--replace", action="store_true", help="Overwrite an existing sheet; refused when it holds verdicts.")
    lb = sub.add_parser("label")
    lb.add_argument("--select", choices=["audit", "design", "tiers"], required=True)
    lb.add_argument("--groups", nargs="*", default=[])
    lb.add_argument("--tiers", nargs="*", type=int, default=[])
    lb.add_argument("--model", default="gpt-6.1-terra")
    lb.add_argument("--effort", default="low")
    lb.add_argument("--batch", type=int, default=40)
    lb.add_argument("--workers", type=int, default=8)
    lb.add_argument("--limit", type=int, default=0)
    sub.add_parser("metrics", help="One record of topic counts by source, year and term (counts/topic_metrics.json).")
    for name in ("design", "agreement", "counts"):
        x = sub.add_parser(name)
        x.add_argument("--rule", default="", help="Version of the rule whose audit labels to read (default: the current one).")
    ms = sub.add_parser("map-sample")
    ms.add_argument("--labels", choices=["production", "first-build", *ENV_SCOPES], required=True)
    ms.add_argument("--per-cell", type=int, default=MAP_PER_CELL)
    me = sub.add_parser("map-embed")
    me.add_argument("--pool", action="store_true", help="Embed the passages to be placed, ahead of the place step.")
    mr = sub.add_parser("map-search")
    mr.add_argument("--round", required=True)
    mr.add_argument("--draw", type=int, choices=[1, 2], default=1)
    mr.add_argument("--settings", default="")
    mr.add_argument("--limit", type=int, default=0)
    mr.add_argument("--workers", type=int, default=4)
    mr.add_argument("--grid", choices=["full", "narrow"], default="full")
    mt = sub.add_parser("map-select")
    mt.add_argument("--grid", choices=["full", "narrow"], default="full")
    mf = sub.add_parser("map-final")
    mf.add_argument("--k", type=int, default=0)
    mp = sub.add_parser("place")
    mg = sub.add_parser("map-figure")
    mg.add_argument("--name", required=True)
    cr = sub.add_parser("cluster-rules")
    cr.add_argument("--names", nargs="+", required=True)
    cf = sub.add_parser("cluster-finer", help="Finer cuts of one finished map, side by side.")
    cf.add_argument("--name", required=True)
    cp = sub.add_parser("cluster-profile")
    cp.add_argument("--names", nargs="+", required=True)
    ma = sub.add_parser("map-auto")
    ma.add_argument("--workers", type=int, default=5)
    ma.add_argument("--grid", choices=["full", "narrow"], default="full", help="The search grid (speech_map.SEARCH_GRIDS).")
    ma.add_argument("--name", required=True)
    mc = sub.add_parser("map-centre")
    mc.add_argument("--source", required=True, help="Name of the map whose sample and vectors to centre.")
    for x in (ms, me, mr, mt, mf, mp, mc):
        x.add_argument("--name", required=True)
    args = p.parse_args()
    {"table": run_table, "audit-sample": run_audit_sample, "hand-sheet": run_hand_sheet, "review-sheet": run_review_sheet, "metrics": run_metrics, "label": run_label, "design": run_design,
     "agreement": run_agreement, "counts": run_counts, "map-sample": run_map_sample, "map-embed": run_map_embed, "map-search": run_map_search,
     "map-select": run_map_select, "map-final": run_map_final, "place": run_place, "map-centre": run_map_centre, "map-auto": run_map_auto, "map-figure": run_map_figure, "cluster-rules": run_cluster_rules, "cluster-finer": run_cluster_finer, "cluster-profile": run_cluster_profile}[args.cmd](args)


if __name__ == "__main__":
    main()
