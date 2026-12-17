"""Fast extraction of report language for preliminary results, with a GPT transcription comparison.

Steps (subcommands), each writing validated records and skipping work already
done:

- ``sample``: draw explore-side reports at random, stratified by presidential
  term of publication and sector exposure; one report per company.
- ``blocks``: our extraction: PyMuPDF text blocks of each PDF.
- ``image-pages``: GPT transcription of pages with almost no text layer
  (text set as an image), merged into the blocks with their origin marked.
- ``label``: GPT labels for every block, by id; then passages (cp-chunk-v1)
  and measures.
- ``transcribe``: GPT transcription of each sampled PDF, page by page.
- ``compare``: word-level agreement of our page text and the transcription.
- ``summary``: one table and one JSON of timings, costs and agreement.

Text-bearing outputs go to ``$REAP_DATA/extraction/``; records without source
text go to ``results/corporate_presidential/extraction/<run>/``. Everything
here is exploratory; nothing is a paper number.

Usage:
    python scripts/run_fast_extraction.py sample --run stage0 --n 10 --extractor-manifest <manifest.db>
    python scripts/run_fast_extraction.py blocks --run stage0
    python scripts/run_fast_extraction.py label --run stage0 --max-usd 5
    python scripts/run_fast_extraction.py transcribe --run stage0 --max-usd 20
    python scripts/run_fast_extraction.py compare --run stage0
    python scripts/run_fast_extraction.py summary --run stage0

Side effects: reads PDFs, call data and records; OpenAI API calls (label,
transcribe); writes the files above.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sqlite3
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fast_extraction.blocks import get_blocks_sha256, get_page_texts, get_report_blocks  # noqa: E402
from fast_extraction.compare import NORMALIZATION, get_diff_spans, get_page_comparison  # noqa: E402
from fast_extraction.labels import (  # noqa: E402
    LABEL_RULE_V2,
    get_document_labels,
    get_document_labels_v2,
    get_document_measures,
    get_document_passages,
    get_sha256_of,
)
from fast_extraction.model import get_cached_call  # noqa: E402
from fast_extraction.schemas import (  # noqa: E402
    BLOCKS_RULE,
    LABEL_RULE,
    DocumentBlocks,
    DocumentLabels,
    DocumentMeasures,
    ModelCall,
    SampleRecord,
    SourceDocument,
    StepRecord,
    Transcription,
    TranscriptionComparison,
)
from fast_extraction.store import (  # noqa: E402
    REPO,
    append_rows,
    get_data_dir,
    get_model,
    get_now,
    get_records_dir,
    get_rows,
    set_model,
    set_text,
)
from fast_extraction.transcribe import (  # noqa: E402
    PAGES_PER_CALL,
    TRANSCRIBE_RULE,
    get_merged_blocks,
    get_pages_from_output,
    get_pdf_page,
    get_pdf_pieces,
    get_transcribe_input,
)

RC = REPO / "results" / "corporate_presidential" / "source_updates" / "report_collection"
SPLIT = REPO / "results" / "corporate_presidential" / "label_exploration" / "e0_reserve" / "split.json"
HIGH_EXPOSURE = {"Utilities", "Energy", "Basic Materials", "Industrials"}
LABEL_MODEL, TRANSCRIBE_MODEL = "gpt-6.1-terra", "gpt-6.1-sol"


def _code_state() -> tuple[str, bool]:
    commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True, check=True).stdout.strip())
    return commit, dirty


def _step(run: str, step: str, started: str, settings: dict[str, str], n_in: int, done: int, cached: int, failures: dict[str, str], calls: int = 0, cost: float = 0.0) -> None:
    commit, dirty = _code_state()
    rec = StepRecord(step=step, run_name=run, started=started, finished=get_now(), code_commit=commit, code_dirty=dirty, settings=settings, documents_in=n_in, documents_done=done, documents_cached=cached, failures=failures, model_calls=calls, cost_usd=round(cost, 4))
    append_rows(get_records_dir(run) / "steps.jsonl", [rec])
    print(rec.model_dump_json(indent=1))
    if failures:
        raise SystemExit(f"{step}: {len(failures)} documents failed; see steps.jsonl")


def _sample(run: str) -> SampleRecord:
    return get_model(get_records_dir(run) / "sample.json", SampleRecord)


def _reports_root() -> Path:
    v = os.environ.get("REAP_REPORTS_DATA", "").strip()
    if not v:
        raise SystemExit("REAP_REPORTS_DATA is not set")
    return Path(v).expanduser()


def _pdf(sha: str) -> Path:
    return _reports_root() / "pdf" / sha[:2] / f"{sha}.pdf"


# --- sample -----------------------------------------------------------------


def _sector_of() -> dict[str, str]:
    import glob

    import pyarrow.parquet as pq

    ext = Path(os.environ.get("REAP_EXTERNAL_DATA", "")).expanduser()
    files = sorted(glob.glob(str(ext / "zcyeee__sp500-earnings-call-turns" / "**" / "*.parquet"), recursive=True))
    if not files:
        raise SystemExit("call turns data not found under REAP_EXTERNAL_DATA")
    out: dict[str, str] = {}
    for f in files:
        t = pq.read_table(f, columns=["symbol", "sector"]).to_pylist()
        for r in t:
            if r["sector"]:
                out[str(r["symbol"])] = str(r["sector"])
    return out


def _earlier_sides(manifest: Path) -> dict[str, str]:
    """PDF SHA-256 -> side, for reports also in the earlier corpus. Side effects: reads."""
    from count_corporate_fulltext import get_doc_id, get_side

    split = json.loads(SPLIT.read_text("utf-8"))
    explore, reserve = set(split["explore_doc_ids"]), set(split["reserve_doc_ids"])
    con = sqlite3.connect(f"file:{manifest}?mode=ro", uri=True)
    rows = con.execute("select record_id, sha256_hash from report_records where sha256_hash is not null").fetchall()
    con.close()
    return {sha: get_side(get_doc_id(rid), explore, reserve) for rid, sha in rows}


def run_sample(args: argparse.Namespace) -> int:
    """Draw the sample. Side effects: reads records and data; writes sample.json."""
    from label_exploration.passages import RESERVE_SALT, get_reserve_value
    from review_report_collection import get_term_of_year

    out = get_records_dir(args.run) / "sample.json"
    if out.is_file():
        raise SystemExit(f"{out} exists; a sample is drawn once per run")
    started = get_now()
    sectors = _sector_of()
    earlier = _earlier_sides(Path(args.extractor_manifest))
    pubs: dict[str, int | None] = {}
    for line in (RC / "verifications.jsonl").read_text("utf-8").splitlines():
        v = json.loads(line)
        if v.get("accepted"):
            pubs[v["sha256"]] = v.get("publication_year")
    cells: dict[tuple[str, str], list[SourceDocument]] = defaultdict(list)
    reserve_n = eligible = 0
    for r in csv.DictReader((RC / "reports_index_sp500.csv").open(encoding="utf-8")):
        if r["preferred"] != "1" or int(r["pages"] or 0) < 8:
            continue
        sha = r["sha256"]
        if not _pdf(sha).is_file():
            continue
        doc_id = "rc-" + sha[:12]
        if sha in earlier:
            side, basis = earlier[sha], "committed split of the earlier corpus (same PDF)"
        else:
            side = "reserve" if get_reserve_value(RESERVE_SALT, doc_id) < 0.5 else "explore"
            basis = "cp-reserve-v1 hash rule on doc_id"
        if side == "reserve":
            reserve_n += 1
            continue
        eligible += 1
        ry = int(r["reporting_year"])
        stated = pubs.get(sha)
        py = int(stated) if stated else ry + 1
        sector = sectors.get(r["company_id"], "")
        doc = SourceDocument(
            doc_id=doc_id, kind="report", company_id=r["company_id"], sector=sector,
            exposure="high" if sector in HIGH_EXPOSURE else "low", sha256=sha, reporting_year=ry,
            publication_year=py, publication_year_basis="stated" if stated else "assumed",
            term=get_term_of_year(py), source_url=r["source_url"], pages=int(r["pages"]),
            side="explore", side_basis=basis,
        )
        if doc.term != "before_window":
            cells[(doc.term, doc.exposure)].append(doc)
    rng = random.Random(args.seed)
    keys = sorted(cells)
    for k in keys:
        rng.shuffle(cells[k])
    order = keys[:]
    rng.shuffle(order)
    chosen: list[SourceDocument] = []
    companies: set[str] = set()
    while len(chosen) < args.n and any(cells[k] for k in order):
        for k in order:
            while cells[k] and cells[k][0].company_id in companies:
                cells[k].pop(0)
            if cells[k] and len(chosen) < args.n:
                d = cells[k].pop(0)
                chosen.append(d)
                companies.add(d.company_id)
    rec = SampleRecord(
        run_name=args.run, seed=args.seed,
        rule=("preferred report per company-year, at least 8 pages, PDF on disk, explore side under "
              "cp-reserve-v1, publication in the study window; strata = presidential term of the "
              "publication year x sector exposure (high: utilities, energy, basic materials, "
              "industrials); random order within strata, strata visited in random order, one "
              "report per company"),
        documents=chosen, transcribe_doc_ids=[d.doc_id for d in chosen],
        eligible_reports=eligible, reserve_reports_excluded=reserve_n,
    )
    set_model(out, rec)
    _step(args.run, "sample", started, {"seed": str(args.seed), "n": str(args.n)}, eligible, len(chosen), 0, {})
    return 0


# --- blocks -----------------------------------------------------------------


def _blocks_path(doc_id: str) -> Path:
    return get_data_dir("blocks") / f"{doc_id}.{BLOCKS_RULE}.json.gz"


def _merged_path(doc_id: str, model: str) -> Path:
    return get_data_dir("blocks") / f"{doc_id}.{BLOCKS_RULE}.pages-{model}.json.gz"


def _blocks_for_labels(doc_id: str) -> DocumentBlocks:
    """Blocks with model-transcribed image pages when that step has run, else text-layer blocks."""
    merged = sorted(get_data_dir("blocks").glob(f"{doc_id}.{BLOCKS_RULE}.pages-*.json.gz"))
    if len(merged) > 1:
        raise SystemExit(f"{doc_id}: more than one merged blocks file; remove all but one")
    return get_model(merged[0] if merged else _blocks_path(doc_id), DocumentBlocks)


def run_image_pages(args: argparse.Namespace) -> int:
    """Transcribe low-text pages with a model and merge them into the blocks.

    Side effects: reads PDFs; OpenAI calls (cached); writes merged blocks and records.
    """
    from run_label_exploration import get_openai_client

    started = get_now()
    client = get_openai_client(REPO)
    docs = _sample(args.run).documents
    jobs: list[tuple[SourceDocument, int, bytes]] = []
    for d in docs:
        b = get_model(_blocks_path(d.doc_id), DocumentBlocks)
        jobs += [(d, p, get_pdf_page(_pdf(d.sha256), p)) for p in b.low_text_pages]

    def one(job: tuple[SourceDocument, int, bytes]) -> tuple[str, int, str, ModelCall, bool]:
        d, p, data = job
        text, call, cached = get_cached_call(client, args.model, args.effort, get_transcribe_input(p, p, data, d.doc_id), None, "image_page", d.doc_id, f"p{p}")
        return d.doc_id, p, text, call, cached

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        results = list(ex.map(one, jobs))
    texts: dict[str, dict[int, str]] = defaultdict(dict)
    failures: dict[str, str] = {}
    calls: list[ModelCall] = []
    new = 0
    for doc_id, p, text, call, cached in results:
        calls.append(call)
        new += 0 if cached else 1
        if call.error:
            failures[f"{doc_id} p{p}"] = call.error
            continue
        pages, _stray = get_pages_from_output(text, p, p)
        texts[doc_id][p] = pages.get(p, "")
    for d in docs:
        b = get_model(_blocks_path(d.doc_id), DocumentBlocks)
        set_model(_merged_path(d.doc_id, args.model), get_merged_blocks(b, texts.get(d.doc_id, {})))
    rec_dir = get_records_dir(args.run)
    known = {x.key for x in get_rows(rec_dir / "model_calls.jsonl", ModelCall)}
    new_rows = [c for c in calls if c.key not in known]
    append_rows(rec_dir / "model_calls.jsonl", new_rows)
    _step(args.run, "image-pages", started, {"model": args.model, "effort": args.effort, "rule": BLOCKS_RULE, "pages": str(len(jobs))}, len(docs), len(docs), 0, failures, new, sum(c.cost_usd for c in new_rows))
    return 0


def _blocks_one(task: tuple[str, str]) -> tuple[str, str, float]:
    doc_id, sha = task
    start = time.time()
    try:
        b = get_report_blocks(doc_id, _pdf(sha), sha)
        set_model(_blocks_path(doc_id), b)
        return doc_id, "", round(time.time() - start, 2)
    except Exception as exc:  # noqa: BLE001 - recorded and fatal at the end
        return doc_id, f"{type(exc).__name__}: {exc}", 0.0


def run_blocks(args: argparse.Namespace) -> int:
    """Our extraction for every sampled report. Side effects: reads PDFs; writes blocks."""
    started = get_now()
    docs = _sample(args.run).documents
    todo = [(d.doc_id, d.sha256) for d in docs if not _blocks_path(d.doc_id).is_file()]
    failures: dict[str, str] = {}
    timings: dict[str, float] = {}
    with ProcessPoolExecutor(max_workers=4) as ex:
        for doc_id, err, secs in ex.map(_blocks_one, todo):
            if err:
                failures[doc_id] = err
            else:
                timings[doc_id] = secs
    path = get_records_dir(args.run) / f"blocks_timing.{BLOCKS_RULE}.json"
    old = json.loads(path.read_text()) if path.is_file() else {}
    set_text(path, json.dumps({**old, **timings}, indent=1, sort_keys=True) + "\n")
    for d in docs:  # every file must validate
        if d.doc_id not in failures:
            get_model(_blocks_path(d.doc_id), DocumentBlocks)
    _step(args.run, "blocks", started, {"rule": BLOCKS_RULE, "processes": "4"}, len(docs), len(docs) - len(failures), len(docs) - len(todo), failures)
    return 0


# --- label ------------------------------------------------------------------


def _labels_path_v2(run: str, doc_id: str, rule: str, model: str) -> Path:
    return get_records_dir(run) / "labels" / f"{doc_id}.{rule}.{model}.json"


def _labels_path(run: str, doc_id: str) -> Path:
    return get_records_dir(run) / "labels" / f"{doc_id}.{LABEL_RULE}.json"


def run_label(args: argparse.Namespace) -> int:
    """GPT labels, passages and measures. Side effects: OpenAI; writes files."""
    from run_label_exploration import get_openai_client

    started = get_now()
    client = get_openai_client(REPO)
    docs = _sample(args.run).documents
    failures: dict[str, str] = {}
    all_calls: list[ModelCall] = []
    new_calls = 0
    cached_docs = 0

    def one(d: SourceDocument) -> tuple[SourceDocument, DocumentLabels | None, list[ModelCall], int, str]:
        blocks = _blocks_for_labels(d.doc_id)
        try:
            if args.rule == LABEL_RULE:
                labels, calls, new = get_document_labels(client, d, blocks, get_blocks_sha256(blocks), args.model, args.effort)
            else:
                labels, calls, new = get_document_labels_v2(client, d, blocks, get_blocks_sha256(blocks), args.model, args.effort, args.tier)
            return d, labels, calls, new, ""
        except Exception as exc:  # noqa: BLE001
            return d, None, [], 0, f"{type(exc).__name__}: {exc}"

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        results = list(ex.map(one, docs))
    measures: list[DocumentMeasures] = []
    for d, labels, calls, new, err in results:
        all_calls += calls
        new_calls += new
        cached_docs += int(new == 0 and bool(calls))
        if labels is None:
            failures[d.doc_id] = err
            continue
        if any("never labelled" in p for p in labels.problems):
            failures[d.doc_id] = "blocks never labelled; see labels file"
        set_model(_labels_path(args.run, d.doc_id) if args.rule == LABEL_RULE else _labels_path_v2(args.run, d.doc_id, args.rule, args.model), labels)
        blocks = _blocks_for_labels(d.doc_id)
        passages = get_document_passages(blocks, labels, d.kind, get_sha256_of(labels))
        suffix = "" if args.rule == LABEL_RULE else f".{args.rule}.{args.model}"
        set_model(get_data_dir("passages") / f"{d.doc_id}{suffix}.json.gz", passages)
        measures.append(get_document_measures(d, blocks, labels, passages))
    rec_dir = get_records_dir(args.run)
    new_rows = [c for c in all_calls if c.key not in {x.key for x in get_rows(rec_dir / "model_calls.jsonl", ModelCall)}]
    append_rows(rec_dir / "model_calls.jsonl", new_rows)
    mname = "measures.jsonl" if args.rule == LABEL_RULE else f"measures.{args.rule}.{args.model}.jsonl"
    set_text(rec_dir / mname, "".join(m.model_dump_json() + "\n" for m in measures))
    cost = sum(c.cost_usd for c in new_rows)
    _step(args.run, "label", started, {"model": args.model, "effort": args.effort, "rule": args.rule, "tier": args.tier, "blocks_rule": BLOCKS_RULE}, len(docs), len(docs) - len(failures), cached_docs, failures, new_calls, cost)
    return 0


# --- transcribe -------------------------------------------------------------


def _transcription_path(doc_id: str, model: str) -> Path:
    return get_data_dir("transcriptions") / f"{doc_id}.{model}.{TRANSCRIBE_RULE}.json.gz"


def run_transcribe(args: argparse.Namespace) -> int:
    """GPT transcription of sampled PDFs. Side effects: reads PDFs; OpenAI; writes files."""
    from run_label_exploration import get_openai_client

    started = get_now()
    client = get_openai_client(REPO)
    sample = _sample(args.run)
    docs = [d for d in sample.documents if d.doc_id in set(sample.transcribe_doc_ids)]
    pieces = {d.doc_id: get_pdf_pieces(_pdf(d.sha256), args.pages_per_call) for d in docs}
    jobs = [(d, a, b, data) for d in docs for a, b, data in pieces[d.doc_id]]
    spent = [0.0]

    def one(job: tuple[SourceDocument, int, int, bytes]) -> tuple[str, int, int, str, ModelCall, bool]:
        d, a, b, data = job
        if spent[0] > args.max_usd:
            raise SystemExit(f"cost cap {args.max_usd} reached")
        text, call, cached = get_cached_call(client, args.model, args.effort, get_transcribe_input(a, b, data, d.doc_id), None, "transcribe", d.doc_id, f"p{a}-{b}")
        spent[0] += 0 if cached else call.cost_usd
        return d.doc_id, a, b, text, call, cached

    wall = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        results = list(ex.map(one, jobs))
    wall = round(time.time() - wall, 1)
    by_doc: dict[str, list[tuple[int, int, str, ModelCall]]] = defaultdict(list)
    calls: list[ModelCall] = []
    new = 0
    for doc_id, a, b, text, call, cached in results:
        by_doc[doc_id].append((a, b, text, call))
        calls.append(call)
        new += 0 if cached else 1
    failures: dict[str, str] = {}
    for d in docs:
        pages: dict[int, str] = {}
        stray: list[str] = []
        problems: list[str] = []
        for a, b, text, call in sorted(by_doc[d.doc_id]):
            if call.error:
                problems.append(f"p{a}-{b}: {call.error}")
                continue
            got, s = get_pages_from_output(text, a, b)
            pages.update(got)
            stray += s
            problems += [f"page {p}: no marker in output" for p in range(a, b + 1) if p not in got]
        set_model(_transcription_path(d.doc_id, args.model), Transcription(doc_id=d.doc_id, source_sha256=d.sha256, model=args.model, pages_per_call=args.pages_per_call, pages=pages, unmarked_text=stray, call_keys=[c.key for _, _, _, c in by_doc[d.doc_id]], problems=problems))
        if any(": status" in p or "Error" in p for p in problems):
            failures[d.doc_id] = "; ".join(problems)[:300]
    rec_dir = get_records_dir(args.run)
    known = {x.key for x in get_rows(rec_dir / "model_calls.jsonl", ModelCall)}
    new_rows = [c for c in calls if c.key not in known]
    append_rows(rec_dir / "model_calls.jsonl", new_rows)
    set_text(rec_dir / f"transcribe_wall_{args.model}.json", json.dumps({"wall_seconds": wall, "workers": args.workers, "calls": len(jobs), "new_calls": new}, indent=1) + "\n")
    _step(args.run, "transcribe", started, {"model": args.model, "effort": args.effort, "pages_per_call": str(args.pages_per_call), "rule": TRANSCRIBE_RULE}, len(docs), len(docs) - len(failures), 0, failures, new, sum(c.cost_usd for c in new_rows))
    return 0


# --- compare ----------------------------------------------------------------


def run_compare(args: argparse.Namespace) -> int:
    """Compare our page text with each transcription. Side effects: writes files."""
    started = get_now()
    sample = _sample(args.run)
    rec_dir = get_records_dir(args.run) / "comparison"
    diffs_dir = get_data_dir("comparison_diffs")
    failures: dict[str, str] = {}
    for d in sample.documents:
        if d.doc_id not in sample.transcribe_doc_ids:
            continue
        tpath = _transcription_path(d.doc_id, args.model)
        if not tpath.is_file():
            failures[d.doc_id] = "no transcription"
            continue
        t = get_model(tpath, Transcription)
        ours = get_page_texts(get_model(_blocks_path(d.doc_id), DocumentBlocks))
        pages = [get_page_comparison(p, ours[p], t.pages.get(p, "")) for p in sorted(ours)]
        cmp = TranscriptionComparison(
            doc_id=d.doc_id, model=args.model, normalization=NORMALIZATION, pages=pages,
            words_ours=sum(p.words_ours for p in pages), words_model=sum(p.words_model for p in pages),
            matched_in_order=sum(p.matched_in_order for p in pages), matched_any_order=sum(p.matched_any_order for p in pages),
            pages_missing_in_model=[p.page for p in pages if p.words_ours and not p.words_model],
            pages_missing_in_ours=[p.page for p in pages if p.words_model and not p.words_ours],
        )
        set_model(rec_dir / f"{d.doc_id}.{args.model}.{BLOCKS_RULE}.json", cmp)
        spans = [{"page": p, **s} for p in sorted(ours) for s in get_diff_spans(ours[p], t.pages.get(p, ""))]
        set_text(diffs_dir / f"{d.doc_id}.{args.model}.{BLOCKS_RULE}.jsonl", "".join(json.dumps(s) + "\n" for s in spans))
    _step(args.run, "compare", started, {"model": args.model, "normalization": NORMALIZATION}, len(sample.transcribe_doc_ids), len(sample.transcribe_doc_ids) - len(failures), 0, failures)
    return 0


# --- summary ----------------------------------------------------------------


def run_summary(args: argparse.Namespace) -> int:
    """One table of the run. Side effects: writes summary.csv and summary.json."""
    rec_dir = get_records_dir(args.run)
    sample = _sample(args.run)
    calls = get_rows(rec_dir / "model_calls.jsonl", ModelCall)
    measures = {m.doc_id: m for m in get_rows(rec_dir / "measures.jsonl", DocumentMeasures)}
    timing = json.loads((rec_dir / f"blocks_timing.{BLOCKS_RULE}.json").read_text())
    rows: list[dict[str, Any]] = []
    for d in sample.documents:
        m = measures.get(d.doc_id)
        lab = get_model(_labels_path(args.run, d.doc_id), DocumentLabels) if _labels_path(args.run, d.doc_id).is_file() else None
        cpath = rec_dir / "comparison" / f"{d.doc_id}.{args.model}.{BLOCKS_RULE}.json"
        c = get_model(cpath, TranscriptionComparison) if cpath.is_file() else None
        lc = [x for x in calls if x.doc_id == d.doc_id and x.purpose == "label"]
        tc = [x for x in calls if x.doc_id == d.doc_id and x.purpose == "transcribe" and x.model == args.model]
        rows.append({
            "doc_id": d.doc_id, "company": d.company_id, "sector": d.sector, "term": d.term,
            "reporting_year": d.reporting_year, "pages": d.pages,
            "our_seconds": timing.get(d.doc_id), "our_words": m.words_total if m else None,
            "empty_pages": m.empty_pages if m else None,
            "label_calls": len(lc), "label_seconds": round(sum(x.seconds for x in lc), 1), "label_usd": round(sum(x.cost_usd for x in lc), 4),
            "label_problems": len(lab.problems) if lab else None,
            "body_share": round(m.words_by_kind.get("body", 0) / m.words_total, 3) if m and m.words_total else None,
            "passages": m.passages if m else None, "climate_energy_model": m.climate_or_energy_model if m else None,
            "keyword_kept": m.keyword_kept if m else None, "model_only": m.model_only if m else None, "keyword_only": m.keyword_only if m else None,
            "title": lab.facts.title if lab and lab.facts else "", "title_quote_found": lab.facts.title_quote_found if lab and lab.facts else None,
            "publication_date": lab.facts.publication_date if lab and lab.facts else "",
            "transcribe_calls": len(tc), "transcribe_seconds": round(sum(x.seconds for x in tc), 1), "transcribe_usd": round(sum(x.cost_usd for x in tc), 4),
            "transcribe_in_tokens": sum(x.input_tokens for x in tc), "transcribe_out_tokens": sum(x.output_tokens for x in tc),
            "model_words": c.words_model if c else None,
            "ours_found_in_model_any_order": round(c.matched_any_order / c.words_ours, 4) if c and c.words_ours else None,
            "model_found_in_ours_any_order": round(c.matched_any_order / c.words_model, 4) if c and c.words_model else None,
            "ours_found_in_model_in_order": round(c.matched_in_order / c.words_ours, 4) if c and c.words_ours else None,
            "pages_missing_in_model": len(c.pages_missing_in_model) if c else None,
            "pages_missing_in_ours": len(c.pages_missing_in_ours) if c else None,
        })
    import io

    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    set_text(rec_dir / f"summary_{args.model}.{BLOCKS_RULE}.csv", buf.getvalue())
    print(buf.getvalue())
    return 0


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and run one step."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--n", type=int, default=10)
    s.add_argument("--seed", type=int, default=20261119)
    s.add_argument("--extractor-manifest", required=True, help="Earlier corpus manifest.db, to keep its reserve side for the same PDFs.")
    for name in ("blocks", "image-pages", "label", "transcribe", "compare", "summary"):
        x = sub.add_parser(name)
        if name == "label":
            x.add_argument("--model", default=LABEL_MODEL)
            x.add_argument("--effort", default="low")
            x.add_argument("--rule", default=LABEL_RULE_V2, choices=[LABEL_RULE, LABEL_RULE_V2])
            x.add_argument("--tier", default="flex", choices=["default", "flex"])
            x.add_argument("--workers", type=int, default=5)
            x.add_argument("--max-usd", type=float, default=5.0)
        if name in ("transcribe", "compare", "summary", "image-pages"):
            x.add_argument("--model", default=TRANSCRIBE_MODEL)
        if name == "image-pages":
            x.add_argument("--effort", default="low")
            x.add_argument("--workers", type=int, default=8)
        if name == "transcribe":
            x.add_argument("--effort", default="low")
            x.add_argument("--workers", type=int, default=8)
            x.add_argument("--pages-per-call", type=int, default=PAGES_PER_CALL)
            x.add_argument("--max-usd", type=float, default=20.0)
    for x in sub.choices.values():
        x.add_argument("--run", required=True)
    args = p.parse_args(argv)
    return {"sample": run_sample, "blocks": run_blocks, "image-pages": run_image_pages, "label": run_label, "transcribe": run_transcribe, "compare": run_compare, "summary": run_summary}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
