"""Production coding of environmental and energy language in a nested random sample (case 3).

Design: ``docs/2026-11-22-environmental-language-tranche-design.md``. Codebook: the frozen
``env-concepts-v3.1`` in ``env_codebook.py``. Each tranche is a prefix of fixed random orders, so a
larger tranche contains the smaller one and nothing coded is redone.

Subcommands:
    draw      build the sampling frame and draw a tranche (local text; committed ids with
              inclusion probabilities).
    code      code passages of a tranche that are not coded yet, synchronously (``--mode sync``)
              or through the OpenAI batch interface (``--mode batch``); ``--limit`` codes only the
              first N in random passage order (the smoke run and the pilot).
    collect   fetch a finished batch, validate its replies, retry failed ones synchronously, store.
    status    passages drawn, coded, pending batches.
    carry     reuse the codes of a smaller tranche (``--source``) in a larger one, after its draw
              and before coding; fails when the smaller tranche is not nested in the larger one.

Inputs (read only): the case-3 passage table ``$REAP_DATA/case3_rebuild/table/passages.parquet``,
the four vocabulary-pilot lists, and seed manifest ``rr-analysis-v2``. Text-bearing outputs go to
``$REAP_DATA/env_coding/<tranche>/``; committed outputs (ids, probabilities, codes without
evidence, feedback, run records) to ``results/corporate_presidential/env_coding/<tranche>/``.

Exports: ``TRANCHES``, ``get_uniform``, ``get_frame_draw``, ``get_carried``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from env_codebook import CODEBOOKS, FROZEN, get_codes, get_prompt  # noqa: E402
from run_env_lexicon_pilot import (  # noqa: E402
    get_client,
    get_commit,
    get_data,
    get_list_terms,
    get_lists,
    get_seed,
    get_spec,
    set_json,
)
from run_env_reader_pilot import get_flat, get_rows  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "corporate_presidential" / "env_coding"
LISTS = ROOT / "results" / "corporate_presidential" / "env_lexicon" / "pilot" / "lists"
CALLS = ("calls_prepared", "calls_answers", "calls_questions")
PRES = ("pres_speech", "pres_written")
MODEL, EFFORT, BATCH = "gpt-6.1-terra", "low", 40
SEEDS = {"company": 59, "call": 60, "pres_doc": 61, "report": 62, "passage": 63}
# Tranche settings. Larger tranches only raise shares and probabilities, so they nest.
TRANCHES: dict[str, dict[str, float]] = {
    "tranche1": {"company_share": 0.40, "pres_doc_share": 0.50, "unmatched_p": 0.05, "report_matched_p": 0.10},
    "floor": {"company_share": 0.75, "pres_doc_share": 0.67, "unmatched_p": 0.05, "report_matched_p": 0.20},
    "full": {"company_share": 1.00, "pres_doc_share": 1.00, "unmatched_p": 0.05, "report_matched_p": 0.20},
}


def get_uniform(ids: pd.Series, seed: int) -> pd.Series:
    """A fixed uniform number in [0, 1) per id from a salted SHA-256. Pure."""
    return ids.map(lambda i: int(hashlib.sha256(f"{seed}:{i}".encode()).hexdigest()[:15], 16) / 16**15)


def get_first_per(df: pd.DataFrame, keys: list[str], doc: str, seed: int) -> pd.DataFrame:
    """For each group of ``keys``, the document with the smallest salted hash, and the group's
    document count. Pure. ``df`` has one row per document."""
    d = df.assign(u=get_uniform(pd.Series(df[doc]), seed))
    n = d.groupby(keys)[doc].transform("size")
    d = d.assign(n_docs=n).sort_values("u")
    return pd.DataFrame(d.groupby(keys, as_index=False).first())


def get_frame_draw(p: pd.DataFrame, settings: dict[str, float], seeds: dict[str, int]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Select the documents of a tranche. Pure.

    ``p`` has id, group, parent, owner, term, year, route. Output: the selected documents (part,
    parent, owner, term, doc_p = probability the document is selected) and the passages of those
    documents (without the passage-level draw, which needs the matched flag).
    """
    docs = p.drop_duplicates("parent")[["parent", "group", "owner", "term", "year"]]
    out = []
    # Calls: companies in fixed order; one call per company and term.
    calls = pd.DataFrame(docs[docs.group.isin(CALLS)]).drop_duplicates("parent")
    companies = sorted(calls.owner.unique(), key=lambda o: hashlib.sha256(f"{seeds['company']}:{o}".encode()).hexdigest())
    k = math.ceil(settings["company_share"] * len(companies))
    chosen = set(companies[:k])
    first = get_first_per(pd.DataFrame(calls[calls.owner.isin(chosen)]), ["owner", "term"], "parent", seeds["call"])
    out.append(first.assign(part="calls", doc_p=(k / len(companies)) / first.n_docs))
    # Presidential documents: a share of documents in each part and term.
    for g in PRES:
        d = pd.DataFrame(docs[docs.group == g]).assign(u=lambda x: get_uniform(x.parent, seeds["pres_doc"]))
        for _, dt in d.groupby("term"):
            m = math.ceil(settings["pres_doc_share"] * len(dt))
            sel = dt.sort_values("u").head(m)
            out.append(sel.assign(part=g, doc_p=m / len(dt), n_docs=len(dt)))
    # Reports: one report per company and term.
    reps = pd.DataFrame(docs[docs.group == "reports"])
    first_r = get_first_per(reps, ["owner", "term"], "parent", seeds["report"])
    out.append(first_r.assign(part="reports", doc_p=1 / first_r.n_docs))
    sel_docs = pd.DataFrame(pd.concat(out)[["parent", "part", "owner", "term", "doc_p"]])
    passages = pd.DataFrame(p[p.parent.isin(sel_docs.parent) & p.group.isin(CALLS + PRES + ("reports",))])
    passages = passages.merge(sel_docs[["parent", "part", "doc_p"]], on="parent")
    return sel_docs, passages


def get_passage_draw(passages: pd.DataFrame, settings: dict[str, float], seed: int) -> pd.DataFrame:
    """Draw passages within selected documents. Pure.

    ``passages`` has id, part, matched, doc_p. Matched call and presidential passages are all
    taken; matched report passages with ``report_matched_p``; unmatched passages with
    ``unmatched_p``. Output adds passage_p, incl_p (document times passage probability) and u.
    """
    u = get_uniform(passages.id, seed)
    pp = pd.Series(settings["unmatched_p"], index=passages.index)
    pp[passages.matched & (passages.part != "reports")] = 1.0
    pp[passages.matched & (passages.part == "reports")] = settings["report_matched_p"]
    d = passages.assign(u=u, passage_p=pp)
    d = pd.DataFrame(d[d.u < d.passage_p])
    return d.assign(incl_p=d.doc_p * d.passage_p).sort_values("u")


def get_chunked_matches(texts: pd.Series, spec: dict[str, Any], workers: int) -> pd.Series:
    """Whether ``spec`` matches each text, splitting the texts across worker processes.
    Side effect: forks worker processes."""
    import multiprocessing as mp

    import run_env_lexicon_pilot as lex

    items = texts.fillna("").tolist()
    size = max(1, math.ceil(len(items) / (workers * 4)))
    chunks = [items[i:i + size] for i in range(0, len(items), size)]
    lex.set_texts([])
    with mp.get_context("fork").Pool(workers) as pool:
        parts = pool.starmap(get_chunk_matches, [(c, spec) for c in chunks])
    return pd.Series([x for part in parts for x in part], index=texts.index, dtype=bool)


def get_chunk_matches(chunk: list[str], spec: dict[str, Any]) -> list[bool]:
    """Matches of ``spec`` over one chunk of texts. Side effect: sets the matcher's module texts."""
    import run_env_lexicon_pilot as lex

    lex.set_texts(chunk)
    return lex.get_matches(spec)


def get_dirs(tranche: str) -> tuple[Path, Path]:
    """Local and committed folders of a tranche. Side effect: creates them."""
    local = get_data() / "env_coding" / tranche
    out = RESULTS / tranche
    for d in (local, local / "raw", out, out / "runs"):
        d.mkdir(parents=True, exist_ok=True)
    return local, out


def run_draw(args: argparse.Namespace) -> None:
    """Draw a tranche. Side effects: reads data; writes local sample text and committed ids."""
    t0 = time.time()
    settings = TRANCHES[args.tranche]
    manifest = Path(args.seed_manifest)
    seeds = {k: get_seed(manifest, v) for k, v in SEEDS.items()}
    p = pd.read_parquet(get_data() / "case3_rebuild" / "table" / "passages.parquet",
                        columns=["id", "group", "parent", "owner", "term", "year", "route", "context", "text"])
    docs, passages = get_frame_draw(p, settings, seeds)
    lists = get_lists(sorted(LISTS.glob("*.json")))
    terms = list(dict.fromkeys(t for lst in lists.values() for t in get_list_terms(lst)))
    hit = get_chunked_matches(passages.text, get_spec(terms), args.workers)
    passages = passages.assign(matched=(passages.route != "no_route") | hit)
    s = get_passage_draw(passages, settings, seeds["passage"])
    local, out = get_dirs(args.tranche)
    s.to_json(local / "sample.jsonl", orient="records", lines=True, force_ascii=False)
    cols = ["id", "group", "part", "parent", "owner", "term", "year", "route", "matched", "doc_p", "passage_p", "incl_p", "u"]
    s[cols].to_csv(out / "sample_ids.csv", index=False)
    docs.to_csv(out / "documents.csv", index=False)
    frame = passages.groupby(["part", "term"]).agg(passages=("id", "size"), matched=("matched", "sum")).reset_index()
    frame.to_csv(out / "frame_selected_documents.csv", index=False)
    set_json(out / "runs" / "draw.json", {
        "tranche": args.tranche, "settings": settings, "seed_positions": SEEDS, "seed_set": "rr-analysis-v2",
        "documents": len(docs), "passages_in_documents": len(passages), "passages_drawn": len(s),
        "by_part": s.groupby("part").size().to_dict(), "lists": sorted(lists), "terms": len(terms),
        "seconds": round(time.time() - t0, 1), "code_commit": get_commit(),
        "finished_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")})
    print(s.groupby(["part", "term"]).size().unstack(), "\ntotal", len(s), "documents", len(docs), f"{time.time() - t0:.0f}s")


def get_done(local: Path) -> set[str]:
    """Ids already coded in a tranche. Reads the local code store."""
    f = local / "codes_full.jsonl"
    return {json.loads(line)["id"] for line in f.read_text().splitlines()} if f.exists() else set()


def set_store(local: Path, out: Path, flat: list[dict[str, Any]], feedback: list[dict[str, Any]]) -> None:
    """Append codes and feedback. Side effects: appends to the local store (with evidence) and rewrites
    the committed codes table (without evidence) and feedback file."""
    with (local / "codes_full.jsonl").open("a") as f:
        for r in flat:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (local / "feedback.jsonl").open("a") as f:
        for r in feedback:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    allc = pd.read_json(local / "codes_full.jsonl", lines=True)
    allc.drop(columns=["evidence"]).to_csv(out / "codes.csv", index=False)
    (out / "feedback.jsonl").write_text((local / "feedback.jsonl").read_text())


def get_request(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Chat-completions request body for one batch of rows. Pure."""
    return {"model": MODEL, "reasoning_effort": EFFORT, "max_completion_tokens": 60000,
            "messages": [{"role": "user", "content": get_prompt(rows, FROZEN)}],
            "response_format": {"type": "json_object"}, "prompt_cache_key": f"{FROZEN}:production"}


def get_usage_row(usage: dict[str, Any]) -> dict[str, int]:
    """Token counts from a usage object as a dict. Pure."""
    det = usage.get("prompt_tokens_details") or {}
    cdet = usage.get("completion_tokens_details") or {}
    return {"prompt": usage.get("prompt_tokens", 0), "cached_prompt": det.get("cached_tokens", 0) or 0,
            "completion": usage.get("completion_tokens", 0), "reasoning": cdet.get("reasoning_tokens", 0) or 0}


def run_one(client: Any, rows: list[dict[str, Any]], back: dict[str, str], local: Path, tag: str) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    """Code one batch synchronously, asking again on invalid replies (at most 3 attempts).
    Side effects: calls the OpenAI API; writes raw replies. Output: flat codes, feedback, log."""
    body = get_request(rows)
    log: dict[str, Any] = {"tag": tag, "attempts": [], "ids": list(back.values())}
    for attempt in range(1, 4):
        t = time.time()
        r = client.chat.completions.create(**body)
        content = r.choices[0].message.content or ""
        (local / "raw" / f"{tag}_a{attempt}.json").write_text(json.dumps({"ids": back, "response_id": r.id, "content": content}, ensure_ascii=False))
        codes, fb, errors = get_codes(content, list(back))
        log["attempts"].append({**get_usage_row(r.usage.model_dump()), "seconds": round(time.time() - t, 1), "errors": errors[:5],
                                "response_id": r.id, "reported_model": r.model,
                                "prompt_sha256": hashlib.sha256(body["messages"][0]["content"].encode()).hexdigest(),
                                "reply_sha256": hashlib.sha256(content.encode()).hexdigest()})
        if not errors:
            return get_flat(codes, back, "terra"), {"tag": tag, **fb.model_dump()}, log
    raise RuntimeError(f"{tag}: no valid reply after 3 attempts: {errors[:3]}")


def get_todo(local: Path, limit: int | None) -> pd.DataFrame:
    """Passages of the tranche not yet coded, in random passage order. Reads local files."""
    s = pd.read_json(local / "sample.jsonl", lines=True).sort_values("u")
    s = pd.DataFrame(s[~s.id.isin(get_done(local))])
    pend = local / "pending_batches.json"
    if pend.exists():
        busy = {i for b in json.loads(pend.read_text()) for i in b["ids"]}
        s = pd.DataFrame(s[~s.id.isin(busy)])
    return s.head(limit) if limit else s


def get_tokens(logs: list[dict[str, Any]]) -> dict[str, int]:
    """Summed tokens over request logs. Pure."""
    keys = ["prompt", "cached_prompt", "completion", "reasoning"]
    return {k: sum(a.get(k, 0) for lg in logs for a in lg["attempts"]) for k in keys}


def get_cost(tok: dict[str, int], price_in: float, price_out: float, discount: float = 1.0) -> float:
    """Dollar cost of tokens at per-million prices. Pure."""
    return round(discount * (tok["prompt"] * price_in + tok["completion"] * price_out) / 1e6, 4)


def run_code(args: argparse.Namespace) -> None:
    """Code pending passages. Side effects: OpenAI API calls; writes codes, raw replies and run records."""
    local, out = get_dirs(args.tranche)
    todo = get_todo(local, args.limit)
    if todo.empty:
        print("nothing to code")
        return
    client = get_client(Path(args.env_file))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    chunks = [pd.DataFrame(todo.iloc[i:i + BATCH]) for i in range(0, len(todo), BATCH)]
    if args.mode == "sync":
        t0 = time.time()
        flat, fbs, logs = [], [], []

        def work(i: int) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
            rows, back = get_rows(chunks[i])
            return run_one(client, rows, back, local, f"{stamp}_b{i:04d}")

        with ThreadPoolExecutor(args.workers) as ex:
            for f_, fb, lg in ex.map(work, range(len(chunks))):
                flat += f_
                fbs.append(fb)
                logs.append(lg)
        set_store(local, out, flat, fbs)
        tok = get_tokens(logs)
        set_json(out / "runs" / f"code_sync_{stamp}.json", {
            "mode": "sync", "model": MODEL, "reasoning_effort": EFFORT, "codebook": FROZEN,
            "codebook_sha256": hashlib.sha256(CODEBOOKS[FROZEN].encode()).hexdigest(), "passages": len(flat),
            "requests": len(logs), "batch_size": BATCH, "workers": args.workers, "tokens": tok,
            "cost_usd_at_1_5": get_cost(tok, 1, 5), "seconds": round(time.time() - t0, 1), "logs": logs,
            "code_commit": get_commit(), "finished_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")})
        print(f"coded {len(flat)} in {time.time() - t0:.0f}s; tokens {tok}; ${get_cost(tok, 1, 5)}")
        return
    # Batch mode: one JSONL of requests, uploaded and submitted; collected later.
    lines, meta = [], []
    for i, c in enumerate(chunks):
        rows, back = get_rows(c)
        cid = f"{stamp}_b{i:04d}"
        lines.append(json.dumps({"custom_id": cid, "method": "POST", "url": "/v1/chat/completions", "body": get_request(rows)}, ensure_ascii=False))
        meta.append({"custom_id": cid, "back": back})
    req = local / f"batch_{stamp}.jsonl"
    req.write_text("\n".join(lines) + "\n")
    (local / f"batch_{stamp}_meta.json").write_text(json.dumps(meta, ensure_ascii=False))
    f = client.files.create(file=req.open("rb"), purpose="batch")
    b = client.batches.create(input_file_id=f.id, endpoint="/v1/chat/completions", completion_window="24h")
    pend = local / "pending_batches.json"
    cur = json.loads(pend.read_text()) if pend.exists() else []
    cur.append({"batch_id": b.id, "stamp": stamp, "ids": todo.id.tolist(), "submitted_at": time.time()})
    pend.write_text(json.dumps(cur))
    set_json(out / "runs" / f"batch_submit_{stamp}.json", {
        "mode": "batch", "batch_id": b.id, "input_file_id": f.id, "requests": len(lines), "passages": len(todo),
        "request_file_sha256": hashlib.sha256(req.read_bytes()).hexdigest(), "codebook": FROZEN,
        "code_commit": get_commit(), "submitted_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")})
    print("submitted batch", b.id, "with", len(lines), "requests,", len(todo), "passages")


def run_collect(args: argparse.Namespace) -> None:
    """Collect finished batches. Side effects: OpenAI API calls; writes codes and run records."""
    local, out = get_dirs(args.tranche)
    pend = local / "pending_batches.json"
    if not pend.exists():
        print("no pending batches")
        return
    client = get_client(Path(args.env_file))
    keep = []
    for pb in json.loads(pend.read_text()):
        b = client.batches.retrieve(pb["batch_id"])
        if b.status not in ("completed", "failed", "expired", "cancelled"):
            print(pb["batch_id"], b.status, b.request_counts)
            keep.append(pb)
            continue
        meta = {m["custom_id"]: m["back"] for m in json.loads((local / f"batch_{pb['stamp']}_meta.json").read_text())}
        flat, fbs, logs, retry = [], [], [], []
        if b.output_file_id:
            text = client.files.content(b.output_file_id).text
            (local / "raw" / f"batch_{pb['stamp']}_output.jsonl").write_text(text)
            for line in text.splitlines():
                o = json.loads(line)
                cid, body = o["custom_id"], (o.get("response") or {}).get("body") or {}
                content = ((body.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
                codes, fb, errors = get_codes(content, list(meta[cid]))
                logs.append({"tag": cid, "ids": list(meta[cid].values()), "attempts": [{**get_usage_row(body.get("usage") or {}), "errors": errors[:5],
                             "reply_sha256": hashlib.sha256(content.encode()).hexdigest(), "batch": True}]})
                if errors:
                    retry.append(cid)
                else:
                    flat += get_flat(codes, meta[cid], "terra")
                    fbs.append({"tag": cid, **fb.model_dump()})
        seen = {lg["tag"] for lg in logs}
        retry += [cid for cid in meta if cid not in seen]
        s = pd.read_json(local / "sample.jsonl", lines=True).set_index("id")
        for cid in retry:  # failed or missing replies: ask synchronously
            ids = list(meta[cid].values())
            rows, back = get_rows(pd.DataFrame(s.loc[ids].reset_index()))
            f_, fb, lg = run_one(client, rows, back, local, f"{cid}_retry")
            flat += f_
            fbs.append(fb)
            logs.append(lg)
        set_store(local, out, flat, fbs)
        tok = get_tokens([lg for lg in logs if lg["attempts"][0].get("batch")])
        tok_r = get_tokens([lg for lg in logs if not lg["attempts"][0].get("batch")])
        elapsed = time.time() - pb["submitted_at"]
        set_json(out / "runs" / f"batch_collect_{pb['stamp']}.json", {
            "batch_id": pb["batch_id"], "status": b.status, "request_counts": b.request_counts.model_dump() if b.request_counts else None,
            "passages": len(flat), "retried_requests": len(retry), "tokens_batch": tok, "tokens_retry_sync": tok_r,
            "cost_usd_at_1_5_batch_half_price": get_cost(tok, 1, 5, 0.5), "cost_usd_at_1_5_retry": get_cost(tok_r, 1, 5),
            "seconds_submit_to_collect": round(elapsed, 1), "logs": logs, "code_commit": get_commit(),
            "finished_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")})
        print(pb["batch_id"], b.status, "coded", len(flat), "retried", len(retry), f"{elapsed / 60:.1f} min since submit")
    pend.write_text(json.dumps(keep))


def get_carried(prior: list[dict[str, Any]], sample_ids: set[str]) -> list[dict[str, Any]]:
    """Codes of a smaller tranche to reuse in a larger one. Pure.

    Tranches nest, so every coded passage of the smaller tranche must be drawn in the larger one;
    raises ValueError when one is not (a changed frame, word list or seed would break nesting).
    """
    missing = [r["id"] for r in prior if r["id"] not in sample_ids]
    if missing:
        raise ValueError(f"{len(missing)} coded passages of the smaller tranche are not in this draw, e.g. {missing[:3]}")
    return prior


def run_carry(args: argparse.Namespace) -> None:
    """Reuse the codes of a smaller tranche. Side effects: reads both local stores; writes this
    tranche's local store, committed codes and feedback, and a run record. Refuses to run on a
    tranche that already has codes."""
    local, out = get_dirs(args.tranche)
    src, _ = get_dirs(args.source)
    if (local / "codes_full.jsonl").exists():
        raise SystemExit(f"{args.tranche} already has codes; carry runs once, before any coding")
    ids = set(pd.read_json(local / "sample.jsonl", lines=True).id)
    prior = [json.loads(x) for x in (src / "codes_full.jsonl").read_text().splitlines()]
    flat = get_carried(prior, ids)
    fbs = [dict(json.loads(x), carried_from=args.source) for x in (src / "feedback.jsonl").read_text().splitlines()]
    set_store(local, out, flat, fbs)
    set_json(out / "runs" / "carry.json", {
        "source": args.source, "passages": len(flat), "drawn": len(ids), "to_code": len(ids) - len(flat),
        "source_codes_sha256": hashlib.sha256((src / "codes_full.jsonl").read_bytes()).hexdigest(),
        "code_commit": get_commit(), "finished_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")})
    print(f"carried {len(flat)} codes from {args.source}; {len(ids) - len(flat)} left to code")


def run_status(args: argparse.Namespace) -> None:
    """Show progress. Reads local files."""
    local, _ = get_dirs(args.tranche)
    s = pd.read_json(local / "sample.jsonl", lines=True)
    done = get_done(local)
    pend = json.loads((local / "pending_batches.json").read_text()) if (local / "pending_batches.json").exists() else []
    print(f"drawn {len(s)}, coded {len(done)}, pending batches {len(pend)}")


def main() -> None:
    """Command line entry point."""
    p = argparse.ArgumentParser(description="Production coding of environmental and energy language.")
    p.add_argument("--tranche", default="tranche1", choices=sorted(TRANCHES))
    p.add_argument("--env-file", default=str(Path.home() / "Developer" / "REAP-research" / ".env"))
    p.add_argument("--workers", type=int, default=6)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("draw")
    a.add_argument("--seed-manifest", required=True)
    c = sub.add_parser("code")
    c.add_argument("--mode", choices=["sync", "batch"], required=True)
    c.add_argument("--limit", type=int, default=None)
    sub.add_parser("collect")
    sub.add_parser("status")
    r = sub.add_parser("carry")
    r.add_argument("--source", required=True, choices=sorted(TRANCHES))
    args = p.parse_args()
    {"draw": run_draw, "code": run_code, "collect": run_collect, "status": run_status, "carry": run_carry}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
