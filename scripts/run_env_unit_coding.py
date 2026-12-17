"""Production run of the environmental-unit coding pass on the case-3 environmental-language sample.

Every eligible environmental passage of the sample (the passages of the presidential map
`env_pres_only_centred` and its out-of-sample data, after the boilerplate screen) is coded under
env-unit-v1. That codebook is the pilot's draft, ``run_env_unit_pilot.UNIT_CODEBOOK``, frozen
unchanged: the environmental sentences, centrality, boilerplate and position. The codes then give
each passage its environmental unit (the environmental sentences and one sentence on each side,
sentence rule unit-split-v1). Pilot: results/corporate_presidential/env_coding/unit_pilot/.
EXPLORATORY.

Subcommands:
    submit   send every passage not yet coded through the OpenAI batch interface (key from .env,
             never printed); the 150 pilot codes of the final pilot run are carried over.
    code     the same through parallel direct calls (``--workers``), optionally for some sources only
             (``--groups``); faster than the batch interface at about twice the price.
    collect  fetch a finished batch, validate replies, retry failed requests synchronously, store.
    units    write the units (local, with text) and the committed summary.
    blind    write the researcher's blind check sheet (local, with text).

Text-bearing outputs go to $REAP_DATA/env_unit/; committed outputs (ids, sentence numbers, labels,
counts, run records) to results/corporate_presidential/env_coding/unit/.

Exports: ``CODEBOOK_ID``, ``main``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_case3_rebuild as rb  # noqa: E402
import run_env_coding as ec  # noqa: E402
import run_env_unit_pilot as up  # noqa: E402

CODEBOOK_ID = "env-unit-v1"  # the pilot draft env-unit-pilot-v0, frozen unchanged
MAP = "env_pres_only_centred"
OUT = rb.REPO / "results/corporate_presidential/env_coding/unit"


def _local() -> Path:
    return rb._dd("env_unit")


def get_body(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Chat-completions request body for one batch of passages. Pure."""
    prompt = up.UNIT_CODEBOOK + "\n\n" + up.FORMAT + "\n\nPassages:\n" + json.dumps(rows, ensure_ascii=False)
    return {"model": ec.MODEL, "reasoning_effort": ec.EFFORT, "max_completion_tokens": 30000,
            "messages": [{"role": "user", "content": prompt}], "response_format": {"type": "json_object"},
            "prompt_cache_key": f"{CODEBOOK_ID}:production"}


def get_rows(part: pd.DataFrame) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Numbered-sentence rows and the short-id map for one batch. Pure."""
    back = {f"p{i + 1:02d}": pid for i, pid in enumerate(part["id"])}
    rows = [{"id": k, "sentences": {str(j + 1): s for j, s in enumerate(up.get_sentences(t))}} for k, t in zip(back, part["text"])]
    return rows, back


def get_parsed(content: str, back: dict[str, str]) -> list[dict[str, Any]]:
    """Validated codes of one reply, keyed back to passage ids; raises ValueError on a bad reply. Pure."""
    got = [up.UnitCode.model_validate(c) for c in json.loads(content)["codes"]]
    if sorted(c.id for c in got) != sorted(back):
        raise ValueError("ids do not match")
    return [{"id": back[c.id], **c.model_dump(exclude={"id"})} for c in got]


def _store(codes: list[dict[str, Any]]) -> None:
    path = _local() / "codes.jsonl"
    with path.open("a") as f:
        for c in codes:
            f.write(json.dumps(c) + "\n")


def _done() -> set[str]:
    path = _local() / "codes.jsonl"
    return {json.loads(line)["id"] for line in path.read_text().splitlines()} if path.exists() else set()


def run_submit(args: argparse.Namespace) -> None:
    """Side effects: carries the pilot codes; writes the request file; calls the OpenAI API."""
    from openai import OpenAI

    pool = up.get_pool(MAP)
    rb._write_frame(_local() / "pool.parquet", pool)
    if not (_local() / "codes.jsonl").exists():
        pilot = pd.read_csv(up.OUT / "codes.csv", keep_default_na=False)
        _store([{"id": r["id"], "env_sentences": [int(x) for x in str(r["env_sentences"]).split(";") if x], "centrality": r["centrality"],
                 "register": r["register"], "position": r["position"], "note": r["note"]} for _, r in pilot.iterrows()])
    todo = pd.DataFrame(pool.loc[~pool["id"].isin(sorted(_done()))]).reset_index(drop=True)
    if args.limit:
        todo = todo.head(args.limit)
    stamp = time.strftime("%Y%m%dT%H%M%S")
    lines, meta = [], []
    for b in range(0, len(todo), up.BATCH):
        rows, back = get_rows(todo.iloc[b: b + up.BATCH])
        cid = f"{stamp}_b{b // up.BATCH:05d}"
        lines.append(json.dumps({"custom_id": cid, "method": "POST", "url": "/v1/chat/completions", "body": get_body(rows)}, ensure_ascii=False))
        meta.append({"custom_id": cid, "back": back})
    req = _local() / f"batch_{stamp}.jsonl"
    req.write_text("\n".join(lines))
    (_local() / f"batch_{stamp}_meta.json").write_text(json.dumps(meta))
    client = OpenAI(api_key=up._get_key())
    f = client.files.create(file=req.open("rb"), purpose="batch")
    b = client.batches.create(input_file_id=f.id, endpoint="/v1/chat/completions", completion_window="24h")
    (_local() / "pending.json").write_text(json.dumps({"batch_id": b.id, "stamp": stamp}))
    rb._write_json(OUT / "runs" / f"submit_{stamp}.json", {
        "schema_version": "1.0", "codebook": CODEBOOK_ID, "sentence_rule": up.SENTENCE_RULE, "model": ec.MODEL,
        "reasoning_effort": ec.EFFORT, "batch_id": b.id, "requests": len(lines), "passages": int(len(todo)),
        "carried_from_pilot": int(len(pool) - len(todo)) if not args.limit else None,
        "request_file_sha256": hashlib.sha256(req.read_bytes()).hexdigest(),
        "built_at_utc": rb.rc.get_now(), "code_commit": rb.rc.get_code_state(rb.REPO)[0]})
    print("submitted", b.id, len(lines), "requests", len(todo), "passages")


def _carry_pilot() -> None:
    if not (_local() / "codes.jsonl").exists():
        pilot = pd.read_csv(up.OUT / "codes.csv", keep_default_na=False)
        _store([{"id": r["id"], "env_sentences": [int(x) for x in str(r["env_sentences"]).split(";") if x], "centrality": r["centrality"],
                 "register": r["register"], "position": r["position"], "note": r["note"]} for _, r in pilot.iterrows()])


def run_code(args: argparse.Namespace) -> None:
    """Side effects: carries the pilot codes; calls the OpenAI API in parallel; stores codes; writes a run record."""
    from concurrent.futures import ThreadPoolExecutor

    from openai import OpenAI

    pool = up.get_pool(MAP)
    rb._write_frame(_local() / "pool.parquet", pool)
    _carry_pilot()
    groups = args.groups.split(",") if args.groups else list(up.SOURCES)
    todo = pd.DataFrame(pool.loc[pool["group"].isin(groups) & ~pool["id"].isin(sorted(_done()))]).reset_index(drop=True)
    if args.limit:
        todo = todo.head(args.limit)
    client = OpenAI(api_key=up._get_key())
    parts = [todo.iloc[b: b + up.BATCH] for b in range(0, len(todo), up.BATCH)]

    def work(part: pd.DataFrame) -> dict[str, Any]:
        rows, back = get_rows(part)
        body = get_body(rows)
        for attempt in range(1, 4):
            r = client.chat.completions.create(**body)
            try:
                codes = get_parsed(r.choices[0].message.content or "", back)
            except (ValueError, KeyError, json.JSONDecodeError):
                continue
            u = r.usage.model_dump() if r.usage else {}
            return {"codes": codes, "attempts": attempt, "prompt": u.get("prompt_tokens", 0), "completion": u.get("completion_tokens", 0)}
        raise RuntimeError("no valid reply after 3 attempts")

    t0, done, tok = time.time(), 0, {"prompt": 0, "completion": 0}
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for res in ex.map(work, parts):
            _store(res["codes"])
            done += len(res["codes"])
            tok["prompt"] += res["prompt"]
            tok["completion"] += res["completion"]
    stamp = time.strftime("%Y%m%dT%H%M%S")
    rb._write_json(OUT / "runs" / f"code_{stamp}.json", {
        "schema_version": "1.0", "mode": "sync parallel", "codebook": CODEBOOK_ID, "sentence_rule": up.SENTENCE_RULE, "model": ec.MODEL,
        "reasoning_effort": ec.EFFORT, "groups": groups, "passages": done, "requests": len(parts), "workers": args.workers,
        "seconds": round(time.time() - t0, 1), "tokens": tok, "cost_usd_at_1_5": ec.get_cost(tok, 1, 5),
        "built_at_utc": rb.rc.get_now(), "code_commit": rb.rc.get_code_state(rb.REPO)[0]})
    print(f"coded {done} passages in {time.time() - t0:.0f} s; tokens {tok}")


def run_collect(args: argparse.Namespace) -> None:
    """Side effects: calls the OpenAI API; stores codes; writes the collect record."""
    del args
    from openai import OpenAI

    pend = json.loads((_local() / "pending.json").read_text())
    client = OpenAI(api_key=up._get_key())
    b = client.batches.retrieve(pend["batch_id"])
    print("status", b.status, b.request_counts)
    if b.status != "completed":
        return
    meta = {m["custom_id"]: m["back"] for m in json.loads((_local() / f"batch_{pend['stamp']}_meta.json").read_text())}
    reqs = {json.loads(line)["custom_id"]: json.loads(line)["body"] for line in (_local() / f"batch_{pend['stamp']}.jsonl").read_text().splitlines()}
    text = client.files.content(b.output_file_id).text if b.output_file_id else ""
    tok = {"prompt": 0, "completion": 0}
    failed: list[str] = []
    for line in text.splitlines():
        o = json.loads(line)
        cid, body = o["custom_id"], (o.get("response") or {}).get("body") or {}
        try:
            _store(get_parsed(body["choices"][0]["message"]["content"], meta[cid]))
            tok["prompt"] += body["usage"]["prompt_tokens"]
            tok["completion"] += body["usage"]["completion_tokens"]
        except (KeyError, IndexError, ValueError, json.JSONDecodeError):
            failed.append(cid)
    failed += [c for c in meta if c not in {json.loads(x)["custom_id"] for x in text.splitlines()}]
    retried = 0
    for cid in failed:
        for _ in range(3):
            r = client.chat.completions.create(**reqs[cid])
            try:
                _store(get_parsed(r.choices[0].message.content or "", meta[cid]))
                retried += 1
                break
            except (ValueError, KeyError, json.JSONDecodeError):
                continue
        else:
            raise SystemExit(f"{cid}: no valid reply after 3 attempts")
    (_local() / "pending.json").unlink()
    rb._write_json(OUT / "runs" / f"collect_{pend['stamp']}.json", {
        "schema_version": "1.0", "batch_id": b.id, "request_counts": b.request_counts.model_dump() if b.request_counts else None,
        "tokens_batch": tok, "cost_usd_at_1_5_batch_half_price": ec.get_cost(tok, 1, 5, 0.5), "retried_requests": retried,
        "built_at_utc": rb.rc.get_now(), "code_commit": rb.rc.get_code_state(rb.REPO)[0]})
    print("collected; retried", retried)


def run_units(args: argparse.Namespace) -> None:
    """Units of the sources in ``--groups`` (default all); every passage of those sources must be
    coded. Side effects: writes $REAP_DATA/env_unit/units.parquet and the committed codes.csv and
    before_after.csv."""
    pool = pd.read_parquet(_local() / "pool.parquet")
    groups = args.groups.split(",") if args.groups else list(up.SOURCES)
    pool = pd.DataFrame(pool.loc[pool["group"].isin(groups)])
    codes = pd.DataFrame([json.loads(line) for line in (_local() / "codes.jsonl").read_text().splitlines()]).drop_duplicates("id", keep="last")
    d = pool.merge(codes, on="id", how="left")
    if bool(d["centrality"].isna().any()):
        raise SystemExit(f"{int(np.sum(d['centrality'].isna().to_numpy()))} passages of {groups} are not coded")
    d["sentences"] = d["text"].map(up.get_sentences)
    d["unit"] = [up.get_unit(s, e) for s, e in zip(d["sentences"], d["env_sentences"])]
    d["words_before"] = d["text"].str.split().str.len()
    d["words_after"] = d["unit"].str.split().str.len().fillna(0).astype(int)
    d["kept"] = d["register"].eq("substantive") & d["words_after"].gt(0) & d["centrality"].ne("none")
    rb._write_frame(_local() / "units.parquet", pd.DataFrame(d[["id", "group", "kind", "text", "unit", "words_before", "words_after",
                                                                 "centrality", "register", "position", "kept"]]))
    c = pd.DataFrame(d[["id", "group", "kind", "centrality", "register", "position", "words_before", "words_after", "kept"]])
    c["env_sentences"] = d["env_sentences"].map(lambda v: ";".join(str(x) for x in v))
    rb._write_frame(OUT / "codes.csv", c)
    rows = []
    for key, sub in d.groupby(["group", "kind"]):
        g, k = key  # type: ignore[misc]
        kept = sub.loc[sub["kept"]]
        wa, wb = kept["words_after"].to_numpy(dtype=float), sub["words_before"].to_numpy(dtype=float)
        rows.append({"source": g, "set": k, "passages": int(len(sub)), "kept": int(len(kept)),
                     "boilerplate": int(np.sum(sub["register"].to_numpy() == "boilerplate")),
                     "no_environmental_sentence": int(np.sum((sub["centrality"].to_numpy() == "none") | (sub["words_after"].to_numpy() == 0))),
                     **{f"kept_{x}": int(np.sum(kept["centrality"].to_numpy() == x)) for x in ("central", "partial", "passing")},
                     "words_before_median": int(np.median(wb)), "words_after_median": int(np.median(wa)) if len(wa) else 0,
                     "words_after_p10": int(np.quantile(wa, 0.1)) if len(wa) else 0, "words_after_p90": int(np.quantile(wa, 0.9)) if len(wa) else 0,
                     "under_25_words_after": int(np.sum(wa < 25))})
    t = pd.DataFrame(rows)
    rb._write_frame(OUT / "before_after.csv", t)
    print(t.to_string())


BLIND_PER_SOURCE = 10


def run_blind(args: argparse.Namespace) -> None:
    """A blind check sheet for the researcher: ``BLIND_PER_SOURCE`` coded passages per source
    (seed position 48), shown as numbered sentences with empty columns for the four codes. The
    model's codes are not in the sheet. Side effects: writes $REAP_DATA/env_unit/blind_check.xlsx
    (text, local only) and the committed list of its ids."""
    del args
    pool = pd.read_parquet(_local() / "pool.parquet")
    coded = _done()
    seed = rb.get_seeds()[48]
    rows = []
    for g in up.SOURCES:
        sub = pd.DataFrame(pool.loc[(pool["group"] == g) & pool["id"].isin(sorted(coded))])
        sub["h"] = [rb.get_hash(f"unit-blind-{seed}-{g}", i) for i in sub["id"]]
        rows.append(sub.sort_values("h").head(BLIND_PER_SOURCE))
    d = pd.concat(rows, ignore_index=True).sample(frac=1.0, random_state=seed % (2**31)).reset_index(drop=True)
    sheet = pd.DataFrame({
        "row": range(1, len(d) + 1), "id": d["id"], "source": d["group"],
        "numbered sentences": ["\n".join(f"[{j + 1}] {t}" for j, t in enumerate(up.get_sentences(x))) for x in d["text"]],
        "env_sentences (numbers, e.g. 2;3)": "", "centrality (central/partial/passing/none)": "",
        "register (substantive/boilerplate)": "", "position (takes_position/describes_activity/neither)": "", "note": ""})
    guide = pd.DataFrame({"codebook env-unit-v1": up.UNIT_CODEBOOK.splitlines()})
    path = _local() / "blind_check.xlsx"
    with pd.ExcelWriter(path) as w:
        sheet.to_excel(w, sheet_name="passages", index=False)
        guide.to_excel(w, sheet_name="codebook", index=False)
    rb._write_frame(OUT / "blind_check_ids.csv", pd.DataFrame(sheet[["row", "id", "source"]]))
    print(path, len(sheet), "passages")


def main() -> None:
    a = argparse.ArgumentParser(description="Environmental-unit coding of the case-3 sample.")
    a.add_argument("command", choices=["submit", "code", "collect", "units", "blind"])
    a.add_argument("--limit", type=int, default=None)
    a.add_argument("--groups", default=None, help="Comma-separated sources to code (default: all).")
    a.add_argument("--workers", type=int, default=8)
    args = a.parse_args()
    {"submit": run_submit, "code": run_code, "collect": run_collect, "units": run_units, "blind": run_blind}[args.command](args)


if __name__ == "__main__":
    main()
