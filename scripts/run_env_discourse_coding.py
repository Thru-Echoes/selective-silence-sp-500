"""Code company environmental passages with codebook ``env-discourse-v1`` (see ``env_discourse.py``).

Subcommands:
    pilot   draw a small stratified sample (source x presidential term, in the order of a salted
            hash of the id), code it on every angle, and code a second sample for blind subject
            fit on one map and cut; report time and tokens. Nothing larger runs from here until
            the pilot has been read.

Inputs (read only): the placement pool ``$REAP_DATA/case3_rebuild/placement/<map>/passages.parquet``
(text), the committed ``placement/<map>/placed.csv.gz`` and ``speech_map/<map>/clusters_by_rule.csv``,
and the map sample text ``$REAP_DATA/case3_rebuild/speech_map/<map>/sample.parquet``. The OpenAI key
is read from the REAP-research ``.env`` and never printed.
Outputs: text-bearing replies under ``$REAP_DATA/env_discourse/<tag>/``; codes without evidence and
a run record under ``results/corporate_presidential/env_discourse/<tag>/``. EXPLORATORY.

Usage: python scripts/run_env_discourse_coding.py pilot --map env_pres_unit_core_centred --cut two_level
Exports: ``get_order``, ``get_stratified``, ``main``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import env_discourse as ed  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results" / "corporate_presidential"
DATA = Path(os.environ.get("REAP_DATA", "")).expanduser()
MODEL, EFFORT = "gpt-6.2-sol", "low"
PER_REQUEST = 8  # passages per request
SOURCES = ("calls_prepared", "calls_answers", "calls_questions", "reports")
TERMS = ("obama", "trump_1", "biden", "trump_2")
SOURCE_NAMES = {"calls_prepared": "earnings call, prepared remarks", "calls_answers": "earnings call, management answer",
                "calls_questions": "earnings call, analyst question", "reports": "sustainability report"}
PRICE_IN, PRICE_OUT = None, None  # not recorded here; token counts are reported instead


def get_order(ids: list[str], salt: str) -> list[str]:
    """Salted SHA-256 of each id, for a fixed random order. Pure."""
    return [hashlib.sha256(f"{salt}|{i}".encode()).hexdigest() for i in ids]


def get_stratified(frame: pd.DataFrame, per_cell: int, salt: str) -> pd.DataFrame:
    """Up to ``per_cell`` rows per (group, term), first in salted-hash order. Pure."""
    f = frame.assign(o=get_order(list(frame["id"]), salt)).sort_values("o")
    return pd.DataFrame(f.groupby(["group", "term"], sort=True).head(per_cell).drop(columns="o")).reset_index(drop=True)


def _key() -> str:
    """The OpenAI key from the REAP-research .env (sibling checkout or this one). Never printed."""
    for p in (REPO / ".env", REPO.parent / "REAP-research" / ".env"):
        if p.is_file():
            for line in p.read_text().splitlines():
                if line.startswith("OPENAI_API_KEY="):
                    return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit("no OPENAI_API_KEY in a REAP-research .env")


def _call(client: Any, prompt: str, check: Any, n: int) -> tuple[Any, dict[str, Any]]:
    """One request, asked again on an invalid reply (at most 3 attempts). Side effect: API call."""
    usage = {"prompt": 0, "completion": 0, "reasoning": 0, "attempts": 0, "seconds": 0.0}
    last = ""
    for _ in range(3):
        t = time.time()
        r = client.chat.completions.create(model=MODEL, reasoning_effort=EFFORT, max_completion_tokens=40000,
                                           response_format={"type": "json_object"}, messages=[{"role": "user", "content": prompt}])
        u = r.usage
        usage["prompt"] += u.prompt_tokens if u else 0
        usage["completion"] += u.completion_tokens if u else 0
        usage["reasoning"] += (u.completion_tokens_details.reasoning_tokens or 0) if u and u.completion_tokens_details else 0
        usage["attempts"] += 1
        usage["seconds"] += round(time.time() - t, 1)
        try:
            return check(r.choices[0].message.content or "", n), usage
        except ValueError as e:
            last = str(e)
    raise RuntimeError(f"no valid reply after 3 attempts: {last}")


def run_pilot(args: argparse.Namespace) -> None:
    """Side effects: reads local text and committed placement files; calls the OpenAI API; writes
    local replies and committed codes without evidence."""
    from openai import OpenAI

    if not str(DATA):
        raise SystemExit("set REAP_DATA")
    pool = pd.read_parquet(DATA / "case3_rebuild" / "placement" / args.map / "passages.parquet")
    pool = pd.DataFrame(pool.loc[pool["kind"] == "out_of_sample", ["id", "group", "term", "owner", "text"]])
    tag = f"pilot_{args.map}_{args.cut}"
    local, out = DATA / "env_discourse" / tag, OUT / "env_discourse" / tag
    local.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    client = OpenAI(api_key=_key())
    t0 = time.time()

    # Task 1: every angle, on a stratified sample.
    draw = get_stratified(pool, args.per_cell, f"{ed.CODEBOOK}-pilot")
    chunks = [draw.iloc[i:i + PER_REQUEST] for i in range(0, len(draw), PER_REQUEST)]

    def code(chunk: pd.DataFrame) -> tuple[list[dict[str, Any]], dict[str, Any], str]:
        rows = [{"source": SOURCE_NAMES[g], "text": " ".join(str(t).split()[:args.words])} for g, t in zip(chunk["group"], chunk["text"])]
        reply, usage = _call(client, ed.get_prompt(rows), ed.get_reply, len(rows))
        flat = [{"id": i, **c.model_dump(exclude={"n"})} for i, c in zip(chunk["id"], sorted(reply.codes, key=lambda c: c.n))]
        return flat, usage, reply.codebook_problems

    with ThreadPoolExecutor(args.workers) as ex:
        res = list(ex.map(code, chunks))
    codes = pd.DataFrame([r for flat, _, _ in res for r in flat]).merge(draw[["id", "group", "term", "owner"]], on="id")
    problems = [p for _, _, p in res if p]
    usage1 = {k: sum(u[k] for _, u, _ in res) for k in ("prompt", "completion", "reasoning", "attempts", "seconds")}

    # Task 2: blind subject fit on one map and cut.
    placed = pd.read_csv(OUT / "case3_rebuild" / "placement" / args.map / "placed.csv.gz", keep_default_na=False)
    placed = pd.DataFrame(placed.loc[(placed["kind"] == "out_of_sample") & (placed[f"{args.cut}_cluster"] >= 0), ["id", f"{args.cut}_cluster"]])
    placed = placed.rename(columns={f"{args.cut}_cluster": "cluster"}).merge(pool, on="id")
    sample = pd.read_parquet(DATA / "case3_rebuild" / "speech_map" / args.map / "sample.parquet")[["id", "text"]]
    rules = pd.read_csv(OUT / "case3_rebuild" / "speech_map" / args.map / "clusters_by_rule.csv")[["id", args.cut]]
    ref = sample.merge(rules, on="id").rename(columns={args.cut: "cluster"})
    ref = ref.assign(o=get_order(list(ref["id"]), f"{ed.CODEBOOK}-fit-ref")).sort_values("o")
    fit_draw = placed.assign(o=get_order(list(placed["id"]), f"{ed.CODEBOOK}-fit")).sort_values("o").head(args.fit_items)
    items = [{"reference": [" ".join(str(t).split()[:60]) for t in ref.loc[ref["cluster"] == c, "text"].head(6)],
              "text": " ".join(str(t).split()[:args.words])} for c, t in zip(fit_draw["cluster"], fit_draw["text"])]
    fit_chunks = [list(range(i, min(i + PER_REQUEST // 2, len(items)))) for i in range(0, len(items), PER_REQUEST // 2)]

    def fit(idx: list[int]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        reply, usage = _call(client, ed.get_fit_prompt([items[i] for i in idx]), ed.get_fit_reply, len(idx))
        rows = fit_draw.iloc[idx]
        return [{"id": i, "cluster": int(c), **x.model_dump(exclude={"n"})} for i, c, x in
                zip(rows["id"], rows["cluster"], sorted(reply.codes, key=lambda x: x.n))], usage

    with ThreadPoolExecutor(args.workers) as ex:
        res2 = list(ex.map(fit, fit_chunks))
    fits = pd.DataFrame([r for flat, _ in res2 for r in flat]).merge(fit_draw[["id", "group", "term"]], on="id")
    usage2 = {k: sum(u[k] for _, u in res2) for k in ("prompt", "completion", "reasoning", "attempts", "seconds")}

    codes.to_json(local / "codes_full.jsonl", orient="records", lines=True)
    fits.to_json(local / "fit_full.jsonl", orient="records", lines=True)
    c = codes.drop(columns=["evidence"]).copy()
    c["framing"], c["claim_cues"] = c["framing"].map("|".join), c["claim_cues"].map("|".join)
    c.to_csv(out / "codes.csv", index=False)
    fits.drop(columns=["evidence", "subject_of_reference"]).to_csv(out / "fit.csv", index=False)
    (out / "record.json").write_text(json.dumps({
        "codebook": ed.CODEBOOK, "model": MODEL, "reasoning_effort": EFFORT, "map": args.map, "cut": args.cut,
        "per_cell": args.per_cell, "words": args.words, "passages_coded": len(codes), "fit_items": len(fits),
        "usage_codes": usage1, "usage_fit": usage2, "wall_seconds": round(time.time() - t0, 1),
        "codebook_problems": problems, "status": "EXPLORATORY pilot"}, indent=1) + "\n")
    print(json.dumps({"codes": len(codes), "fits": len(fits), "usage_codes": usage1, "usage_fit": usage2,
                      "wall_seconds": round(time.time() - t0, 1), "problems": problems}, indent=1))


def main() -> None:
    """Parse arguments and run the subcommand."""
    a = argparse.ArgumentParser(description="Code company environmental passages with env-discourse-v1.")
    sub = a.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pilot")
    p.add_argument("--map", required=True)
    p.add_argument("--cut", required=True, choices=["two_level", "islands", "islands_smaller", "rule_now"])
    p.add_argument("--per-cell", type=int, default=3)
    p.add_argument("--fit-items", type=int, default=24)
    p.add_argument("--words", type=int, default=160)
    p.add_argument("--workers", type=int, default=4)
    args = a.parse_args()
    run_pilot(args)


if __name__ == "__main__":
    main()
