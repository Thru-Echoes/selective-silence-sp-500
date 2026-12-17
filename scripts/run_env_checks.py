"""Checks and estimates for the environmental language measure (case 3).

Design: ``docs/2026-11-22-environmental-language-tranche-design.md``, sections 4 and 5.

Subcommands:
    sample     draw the check samples from a tranche: 2,000 passages for GPT-6.2-sol, stratified
               by part, term and matched stratum, with the first 500 of them for Claude inline.
    sol        code the sol check sample synchronously (records and raw replies kept).
    export     write Claude's 500 to a local file for inline coding.
    ingest     validate and store Claude's inline codes.
    compare    agreement of the production codes (GPT-terra) with sol and with Claude, overall and
               by part, term and stratum; the list of disagreements for the researcher's review.
    estimate   weighted shares by part, term and year with 95% intervals from a bootstrap over
               documents within part and term.

Exports: ``CHECK_ALLOC``, ``get_check_sample``, ``get_weighted_share``, ``get_estimates``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from env_codebook import CODEBOOKS, FROZEN, SUBTOPICS, get_codes, get_prompt  # noqa: E402
from run_env_coding import get_dirs, get_uniform, get_usage_row  # noqa: E402
from run_env_lexicon_pilot import get_client, get_commit, get_seed, set_json  # noqa: E402
from run_env_reader_pilot import get_agreement, get_flat, get_rows  # noqa: E402

SEED_POSITION = 64
# Per part, term and stratum: passages for sol; the first ones in the same order go to Claude.
CHECK_ALLOC = {"sol": {True: 100, False: 25}, "claude": {True: 25, False: 6}}
SOL = ("gpt-6.2-sol", "high")
MEASURES = ["environmental", "energy", "disaster_weather"] + [f"sub_{s}" for s in SUBTOPICS] + [
    "stance_pro_environmental", "stance_neutral", "stance_non_environmental_framing", "stance_anti_environmental"]


def get_check_sample(sample: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Stratified check sample. Pure.

    Per part, term and matched stratum, passages in salted-hash order: the first
    ``CHECK_ALLOC['sol']`` go to sol, and the first ``CHECK_ALLOC['claude']`` of those also to
    Claude. Output: id, part, term, matched, check_rank, to_claude.
    """
    s = sample.assign(o=get_uniform(pd.Series(sample["id"]), seed)).sort_values("o")
    parts = []
    for key, d in s.groupby(["part", "term", "matched"]):
        m = bool(list(key)[2]) if isinstance(key, tuple) else bool(key)
        d = d.head(CHECK_ALLOC["sol"][bool(m)]).assign(check_rank=range(min(len(d), CHECK_ALLOC["sol"][bool(m)])))
        parts.append(d.assign(to_claude=d.check_rank < CHECK_ALLOC["claude"][bool(m)]))
    return pd.DataFrame(pd.concat(parts)[["id", "part", "term", "matched", "check_rank", "to_claude"]])


def get_indicators(codes: pd.DataFrame, exclude_reference_only: bool = False) -> pd.DataFrame:
    """0/1 indicator per measure for each coded passage. Pure.

    With ``exclude_reference_only``, passages whose content is only a named item are set to 0 for
    every measure (they stay in the denominator).
    """
    c = codes.copy()
    sub = c["subtopics"].fillna("").astype(str)
    out = pd.DataFrame({"id": c["id"]})
    out["environmental"] = c["environmental"].astype(int)
    out["energy"] = c["energy"].astype(int)
    out["disaster_weather"] = (c["disaster_weather"] if "disaster_weather" in c else pd.Series(False, index=c.index)).astype(int)
    for s in SUBTOPICS:
        out[f"sub_{s}"] = sub.str.split(";").map(lambda v, s=s: s in v).astype(int)
    for st in ["pro_environmental", "neutral", "non_environmental_framing", "anti_environmental"]:
        out[f"stance_{st}"] = (c["stance"] == st).astype(int)
    if exclude_reference_only:
        ro = (c["reference_only"] if "reference_only" in c else pd.Series(False, index=c.index)).astype(bool).to_numpy()
        out.loc[ro, MEASURES] = 0
    return out


def get_weighted_share(y: np.ndarray, w: np.ndarray) -> float:
    """Weighted share sum(w*y)/sum(w). Pure."""
    return float((w * y).sum() / w.sum()) if w.sum() > 0 else float("nan")


def get_estimates(d: pd.DataFrame, by: list[str], reps: int, seed: int) -> pd.DataFrame:
    """Weighted shares with bootstrap intervals. Pure apart from random draws from ``seed``.

    ``d`` has the measure columns, ``w`` (inverse inclusion probability), ``parent`` and the
    ``by`` columns. Within each ``by`` cell, documents are resampled with replacement ``reps``
    times; the interval is the 2.5th and 97.5th percentile. Output: one row per cell and
    measure with n passages, n documents, the share and its interval.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for key, g in d.groupby(by):
        key = key if isinstance(key, tuple) else (key,)
        docs = np.asarray(g["parent"].unique())
        idx = {p: np.flatnonzero(g["parent"].values == p) for p in docs}
        boots = {m: [] for m in MEASURES}
        Y = {m: g[m].to_numpy(float) for m in MEASURES}
        W = g["w"].to_numpy(float)
        for _ in range(reps):
            pick = np.concatenate([idx[p] for p in rng.choice(docs, size=len(docs), replace=True)])
            for m in MEASURES:
                boots[m].append(get_weighted_share(Y[m][pick], W[pick]))
        for m in MEASURES:
            lo, hi = np.nanpercentile(boots[m], [2.5, 97.5])
            rows.append({**dict(zip(by, key)), "measure": m, "passages": len(g), "documents": len(docs),
                         "share": round(get_weighted_share(Y[m], W), 5), "lo95": round(float(lo), 5), "hi95": round(float(hi), 5)})
    return pd.DataFrame(rows)


def run_sample(args: argparse.Namespace) -> None:
    """Draw the check samples. Side effects: reads the tranche sample; writes committed ids."""
    local, out = get_dirs(args.tranche)
    s = pd.read_json(local / "sample.jsonl", lines=True)
    c = get_check_sample(s, get_seed(Path(args.seed_manifest), SEED_POSITION))
    (out / "checks").mkdir(exist_ok=True)
    c.to_csv(out / "checks" / "check_sample_ids.csv", index=False)
    set_json(out / "checks" / "check_sample.json", {"seed_position": SEED_POSITION, "allocation": {k: {str(a): b for a, b in v.items()} for k, v in CHECK_ALLOC.items()},
                                                    "sol": len(c), "claude": int(c.to_claude.sum()), "code_commit": get_commit()})
    print("sol", len(c), "claude", int(c.to_claude.sum()))


def run_sol(args: argparse.Namespace) -> None:
    """Code the sol check sample. Side effects: OpenAI API calls; writes codes, raw replies and a record."""
    local, out = get_dirs(args.tranche)
    s = pd.read_json(local / "sample.jsonl", lines=True)
    ids = pd.read_csv(out / "checks" / "check_sample_ids.csv")["id"]
    todo = pd.DataFrame(s[s.id.isin(ids)]).sort_values("u")
    client = get_client(Path(args.env_file))
    chunks = [pd.DataFrame(todo.iloc[i:i + 40]) for i in range(0, len(todo), 40)]
    raw = local / "raw_sol"
    raw.mkdir(exist_ok=True)

    def work(i: int) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
        rows, back = get_rows(chunks[i])
        body = {"model": SOL[0], "reasoning_effort": SOL[1], "max_completion_tokens": 60000,
                "messages": [{"role": "user", "content": get_prompt(rows, FROZEN)}],
                "response_format": {"type": "json_object"}, "prompt_cache_key": f"{FROZEN}:sol-check"}
        log: dict[str, Any] = {"tag": f"sol_b{i:03d}", "ids": list(back.values()), "attempts": []}
        for old in sorted(raw.glob(f"sol_b{i:03d}_a*.json")):  # reuse a saved valid reply for the same passages
            saved = json.loads(old.read_text())
            if saved.get("ids") == back:
                codes, fb, errors = get_codes(saved.get("content") or "", list(back))
                if not errors:
                    log["attempts"].append({"reused_saved_reply": old.name, "response_id": saved.get("response_id"),
                                            "reply_sha256": hashlib.sha256((saved.get("content") or "").encode()).hexdigest()})
                    return get_flat(codes, back, "sol"), {"tag": log["tag"], **fb.model_dump()}, log
        start = len(list(raw.glob(f"sol_b{i:03d}_a*.json")))
        for attempt in range(start + 1, start + 4):
            t = time.time()
            r = client.chat.completions.create(**body)
            content = r.choices[0].message.content or ""
            (raw / f"sol_b{i:03d}_a{attempt}.json").write_text(json.dumps({"ids": back, "response_id": r.id, "content": content}, ensure_ascii=False))
            codes, fb, errors = get_codes(content, list(back))
            log["attempts"].append({**get_usage_row(r.usage.model_dump()), "seconds": round(time.time() - t, 1), "errors": errors[:5], "response_id": r.id,
                                    "reply_sha256": hashlib.sha256(content.encode()).hexdigest()})
            if not errors:
                return get_flat(codes, back, "sol"), {"tag": log["tag"], **fb.model_dump()}, log
        raise RuntimeError(f"sol batch {i} failed: {errors[:3]}")

    t0 = time.time()
    flat, fbs, logs = [], [], []
    with ThreadPoolExecutor(args.workers) as ex:
        for f_, fb, lg in ex.map(work, range(len(chunks))):
            flat += f_
            fbs.append(fb)
            logs.append(lg)
    df = pd.DataFrame(flat)
    df.to_csv(local / "codes_sol.csv", index=False)
    df.drop(columns=["evidence"]).to_csv(out / "checks" / "codes_sol.csv", index=False)
    set_json(out / "checks" / "feedback_sol.json", fbs)
    tok = {k: sum(a.get(k, 0) for lg in logs for a in lg["attempts"]) for k in ["prompt", "cached_prompt", "completion", "reasoning"]}
    set_json(out / "checks" / "runs_sol.json", {"model": SOL[0], "reasoning_effort": SOL[1], "codebook": FROZEN,
             "codebook_sha256": hashlib.sha256(CODEBOOKS[FROZEN].encode()).hexdigest(), "passages": len(df), "tokens": tok,
             "cost_usd_at_2_10": round((tok["prompt"] * 2 + tok["completion"] * 10) / 1e6, 4), "seconds": round(time.time() - t0, 1),
             "logs": logs, "code_commit": get_commit(), "finished_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")})
    print(f"sol coded {len(df)} in {time.time() - t0:.0f}s; {tok}")


def run_export(args: argparse.Namespace) -> None:
    """Write Claude's check passages with short ids. Side effect: writes a local file."""
    local, out = get_dirs(args.tranche)
    s = pd.read_json(local / "sample.jsonl", lines=True)
    c = pd.read_csv(out / "checks" / "check_sample_ids.csv")
    todo = pd.DataFrame(s[s.id.isin(c[c.to_claude].id)]).sort_values("u")
    rows, back = get_rows(todo, prefix="c")
    set_json(local / "claude_check.json", {"rows": rows, "back": back})
    print(len(rows), "passages for Claude")


def run_ingest(args: argparse.Namespace) -> None:
    """Validate and store Claude's codes. Side effects: reads and writes files."""
    local, out = get_dirs(args.tranche)
    half = json.loads((local / "claude_check.json").read_text())
    content = Path(args.codes).read_text()
    codes, fb, errors = get_codes(content, list(half["back"]))
    if errors:
        raise SystemExit(f"Claude codes invalid: {errors[:10]}")
    texts = {r["id"]: r["text"] for r in half["rows"]}
    nf = sum(1 for k, c in codes.items() if c.evidence and c.evidence not in texts[k])
    df = pd.DataFrame(get_flat(codes, half["back"], "claude"))
    df.to_csv(local / "codes_claude.csv", index=False)
    df.drop(columns=["evidence"]).to_csv(out / "checks" / "codes_claude.csv", index=False)
    set_json(out / "checks" / "feedback_claude.json", [fb.model_dump()])
    set_json(out / "checks" / "runs_claude.json", {"reader": "claude-inline", "codebook": FROZEN,
             "codebook_sha256": hashlib.sha256(CODEBOOKS[FROZEN].encode()).hexdigest(), "passages": len(df), "evidence_not_found": nf,
             "codes_sha256": hashlib.sha256(content.encode()).hexdigest(), "code_commit": get_commit(),
             "finished_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")})
    print(len(df), "Claude codes stored; evidence not found", nf)


def run_compare(args: argparse.Namespace) -> None:
    """Agreement tables and the review list. Side effects: reads codes; writes committed tables."""
    local, out = get_dirs(args.tranche)
    prod = pd.read_json(local / "codes_full.jsonl", lines=True)
    c = pd.read_csv(out / "checks" / "check_sample_ids.csv")
    res: dict[str, Any] = {}
    others = {"sol": local / "codes_sol.csv", "claude": local / "codes_claude.csv"}
    review = []
    for name, f in others.items():
        if not f.exists():
            continue
        o = pd.read_csv(f)
        p = pd.DataFrame(prod[prod.id.isin(o.id)])
        res[f"terra_vs_{name}"] = get_agreement(p, o)
        for key, ids in c[c.id.isin(o.id)].groupby(["part", "term"])["id"]:
            part, term = list(key) if isinstance(key, tuple) else (key, "")
            res[f"terra_vs_{name}:{part}:{term}"] = get_agreement(pd.DataFrame(p[p.id.isin(ids)]), pd.DataFrame(o[o.id.isin(ids)]))
        m = p.merge(o, on="id", suffixes=("_terra", f"_{name}"))
        bad = m[(m.environmental_terra != m[f"environmental_{name}"]) | (m.energy_terra != m[f"energy_{name}"]) | (m.stance_terra != m[f"stance_{name}"])]
        for _, r in bad.iterrows():
            review.append({"id": r.id, "other_reader": name, "environmental": f"{r.environmental_terra}/{r[f'environmental_{name}']}",
                           "energy": f"{r.energy_terra}/{r[f'energy_{name}']}", "stance": f"{r.stance_terra}/{r[f'stance_{name}']}",
                           "concept_terra": r.concept_terra, f"concept_other": r[f"concept_{name}"]})
    if "sol" in others and others["sol"].exists() and others["claude"].exists():
        res["claude_vs_sol"] = get_agreement(pd.read_csv(others["claude"]), pd.read_csv(others["sol"]))
    set_json(out / "checks" / "agreement.json", res)
    rv = pd.DataFrame(review)
    if len(rv):
        rv = rv.merge(c[["id", "part", "term", "matched"]], on="id")
    rv.to_csv(out / "checks" / "review_list.csv", index=False)
    print(json.dumps({k: v for k, v in res.items() if ":" not in k}, indent=1))
    print("passages for review:", rv.id.nunique() if len(rv) else 0)


def run_estimate(args: argparse.Namespace) -> None:
    """Weighted estimates. Side effects: reads codes and the sample; writes committed tables."""
    local, out = get_dirs(args.tranche)
    s = pd.read_csv(out / "sample_ids.csv")
    prod = pd.read_json(local / "codes_full.jsonl", lines=True)
    coded = s[s.id.isin(prod.id)]
    if len(coded) < len(s) and not args.partial:
        raise SystemExit(f"only {len(coded)} of {len(s)} drawn passages are coded; pass --partial for a labelled interim run")
    (out / "estimates").mkdir(exist_ok=True)
    tag = "partial_" if len(coded) < len(s) else ""
    for excl in (False, True):
        ind = get_indicators(prod, exclude_reference_only=excl)
        d = coded.merge(ind, on="id").assign(w=lambda x: 1 / x.incl_p)
        d = d.assign(section=d.group.where(d.part == "calls", d.part))
        suffix = "_without_reference_only" if excl else ""
        for by, name in ((["part", "term"], "by_part_term"), (["section", "term"], "by_section_term"), (["part", "year"], "by_part_year")):
            get_estimates(d, by, args.reps, 7).to_csv(out / "estimates" / f"{tag}{name}{suffix}.csv", index=False)
    set_json(out / "estimates" / f"{tag}record.json", {"coded": len(coded), "drawn": len(s), "bootstrap_reps": args.reps,
             "interval": "2.5 and 97.5 percentiles of a bootstrap over documents within each cell", "weights": "inverse inclusion probability",
             "code_commit": get_commit(), "finished_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")})
    print("estimates written", "(partial)" if tag else "")


def main() -> None:
    """Command line entry point."""
    p = argparse.ArgumentParser(description="Checks and estimates for the environmental language measure.")
    p.add_argument("--tranche", default="tranche1")
    p.add_argument("--env-file", default=str(Path.home() / "Developer" / "REAP-research" / ".env"))
    p.add_argument("--workers", type=int, default=5)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("sample")
    a.add_argument("--seed-manifest", required=True)
    sub.add_parser("sol")
    sub.add_parser("export")
    b = sub.add_parser("ingest")
    b.add_argument("--codes", required=True)
    sub.add_parser("compare")
    e = sub.add_parser("estimate")
    e.add_argument("--reps", type=int, default=1000)
    e.add_argument("--partial", action="store_true")
    args = p.parse_args()
    {"sample": run_sample, "sol": run_sol, "export": run_export, "ingest": run_ingest, "compare": run_compare, "estimate": run_estimate}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
