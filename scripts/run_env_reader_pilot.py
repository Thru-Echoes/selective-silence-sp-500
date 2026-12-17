"""Reader pilot: LLM readers code passages with the concept codebook ``env-concepts-v1``.

Exploratory: nothing written here is citable. The pilot tests whether coding by concept (not by
word list) works, before any full run.

Design. Six passages per source group and calendar year, over every group and year with text
(reports 2015 to 2025): three drawn at random from passages any word list matches (the four
pilot lists or a current case-3 route) and three from the rest. In each cell the six are split
between two readers by salted-hash order: GPT-terra (low effort) codes one half and Claude
inline the other. GPT-6.2-sol (high effort) then codes a check sample drawn from both halves
without seeing their codes.

Subcommands:
    sample     draw the passages and split them (writes local text and committed ids).
    export     write the Claude half to a local file for inline coding.
    ingest     validate Claude's inline codes and store them.
    gpt        run a GPT reader on its half (``terra``) or on the check sample (``sol``).
    compare    agreement of each first reader with the check reader, and the codebook feedback.

Inputs (read only): the case-3 passage table ``$REAP_DATA/case3_rebuild/table/passages.parquet``
and the four pilot vocabulary lists. Text-bearing outputs go to ``$REAP_DATA/env_reader/pilot/``;
committed outputs (ids, codes without evidence, feedback, run records, tables) to
``results/corporate_presidential/env_reader/pilot/``.

Exports: ``GROUPS``, ``PER_CELL``, ``get_sample``, ``get_check_sample``, ``get_agreement``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from env_codebook import CODEBOOKS, SUBTOPICS, SUBTOPICS_V1, get_codes, get_prompt  # noqa: E402
from run_env_lexicon_pilot import (  # noqa: E402
    get_client,
    get_commit,
    get_data,
    get_family_regex,
    get_list_terms,
    get_lists,
    get_salted_order,
    get_seed,
    set_json,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "corporate_presidential" / "env_reader" / "pilot"
LISTS = ROOT / "results" / "corporate_presidential" / "env_lexicon" / "pilot" / "lists"
GROUPS = ("pres_speech", "pres_written", "calls_prepared", "calls_answers", "calls_questions", "reports")
PER_CELL = {"matched": 3, "unmatched": 3}
SEED_POSITION = 56  # rr-analysis-v2; 55 is the vocabulary pilot
CHECK_PER_GROUP_HALF = {"on_subject": 4, "other": 4}
BATCH = 30
MODELS = {"terra": ("gpt-6.1-terra", "low"), "sol": ("gpt-6.2-sol", "high")}
CODEBOOK_RUN = "env-concepts-v1"
LOCAL_SUB = "pilot"
EXCLUDE_ROUNDS: tuple[int, ...] = ()
# Each review round has fixed settings. Round 1 keeps the values it was run with.
ROUNDS: dict[int, dict[str, Any]] = {
    1: {"out": OUT, "local": "pilot", "seed_position": 56, "per_cell": {"matched": 3, "unmatched": 3},
        "check": {"on_subject": 4, "other": 4}, "batch": 30, "codebook": "env-concepts-v1", "exclude": ()},
    2: {"out": OUT / "round2", "local": "pilot/round2", "seed_position": 57, "per_cell": {"matched": 2, "unmatched": 1},
        "check": {"on_subject": 3, "other": 2}, "batch": 40, "codebook": "env-concepts-v2", "exclude": (1,)},
    # Round 3 tests the v3 rule changes, which bite on matched text; rounds 1 and 2 already put
    # environmental statements in unmatched text at 1 of 324, so no unmatched passages are drawn.
    3: {"out": OUT / "round3", "local": "pilot/round3", "seed_position": 58, "per_cell": {"matched": 2, "unmatched": 0},
        "check": {"on_subject": 3, "other": 2}, "batch": 40, "codebook": "env-concepts-v3", "exclude": (1, 2)},
}


def set_round(n: int) -> None:
    """Select a review round's settings. Side effect: sets module globals used by every step."""
    global OUT, PER_CELL, SEED_POSITION, CHECK_PER_GROUP_HALF, BATCH, CODEBOOK_RUN, LOCAL_SUB, EXCLUDE_ROUNDS
    r = ROUNDS[n]
    OUT, PER_CELL, SEED_POSITION = r["out"], r["per_cell"], r["seed_position"]
    CHECK_PER_GROUP_HALF, BATCH, CODEBOOK_RUN = r["check"], r["batch"], r["codebook"]
    LOCAL_SUB, EXCLUDE_ROUNDS = r["local"], r["exclude"]


def get_codebook_record() -> dict[str, str]:
    """Codebook id and the SHA-256 of its text, for run records. Pure apart from module globals."""
    return {"codebook": CODEBOOK_RUN, "codebook_sha256": hashlib.sha256(CODEBOOKS[CODEBOOK_RUN].encode()).hexdigest()}


def get_local() -> Path:
    """Local folder for text-bearing files. Reads the environment."""
    d = get_data() / "env_reader" / LOCAL_SUB
    d.mkdir(parents=True, exist_ok=True)
    return d


def get_sample(p: pd.DataFrame, rx: re.Pattern[str], seed: int) -> pd.DataFrame:
    """Draw and split the pilot sample. Pure (apart from time spent matching).

    ``p`` has id, group, term, year, route, context, text. A passage is ``matched`` when ``rx``
    finds it or a current route (anything but no_route) does. Per group and year, passages are
    taken in salted-hash order until each stratum has its quota; matching is only run on the
    passages examined. The six are then split: positions alternate between readers within each
    stratum, starting with GPT in even cells and Claude in odd cells, so each reader gets three
    per cell. Output adds stratum, reader, the stratum's size in the cell is not known here and
    is added from the coverage counts at comparison time. Raises when a cell cannot be filled.
    """
    p = p.assign(order=get_salted_order(p.id, seed)).sort_values("order")
    rows = []
    cell_no = 0
    for g in GROUPS:
        for y in sorted(p[p.group == g].year.unique()):
            c = pd.DataFrame(p[(p.group == g) & (p.year == y)])
            got: dict[str, list[dict[str, Any]]] = {"matched": [], "unmatched": []}
            for r in c.to_dict("records"):
                s = "matched" if (r["route"] != "no_route" or rx.search(r["text"] or "")) else "unmatched"
                if len(got[s]) < PER_CELL[s]:
                    got[s].append(r)
                if all(len(got[k]) == n for k, n in PER_CELL.items()):
                    break
            for s, items in got.items():
                if len(items) < PER_CELL[s]:
                    raise ValueError(f"cell {g}/{y} has {len(items)} {s} passages of {PER_CELL[s]}")
                for i, r in enumerate(items):
                    first = "gpt" if cell_no % 2 == 0 else "claude"
                    other = "claude" if first == "gpt" else "gpt"
                    rows.append({**r, "stratum": s, "reader": first if i % 2 == 0 else other})
            cell_no += 1
    out = pd.DataFrame(rows).drop(columns=["order"])
    return pd.DataFrame(out[["id", "group", "term", "year", "route", "stratum", "reader", "context", "text"]])


def get_check_sample(codes: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Draw the check sample from both halves. Pure.

    ``codes`` has id, group, reader, environmental, energy. Per group and reader: four passages
    the first reader coded on subject (environmental or energy) and four others, in salted-hash
    order (fewer when a group has fewer). Output: the drawn rows.
    """
    c = codes.assign(order=get_salted_order(codes.id, seed + 1), on=codes.environmental | codes.energy).sort_values("order")
    parts = []
    for _, d in c.groupby(["group", "reader"]):
        parts.append(d[d.on].head(CHECK_PER_GROUP_HALF["on_subject"]))
        parts.append(d[~d.on].head(CHECK_PER_GROUP_HALF["other"]))
    return pd.DataFrame(pd.concat(parts).drop(columns=["order", "on"]))


def get_rows(df: pd.DataFrame, prefix: str = "p") -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Reader-facing rows with short ids, and the map back to passage ids. Pure."""
    rows, back = [], {}
    for i, r in enumerate(df.to_dict("records")):
        sid = f"{prefix}{i + 1:03d}"
        back[sid] = r["id"]
        rows.append({"id": sid, "source": r["group"], "year": int(r["year"]), "context": r["context"] or "", "text": r["text"]})
    return rows, back


def get_flat(codes: dict[str, Any], back: dict[str, str], reader: str) -> list[dict[str, Any]]:
    """Codes as flat rows keyed by passage id. Pure."""
    out = []
    for sid, c in codes.items():
        d = c.model_dump()
        d["id"] = back[sid]
        d["subtopics"] = ";".join(d["subtopics"])
        d["reader"] = reader
        out.append(d)
    return out


def get_agreement(a: pd.DataFrame, b: pd.DataFrame) -> dict[str, Any]:
    """Agreement between two coders on the same passages. Pure.

    Output: n; share agreeing on environmental, on energy, on in scope (either), on stance
    among passages both put in scope, and per subtopic among passages both code environmental;
    Cohen's kappa for environmental.
    """
    m = a.merge(b, on="id", suffixes=("_a", "_b"))
    n = len(m)
    if not n:
        return {"n": 0}

    def share(x: pd.Series) -> float:
        return round(float(x.mean()), 4) if len(x) else float("nan")

    def kappa(x: pd.Series, y: pd.Series) -> float:
        po = float((x == y).mean())
        pe = float(x.mean() * y.mean() + (1 - x.mean()) * (1 - y.mean()))
        return round((po - pe) / (1 - pe), 4) if pe < 1 else float("nan")

    ina = m.environmental_a | m.energy_a
    inb = m.environmental_b | m.energy_b
    both_in = m[ina & inb]
    both_env = m[m.environmental_a & m.environmental_b]
    sub = {}
    for s in dict.fromkeys(SUBTOPICS + SUBTOPICS_V1):
        sa = both_env.subtopics_a.fillna("").str.split(";").map(lambda v, s=s: s in v)
        sb = both_env.subtopics_b.fillna("").str.split(";").map(lambda v, s=s: s in v)
        sub[s] = share(pd.Series(sa.values == sb.values))
    extra = {}
    if "disaster_weather_a" in m and "disaster_weather_b" in m:
        extra["disaster_weather_agreement"] = share(m.disaster_weather_a == m.disaster_weather_b)
    return {
        **extra, "n": n, "environmental_agreement": share(m.environmental_a == m.environmental_b),
        "environmental_kappa": kappa(m.environmental_a.astype(int), m.environmental_b.astype(int)),
        "energy_agreement": share(m.energy_a == m.energy_b), "in_scope_agreement": share(ina == inb),
        "stance_agreement_both_in_scope": share(both_in.stance_a == both_in.stance_b), "both_in_scope": len(both_in),
        "subtopic_agreement_both_environmental": sub, "both_environmental": len(both_env),
        "environmental_share_a": share(m.environmental_a), "environmental_share_b": share(m.environmental_b),
    }


def set_codes(local: Path, name: str, flat: list[dict[str, Any]], feedback: list[dict[str, Any]], record: dict[str, Any]) -> None:
    """Store codes: full locally; committed without evidence; feedback and record committed. Side effect: writes files."""
    df = pd.DataFrame(flat)
    df.to_csv(local / f"codes_{name}.csv", index=False)
    OUT.mkdir(parents=True, exist_ok=True)
    df.drop(columns=["evidence"]).to_csv(OUT / f"codes_{name}.csv", index=False)
    set_json(OUT / f"feedback_{name}.json", feedback)
    set_json(OUT / "runs" / f"{name}.json", record)


def run_sample(args: argparse.Namespace) -> None:
    """Draw the sample. Side effects: reads data; writes local text and committed ids."""
    seed = get_seed(Path(args.seed_manifest), SEED_POSITION)
    lists = get_lists(sorted(LISTS.glob("*.json")))
    terms = list(dict.fromkeys(t for lst in lists.values() for t in get_list_terms(lst)))
    rx = get_family_regex(terms)
    p = pd.read_parquet(get_data() / "case3_rebuild" / "table" / "passages.parquet",
                        columns=["id", "group", "term", "year", "route", "context", "text"])
    p = pd.DataFrame(p[p.group.isin(GROUPS)])
    used: set[str] = set()
    for n in EXCLUDE_ROUNDS:
        used |= set(pd.read_csv(ROUNDS[n]["out"] / "sample_ids.csv")["id"])
    p = pd.DataFrame(p[~p.id.isin(used)])
    s = get_sample(p, rx, seed)
    local = get_local()
    s.to_json(local / "sample.jsonl", orient="records", lines=True, force_ascii=False)
    OUT.mkdir(parents=True, exist_ok=True)
    s.drop(columns=["context", "text"]).to_csv(OUT / "sample_ids.csv", index=False)
    set_json(OUT / "runs" / "sample.json", {"seed_position": SEED_POSITION, "seed_set": "rr-analysis-v2", "passages": len(s),
                                           "lists": sorted(lists), "terms": len(terms), "per_cell": PER_CELL,
                                           "excluded_rounds": list(EXCLUDE_ROUNDS), "excluded_passages": len(used), "code_commit": get_commit(),
                                           "finished_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")})
    print(s.groupby(["group", "reader"]).size().unstack(), "\n", s.stratum.value_counts().to_dict())


def run_export(args: argparse.Namespace) -> None:
    """Write the Claude half, with short ids, to a local file. Side effect: writes a local file."""
    local = get_local()
    s = pd.read_json(local / "sample.jsonl", lines=True)
    rows, back = get_rows(pd.DataFrame(s[s.reader == "claude"]), prefix="c")
    set_json(local / "claude_half.json", {"rows": rows, "back": back})
    print(len(rows), "passages for Claude")


def run_ingest(args: argparse.Namespace) -> None:
    """Validate and store Claude's inline codes. Side effects: reads and writes files.

    The file (``--codes``) holds {"codes": [...], "codebook_feedback": {...}} for all short ids,
    in the codebook's format, written before any GPT code was read.
    """
    local = get_local()
    half = json.loads((local / "claude_half.json").read_text())
    content = Path(args.codes).read_text()
    codes, fb, errors = get_codes(content, list(half["back"]))
    if errors:
        raise SystemExit(f"Claude codes invalid: {errors[:10]}")
    texts = {r["id"]: r["text"] for r in half["rows"]}
    not_found = [k for k, c in codes.items() if c.evidence and c.evidence not in texts[k]]
    flat = get_flat(codes, half["back"], "claude")
    set_codes(local, "claude", flat, [fb.model_dump()], {
        "reader": "claude-inline", **get_codebook_record(),
        "passages": len(flat), "evidence_not_found": len(not_found), "codes_sha256": hashlib.sha256(content.encode()).hexdigest(),
        "code_commit": get_commit(), "finished_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")})
    print(len(flat), "codes stored; evidence not found:", len(not_found))


def run_gpt(args: argparse.Namespace) -> None:
    """Run a GPT reader. Side effects: calls the OpenAI API; writes codes, feedback and a run record."""
    local = get_local()
    model, effort = MODELS[args.reader]
    s = pd.read_json(local / "sample.jsonl", lines=True)
    if args.reader == "terra":
        todo = pd.DataFrame(s[s.reader == "gpt"])
    else:
        first = pd.concat([pd.read_csv(local / "codes_terra.csv"), pd.read_csv(local / "codes_claude.csv")])
        first = first.merge(s[["id", "group"]], on="id")
        check = get_check_sample(first, get_seed(Path(args.seed_manifest), SEED_POSITION))
        check[["id", "group", "reader"]].to_csv(OUT / "check_sample_ids.csv", index=False)
        todo = pd.DataFrame(s[s.id.isin(check.id)])
    client = get_client(Path(args.env_file))
    flat, feedback, logs = [], [], []
    t0 = time.time()
    for start in range(0, len(todo), BATCH):
        rows, back = get_rows(pd.DataFrame(todo.iloc[start:start + BATCH]))
        for attempt in range(1, 4):
            prompt = get_prompt(rows, CODEBOOK_RUN)
            r = client.chat.completions.create(model=model, reasoning_effort=effort, max_completion_tokens=60000,
                                               messages=[{"role": "user", "content": prompt}],
                                               response_format={"type": "json_object"},
                                               prompt_cache_key=f"{CODEBOOK_RUN}:{args.reader}")
            content = r.choices[0].message.content or ""
            raw = local / "raw" / f"{args.reader}_batch{start // BATCH:03d}_attempt{attempt}.json"
            raw.parent.mkdir(parents=True, exist_ok=True)
            raw.write_text(json.dumps({"ids": back, "response_id": r.id, "content": content}, ensure_ascii=False))
            codes, fb, errors = get_codes(content, list(back))
            u = r.usage
            cached = getattr(getattr(u, "prompt_tokens_details", None), "cached_tokens", 0) or 0
            logs.append({"batch": start // BATCH, "attempt": attempt, "errors": errors[:10], "prompt": u.prompt_tokens,
                         "cached_prompt": cached, "completion": u.completion_tokens,
                         "reasoning": getattr(u.completion_tokens_details, "reasoning_tokens", 0),
                         "reported_model": r.model, "finish_reason": r.choices[0].finish_reason, "response_id": r.id,
                         "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                         "reply_sha256": hashlib.sha256(content.encode()).hexdigest(), "ids": list(back.values())})
            if not errors:
                break
        if errors:
            raise SystemExit(f"batch {start // BATCH} failed after 3 attempts: {errors[:5]}")
        flat += get_flat(codes, back, args.reader)
        feedback.append(fb.model_dump())
        print(f"batch {start // BATCH}: {len(codes)} codes", flush=True)
    tok = {k: sum(x.get(k, 0) for x in logs) for k in ["prompt", "cached_prompt", "completion", "reasoning"]}
    set_codes(local, args.reader, flat, feedback, {
        "reader": args.reader, "model": model, "reasoning_effort": effort, **get_codebook_record(),
        "passages": len(flat), "batch_size": BATCH, "prompt_cache_key": f"{CODEBOOK_RUN}:{args.reader}",
        "tokens": tok, "seconds": round(time.time() - t0, 1), "requests": logs, "code_commit": get_commit(),
        "finished_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")})
    print(args.reader, len(flat), "codes;", tok)


def run_compare(args: argparse.Namespace) -> None:
    """Agreement tables and codebook feedback. Side effects: reads codes; writes committed tables."""
    local = get_local()
    terra, claude, sol = (pd.read_csv(local / f"codes_{k}.csv") for k in ("terra", "claude", "sol"))
    s = pd.read_json(local / "sample.jsonl", lines=True)[["id", "group", "term", "year", "stratum"]]
    res = {"terra_vs_sol": get_agreement(terra, sol), "claude_vs_sol": get_agreement(claude, sol)}
    for g in GROUPS:
        ids = set(pd.DataFrame(s[s.group == g])["id"])
        res[f"by_group:{g}"] = {"terra_vs_sol": get_agreement(pd.DataFrame(terra[terra.id.isin(ids)]), sol),
                                "claude_vs_sol": get_agreement(pd.DataFrame(claude[claude.id.isin(ids)]), sol)}
    set_json(OUT / "agreement.json", res)
    first = pd.concat([terra, claude]).merge(s, on="id")
    first["on_subject"] = first.environmental | first.energy
    summary = first.groupby(["group", "stratum", "reader"]).agg(passages=("id", "size"), environmental=("environmental", "sum"),
                                                                 energy=("energy", "sum"), uses_context=("uses_context", "sum")).reset_index()
    summary.to_csv(OUT / "first_readers_by_group_stratum.csv", index=False)
    rows = []
    for name in ("terra", "claude", "sol"):
        fb = json.loads((OUT / f"feedback_{name}.json").read_text())
        for b, f in enumerate(fb):
            for kind in ("missing", "remove_or_merge", "unclear"):
                for item in f.get(kind, []):
                    rows.append({"reader": name, "batch": b, "kind": kind, "note": item})
        codes = {"terra": terra, "claude": claude, "sol": sol}[name]
        for _, r in codes[codes.outside_codebook.fillna("") != ""].iterrows():
            rows.append({"reader": name, "batch": None, "kind": "outside_codebook_passage", "note": r.outside_codebook, "id": r.id})
    pd.DataFrame(rows).to_csv(OUT / "codebook_feedback.csv", index=False)
    disagree = []
    for name, df in (("terra", terra), ("claude", claude)):
        m = df.merge(sol, on="id", suffixes=("_first", "_sol"))
        bad = m[(m.environmental_first != m.environmental_sol) | (m.energy_first != m.energy_sol) | (m.stance_first != m.stance_sol)]
        for _, r in bad.iterrows():
            disagree.append({"id": r.id, "first_reader": name, "environmental": f"{r.environmental_first}/{r.environmental_sol}",
                             "energy": f"{r.energy_first}/{r.energy_sol}", "stance": f"{r.stance_first}/{r.stance_sol}",
                             "concept_first": r.concept_first, "concept_sol": r.concept_sol})
    pd.DataFrame(disagree).to_csv(OUT / "disagreements.csv", index=False)
    print(json.dumps({k: v for k, v in res.items() if not k.startswith("by_group")}, indent=1))


def main() -> None:
    """Command line entry point."""
    p = argparse.ArgumentParser(description="Reader pilot for the environmental concept codebook.")
    p.add_argument("--round", type=int, default=1, choices=sorted(ROUNDS))
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("sample")
    a.add_argument("--seed-manifest", required=True)
    sub.add_parser("export")
    b = sub.add_parser("ingest")
    b.add_argument("--codes", required=True)
    c = sub.add_parser("gpt")
    c.add_argument("reader", choices=["terra", "sol"])
    c.add_argument("--seed-manifest", default="")
    c.add_argument("--env-file", default=str(Path.home() / "Developer" / "REAP-research" / ".env"))
    sub.add_parser("compare")
    args = p.parse_args()
    set_round(args.round)
    {"sample": run_sample, "export": run_export, "ingest": run_ingest, "gpt": run_gpt, "compare": run_compare}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
