"""Pilot of a second coding pass that cuts each environmental passage to its environmental part.

The case-3 unit is a window of up to 250 words, coded environmental when any part of it is
(codebook env-concepts-v3.1). This pilot asks a model, for a small random draw of passages from
each source, which numbered sentences carry the environmental content. It also asks how central
that content is, whether the passage is recurring boilerplate, and whether it takes a position or
describes an activity. It then reports the passage before and after the cut (word counts, and how
much is kept). Draft codebook: ``UNIT_CODEBOOK`` (env-unit-pilot-v0). EXPLORATORY; no result here
is a map input.

Subcommands:
    words   word counts now, by source, for the map passages and the out-of-sample passages of a
            map (no API call).
    code    draw ``--per`` passages per source (seed position 47), code them through the OpenAI API
            (key read from the repository's .env, never printed), and write the codes.
    report  before/after word counts and the share of each label, by source.

Text-bearing outputs go to $REAP_DATA/env_unit_pilot/; committed outputs (ids, sentence numbers,
labels, counts) to results/corporate_presidential/env_coding/unit_pilot/.

Exports: ``UNIT_CODEBOOK``, ``UnitCode``, ``get_sentences``, ``get_unit``, ``get_word_table``, ``main``.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_case3_preliminary as pre  # noqa: E402
import run_case3_rebuild as rb  # noqa: E402
import run_env_coding as ec  # noqa: E402

SOURCES = ("pres_speech", "pres_written", "calls_prepared", "calls_answers", "calls_questions", "reports")
BATCH = 25
CONTEXT_SENTENCES = 1  # sentences kept on each side of an environmental sentence
QUANTILES = (0.1, 0.25, 0.5, 0.75, 0.9)
OUT = rb.REPO / "results/corporate_presidential/env_coding/unit_pilot"

UNIT_CODEBOOK = """Codebook env-unit-pilot-v0 (draft, for a pilot only).

Every passage below was already coded as containing environmental language: a statement about
impact on the natural environment, including climate, air, water, waste and toxics, land and
nature, environmental justice, environmental regulation and compliance, and sustainability or ESG
programmes. Each passage is given as numbered sentences. For each passage return:

- env_sentences: the numbers of the sentences that themselves carry the environmental content.
  Include a sentence only if, read on its own or with the sentence next to it, it is still about
  the environment. A sentence that is only about money, operations, products, the economy or
  politics, with no environmental content, is not included. Use [] if no sentence qualifies.
- centrality: "central" when the environmental content is the main subject of the passage;
  "partial" when it is a substantial part but not the main subject; "passing" when it is one
  clause or one item in a list inside a passage about something else; "none" when there is no
  environmental content after all.
- register: "boilerplate" for text that recurs across documents and carries no position of its
  own: the standard legal clauses of proclamations and orders (savings clauses such as "Nothing in
  this proclamation shall...", withdrawal and valid-existing-rights wording, recitals, definitions,
  signature and date lines, general provisions) and company disclaimers, assurance statements or
  reporting-index text. Operative directives that tell agencies or people what to do, and
  descriptions of places, species or programmes, are "substantive".
- position: "takes_position" when the environmental content evaluates, argues for or argues
  against environmental protection, an environmental policy or a regulation; "describes_activity"
  when it reports what the speaker or organisation does, makes, sells, invests in, measures or
  complies with, without arguing; "neither" otherwise.
- note: at most 15 words on anything unclear, or ""."""

FORMAT = """Return JSON only:
{"codes": [{"id": "p01", "env_sentences": [2, 3], "centrality": "partial", "register": "substantive", "position": "describes_activity", "note": ""}]}
Give exactly one entry for each passage id."""


class UnitCode(BaseModel):
    """One model code of one passage under env-unit-pilot-v0."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    id: str = Field(..., description="Short passage id shown to the model.")
    env_sentences: list[int] = Field(default_factory=list, description="Numbers of the environmental sentences.")
    centrality: Literal["central", "partial", "passing", "none"] = Field(..., description="How central the environmental content is.")
    register: Literal["substantive", "boilerplate"] = Field(..., description="Recurring boilerplate or substantive text.")
    position: Literal["takes_position", "describes_activity", "neither"] = Field(..., description="Position or activity.")
    note: str = Field("", description="Short note on anything unclear.")


SENTENCE_RULE = "unit-split-v1"  # v0 split only after . ! ?; v1 also at line breaks, after semicolons and at bullets


def get_sentences(text: str) -> list[str]:
    """Sentences of a passage (rule ``SENTENCE_RULE``): split after ., ! or ? followed by a space
    and a capital, a digit, a quote or a bracket; at line breaks; after a semicolon followed by a
    space; and at bullet marks, so that legal lists and report bullets are cut item by item. Pure."""
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"“‘(\[])|\s*\n+\s*|(?<=;)\s+|\s*[•▪●]\s*", text.strip())
    return [p.strip() for p in parts if p and p.strip()]


def get_unit(sentences: list[str], env: list[int], context: int = CONTEXT_SENTENCES) -> str:
    """The environmental part of a passage: its environmental sentences (numbered from 1) and
    ``context`` sentences on each side, in order, joined. Empty when ``env`` is empty. Pure."""
    keep: set[int] = set()
    for n in env:
        if 1 <= n <= len(sentences):
            keep |= set(range(max(1, n - context), min(len(sentences), n + context) + 1))
    return " ".join(sentences[i - 1] for i in sorted(keep))


def get_word_table(words: pd.Series, groups: pd.Series) -> pd.DataFrame:
    """Passages, mean and quantiles of word counts by group. Pure."""
    rows = []
    for g, w in words.groupby(groups):
        q = np.quantile(w.to_numpy(), QUANTILES)
        rows.append({"source": g, "passages": int(len(w)), "mean": round(float(w.mean()), 1), "min": int(w.min()),
                     **{f"p{int(p * 100)}": int(round(v)) for p, v in zip(QUANTILES, q)}, "max": int(w.max())})
    return pd.DataFrame(rows)


def _get_key() -> str:
    """The OpenAI key from this repository's .env, or the main checkout's when run from a
    worktree. Never printed. Side effects: reads files and runs git."""
    common = Path(subprocess.run(["git", "-C", str(rb.REPO), "rev-parse", "--git-common-dir"], capture_output=True, text=True).stdout.strip())
    for env in (rb.REPO / ".env", (rb.REPO / common).resolve().parent / ".env"):
        if env.exists():
            for line in env.read_text().splitlines():
                if line.startswith("OPENAI_API_KEY="):
                    return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit("OPENAI_API_KEY missing from .env")


def get_pool(name: str) -> pd.DataFrame:
    """The passages of a map and of its out-of-sample data, with text: id, group, kind, text.
    Reads the map sample and the placement's local passages (boilerplate already screened)."""
    ref = pre.get_map(name)["sample"][["id", "group", "text"]].assign(kind="map")
    pool = pd.read_parquet(rb._dd("placement", name) / "passages.parquet")
    oos = pd.DataFrame(pool.loc[pool["kind"].isin(["out_of_sample", "validation"]), ["id", "group", "kind", "text"]])
    return pd.concat([ref, oos], ignore_index=True)


def run_words(args: argparse.Namespace) -> None:
    """Side effects: writes words_now.csv."""
    d = get_pool(args.name)
    d["words"] = d["text"].str.split().str.len()
    d["set"] = np.where(d["kind"].eq("map"), "map", "projected")
    t = pd.concat([get_word_table(pd.Series(g["words"]), pd.Series(g["group"])).assign(set=s) for s, g in d.groupby("set")], ignore_index=True)
    rb._write_frame(OUT / "words_now.csv", t)
    print(t.to_string())


def run_code(args: argparse.Namespace) -> None:
    """Side effects: calls the OpenAI API; writes raw replies locally and codes.csv, run.json."""
    from openai import OpenAI

    d = get_pool(args.name)
    seed = rb.get_seeds()[47]
    draw = []
    for g in SOURCES:
        sub = pd.DataFrame(d.loc[d["group"] == g])
        sub["h"] = [rb.get_hash(f"unit-pilot-{seed}-{g}", i) for i in sub["id"]]
        draw.append(sub.sort_values("h").head(args.per))
    draw_df = pd.concat(draw, ignore_index=True).drop(columns=["h"])
    local = rb._dd("env_unit_pilot")
    (local / "raw").mkdir(parents=True, exist_ok=True)
    rb._write_frame(local / "draw.parquet", draw_df)
    client = OpenAI(api_key=_get_key())
    codes, log = [], []
    for b in range(0, len(draw_df), BATCH):
        part = draw_df.iloc[b: b + BATCH]
        back = {f"p{i + 1:02d}": pid for i, pid in enumerate(part["id"])}
        rows = [{"id": k, "sentences": {str(j + 1): s for j, s in enumerate(get_sentences(t))}} for k, t in zip(back, part["text"])]
        prompt = UNIT_CODEBOOK + "\n\n" + FORMAT + "\n\nPassages:\n" + json.dumps(rows, ensure_ascii=False)
        for attempt in range(1, 4):
            t0 = time.time()
            r = client.chat.completions.create(model=ec.MODEL, reasoning_effort=ec.EFFORT, max_completion_tokens=30000,
                                               messages=[{"role": "user", "content": prompt}], response_format={"type": "json_object"})
            content = r.choices[0].message.content or ""
            (local / "raw" / f"b{b // BATCH:02d}_a{attempt}.json").write_text(json.dumps({"ids": back, "content": content}))
            try:
                got = [UnitCode.model_validate(c) for c in json.loads(content)["codes"]]
                if sorted(c.id for c in got) != sorted(back):
                    raise ValueError("ids do not match")
            except (ValueError, KeyError, json.JSONDecodeError) as e:
                log.append({"batch": b // BATCH, "attempt": attempt, "error": str(e)[:200]})
                continue
            log.append({"batch": b // BATCH, "attempt": attempt, "seconds": round(time.time() - t0, 1),
                        **(ec.get_usage_row(r.usage.model_dump()) if r.usage else {}), "reported_model": r.model})
            codes += [{"id": back[c.id], **c.model_dump(exclude={"id"})} for c in got]
            break
        else:
            raise SystemExit(f"batch {b // BATCH}: no valid reply after 3 attempts")
    out = pd.DataFrame(codes)
    out["env_sentences"] = out["env_sentences"].map(lambda v: ";".join(str(x) for x in v))
    out = draw_df[["id", "group", "kind"]].merge(out, on="id")
    rb._write_frame(OUT / "codes.csv", out)
    tok = {k: sum(int(e.get(k, 0)) for e in log) for k in ("prompt", "cached_prompt", "completion", "reasoning")}
    rb._write_json(OUT / "run.json", {
        "schema_version": "1.0", "codebook": "env-unit-pilot-v0", "map": args.name, "per_source": args.per, "seed_position": 47,
        "model": ec.MODEL, "reasoning_effort": ec.EFFORT, "batch": BATCH, "context_sentences": CONTEXT_SENTENCES, "sentence_rule": SENTENCE_RULE,
        "log": log, "tokens": tok, "cost_usd_at_1_5": ec.get_cost(tok, 1, 5),
        "built_at_utc": rb.rc.get_now(), "code_commit": rb.rc.get_code_state(rb.REPO)[0]})
    print(out.groupby("group")[["centrality", "register", "position"]].agg(lambda s: s.value_counts().to_dict()).to_string())


def run_report(args: argparse.Namespace) -> None:
    """Side effects: reads the local draw and the codes; writes before_after.csv, labels.csv."""
    del args
    draw = pd.read_parquet(rb._dd("env_unit_pilot") / "draw.parquet")
    codes = pd.read_csv(OUT / "codes.csv", keep_default_na=False)
    d = draw.merge(codes[["id", "env_sentences", "centrality", "register", "position"]], on="id")
    d["sentences"] = d["text"].map(get_sentences)
    d["env"] = d["env_sentences"].map(lambda s: [int(x) for x in str(s).split(";") if x])
    d["unit"] = [get_unit(s, e) for s, e in zip(d["sentences"], d["env"])]
    d["words_before"] = d["text"].str.split().str.len()
    d["words_after"] = d["unit"].str.split().str.len().fillna(0).astype(int)
    d["kept"] = d["words_after"] / d["words_before"]
    rows = []
    for g, sub in d.groupby("group"):
        kept = sub.loc[sub["register"].eq("substantive") & sub["words_after"].gt(0)]
        wb, wa = sub["words_before"].to_numpy(dtype=float), kept["words_after"].to_numpy(dtype=float)
        rows.append({"source": g, "passages": int(len(sub)),
                     "words_before_median": int(np.median(wb)), "words_before_p10_p90": f"{int(np.quantile(wb, .1))}-{int(np.quantile(wb, .9))}",
                     "words_after_median": int(np.median(wa)) if len(wa) else 0,
                     "words_after_p10_p90": f"{int(np.quantile(wa, .1))}-{int(np.quantile(wa, .9))}" if len(wa) else "",
                     "share_of_words_kept_median": round(float(np.median(kept["kept"].to_numpy(dtype=float))), 2) if len(wa) else 0.0,
                     "boilerplate": int(np.sum(sub["register"].to_numpy() == "boilerplate")), "no_env_sentence": int(np.sum(sub["words_after"].to_numpy() == 0)),
                     "left_after_cut": int(len(kept)), "under_25_words_after": int(np.sum(wa < 25))})
    ba = pd.DataFrame(rows)
    rb._write_frame(OUT / "before_after.csv", ba)
    lab = pd.concat([pd.crosstab(d[c], d["group"]).reset_index().rename(columns={c: "value"}).assign(label=c)
                     for c in ("centrality", "register", "position")], ignore_index=True)
    rb._write_frame(OUT / "labels.csv", lab)
    d[["id", "group", "words_before", "words_after"]].to_csv(rb._dd("env_unit_pilot") / "per_passage.csv", index=False)
    (rb._dd("env_unit_pilot") / "examples.md").write_text("\n\n".join(
        f"[{r['id']}] {r['group']} | {r['centrality']} | {r['register']} | {r['position']}\nBEFORE ({r['words_before']}): {r['text']}\nAFTER ({r['words_after']}): {r['unit']}"
        for _, r in d.iterrows()))
    print(ba.to_string())
    print(lab.to_string())


def main() -> None:
    a = argparse.ArgumentParser(description="Pilot of cutting environmental passages to their environmental part.")
    a.add_argument("command", choices=["words", "code", "report"])
    a.add_argument("--name", default="env_pres_only_centred")
    a.add_argument("--per", type=int, default=25)
    args = a.parse_args()
    {"words": run_words, "code": run_code, "report": run_report}[args.command](args)


if __name__ == "__main__":
    main()
