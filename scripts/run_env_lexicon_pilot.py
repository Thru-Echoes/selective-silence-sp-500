"""Pilot for building the environmental vocabulary list (lexicon) for case 3.

Exploratory: nothing written here is citable. The pilot tests whether the
list-building passes work before a larger run is planned.

Subcommands:
    sample   draw the pilot passages (six source groups x four presidential terms x
             five passages) from the case-3 labelled passages.
    gpt      run one GPT pass: ``knowledge`` (no data) or ``backwards`` (from the sample).
    check    count lists over the whole passage table: coverage against the current lists by
             source group, term and year; lists against each other; per-term counts.
    screen   screen each term against existing labels and recount coverage without broad terms.

Inputs (read only): the case-3 passage table ``$REAP_DATA/case3_rebuild/table/passages.parquet``
and the case-3 production labels (``--labels``). Text-bearing outputs go to
``$REAP_DATA/env_lexicon/pilot/``; committed outputs (ids, lists, counts, run
records, never passage text) go to ``results/corporate_presidential/env_lexicon/pilot/``.

Exports: ``SAMPLE_PLAN``, ``PROMPT_CONTEXT``, ``Family``, ``Term``, ``TermList``,
``get_sample``, ``get_knowledge_prompt``, ``get_backwards_prompt``, ``get_term_regex``,
``get_term_hits``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import multiprocessing as mp
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "corporate_presidential" / "env_lexicon" / "pilot"
GROUPS = ("pres_speech", "pres_written", "calls_prepared", "calls_answers", "calls_questions", "reports")
TERMS = ("obama", "trump_1", "biden", "trump_2")
# Per source group and term: two climate passages, two other-environment passages
# (environmental but not climate), one energy-only passage. One of each label kind is
# taken from passages no current word list found, where any exist, since those carry
# the wording the lists miss.
SAMPLE_PLAN = {"climate": 2, "other_environment": 2, "energy_only": 1}
UNMATCHED_ROUTES = ("no_route", "next_to_a_match")
SEED_POSITION = 55  # rr-analysis-v2; positions up to 47 are used on the case-3 branch, 48-54 left free for it

PROMPT_CONTEXT = """Study. How United States presidents and large United States companies talk about the environment, from January 2013 to 2026, across four presidential terms: Barack Obama's second term (2013-2016), Donald Trump's first term (2017-2020), Joe Biden (2021-2024) and Donald Trump's second term (2025 on). Sources: the Daily Compilation of Presidential Documents (the president's spoken remarks, interviews and press exchanges; written executive orders, proclamations, statements, memoranda and messages), and S&P 500 companies' quarterly earnings calls (management's prepared remarks, management's answers, analysts' questions) and their sustainability reports.

Goal. A search vocabulary of words and phrases that finds every passage making a statement related to environmental impact: the effects of human activity on the natural environment and the response to them. That covers climate change, and also air pollution, water, waste, toxics and cleanup, land and nature, environmental rules and compliance, efficiency presented as cutting harm, and umbrella terms such as sustainability or ESG. It covers every framing:
- pro-environmental: protection, action, progress, targets, investment;
- anti-environmental: opposing, belittling or rolling back environmental or climate rules and action, calling them harmful to jobs or prices, unnecessary, ineffective or fake, attacking the movement, or doubting the science;
- non-environmental energy framing set against environmental concern: energy treated only as output, price, jobs, reliability or national security in a way that stands in for or answers environmental concerns;
- neutral or descriptive: compliance, costs, disclosure, reporting.

Wording changes over time and differs between presidents and companies. Older, plainer or technical wording (rule and programme names, compliance language, efficiency programmes, pollutant names, slogans of a particular administration, euphemisms and indirect wording) matters as much as current terms. A good list misses nothing obvious to an informed reader, and says where a term has an unrelated sense that would bring in off-topic text."""

FAMILY_FORMAT = """Return JSON only, in this shape:
{"families": [{"family": "short name", "concept": "one sentence", "polarity": "pro_environmental | anti_environmental | non_environmental_energy | neutral_descriptive | mixed", "subtopic": "climate | air | water | waste_toxics_cleanup | land_nature | regulation_compliance | efficiency | sustainability_esg | energy | other", "terms": [{"term": "the word or phrase as it would be searched", "where": "presidential | corporate | both", "eras": ["obama", "trump_1", "biden", "trump_2"], "false_senses": "unrelated senses that would match, or empty"}]}], "notes": "anything the list cannot capture by wording alone"}"""


class Term(BaseModel):
    """One search term of a concept family."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    term: str = Field(..., min_length=1, description="Word or phrase as searched (case-insensitive, word boundaries).")
    where: str = Field(..., description="presidential, corporate or both.")
    eras: list[str] = Field(..., description="Presidential terms in which the term is expected to be used.")
    false_senses: str = Field("", description="Unrelated senses that would match.")


class Family(BaseModel):
    """A concept family: one environmental concept and the terms that express it."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    family: str = Field(..., min_length=1, description="Short family name.")
    concept: str = Field(..., description="One-sentence statement of the concept.")
    polarity: str = Field(..., description="Framing of the concept.")
    subtopic: str = Field(..., description="Environmental subtopic or energy.")
    terms: list[Term] = Field(..., description="Search terms of the family.")


class TermList(BaseModel):
    """A list as returned by one pass."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    families: list[Family] = Field(..., description="Concept families.")
    notes: str = Field("", description="What wording alone cannot capture.")


def get_data() -> Path:
    """``$REAP_DATA`` as a path. Raises SystemExit when unset or missing. Reads the environment."""
    v = os.environ.get("REAP_DATA")
    if not v or not Path(v).is_dir():
        raise SystemExit("REAP_DATA is not set to an existing folder")
    return Path(v)


def get_seed(manifest: Path, position: int) -> int:
    """Seed at ``position`` of a seed manifest. Reads a file; raises when absent."""
    seeds = json.loads(manifest.read_text())["seeds"]
    return int(seeds[position])


def get_salted_order(ids: pd.Series, seed: int) -> pd.Series:
    """Deterministic random order key per id from a salted SHA-256. Pure."""
    return ids.map(lambda i: hashlib.sha256(f"{seed}:{i}".encode()).hexdigest())


def get_sample(passages: pd.DataFrame, labels: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Draw the pilot sample. Pure.

    Inputs: the passage table (id, group, term, year, route, text, context) and production
    labels (id, climate, energy_only, other_environment, extent). Eligible: extent central or
    part. Per group and term, ``SAMPLE_PLAN`` passages per label kind, one of each kind from
    ``UNMATCHED_ROUTES`` where one exists, the rest from any route, in salted-hash order.
    Output: one row per drawn passage with its label kind and route. Raises when a cell
    cannot be filled.
    """
    d = labels[labels.extent.isin(["central", "part"])].merge(passages, on="id")
    d = d.assign(kind=None)
    d.loc[d.energy_only, "kind"] = "energy_only"
    d.loc[d.other_environment & ~d.climate, "kind"] = "other_environment"
    d.loc[d.climate, "kind"] = "climate"
    d = d[d.kind.notna()].assign(order=lambda x: get_salted_order(x.id, seed)).sort_values("order")
    rows = []
    for g in GROUPS:
        for t in TERMS:
            for kind, n in SAMPLE_PLAN.items():
                c = pd.DataFrame(d[(d.group == g) & (d.term == t) & (d.kind == kind)])
                first = pd.DataFrame(c[c.route.isin(UNMATCHED_ROUTES)]).head(1)
                rest = pd.DataFrame(c[~c.id.isin(first.id)]).head(n - len(first))
                got = pd.concat([first, rest])
                if len(got) < n:
                    raise ValueError(f"cell {g}/{t}/{kind} has {len(got)} of {n} passages")
                rows.append(got)
    cols = ["id", "group", "term", "year", "kind", "route", "context", "text"]
    return pd.DataFrame(pd.concat(rows)[cols]).reset_index(drop=True)


def get_knowledge_prompt() -> str:
    """Prompt of the pass that draws on knowledge alone. Pure."""
    return (
        f"{PROMPT_CONTEXT}\n\nTask. Without any data, build the vocabulary from what you know of the period, "
        "the four administrations, US environmental law and agencies, energy industries, corporate "
        "reporting, and the political language of each side. Think about each term, each source "
        "and each subtopic in turn, and about both positive and negative framings. Be complete; do "
        "not stop at the obvious words.\n\n" + FAMILY_FORMAT
    )


def get_backwards_prompt(sample: pd.DataFrame) -> str:
    """Prompt of the pass that works back from passages. Pure.

    The passages are shown with a short id, source group, year and the 60 words before them;
    not with any existing label.
    """
    shown = [
        {"id": f"p{i + 1:03d}", "source": r["group"], "year": int(r["year"]), "context_before": r["context"] or "", "text": r["text"]}
        for i, r in enumerate(sample.to_dict("records"))
    ]
    return (
        f"{PROMPT_CONTEXT}\n\nTask. Below are {len(shown)} passages from the sources. Most were judged to be "
        "about the environment or energy; some may not be. Work backwards from them. For each passage, "
        "say what environmental concept it carries (or none), and which words or phrases that appear "
        "in the passage a search would need in order to find it. Then generalise: from these "
        "passages and what they imply about how each source talks in each period, build the "
        "vocabulary, including related wording that would find similar passages these ones do not "
        "show.\n\n"
        'Return JSON only, with two keys: "passages": [{"id": "p001", "concept": "short description or none", '
        '"terms_that_find_it": ["words or phrases copied from the passage"]}], and the keys of this shape:\n'
        + FAMILY_FORMAT
        + "\n\nPassages:\n"
        + json.dumps(shown, ensure_ascii=False)
    )


_CJK = re.compile(r"[\u3000-\u9fff\uac00-\ud7af]")
_NEAR = re.compile(r"\s+near/(\d+)\s+", re.IGNORECASE)


def get_simple_pattern(term: str) -> str:
    """Regex source for one plain word or phrase, with its own case flag. Pure.

    Words are matched on word boundaries; a word ending in ``*`` takes any ending; spaces and
    hyphens between words are interchangeable. A short all-capitals acronym (``RIN``, ``ESA``)
    matches case-sensitively; everything else ignores case. Chinese, Japanese or Korean text is
    matched without word boundaries, since those scripts do not separate words with spaces.
    """
    raw = term.strip().strip("()").strip()
    letters = re.sub(r"[^A-Za-z]", "", raw)
    acronym = 2 <= len(letters) <= 6 and letters.isupper() and not _CJK.search(raw)
    parts = [w for w in re.split(r"[\s\-]+", raw) if w]
    body = r"[\s\-]+".join(re.escape(w[:-1]) + r"\w*" if w.endswith("*") else re.escape(w) for w in parts)
    if not _CJK.search(raw):
        tail = "" if parts and parts[-1].endswith("*") else r"(?!\w)"
        body = r"(?<!\w)" + body + tail
    return f"(?-i:{body})" if acronym else f"(?i:{body})"


def get_alternatives_pattern(expr: str) -> str:
    """Regex source for alternatives written ``a | b | c``, optionally in parentheses. Pure."""
    alts = [a for a in expr.strip().strip("()").split("|") if a.strip()]
    return "(?:" + "|".join(get_simple_pattern(a) for a in alts) + ")"


def get_term_regex(term: str) -> re.Pattern[str]:
    """Regex for a term as written in a list. Pure.

    Accepts a plain word or phrase; alternatives ``a | b``; and a proximity rule
    ``(a | b) near/N (c | d)``, true when one side appears within N words of the other in
    either order. Corpus counts use ``get_spec`` instead, which is much faster.
    """
    m = _NEAR.search(term)
    if m:
        left, right, n = term[: m.start()], term[m.end():], int(m.group(1))
        lp, rp = get_alternatives_pattern(left), get_alternatives_pattern(right)
        gap = r"(?:\W+\w+){0,%d}?\W+" % n
        return re.compile(f"{lp}{gap}{rp}|{rp}{gap}{lp}")
    return re.compile(get_alternatives_pattern(term))


def get_family_regex(terms: list[str]) -> re.Pattern[str]:
    """One alternation regex for many terms. Pure."""
    return re.compile("|".join(f"(?:{get_term_regex(t).pattern})" for t in terms))


def get_spec(terms: list[str]) -> dict[str, Any]:
    """Fast matching spec for many terms, used for corpus counts. Pure.

    Plain terms and alternatives go into one alternation. A proximity rule ``a near/N b`` is
    split into its two sides, and a passage matches it when both sides appear anywhere in the
    passage. Passages are at most 250 words, so this is a close stand-in for the N-word window,
    and it avoids the backtracking that made the exact window too slow over 2.1 million passages.
    """
    simple, pairs = [], []
    for t in terms:
        m = _NEAR.search(t)
        if m:
            pairs.append((get_alternatives_pattern(t[: m.start()]), get_alternatives_pattern(t[m.end():])))
        else:
            simple.append(get_alternatives_pattern(t))
    return {"simple": "|".join(simple), "pairs": pairs}


def get_term_hits(texts: pd.Series, terms: list[str]) -> pd.DataFrame:
    """Boolean frame (passage x term) of which terms match. Pure; can take minutes on the full table."""
    return pd.DataFrame({t: texts.str.contains(get_term_regex(t)) for t in terms}, index=texts.index)


def set_json(path: Path, obj: Any) -> None:
    """Write JSON atomically (temporary file then rename). Side effect: writes ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, suffix=".tmp") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)
    os.replace(f.name, path)


def get_commit() -> str:
    """Current git commit of this repository. Runs git."""
    return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()


def get_client(env_file: Path) -> Any:
    """OpenAI client with OPENAI_API_KEY read from ``env_file``. Never prints the key."""
    from openai import OpenAI

    key = ""
    for line in env_file.read_text().splitlines():
        if line.startswith("OPENAI_API_KEY="):
            key = line.split("=", 1)[1].strip().strip('"').strip("'")
    if not key:
        raise RuntimeError(f"OPENAI_API_KEY missing from {env_file.name}")
    return OpenAI(api_key=key)


def run_sample(args: argparse.Namespace) -> None:
    """Draw and store the sample. Side effects: reads data; writes the local sample and committed ids."""
    seed = get_seed(Path(args.seed_manifest), SEED_POSITION)
    passages = pd.read_parquet(get_data() / "case3_rebuild" / "table" / "passages.parquet",
                               columns=["id", "group", "term", "year", "route", "context", "text"])
    labels = pd.read_csv(args.labels)
    s = get_sample(passages, labels, seed)
    local = get_data() / "env_lexicon" / "pilot"
    local.mkdir(parents=True, exist_ok=True)
    s.to_json(local / "sample.jsonl", orient="records", lines=True, force_ascii=False)
    OUT.mkdir(parents=True, exist_ok=True)
    s.drop(columns=["context", "text"]).to_csv(OUT / "sample_ids.csv", index=False)
    print(s.groupby(["group", "kind"]).size().unstack(), "\nunmatched routes:", s.route.isin(UNMATCHED_ROUTES).sum())


def run_gpt(args: argparse.Namespace) -> None:
    """One GPT pass. Side effects: calls the OpenAI API; writes the raw reply locally and the list and record to OUT."""
    local = get_data() / "env_lexicon" / "pilot"
    if args.pass_kind == "knowledge":
        prompt = get_knowledge_prompt()
    else:
        prompt = get_backwards_prompt(pd.read_json(local / "sample.jsonl", lines=True))
    client = get_client(Path(args.env_file))
    t0 = time.time()
    r = client.chat.completions.create(
        model=args.model, reasoning_effort=args.effort, max_completion_tokens=100000,
        messages=[{"role": "user", "content": prompt}], response_format={"type": "json_object"},
    )
    content = r.choices[0].message.content or ""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    name = f"gpt_{args.pass_kind}_{args.model}_{args.effort}_{stamp}"
    (local / f"{name}.raw.json").write_text(content)
    parsed = json.loads(content)
    lst = TermList.model_validate(parsed)
    set_json(OUT / "lists" / f"{name}.json", lst.model_dump())
    u = r.usage
    set_json(OUT / "runs" / f"{name}.json", {
        "schema_version": "1.0", "pass": args.pass_kind, "model": args.model, "reported_model": r.model,
        "reasoning_effort": args.effort, "finish_reason": r.choices[0].finish_reason, "seconds": round(time.time() - t0, 1),
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "tokens": {"prompt": u.prompt_tokens, "completion": u.completion_tokens,
                   "reasoning": getattr(u.completion_tokens_details, "reasoning_tokens", 0)},
        "families": len(lst.families), "terms": sum(len(f.terms) for f in lst.families),
        "passages_answered": len(parsed.get("passages", [])), "code_commit": get_commit(),
        "finished_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    })
    print(name, "families", len(lst.families), "terms", sum(len(f.terms) for f in lst.families))


_TEXTS: list[str] = []


def set_texts(texts: list[str]) -> None:
    """Set the texts that worker processes search. Side effect: sets a module global."""
    global _TEXTS
    _TEXTS = texts


def get_matches(spec: dict[str, Any] | str) -> list[bool]:
    """Whether a spec (or a plain pattern) matches each text in the module's texts. Reads a module global."""
    if isinstance(spec, str):
        spec = {"simple": spec, "pairs": []}
    rx = re.compile(spec["simple"]) if spec["simple"] else None
    pairs = [(re.compile(a), re.compile(b)) for a, b in spec["pairs"]]
    out = []
    for t in _TEXTS:
        hit = bool(rx and rx.search(t))
        if not hit:
            hit = any(a.search(t) and b.search(t) for a, b in pairs)
        out.append(hit)
    return out


def get_match_frame(texts: pd.Series, patterns: dict[str, Any], workers: int) -> pd.DataFrame:
    """Boolean frame (passage x pattern) computed in parallel. Side effect: forks worker processes."""
    set_texts(texts.fillna("").tolist())
    with mp.get_context("fork").Pool(workers) as pool:
        cols = pool.map(get_matches, list(patterns.values()), chunksize=1)
    return pd.DataFrame(dict(zip(patterns.keys(), cols)), index=texts.index)


def get_lists(paths: list[Path]) -> dict[str, TermList]:
    """Read term lists by file stem. Reads files; raises on an invalid list."""
    return {p.stem: TermList.model_validate_json(p.read_text()) for p in paths}


def get_list_terms(lst: TermList) -> list[str]:
    """Unique terms of a list, in first-seen order. Pure."""
    seen: dict[str, None] = {}
    for f in lst.families:
        for t in f.terms:
            seen.setdefault(t.term.strip(), None)
    return list(seen)


def get_coverage(p: pd.DataFrame, hit_new: pd.Series) -> pd.DataFrame:
    """Coverage by source group, term and year. Pure.

    ``p`` needs group, term, year, kw (first-build keyword match) and route; ``hit_new`` is a
    boolean per passage. Output columns: passages; current_keyword (first-build list);
    current_candidates (any current route: keyword, wider list or next to a match);
    new_list; new_only (new list, no current route); union; each also as a share of passages.
    """
    cand = p.route != "no_route"
    d = pd.DataFrame({"group": p.group, "term": p.term, "year": p.year, "passages": 1,
                      "current_keyword": p.kw.astype(int), "current_candidates": cand.astype(int),
                      "new_list": hit_new.astype(int), "new_only": (hit_new & ~cand).astype(int),
                      "union": (hit_new | cand).astype(int)})
    out = pd.DataFrame(d.groupby(["group", "term", "year"], as_index=False).sum())
    cols = ["current_keyword", "current_candidates", "new_list", "new_only", "union"]
    shares = {f"share_{c}": (out[c] / out["passages"]).round(4) for c in cols}
    return out.assign(**shares)


def run_check(args: argparse.Namespace) -> None:
    """Count lists over the whole passage table. Side effects: reads data; writes committed counts to OUT/check/."""
    lists = get_lists([Path(x) for x in args.lists])
    p = pd.read_parquet(get_data() / "case3_rebuild" / "table" / "passages.parquet",
                        columns=["id", "group", "term", "year", "route", "kw", "text"])
    p = pd.DataFrame(p[p.group.isin(GROUPS)]).reset_index(drop=True)
    labels = pd.read_csv(args.labels)
    out = OUT / "check"
    out.mkdir(parents=True, exist_ok=True)
    fams = {(name, i): get_spec([t.term for t in f.terms])
            for name, lst in lists.items() for i, f in enumerate(lst.families)}
    fm = get_match_frame(p.text, {f"{k[0]}::{k[1]}": v for k, v in fams.items()}, args.workers)
    hits: dict[str, pd.Series] = {}
    fam_rows = []
    for name, lst in lists.items():
        any_hit = pd.Series(False, index=p.index)
        for i, f in enumerate(lst.families):
            h = pd.Series(fm[f"{name}::{i}"], dtype=bool)
            any_hit |= h
            fam_rows.append({"list": name, "family": f.family, "polarity": f.polarity, "subtopic": f.subtopic,
                             "terms": len(f.terms), "passages_matched": int(h.sum()),
                             "matched_no_current_route": int((h & (p.route == "no_route")).sum())})
        hits[name] = any_hit
        print(name, "matched", int(any_hit.sum()), flush=True)
    union = pd.Series(False, index=p.index)
    for h in hits.values():
        union |= h
    pd.DataFrame(fam_rows).to_csv(out / "families.csv", index=False)
    cov = get_coverage(p, union)
    cov.to_csv(out / "coverage_by_group_term_year.csv", index=False)
    counts = pd.DataFrame(cov[["group", "term", "passages", "current_keyword", "current_candidates", "new_list", "new_only", "union"]])
    by_term = pd.DataFrame(counts.groupby(["group", "term"], as_index=False).sum())
    by_term.to_csv(out / "coverage_by_group_term.csv", index=False)
    # Lists against each other: passages each finds that the others do not.
    pair = []
    for a in hits:
        others = pd.Series(False, index=p.index)
        for b in hits:
            if b != a:
                others |= hits[b]
        pair.append({"list": a, "matched": int(hits[a].sum()), "only_this_list": int((hits[a] & ~others).sum()),
                     "only_this_list_no_current_route": int((hits[a] & ~others & (p.route == "no_route")).sum())})
    pd.DataFrame(pair).to_csv(out / "lists_against_each_other.csv", index=False)
    # How often new-only hits are on subject: labelled no-route passages were a random draw of
    # that route, so among them the share labelled climate, other environment or energy is a fair
    # estimate for new-only hits (under the current label rule, which is narrower than the new one).
    lab = labels.set_index("id")
    nr = pd.DataFrame(p[(p.route == "no_route") & p.id.isin(lab.index)])
    nr = nr.assign(hit=union.loc[nr.index], env=lab.loc[nr.id, "climate"].values | lab.loc[nr.id, "other_environment"].values,
                   energy=lab.loc[nr.id, "energy_only"].values)
    prec = pd.DataFrame(nr.groupby(["group", "hit"]).agg(labelled=("id", "size"), environmental=("env", "sum"), energy_only=("energy", "sum")).reset_index())
    prec = prec.assign(share_environmental=(prec["environmental"] / prec["labelled"]).round(4))
    prec.to_csv(out / "no_route_labelled_by_hit.csv", index=False)
    # Per-term counts on a fixed random eighth of passages (for review of noisy terms).
    seed = get_seed(Path(args.seed_manifest), SEED_POSITION)
    eighth = pd.DataFrame(p[get_salted_order(p.id, seed).str[:1].isin(list("0123456789abcdef")[:2])])
    keys = [(name, f.family, t.term) for name, lst in lists.items() for f in lst.families for t in f.terms]
    tm = get_match_frame(eighth.text, {f"{i}": get_spec([k[2]]) for i, k in enumerate(keys)}, args.workers)
    nr8 = eighth.route == "no_route"
    term_rows = []
    for i, k in enumerate(keys):
        h = pd.Series(tm[f"{i}"], dtype=bool)
        term_rows.append({"list": k[0], "family": k[1], "term": k[2], "sample_hits": int(h.sum()),
                          "sample_hits_no_current_route": int((h & nr8).sum())})
    pd.DataFrame(term_rows).to_csv(out / "terms_in_eighth_sample.csv", index=False)
    set_json(out / "record.json", {"lists": {k: hashlib.sha256((OUT / "lists" / f"{k}.json").read_bytes()).hexdigest() if (OUT / "lists" / f"{k}.json").exists() else None for k in lists},
                                   "passages": len(p), "term_sample": len(eighth), "term_sample_rule": "salted hash first hex digit 0 or 1 (one eighth)",
                                   "seed_position": SEED_POSITION, "proximity_rules": "counted as both sides in the same passage",
                                   "code_commit": get_commit(),
                                   "finished_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")})


def run_screen(args: argparse.Namespace) -> None:
    """Screen each term against existing labels, then recount coverage with the specific terms only.

    For every term, among labelled passages it matches: how many there are and the share labelled
    on subject (climate, other environment or energy) under the current label rule. Labelled
    passages over-represent keyword matches, so the share is a screen for noisy terms, not a
    precision estimate. A term is "specific" when at least half of its labelled matches are on
    subject and it has at least 20 labelled matches; others are "broad" or "too rare to judge".
    The cut is descriptive, to show how much coverage depends on broad terms; it decides nothing.
    Side effects: reads data; writes OUT/check/term_screen.csv and coverage_specific_*.csv.
    """
    lists = get_lists([Path(x) for x in args.lists])
    p = pd.read_parquet(get_data() / "case3_rebuild" / "table" / "passages.parquet",
                        columns=["id", "group", "term", "year", "route", "kw", "text"])
    p = pd.DataFrame(p[p.group.isin(GROUPS)]).reset_index(drop=True)
    lab = pd.read_csv(args.labels)
    lab = lab.assign(on_subject=lab.climate | lab.other_environment | lab.energy_only)
    lp = pd.DataFrame(p.merge(lab[["id", "on_subject", "climate", "other_environment"]], on="id"))
    keys = list(dict.fromkeys((name, t.term) for name, lst in lists.items() for f in lst.families for t in f.terms))
    terms = list(dict.fromkeys(k[1] for k in keys))
    tm = get_match_frame(lp.text, {f"{i}": get_spec([t]) for i, t in enumerate(terms)}, args.workers)
    rows = []
    for i, t in enumerate(terms):
        h = pd.Series(tm[f"{i}"], dtype=bool)
        n = int(h.sum())
        share = float(lp.on_subject[h].mean()) if n else float("nan")
        kind = "too_rare" if n < 20 else ("specific" if share >= 0.5 else "broad")
        rows.append({"term": t, "labelled_matches": n, "share_on_subject": round(share, 4) if n else None,
                     "share_environmental": round(float((lp.climate | lp.other_environment)[h].mean()), 4) if n else None,
                     "screen": kind, "lists": ";".join(sorted({k[0] for k in keys if k[1] == t}))})
    sc = pd.DataFrame(rows)
    out = OUT / "check"
    sc.to_csv(out / "term_screen.csv", index=False)
    keep = sc[sc.screen != "broad"].term.tolist()
    hit = pd.Series(get_match_frame(p.text, {"specific": get_spec(keep)}, 1)["specific"], dtype=bool)
    cov = get_coverage(p, hit)
    cov.to_csv(out / "coverage_specific_by_group_term_year.csv", index=False)
    counts = pd.DataFrame(cov[["group", "term", "passages", "current_keyword", "current_candidates", "new_list", "new_only", "union"]])
    pd.DataFrame(counts.groupby(["group", "term"], as_index=False).sum()).to_csv(out / "coverage_specific_by_group_term.csv", index=False)
    print(sc.screen.value_counts().to_dict(), "specific-or-rare terms", len(keep))


def main() -> None:
    """Command line entry point."""
    p = argparse.ArgumentParser(description="Pilot for building the environmental vocabulary list.")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("sample")
    a.add_argument("--labels", required=True)
    a.add_argument("--seed-manifest", required=True)
    b = sub.add_parser("gpt")
    b.add_argument("pass_kind", choices=["knowledge", "backwards"])
    b.add_argument("--model", default="gpt-6.2-sol")
    b.add_argument("--effort", default="high")
    b.add_argument("--env-file", default=str(Path.home() / "Developer" / "REAP-research" / ".env"))
    c = sub.add_parser("check")
    c.add_argument("lists", nargs="+")
    c.add_argument("--labels", required=True)
    c.add_argument("--seed-manifest", required=True)
    c.add_argument("--workers", type=int, default=8)
    e = sub.add_parser("screen")
    e.add_argument("lists", nargs="+")
    e.add_argument("--labels", required=True)
    e.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    {"sample": run_sample, "gpt": run_gpt, "check": run_check, "screen": run_screen}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
