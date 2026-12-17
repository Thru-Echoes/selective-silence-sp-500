"""Blind GPT idea passes and their samples. EXPLORATORY.

Two disjoint explore-side samples (A, B) of 14 passages per corner, with four
same-company call/report pairs each, ordered by salted hashes whose salts
come from the rr-analysis-v1 seed manifest. Six blind lens passes (three
lenses x two samples), two adversarial critics that see every lens report and
Claude's sealed idea list, and one consensus pass. The prompt constants below
are the ones the recorded passes used.

Exports: prompt constants, ``get_sample``, ``get_sample_markdown``,
``get_pass_jobs``, ``run_pass``, ``get_client``, ``PassLog``.
"""

from __future__ import annotations

import hashlib
import re
import time
from pathlib import Path
from typing import Any

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from source_combinations.probes import get_group, get_hash

PER_CORNER = 14
PAIRS = 4
MAX_WORDS = 220

MODEL = "gpt-6.2-sol"

SYSTEM = (
    "You are an independent senior research advisor. You are opinionated, concrete and "
    "specific; you do not hedge. Write plain markdown. Never use em dashes or emoji."
)

LENSES = {
    "genre": (
        "Your lens: genre, register and discourse. You think like a computational linguist and "
        "discourse analyst: register variation, genre theory, intertextuality, reported speech, "
        "dialogue structure, stance and hedging, and how institutional texts quote and "
        "recontextualize each other."
    ),
    "policy": (
        "Your lens: political economy and environmental policy. You think like a scholar of "
        "business-government relations, regulation and corporate disclosure: policy "
        "instruments, compliance, signalling to investors, how firms translate federal action "
        "into cost, risk and opportunity, and how presidents talk to and about industry."
    ),
    "human": (
        "Your lens: human-in-the-loop qualitative and mixed-methods design. You think like a "
        "methodologist: grounded theory, abductive coding, card sorts, adjudication, linking "
        "documents into case files, what a careful human reader can judge that embeddings and "
        "keyword rules cannot, and how to make such judgments reliable and auditable with one "
        "or two coders."
    ),
}

LENS_TASK = """Using the brief and the sample, do the following.

1. **Patterns in the sample** (6 to 10): what you see across the four corners, including things the probes may not show. Cite sample ids.
2. **Ideas** (10 to 14): ways to combine the written and spoken sources, merged into one corpus or kept as sibling datasets or arranged some other way, that would yield more interesting or fuzzier clusters. For each idea give: a short name; the arrangement (merged, sibling, other); which data it uses; the human reasoning steps, if any, and roughly how many hours they would take one or two coders; what clusters you expect and why they would be fuzzier or more interesting than the current ones; which sample ids suggest it; the smallest pilot that would tell us whether it works, and what to measure; the strongest objection.
3. **Two or three wild ideas** that break the frame of the project.
4. **Your top five**, ranked, one line each on why.

Think beyond the obvious. Do not re-propose what the brief says failed (rewriting, linear transformations, temporal co-movement) unless you explain concretely why your version is different. Respect the rules in section 2 of the brief. Quote at most eight words from any passage."""

CRITICS = {
    "validity": (
        "Your attack angle: validity and inference. Assume the ideas are wrong or would "
        "mislead. Look for confounds (owner, genre, time, company composition, document length, "
        "PDF extraction artifacts, an energy-heavy company sample), circularity (for example, "
        "subtracting corner means forces mixing; labels defined from the same text they are "
        "scored on), reserve leakage, and what a hostile reviewer of a methods chapter would "
        "say. Decide whether each idea could ever produce defensible evidence, and under what "
        "design."
    ),
    "payoff": (
        "Your attack angle: payoff, novelty and feasibility. Assume most ideas are trivial, "
        "already tried (see section 3 of the brief), infeasible for one or two coders with the "
        "data on hand, or interesting only in the abstract. Ask whether 'fuzzier clusters' is "
        "a coherent goal or an artifact of preprocessing. For each idea, judge novelty against "
        "what was tried, cost in coder hours and compute, the realistic best outcome, and "
        "whether that outcome would interest a reader of a methods chapter or environmental "
        "social scientists."
    ),
}

CRITIC_TASK = """You receive the brief, both samples, six independent advisor reports (three lenses, each run separately on sample A and on sample B; none saw the others) and the idea list of the researcher's AI assistant (Claude), written and hashed before the advisors ran.

1. Start with a table that groups the ideas from all seven sources into distinct idea groups and lists which sources proposed each (genre-A, genre-B, policy-A, policy-B, human-A, human-B, Claude), so independent recurrence is visible.
2. Attack each idea group from your angle. Be specific; cite sample ids or brief sections where they matter.
3. Check the patterns the advisors claim to see in the samples: name any that the cited passages do not support.
4. End with the five idea groups that survive best, each with the design changes it needs to survive.

Quote at most eight words from any passage."""

CONSENSUS_TASK = """You receive everything: the brief, both samples, six independent advisor reports, Claude's sealed idea list, and two adversarial critiques (validity; payoff and feasibility). Produce:

1. **Recurrence table**: idea groups, which of the seven idea sources proposed each, and each critic's verdict (survives, survives with changes, drop).
2. **The eight best idea groups**, ranked. For each: the consolidated design; merged or sibling or other; human steps and rough hours; the first pilot (smallest concrete version, what to measure, and what result would kill the idea); the main risk and its mitigation.
3. **Drop list**: ideas to drop, one line each on why.
4. **Patterns already visible**: up to five patterns in the data that the evidence supports, with the sources that support them, and any claimed pattern that does not hold up.
5. **Two-week plan** for one or two coders: the order of work, with what is done by people, by GPT, and by code.

Be decisive. Quote at most eight words from any passage."""


class PassLog(BaseModel):
    """Call record of one GPT pass attempt (no prompt or key)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(..., description="Pass name, e.g. lens_genre_A.")
    attempt: int = Field(..., description="1, or 2 for the retry on empty content.")
    model_requested: str = Field(..., description="Model id sent.")
    model_reported: str = Field(..., description="Model id the API reported.")
    response_id: str = Field(..., description="API response id.")
    reasoning_effort: str = Field(..., description="Reasoning effort sent.")
    max_completion_tokens: int = Field(..., description="Completion budget sent.")
    finish_reason: str | None = Field(..., description="API finish reason.")
    prompt_tokens: int | None = Field(..., description="Prompt tokens reported.")
    completion_tokens: int | None = Field(..., description="Completion tokens reported.")
    reasoning_tokens: int | None = Field(..., description="Hidden reasoning tokens reported.")
    seconds: float = Field(..., description="Wall time of the call.")
    content_chars: int = Field(..., description="Characters of returned content.")
    prompt_sha256: str = Field(..., description="SHA-256 of system + user prompt text.")


def _get_spread(sub: pd.DataFrame, keys: list[str], n: int) -> pd.DataFrame:
    """Round-robin over ``keys`` strata in hash order, one passage per document. Pure."""
    sub = sub.sort_values(by="h").drop_duplicates("group")
    sub = sub.assign(rk=sub.groupby(keys).cumcount()).sort_values(by=["rk", "h"])
    return sub.head(n)


def get_sample(df: pd.DataFrame, salt: str, used_groups: set[str]) -> pd.DataFrame:
    """One sample: PER_CORNER passages per corner (at least 50 words), PAIRS same-company pairs. Pure.

    Pair companies are the first PAIRS companies with both calls and reports in
    salted-hash order; each gives one call and one report passage. Documents in
    ``used_groups`` are excluded, so a second sample is disjoint from the first.
    """
    df = df.assign(group=df["id"].map(get_group))
    df = pd.DataFrame(df.loc[~df["group"].isin(sorted(used_groups)) & (df["n_words"] >= 50)])
    df = df.assign(h=df["id"].map(lambda s: get_hash(salt, s)))
    both = set(df[df["corner"] == "CS"]["owner"]) & set(df[df["corner"] == "CW"]["owner"])
    pair_cos = sorted(both, key=lambda o: get_hash(salt, o))[:PAIRS]
    parts = [
        pd.DataFrame(df.loc[(df["corner"] == c) & (df["owner"] == co)]).sort_values(by="h").head(1)
        for co in pair_cos
        for c in ("CS", "CW")
    ]
    taken = set(pd.concat(parts)["id"])
    rest = pd.DataFrame(df.loc[~df["id"].isin(sorted(taken)) & ~df["owner"].isin(pair_cos)])
    parts.append(_get_spread(pd.DataFrame(rest.loc[rest["corner"] == "PS"]), ["term", "genre"], PER_CORNER))
    parts.append(_get_spread(pd.DataFrame(rest.loc[rest["corner"] == "PW"]), ["genre", "term"], PER_CORNER))
    parts.append(_get_spread(pd.DataFrame(rest.loc[rest["corner"] == "CS"]), ["stratum", "owner"], PER_CORNER - PAIRS))
    parts.append(_get_spread(pd.DataFrame(rest.loc[rest["corner"] == "CW"]), ["owner", "term"], PER_CORNER - PAIRS))
    s = pd.concat(parts, ignore_index=True)
    return s.assign(pair=s["owner"].isin(pair_cos) & s["corner"].isin(["CS", "CW"]))


def _get_trimmed(text: str) -> str:
    """Text cut to MAX_WORDS words. Pure."""
    w = text.split()
    return " ".join(w[:MAX_WORDS]) + (" [...]" if len(w) > MAX_WORDS else "")


def get_sample_markdown(s: pd.DataFrame, label: str) -> tuple[str, list[dict[str, str]]]:
    """Markdown listing of a sample (text included) and its sample-id to passage-id map. Pure."""
    order = {"PS": 0, "PW": 1, "CS": 2, "CW": 3}
    s = s.assign(o=s["corner"].map(lambda c: order[c])).sort_values(by=["o", "pair", "year"], ascending=[True, False, True])
    lines, ids = [f"## Sample {label}", ""], []
    counter = {c: 0 for c in order}
    for r in s.to_dict(orient="records"):
        counter[r["corner"]] += 1
        sid = f"{label}-{r['corner']}-{counter[r['corner']]:02d}"
        ids.append({"sample_id": sid, "passage_id": r["id"], "corner": r["corner"]})
        meta = [f"corner {r['corner']}", f"genre {r['genre']}"]
        if r["corner"] in ("CS", "CW"):
            meta.append(f"company {r['owner']}")
        if r["corner"] == "CS":
            meta.append(f"turn {r['stratum']}")
        meta.append(f"date {r['date']}" if r["date"] else f"report year {r['year']}")
        term = r["term"]
        if r["corner"] == "PS" and r["date"] and r["date"] < "2013-01-20":
            term = "before_window (Obama first term)"
        meta.append(f"term {term}")
        if r["title"]:
            meta.append(f"title: {r['title'][:140]}")
        if r["pair"]:
            meta.append("same-company pair")
        lines += [f"**{sid}** ({'; '.join(meta)})", "", _get_trimmed(r["text"]), ""]
    return "\n".join(lines), ids


def get_pass_jobs(
    phase: str, brief: str, samples: dict[str, str], reports: dict[str, str], claude: str, seal: str,
    critiques: dict[str, str],
) -> list[tuple[str, str, int]]:
    """(name, user prompt, completion budget) for each pass of a phase. Pure.

    ``reports`` maps 'genre-A' style keys to lens outputs; ``critiques`` maps
    critic names to outputs. Phases: lenses, critics, consensus.
    """
    if phase == "lenses":
        return [
            (f"lens_{lens}_{s}", f"{brief}\n\n---\n\n{samples[s]}\n\n---\n\n{desc}\n\n{LENS_TASK}", 32000)
            for lens, desc in LENSES.items()
            for s in ("A", "B")
        ]
    joined = "\n\n".join(
        f"=== Advisor report {lens}-{s} ===\n\n{reports[f'{lens}-{s}']}" for lens in LENSES for s in ("A", "B")
    )
    base = (
        f"{brief}\n\n---\n\n{samples['A']}\n\n---\n\n{samples['B']}\n\n---\n\n{joined}\n\n"
        f"=== Claude's idea list (sha256 {seal}) ===\n\n{claude}"
    )
    if phase == "critics":
        return [
            (f"critic_{name}", f"{base}\n\n---\n\n{angle}\n\n{CRITIC_TASK}", 40000) for name, angle in CRITICS.items()
        ]
    if phase == "consensus":
        crit = "\n\n".join(f"=== Critique: {n} ===\n\n{critiques[n]}" for n in CRITICS)
        return [("consensus", f"{base}\n\n{crit}\n\n---\n\n{CONSENSUS_TASK}", 48000)]
    raise ValueError(f"unknown phase {phase!r}")


def get_client(env_file: Path) -> Any:
    """OpenAI client with OPENAI_API_KEY from ``env_file``. Reads a file; never prints the key.

    Raises RuntimeError when the key is missing.
    """
    from openai import OpenAI

    key = ""
    for line in env_file.read_text().splitlines():
        if line.startswith("OPENAI_API_KEY="):
            key = line.split("=", 1)[1].strip().strip('"').strip("'")
    if not key:
        raise RuntimeError(f"OPENAI_API_KEY missing from {env_file.name}")
    return OpenAI(api_key=key)


def run_pass(client: Any, name: str, user: str, out: Path, budget: int, system: str = SYSTEM) -> list[PassLog]:
    """One pass, with one retry at medium effort on empty content. Side effects: API call, writes
    ``out/<name>.md`` (when content came back) and ``out/<name>.json``. Skips when the .md exists.
    ``system`` is the system prompt (the advisor prompt ``SYSTEM`` unless given)."""
    md = out / f"{name}.md"
    if md.exists():
        return []
    digest = hashlib.sha256((system + "\n" + user).encode()).hexdigest()
    logs: list[PassLog] = []
    for attempt, (effort, b) in enumerate([("high", budget), ("medium", budget + 16000)], start=1):
        t0 = time.time()
        r = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            max_completion_tokens=b,
            reasoning_effort=effort,
        )
        content = r.choices[0].message.content or ""
        u = r.usage
        details = getattr(u, "completion_tokens_details", None)
        logs.append(
            PassLog(
                name=name,
                attempt=attempt,
                model_requested=MODEL,
                model_reported=r.model,
                response_id=r.id,
                reasoning_effort=effort,
                max_completion_tokens=b,
                finish_reason=r.choices[0].finish_reason,
                prompt_tokens=u.prompt_tokens if u else None,
                completion_tokens=u.completion_tokens if u else None,
                reasoning_tokens=getattr(details, "reasoning_tokens", None) if details else None,
                seconds=round(time.time() - t0, 1),
                content_chars=len(content),
                prompt_sha256=digest,
            )
        )
        if content.strip():
            md.write_text(content)
            break
    (out / f"{name}.json").write_text("[\n" + ",\n".join(x.model_dump_json(indent=1) for x in logs) + "\n]\n")
    return logs


_QUOTE = re.compile(r"[\"“]([^\"”]{1,400})[\"”]")


def get_long_quotes(text: str, max_words: int = 8) -> list[str]:
    """Quoted spans in ``text`` longer than ``max_words`` words (a check on the quoting rule). Pure."""
    return [q for q in _QUOTE.findall(text) if len(q.split()) > max_words]
