# ruff: noqa: E501  (prompt strings)
"""Preprocessing review of the call pilot's REAP input: a profile, a sample, and review passes.

Before the REAP smoke test, model passes read a profile of the candidate input
(explore-side presidential spoken passages and the pilot companies' parsed
call passages), a sample of passages, and short raw excerpts of each call
dataset, and propose preprocessing steps with evidence, risks and a test for
each. The profile is computed here in code: passage lengths, length in
tokens under each candidate encoder and the share each would cut short,
how often non-content patterns occur (operator lines, safe-harbor language,
stage markers, fillers and so on), how much text is repeated across
documents, and the density of numbers and capitalized names. The profile
holds counts only; passage text and repeated word runs go to the packet,
which is kept outside the repository.

Exports: ``PATTERNS``, ``LENSES``, ``ATTACK_ANGLES``, ``REVIEW_SYSTEM``,
``ADVERSARIAL_SYSTEM``, ``get_passage_features``, ``get_token_counts``,
``get_repeat_table``, ``get_profile``, ``get_review_sample``,
``get_excerpt``, ``get_brief``, ``get_analyst_format``,
``get_adversarial_format``, ``get_confirmation_format``,
``get_analyst_prompt``, ``get_adversarial_prompt``, ``run_review_pass``.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from label_discovery.codebooks import get_usage
from label_discovery.passages import get_normalized_words, get_word_ngrams
from label_exploration.passages import get_reserve_value

# Non-content patterns counted per passage (presence, case-insensitive unless noted).
PATTERNS: dict[str, str] = {
    "operator": r"\boperator\b",
    "safe_harbor": r"forward[- ]looking statements?|safe harbor|non-gaap|risk factors|actual results (?:may|could) differ",
    "call_logistics": r"next question|question[- ]and[- ]answer session|press star|star[- ]one|line is open|this call is being recorded|webcast|replay",
    "analyst_pleasantry": r"thanks? (?:you )?for taking my questions?|congrat(?:ulation)?s|nice quarter|great quarter|my (?:first|follow[- ]up) question",
    "opening_thanks": r"^\W*(?:thank you|thanks|good (?:morning|afternoon|evening))\b",
    "stage_marker": r"\((?:applause|laughter|cheers|booing|inaudible|crosstalk)[^)]*\)|\[(?:applause|laughter|cheers|inaudible|indiscernible|crosstalk|unintelligible)[^\]]*\]",
    "inaudible": r"inaudible|indiscernible|unintelligible|crosstalk",
    "filler": r"\b(?:um+|uh+|er|ah)\b",
    "speaker_label": r"(?:^|\n)\s*(?:THE PRESIDENT|Q|AUDIENCE MEMBER|PARTICIPANT|MR\. [A-Z]+|MS\. [A-Z]+)\s*[:.]",
    "time_stamp": r"\b\d{1,2}:\d{2}\s*[AP]\.?\s?M\.?|\bEND\b\s+\d",
    "url": r"https?://|www\.",
}
_COMPILED = {
    k: re.compile(v, re.MULTILINE if k == "speaker_label" else re.IGNORECASE | re.MULTILINE)
    for k, v in PATTERNS.items()
}
_NUMBER_RE = re.compile(r"^[($]*-?\d[\d,.]*%?[)]?$|^\d+(?:st|nd|rd|th)$", re.IGNORECASE)
_MONEY_RE = re.compile(
    r"\$|\bbasis points?\b|\bbps\b|\bmillion\b|\bbillion\b|\bpercent\b|%", re.IGNORECASE
)
_FIRST_PLURAL = {"we", "our", "us", "ours", "we're", "we've", "we'll"}
_SENTENCE_END = re.compile(r"[.!?][\"'”’)]*$")


def get_passage_features(text: str, aliases: tuple[str, ...] = ()) -> dict[str, Any]:
    """Counts that describe one passage. Pure.

    Inputs: the passage text and the names its company uses (empty for
    presidential passages). Output: words, characters, presence (0 or 1) of
    each pattern in ``PATTERNS``, shares of words that are numbers, money
    terms, first-person plural pronouns, or capitalized words not at the
    start of a sentence, question marks, and whether the company is named.
    """
    words = text.split()
    n = len(words) or 1
    caps, prev_end = 0, True
    for w in words:
        core = w.strip("\"'“”‘’()[]")
        if core[:1].isupper() and not prev_end and core.lower() not in ("i", "i'm", "i've", "i'll"):
            caps += 1
        prev_end = bool(_SENTENCE_END.search(w))
    low = text.lower()
    out: dict[str, Any] = {
        "n_words": len(words),
        "n_chars": len(text),
        **{f"has_{k}": int(bool(rx.search(text))) for k, rx in _COMPILED.items()},
        "number_share": round(sum(bool(_NUMBER_RE.match(w.strip(".,;:"))) for w in words) / n, 4),
        "money_terms": len(_MONEY_RE.findall(text)),
        "first_plural_share": round(
            sum(w.lower().strip(".,;:!?\"'") in _FIRST_PLURAL for w in words) / n, 4
        ),
        "capitalized_share": round(caps / n, 4),
        "question_marks": text.count("?"),
        "names_own_company": int(any(re.search(rf"\b{re.escape(a)}\b", low) for a in aliases)),
    }
    return out


def get_token_counts(
    texts: list[str], tokenize: Callable[[list[str]], list[int]], prefix: str
) -> list[int]:
    """Tokens per text under one encoder's tokenizer, with its prefix. Pure given ``tokenize``.

    ``tokenize`` maps texts to token counts including special tokens.
    """
    return tokenize([prefix + t for t in texts])


def get_repeat_table(
    passages: pd.DataFrame, n: int = 8, min_parents: int = 3
) -> tuple[pd.Series, list[tuple[str, int]]]:
    """Which passages share a word run with other documents, and the most widespread runs. Pure.

    Inputs: passages with ``passage_id``, ``parent`` (document or call event)
    and ``text``. A word run of ``n`` normalized words is widespread when it
    occurs in at least ``min_parents`` parents. Output: per passage, the
    number of distinct other parents it shares any run with (indexed by
    passage_id), and the 40 most widespread runs with their parent counts.
    """
    grams = {
        pid: get_word_ngrams(get_normalized_words(t), n)
        for pid, t in zip(passages["passage_id"], passages["text"])
    }
    parents_of: dict[tuple[str, ...], set[str]] = defaultdict(set)
    for pid, parent in zip(passages["passage_id"], passages["parent"]):
        for g in grams[pid]:
            parents_of[g].add(str(parent))
    shared = {}
    for pid, parent in zip(passages["passage_id"], passages["parent"]):
        others: set[str] = set()
        for g in grams[pid]:
            ps = parents_of[g]
            if len(ps) > 1:
                others |= ps
        others.discard(str(parent))
        shared[pid] = len(others)
    top = sorted(
        ((" ".join(g), len(p)) for g, p in parents_of.items() if len(p) >= min_parents),
        key=lambda x: (-x[1], x[0]),
    )[:40]
    return pd.Series(shared, name="other_parents_shared"), top


def _mean(values: Any) -> float:
    """Mean of numbers or booleans. Pure."""
    arr = np.asarray(values, dtype=float)
    return float(arr.mean()) if arr.size else 0.0


def _quantiles(s: Any) -> dict[str, float]:
    levels = (5, 25, 50, 75, 95)
    q = pd.Series(s).quantile([x / 100 for x in levels])
    return {f"p{x}": round(float(v), 1) for x, v in zip(levels, q.tolist())}


def get_profile(
    df: pd.DataFrame, group_cols: list[str], token_cols: dict[str, int]
) -> dict[str, Any]:
    """Summary of passage features per group. Pure.

    Inputs: one row per passage with the columns of ``get_passage_features``,
    ``other_parents_shared``, one token-count column per encoder (name ->
    that encoder's maximum length), and the grouping columns. Output: per
    group, passage count, word-length quantiles, share under 40 words,
    token quantiles and the share each encoder would cut short, the share of
    passages with each pattern, mean shares of numbers, first-person plural
    and capitalized words, and the share of passages sharing an 8-word run
    with at least 1 and at least 3 other documents.
    """
    out: dict[str, Any] = {}
    for key, g in df.groupby(group_cols, sort=True):
        name = "|".join(str(k) for k in (key if isinstance(key, tuple) else (key,)))
        row: dict[str, Any] = {
            "n_passages": len(g),
            "n_parents": len(set(g["parent"])),
            "words": _quantiles(g["n_words"]),
            "share_under_40_words": round(_mean(g["n_words"] < 40), 4),
            "tokens": {
                enc: {
                    **_quantiles(g[col]),
                    "max_length": mx,
                    "share_truncated": round(_mean(g[col] > mx), 4),
                }
                for col, (enc, mx) in ((f"tokens__{e}", (e, m)) for e, m in token_cols.items())
            },
            "share_with_pattern": {k: round(_mean(g[f"has_{k}"]), 4) for k in PATTERNS},
            "mean_number_share": round(_mean(g["number_share"]), 4),
            "mean_money_terms": round(_mean(g["money_terms"]), 3),
            "mean_first_plural_share": round(_mean(g["first_plural_share"]), 4),
            "mean_capitalized_share": round(_mean(g["capitalized_share"]), 4),
            "share_with_question_mark": round(_mean(g["question_marks"] > 0), 4),
            "share_naming_own_company": round(_mean(g["names_own_company"]), 4),
            "share_repeat_1plus_other_docs": round(_mean(g["other_parents_shared"] >= 1), 4),
            "share_repeat_3plus_other_docs": round(_mean(g["other_parents_shared"] >= 3), 4),
        }
        out[name] = row
    return out


def get_review_sample(
    df: pd.DataFrame, quotas: dict[tuple[str, str], int], salt: str, max_per_parent: int = 2
) -> pd.DataFrame:
    """A stratified sample in salted-hash order. Pure.

    Inputs: passages with ``passage_id``, ``source``, ``stratum``, ``parent``;
    quotas per (source, stratum). Inside each stratum passages are taken in
    salted-hash order, at most ``max_per_parent`` per parent.

    Raises
    ------
    ValueError : If a quota cannot be met.
    """
    taken = []
    for (source, stratum), n in quotas.items():
        pool = df.loc[(df["source"] == source) & (df["stratum"] == stratum)].copy()
        pool["order"] = [get_reserve_value(salt, p) for p in pool["passage_id"]]
        per: dict[str, int] = defaultdict(int)
        got = []
        for pid, parent in zip(
            pool.sort_values("order")["passage_id"], pool.sort_values("order")["parent"]
        ):
            if per[parent] >= max_per_parent:
                continue
            per[parent] += 1
            got.append(pid)
            if len(got) == n:
                break
        if len(got) < n:
            raise ValueError(f"quota not met for {source} {stratum}: {len(got)} of {n}")
        taken += got
    return pd.DataFrame(df.loc[df["passage_id"].isin(taken)])


def get_excerpt(
    text: str, head: int = 2500, middle: int = 1500, tail: int = 1500
) -> dict[str, Any]:
    """The opening, a middle stretch and the end of a raw transcript. Pure."""
    n = len(text)
    mid = max(0, n // 2 - middle // 2)
    return {
        "n_chars": n,
        "head": text[:head],
        "middle": text[mid : mid + middle] if n > head + tail else "",
        "tail": text[-tail:] if n > head else "",
    }


REVIEW_SYSTEM = (
    "You are an independent senior methods advisor for computational text analysis. You are "
    "opinionated and concrete: every proposal is an exact, auditable rule, backed by evidence "
    "from the material you were given, with a way to test it. You say plainly when something "
    "is not needed. No hedging, no em dashes, no emoji."
)

ADVERSARIAL_SYSTEM = (
    "You are an adversarial reviewer. Assume the proposals in front of you are wrong, harmful or "
    "unnecessary, and try to prove it from the material: show where a rule removes real content, "
    "manufactures or erases the effect the study measures, treats the two sources unequally, or "
    "rests on evidence that does not hold. Steelman the opposite, then say plainly what survives. "
    "No hedging, no em dashes, no emoji."
)

LENSES: dict[str, str] = {
    "noise": (
        "Your lens: text that is not content. Find transcript machinery and boilerplate in both "
        "sources (operator and call logistics, safe-harbor language, greetings and thanks, "
        "analyst pleasantries, stage markers, speaker labels, time stamps, fillers, web "
        "metadata and participant lists in the raw transcripts, ceremonial openings, fragments, "
        "and templates repeated across documents). For each, say whether to strip it from a "
        "passage, drop the passage, or leave it, with an exact rule, and estimate from the "
        "profile how many passages it touches."
    ),
    "geometry": (
        "Your lens: signal other than subject matter that is likely to drive the embedding "
        "geometry and the clusters (company, product, analyst firm and person names, numbers "
        "and financial language, register and pronouns, passage length and fragments, call "
        "section, transcript provider and formatting, repeated templates). Use the neighbour "
        "diagnostics to say which of these each measured encoder setup lets dominate. Say "
        "which are confounds to remove and which are part of what the study should see, and "
        "whether the chunking rule fits."
    ),
    "validity": (
        "Your lens: what the three experiments claim, and which changes would erase or "
        "manufacture the effects they measure (the difference between corporate and "
        "presidential language on a joint map, placement of later passages over time, and the "
        "filter's rejection of call passages against a presidential reference). Say what must "
        "be held identical across the two sources and across call datasets, which changes may "
        "be defaults and which only named variants, what selection effects the keyword match, "
        "the chunking rule and the per-document cap create, and what each preprocessing step "
        "must record so a reader can audit it."
    ),
    "encoder": (
        "Your lens: the encoder and its input format. Compare the measured encoder setups on "
        "the neighbour diagnostics and the profile: which signal each lets dominate (source, "
        "company, call section, term), how far they agree with one another, and what the topic "
        "instruction changes. Weigh reproducibility (an API model can change or be retired "
        "without notice; open weights can be pinned to a revision), cost at the full corpus, "
        "and fit to REAP (dense pairwise distances over many UMAP seeds). Say which setup "
        "should be the main encoder and which the sensitivity check, the exact input format, "
        "whether any other encoder is worth measuring and why, and the criteria, fixed before "
        "any REAP run, that would confirm or overturn the choice."
    ),
}

ATTACK_ANGLES: dict[str, str] = {
    "over_cleaning": (
        "Your angle of attack: over-cleaning and unequal treatment. Find every rule that "
        "removes real content, is applied to one source or one call dataset but not the other, "
        "or would erase or manufacture the difference between corporate and presidential "
        "language."
    ),
    "under_cleaning": (
        "Your angle of attack: what still contaminates the input. Find non-content text, "
        "parser differences between the call datasets, templates, speaker attribution "
        "problems and selection effects that the reviews left in or handled too weakly, and "
        "show which would drive clusters, placement or filter rejection."
    ),
    "encoder_and_tests": (
        "Your angle of attack: the encoder choice and the tests. Challenge the recommended "
        "encoder setup and input format on the neighbour diagnostics, on reproducibility and "
        "on fit to REAP. Challenge whether each proposed test can decide its question, and "
        "whether its criteria are fixed before any result is seen."
    ),
}


def get_brief(profile_note: str, encoders_note: str, context: str = "") -> str:
    """The shared context for every review pass (GPT and Claude). Pure.

    Inputs: a short note on what the profile covers and its denominators, one
    on the encoder setups measured, and any further context (decisions taken,
    questions to answer) appended at the end. Output: markdown text holding
    no passage text.
    """
    return f"""# Preprocessing review of the REAP input (call pilot)

## The method

REAP embeds passages with a sentence encoder, runs UMAP with many random
seeds, averages the pairwise distance matrices of the seeds into a consensus,
embeds that consensus with a final UMAP, and clusters it. The number of
clusters is chosen by a fixed rule (the K between 5 and 30 that maximizes
half consensus silhouette plus half trustworthiness). A small neural network
(the projection head) learns to place new passages on a fitted map, and a
conformal filter (a Mahalanobis distance test per cluster) flags new passages
that land far from the reference passages.

## The study

A case study compares the climate and energy language of US presidents
(Obama, Trump's first term, Biden, Trump's second term) with that of S&P 500
companies on their quarterly earnings calls. Three experiments use the
passages:

1. Stability on a joint map: presidential and call passages together, REAP
   against baselines, with metrics that need no topic labels.
2. Placement over time: a map fitted on passages dated before a cutoff;
   later call passages placed with the projection head.
3. Presidential reference and the filter: a map of presidential passages
   only; held-out presidential passages as the control; call passages as the
   shifted set; how many each batch the filter rejects.

The pilot runs these at small scale first (1,000 then 2,000 passages, at
most 5 per document or call).

## The passages

- Presidential: passages of explore-side spoken documents (remarks,
  interviews, news conferences) from White House transcripts. A passage is
  one to three paragraphs and at most 250 words; paragraphs under a minimum
  length are merged forward; passages are kept only when a fixed climate and
  energy keyword list matches. Exact duplicate passages were already dropped
  when the pool was built.
- Calls: one dataset of calls already split into speaker turns, with role
  (management, analyst) and section (prepared remarks, Q&A). Management
  prepared remarks, management answers and analyst questions are cut into
  passages with the same rule and the same keyword list. Operator turns are
  not used. This covers 10 pilot companies.
- Two more call datasets are not parsed yet. One of them is the only source
  after mid-May 2025, so the provider changes then. Raw excerpts of each
  (opening, middle, end) are included so you can say what their parsers
  must remove or keep.

Fixed by the design and not open to change: the keyword list (it is not
changed to pass a check), the company-level reserve, and the passages'
sources.

The encoder is not fixed yet, and it is chosen before any REAP run, so it
cannot be tuned to REAP results. The author wants a large, strong encoder:
small sentence encoders (MiniLM, MPNet) are out of scope. Measured on every
candidate passage: {encoders_note}

## What you have

- `profile.json`: counts per group, computed in code. {profile_note}
- `diagnostics.json`: for each encoder setup, what a passage's 10 nearest
  neighbours (cosine, passages of the same document or call excluded) share
  with it: source, company, call section, source and term, document type,
  and at least one keyword family. `observed` is the mean share of
  neighbours with the passage's value, `baseline` the share expected from
  passages of other documents drawn at random, `excess` their difference.
  The keyword family is a lexical proxy, not a topic label. Also the mean
  overlap (Jaccard) of the neighbour sets of every pair of setups.
- `sample.jsonl`: a stratified sample of passages with their source,
  dataset, section or document type, term, year, company and lengths.
- `excerpts.jsonl`: raw transcript excerpts of each call dataset.
- `repeated_runs.json`: the 8-word runs found in the most documents, with
  the number of documents, per source.

## What to deliver

Classify each proposal as cleaning (removes text that is not content, such
as transcript machinery) or transformation (changes the language itself,
such as masking names or rewriting), or as chunking, selection, encoder or
deduplication. Say whether each should be a default for every run, a named
variant run alongside the default, something to test before deciding, or
rejected. Give each a test that would decide it. Also list the
preprocessing you considered and recommend against, and anything you could
not judge from the material.
{context}"""


def _candidate_schema() -> dict[str, Any]:
    kinds = [
        "cleaning",
        "transformation",
        "chunking",
        "selection",
        "encoder",
        "deduplication",
        "other",
    ]
    scope = [
        "presidential",
        "call_management_prepared",
        "call_management_answer",
        "call_analyst_question",
        "call_raw_turn_dataset",
        "call_raw_fool",
        "call_raw_sp500_transcripts",
        "all",
    ]
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "id": {"type": "string"},
            "name": {"type": "string"},
            "kind": {"type": "string", "enum": kinds},
            "applies_to": {"type": "array", "items": {"type": "string", "enum": scope}},
            "rule": {"type": "string"},
            "why": {"type": "string"},
            "evidence_ids": {"type": "array", "items": {"type": "string"}},
            "profile_evidence": {"type": "string"},
            "risk": {"type": "string"},
            "placement": {
                "type": "string",
                "enum": ["default", "named_variant", "test_first", "reject"],
            },
            "test": {"type": "string"},
            "priority": {"type": "string", "enum": ["high", "medium", "low"]},
        },
        "required": [
            "id",
            "name",
            "kind",
            "applies_to",
            "rule",
            "why",
            "evidence_ids",
            "profile_evidence",
            "risk",
            "placement",
            "test",
            "priority",
        ],
    }


def _format(name: str, schema: dict[str, Any]) -> dict[str, Any]:
    return {"type": "json_schema", "json_schema": {"name": name, "strict": True, "schema": schema}}


def _obj(props: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": props,
        "required": list(props),
    }


_STR = {"type": "string"}


def get_analyst_format() -> dict[str, Any]:
    """Strict JSON-schema response format for an analyst pass. Pure."""
    return _format(
        "preprocessing_review",
        _obj(
            {
                "summary": _STR,
                "candidates": {"type": "array", "items": _candidate_schema()},
                "encoder": _obj({"choice": _STR, "input_format": _STR, "why": _STR, "risks": _STR}),
                "not_needed": {"type": "array", "items": _obj({"name": _STR, "why": _STR})},
                "open_questions": {"type": "array", "items": _STR},
            }
        ),
    )


def get_adversarial_format() -> dict[str, Any]:
    """Strict JSON-schema response format for the adversarial pass. Pure."""
    review = _obj(
        {
            "source_pass": _STR,
            "candidate_id": _STR,
            "verdict": {"type": "string", "enum": ["keep", "revise", "drop"]},
            "attack": _STR,
            "revised_rule": _STR,
        }
    )
    missed = _obj(
        {"name": _STR, "rule": _STR, "why": _STR, "evidence_ids": {"type": "array", "items": _STR}}
    )
    return _format(
        "preprocessing_attack",
        _obj(
            {
                "summary": _STR,
                "reviews": {"type": "array", "items": review},
                "missed": {"type": "array", "items": missed},
                "encoder_view": _STR,
                "biggest_risk": _STR,
            }
        ),
    )


def get_confirmation_format() -> dict[str, Any]:
    """Strict JSON-schema response format for the confirmation pass. Pure."""
    item = _obj(
        {
            "objection": _STR,
            "status": {"type": "string", "enum": ["RESOLVED", "PARTIAL", "NOT_RESOLVED"]},
            "note": _STR,
        }
    )
    return _format(
        "preprocessing_confirmation",
        _obj(
            {
                "objections": {"type": "array", "items": item},
                "verdict": {"type": "string", "enum": ["SHIP", "SHIP_WITH_NITS", "REVISE"]},
                "must_fix": {"type": "array", "items": _STR},
                "summary": _STR,
            }
        ),
    )


def _packet_text(files: dict[str, str]) -> str:
    return "\n\n".join(f"===== {name} =====\n{body}" for name, body in files.items())


def get_analyst_prompt(lens: str, files: dict[str, str]) -> str:
    """The user prompt for one analyst pass: lens, then the packet files in full. Pure."""
    return (
        f"{LENSES[lens]}\n\nWork from the files below. Cite passage ids from sample.jsonl and "
        "numbers from profile.json as evidence. Answer in the JSON schema given.\n\n"
        + _packet_text(files)
    )


def get_adversarial_prompt(angle: str, reviews: dict[str, Any], files: dict[str, str]) -> str:
    """The user prompt for one adversarial pass: its angle, every review, then the packet. Pure."""
    return (
        f"{ATTACK_ANGLES[angle]}\n\nBelow are independent preprocessing reviews of the same "
        "material, each under a different lens, followed by the material itself. Review every "
        "candidate of every review from your angle (keep, revise or drop, with your attack and, "
        "if revised, the rule you would use), add what all of them missed, and name the single "
        "biggest risk. Answer in the JSON schema given.\n\n"
        + "\n\n".join(
            f"===== review: {k} =====\n{json.dumps(v, indent=1, ensure_ascii=False)}"
            for k, v in reviews.items()
        )
        + "\n\n"
        + _packet_text(files)
    )


def run_review_pass(
    client: Any,
    model: str,
    system: str,
    prompt: str,
    response_format: dict[str, Any],
    max_completion_tokens: int = 64000,
    max_attempts: int = 3,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """One review pass, retried while the reply is empty or not valid JSON.

    Output: the parsed reply (None after ``max_attempts`` failures) and one
    log entry per attempt (response id, reported model, finish reason, raw
    content, error, token usage). Side effects: calls the OpenAI API.
    """
    logs: list[dict[str, Any]] = []
    for attempt in range(1, max_attempts + 1):
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            max_completion_tokens=max_completion_tokens,
            reasoning_effort="high",
            response_format=response_format,
        )
        content = response.choices[0].message.content or ""
        error = ""
        parsed = None
        try:
            parsed = json.loads(content)
        except ValueError as exc:
            error = f"{type(exc).__name__}: {str(exc)[:200]}"
        logs.append(
            {
                "attempt": attempt,
                "response_id": response.id,
                "reported_model": response.model,
                "finish_reason": response.choices[0].finish_reason,
                "content": content,
                "error": error,
                **get_usage(response),
            }
        )
        if parsed is not None:
            return parsed, logs
    return None, logs
