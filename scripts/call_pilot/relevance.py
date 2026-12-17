"""The GPT relevance filter of the frozen REAP input, and the passage pool it filters.

Pool: keyword-matched passages cut from cleaned speech only, so a keyword
always comes from an eligible speaker: on calls, management and analyst
turns of the chosen version of each call event; in presidential documents,
the president's own turns (``clean.get_president_turns``). Passages never
cross a turn.

Filter: a model applies the frozen relevance definition of codebook version
0 to every pool passage. ``climate``, ``energy`` and ``both`` count as
relevant; ``neither`` and ``cannot_tell`` as not relevant. Before the full
run, a pilot labels a fixed sample with two models; the full run goes ahead
only if they agree on relevant against not relevant for at least
``AGREEMENT_GATE`` of the pilot and the projected run stays under
``TOKEN_GATE`` tokens.

Exports: ``RELEVANT``, ``AGREEMENT_GATE``, ``TOKEN_GATE``, ``RELEVANCE_RULES``,
``get_call_pool_passages``, ``get_president_pool_passages``,
``get_relevance_prompt``, ``get_relevance_format``, ``get_relevance_labels``,
``run_relevance_batch``, ``get_agreement``.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from label_discovery.codebooks import get_usage
from label_discovery.passages import (
    ChunkingRule,
    get_keyword_matches,
    get_paragraphs,
    get_passages,
    get_text_sha256,
)

from call_pilot.clean import get_clean_text
from call_pilot.labels import Codebook

RELEVANT = frozenset({"climate", "energy", "both"})
AGREEMENT_GATE = 0.90
TOKEN_GATE = 15_000_000
# The general rules of codebook version 0 that bear on relevance (by position).
RELEVANCE_RULES = (0, 1, 3, 4, 5)
_ROLE_SECTION = {
    ("management", "prepared"): "management_prepared",
    ("management", "qa"): "management_answer",
    ("analyst", "qa"): "analyst_question",
}


def _passages(text: str, rule: ChunkingRule) -> list[str]:
    return get_passages(get_paragraphs(text.replace("\n", "\n\n")), rule)


def get_call_pool_passages(
    dataset: str,
    native_key: str,
    group_id: str,
    unit: str,
    turns: list[dict],
    rule: ChunkingRule,
    clean_text: Callable[[str], str] = get_clean_text,
) -> list[dict]:
    """Keyword-matched passages of one call's cleaned management and analyst turns. Pure.

    ``clean_text`` is the cleaning rule applied to each turn (``clean.get_clean_text``, rule
    ``cp-clean-v1``, unless another is given). Output: dicts with passage_id, parent (the
    call event), company_unit, dataset, stratum (role and section), text, text_sha256,
    n_words and keywords. Turns of other roles or sections (operator; analyst in the
    prepared remarks) are left out.
    """
    out = []
    for t in turns:
        stratum = _ROLE_SECTION.get((str(t.get("role")), str(t.get("section"))))
        if stratum is None:
            continue
        for k, text in enumerate(_passages(clean_text(t.get("text") or ""), rule)):
            kw = get_keyword_matches(text)
            if kw:
                out.append(
                    {
                        "passage_id": f"{dataset}|{native_key}|t{t['i']}|p{k}",
                        "parent": group_id,
                        "company_unit": unit,
                        "dataset": dataset,
                        "stratum": stratum,
                        "text": text,
                        "text_sha256": get_text_sha256(text),
                        "n_words": len(text.split()),
                        "keywords": ";".join(kw),
                    }
                )
    return out


def get_president_pool_passages(
    doc_id: str, term: str, kept_turns: list[str], rule: ChunkingRule
) -> list[dict]:
    """Keyword-matched passages of the president's own cleaned turns in one document. Pure."""
    out = []
    for i, turn in enumerate(kept_turns):
        for k, text in enumerate(_passages(turn, rule)):
            kw = get_keyword_matches(text)
            if kw:
                out.append(
                    {
                        "passage_id": f"white_house|{doc_id}|t{i}|p{k}",
                        "parent": doc_id,
                        "company_unit": "",
                        "dataset": "white_house",
                        "stratum": term,
                        "text": text,
                        "text_sha256": get_text_sha256(text),
                        "n_words": len(text.split()),
                        "keywords": ";".join(kw),
                    }
                )
    return out


def get_relevance_prompt(book: Codebook, rows: list[dict[str, str]]) -> str:
    """The user prompt for labelling ``rows`` with the frozen relevance definition. Pure."""
    rel = next(s for s in book.sets if s.set_id == "relevance")
    rules = "\n".join(f"- {book.general_rules[i]}" for i in RELEVANCE_RULES)
    values = "\n".join(
        f"- {v.value_id}: {v.definition} Include: {v.include} Exclude: {v.exclude}"
        for v in rel.values
    )
    return (
        f"Label every passage below for relevance. {rel.question}\n\nRules:\n{rules}\n\n"
        f"Values:\n{values}\n\nPassages ({len(rows)}):\n\n"
        + "\n\n".join(f"[{r['id']}] {r['text']}" for r in rows)
    )


def get_relevance_format(book: Codebook) -> dict[str, Any]:
    """Strict JSON-schema response format for relevance labels. Pure."""
    rel = next(s for s in book.sets if s.set_id == "relevance")
    label = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "id": {"type": "string"},
            "relevance": {"type": "string", "enum": [v.value_id for v in rel.values]},
        },
        "required": ["id", "relevance"],
    }
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "relevance_labels",
            "strict": True,
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "properties": {"labels": {"type": "array", "items": label}},
                "required": ["labels"],
            },
        },
    }


def get_relevance_labels(content: str, ids: list[str]) -> tuple[dict[str, str], list[str]]:
    """Parse and check a reply: every id once, no unknown ids. Pure."""
    try:
        rows = json.loads(content)["labels"]
    except (ValueError, KeyError, TypeError) as exc:
        return {}, [f"{type(exc).__name__}: {str(exc)[:200]}"]
    out: dict[str, str] = {}
    errors = []
    for r in rows:
        if r.get("id") not in ids:
            errors.append(f"unknown id {r.get('id')!r}")
        elif r["id"] in out:
            errors.append(f"id {r['id']} labelled twice")
        else:
            out[r["id"]] = r["relevance"]
    missing = len(set(ids) - set(out))
    if missing:
        errors.append(f"{missing} passages unlabelled")
    return out, errors


def run_relevance_batch(
    client: Any,
    model: str,
    reasoning_effort: str,
    book: Codebook,
    rows: list[dict[str, str]],
    max_attempts: int = 3,
) -> tuple[dict[str, str] | None, list[dict[str, Any]]]:
    """Label one batch, retrying while the reply is invalid. Side effects: calls the OpenAI API.

    The model sees short ids (``p01``, ``p02``, ...) that it cannot miscopy; labels come
    back keyed by the rows' own ids.
    """
    from call_pilot.pl_runs import CODER_SYSTEM

    short = {f"p{i + 1:02d}": r["id"] for i, r in enumerate(rows)}
    shown = [{"id": k, "text": r["text"]} for k, r in zip(short, rows)]
    ids = list(short)
    logs: list[dict[str, Any]] = []
    for attempt in range(1, max_attempts + 1):
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": CODER_SYSTEM},
                {"role": "user", "content": get_relevance_prompt(book, shown)},
            ],
            max_completion_tokens=32000,
            reasoning_effort=reasoning_effort,
            response_format=get_relevance_format(book),
        )
        content = response.choices[0].message.content or ""
        labels, errors = get_relevance_labels(content, ids)
        logs.append(
            {
                "attempt": attempt,
                "response_id": response.id,
                "reported_model": response.model,
                "finish_reason": response.choices[0].finish_reason,
                "validation_errors": errors[:20],
                **get_usage(response),
            }
        )
        if not errors:
            return {short[k]: v for k, v in labels.items()}, logs
    return None, logs


def get_agreement(a: dict[str, str], b: dict[str, str]) -> dict[str, float]:
    """Agreement of two labellings on shared ids: relevant against not, and exact value. Pure."""
    ids = sorted(set(a) & set(b))
    if not ids:
        return {"n": 0, "binary": 0.0, "exact": 0.0}
    binary = sum((a[i] in RELEVANT) == (b[i] in RELEVANT) for i in ids) / len(ids)
    exact = sum(a[i] == b[i] for i in ids) / len(ids)
    rel_a = sum(a[i] in RELEVANT for i in ids) / len(ids)
    rel_b = sum(b[i] in RELEVANT for i in ids) / len(ids)
    return {
        "n": len(ids),
        "binary": round(binary, 4),
        "exact": round(exact, 4),
        "relevant_share_a": round(rel_a, 4),
        "relevant_share_b": round(rel_b, 4),
    }
