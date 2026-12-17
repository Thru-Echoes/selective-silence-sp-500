"""Step PL blind GPT runs: label-set generation, applying a generated set, and labelling with ours.

Every coder sees passages only under neutral ids, shuffled by a salted hash,
with no source or metadata. Generation passes reuse the earlier exploration's
blind reasoner (``label_exploration.reasoner``): a model reads the whole
generation set and proposes its own category system with a label for every
passage. That system is hashed and stored before the same model applies it to
the labelling set. Labelling passes apply version 0 of our label sets to the
labelling set in batches. Every reply is validated, retried up to three
times, and logged.

Exports: ``CODER_SYSTEM``, ``get_blind_rows``, ``get_apply_format``,
``run_apply_system``, ``get_codebook_format``, ``get_codebook_prompt``,
``get_codebook_labels``, ``run_codebook_batch``.
"""

from __future__ import annotations

import json
from typing import Any

from label_discovery.codebooks import get_usage
from label_exploration.passages import get_reserve_value
from label_exploration.reasoner import get_system_from_content
from label_exploration.schemas import CategorySystem

from call_pilot.labels import Codebook, get_review_sheet

CODER_SYSTEM = (
    "You are a careful content coder. You apply a fixed coding scheme to passages exactly as "
    "its definitions and rules say. You see only the text of each passage; do not guess who "
    "said it, when, or where. When a passage is hard, choose the closest value the rules allow."
)

_LABEL_FIELDS = (
    "relevance",
    "topic_main",
    "topic_second",
    "climate_action",
    "fossil_supply",
    "political_conflict",
    "policy_exposure",
)


def get_blind_rows(passages: list[dict[str, Any]], salt: str) -> list[dict[str, str]]:
    """Passages as blind rows ``{"id", "text"}`` in salted-hash order. Pure."""
    rows = [{"id": p["neutral_id"], "text": p["text"]} for p in passages]
    return sorted(rows, key=lambda r: get_reserve_value(salt, r["id"]))


def get_apply_format(system: CategorySystem) -> dict[str, Any]:
    """Strict JSON-schema response format for labels under a fixed category system. Pure."""
    dims = [d.name for d in system.dimensions]
    values = sorted({v.value for d in system.dimensions for v in d.values})
    pair = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "dimension": {"type": "string", "enum": dims},
            "value": {"type": "string", "enum": values},
        },
        "required": ["dimension", "value"],
    }
    label = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "id": {"type": "string"},
            "values": {"type": "array", "items": pair},
            "edge_case": {"type": "boolean"},
            "note": {"type": "string"},
        },
        "required": ["id", "values", "edge_case", "note"],
    }
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "labels",
            "strict": True,
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "properties": {"labels": {"type": "array", "items": label}},
                "required": ["labels"],
            },
        },
    }


def _get_system_text(system: CategorySystem) -> str:
    """A category system written out for a coder. Pure."""
    out = [f"Primary dimension: {system.primary_dimension}."]
    for d in system.dimensions:
        out.append(f"\nDimension '{d.name}' ({d.kind}): {d.description}")
        for v in d.values:
            sign = f" [sign {v.sign:+d}]" if v.sign is not None else ""
            out.append(f"- {v.value}{sign}: {v.definition}")
    return "\n".join(out)


def run_apply_system(
    client: Any,
    model: str,
    reasoning_effort: str,
    max_completion_tokens: int,
    system: CategorySystem,
    rows: list[dict[str, str]],
    set_id: str,
    max_attempts: int = 3,
) -> tuple[CategorySystem | None, list[dict[str, Any]]]:
    """Apply a frozen category system to new passages, retrying while the reply is invalid.

    Output: the system with the new labels (None after ``max_attempts``
    invalid replies) and one log entry per attempt. Side effects: calls the
    OpenAI API.
    """
    prompt = (
        "Apply this category system to every passage below. Give every passage a value on "
        "every dimension, exactly once per dimension. A note is at most 25 words and is "
        "required when edge_case is true.\n\n"
        f"{_get_system_text(system)}\n\nPassages ({len(rows)}):\n\n"
        + "\n\n".join(f"[{r['id']}] {r['text']}" for r in rows)
    )
    request = {
        "model": model,
        "messages": [
            {"role": "system", "content": CODER_SYSTEM},
            {"role": "user", "content": prompt},
        ],
        "max_completion_tokens": max_completion_tokens,
        "reasoning_effort": reasoning_effort,
        "response_format": get_apply_format(system),
    }
    blind_map = {r["id"]: r["id"] for r in rows}
    dims = [json.loads(d.model_dump_json()) for d in system.dimensions]
    logs: list[dict[str, Any]] = []
    for attempt in range(1, max_attempts + 1):
        response = client.chat.completions.create(**request)
        content = response.choices[0].message.content or ""
        try:
            labels = json.loads(content)["labels"]
            merged = json.dumps(
                {
                    "dimensions": dims,
                    "primary_dimension": system.primary_dimension,
                    "labels": labels,
                    "findings": [],
                    "approaches": [],
                }
            )
        except (ValueError, KeyError, TypeError) as exc:
            merged, labels = "", None
            errors = [f"{type(exc).__name__}: {str(exc)[:200]}"]
        applied, errs = (
            (None, errors)
            if labels is None
            else get_system_from_content(
                merged, blind_map, f"{system.system_id}@{set_id}", system.coder, system.lens, set_id
            )
        )
        logs.append(
            {
                "attempt": attempt,
                "response_id": response.id,
                "reported_model": response.model,
                "finish_reason": response.choices[0].finish_reason,
                "content": content,
                "validation_errors": errs[:50],
                **get_usage(response),
            }
        )
        if applied is not None:
            return applied, logs
    return None, logs


def get_codebook_format(book: Codebook) -> dict[str, Any]:
    """Strict JSON-schema response format for labels under our codebook. Pure."""
    sets = {s.set_id: [v.value_id for v in s.values] for s in book.sets}
    props: dict[str, Any] = {"id": {"type": "string"}, "note": {"type": "string"}}
    for field in _LABEL_FIELDS:
        if field == "topic_main":
            props[field] = {"type": "string", "enum": [*sets["topic"], "not_applicable"]}
        elif field == "topic_second":
            props[field] = {"type": "string", "enum": [*sets["topic"], "none"]}
        else:
            props[field] = {"type": "string", "enum": sets[field]}
    label = {
        "type": "object",
        "additionalProperties": False,
        "properties": props,
        "required": ["id", *_LABEL_FIELDS, "note"],
    }
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "codebook_labels",
            "strict": True,
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "properties": {"labels": {"type": "array", "items": label}},
                "required": ["labels"],
            },
        },
    }


def get_codebook_prompt(book: Codebook, rows: list[dict[str, str]]) -> str:
    """The user prompt for labelling ``rows`` with our codebook. Pure."""
    return (
        "Label every passage below with this codebook. For each passage give one value of every "
        "set: relevance; topic_main (use 'not_applicable' when relevance is neither or cannot "
        "tell); topic_second (a second topic only when a second subject takes at least a third "
        "of the passage, otherwise 'none'); climate_action; fossil_supply; political_conflict; "
        "policy_exposure. The note is at most 25 words and may be empty.\n\n"
        f"{get_review_sheet(book)}\n\nPassages ({len(rows)}):\n\n"
        + "\n\n".join(f"[{r['id']}] {r['text']}" for r in rows)
    )


def get_codebook_labels(
    content: str, ids: list[str]
) -> tuple[dict[str, dict[str, str]], list[str]]:
    """Parse and check a reply of codebook labels for the given ids. Pure.

    Output: id -> labels, and every error found (unknown, repeated or missing
    ids; topic given when relevance rules it out, or missing when it applies).
    """
    errors: list[str] = []
    try:
        rows = json.loads(content)["labels"]
    except (ValueError, KeyError, TypeError) as exc:
        return {}, [f"{type(exc).__name__}: {str(exc)[:200]}"]
    out: dict[str, dict[str, str]] = {}
    for r in rows:
        rid = r.get("id")
        if rid not in ids:
            errors.append(f"unknown id {rid!r}")
            continue
        if rid in out:
            errors.append(f"id {rid} labelled twice")
            continue
        applies = r.get("relevance") in ("climate", "energy", "both")
        if applies == (r.get("topic_main") == "not_applicable"):
            errors.append(
                f"{rid}: topic_main {r.get('topic_main')!r} with relevance {r.get('relevance')!r}"
            )
        out[rid] = {k: str(r.get(k, "")) for k in (*_LABEL_FIELDS, "note")}
    missing = sorted(set(ids) - set(out))
    if missing:
        errors.append(f"{len(missing)} passages unlabelled")
    return out, errors


def run_codebook_batch(
    client: Any,
    model: str,
    reasoning_effort: str,
    max_completion_tokens: int,
    book: Codebook,
    rows: list[dict[str, str]],
    max_attempts: int = 3,
) -> tuple[dict[str, dict[str, str]] | None, list[dict[str, Any]]]:
    """Label one batch with our codebook, retrying while the reply is invalid.

    Side effects: calls the OpenAI API.
    """
    request = {
        "model": model,
        "messages": [
            {"role": "system", "content": CODER_SYSTEM},
            {"role": "user", "content": get_codebook_prompt(book, rows)},
        ],
        "max_completion_tokens": max_completion_tokens,
        "reasoning_effort": reasoning_effort,
        "response_format": get_codebook_format(book),
    }
    ids = [r["id"] for r in rows]
    logs: list[dict[str, Any]] = []
    for attempt in range(1, max_attempts + 1):
        response = client.chat.completions.create(**request)
        content = response.choices[0].message.content or ""
        labels, errors = get_codebook_labels(content, ids)
        logs.append(
            {
                "attempt": attempt,
                "response_id": response.id,
                "reported_model": response.model,
                "finish_reason": response.choices[0].finish_reason,
                "content": content,
                "validation_errors": errors[:50],
                **get_usage(response),
            }
        )
        if not errors:
            return labels, logs
    return None, logs
