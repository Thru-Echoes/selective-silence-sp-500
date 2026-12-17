"""Blind reasoner passes: a model reads a whole blind passage set and decides the scheme.

Unlike open coding (one passage at a time, then induction), a reasoner pass
sees every passage of one set at once, shuffled and under neutral ids with
no source or metadata, and decides for itself what kinds of passages exist,
how to label them, which dimensions (including signed, directional ones) are
real, and which passages resist any clean scheme. The same output schema is
used for inline Claude passes, so every system can be compared.

Exports: ``LENSES``, ``SYSTEM_PROMPT``, ``get_reasoner_prompt``,
``get_reasoner_format``, ``get_system_from_content``, ``run_reasoner_pass``.
"""

from __future__ import annotations

import json
from typing import Any

from label_discovery.codebooks import get_usage

from label_exploration.schemas import CategorySystem, Dimension, PassageLabel

SYSTEM_PROMPT = (
    "You are a qualitative methodologist designing a coding scheme from scratch. You will read "
    "passages from public texts about climate, energy and related matters, written by several "
    "kinds of organizations; some passages may not be about these topics at all. You see only "
    "the text. Decide from the passages themselves what kinds exist and how best to label and "
    "tell them apart. Prefer distinctions a trained human coder could apply reliably, and say "
    "so when a distinction is real but hard to code."
)

LENSES: dict[str, str] = {
    "taxonomy": (
        "Decide what kinds of passages exist here. Build a category system a trained human "
        "coder could apply reliably: a primary dimension that puts every passage in exactly one "
        "category, with an out-of-scope category if some passages are not about climate, energy "
        "or the environment. Add further dimensions only where they are clearly needed."
    ),
    "topic_direction": (
        "Separate what a passage is about from which way it pushes. Make the primary dimension a "
        "set of general subject categories that do not encode direction, with an out-of-scope "
        "category if needed. Then decide which directional or evaluative dimensions genuinely "
        "exist in these passages, and define each as a signed dimension whose values carry sign "
        "+1, 0 or -1 (name the poles yourself), including a 'not applicable' value with sign 0 "
        "for passages that have no direction. Do not force a direction where the text has none."
    ),
    "edge_cases": (
        "Be highly exploratory. Treat an obvious topic taxonomy as the baseline you must go "
        "beyond. Look for distinctions an analyst would miss at first: rhetorical moves, who is "
        "speaking to whom, implied audiences, hedging, time framing, what is conspicuously "
        "absent, passages that look on-topic but are not, and the reverse. Propose dimensions "
        "that capture what you find, still label every passage on every dimension, and flag as "
        "edge cases the passages that resist any clean scheme, saying why in the note."
    ),
    "minimal": (
        "Find the smallest set of categories that still separates these passages in the ways "
        "that matter most: aim for four to eight in the primary dimension, with an out-of-scope "
        "category if needed. In the findings, say which single distinction separates the "
        "passages most strongly and which distinctions are secondary."
    ),
}

_OUTPUT_RULES = (
    "Output rules: label every passage id exactly once, with a value for every dimension you "
    "define. Each dimension needs at least two values. Use kind 'signed' only for directional "
    "dimensions, and give every value of a signed dimension a sign of -1, 0 or +1; use null for "
    "the sign elsewhere. A note is at most 25 words and is required when edge_case is true. "
    "Findings: up to 10 short statements of patterns you see across the passages. Approaches: "
    "up to 6 suggestions for how these passages could best be labeled or analysed."
)


def get_reasoner_prompt(lens: str, rows: list[dict[str, str]]) -> str:
    """The user prompt for one lens over blind rows ``[{"id", "text"}]``. Pure.

    Raises
    ------
    KeyError : If the lens is unknown.
    """
    passages = "\n\n".join(f"[{r['id']}] {r['text']}" for r in rows)
    return f"{LENSES[lens]}\n\n{_OUTPUT_RULES}\n\nPassages ({len(rows)}):\n\n{passages}"


def get_reasoner_format() -> dict[str, Any]:
    """Strict JSON-schema response format for a category system. Pure."""
    string = {"type": "string"}
    value = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "value": string,
            "definition": string,
            "sign": {"type": ["integer", "null"]},
        },
        "required": ["value", "definition", "sign"],
    }
    dimension = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "name": string,
            "description": string,
            "kind": {"type": "string", "enum": ["categorical", "signed", "ordinal"]},
            "values": {"type": "array", "items": value},
        },
        "required": ["name", "description", "kind", "values"],
    }
    pair = {
        "type": "object",
        "additionalProperties": False,
        "properties": {"dimension": string, "value": string},
        "required": ["dimension", "value"],
    }
    label = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "id": string,
            "values": {"type": "array", "items": pair},
            "edge_case": {"type": "boolean"},
            "note": string,
        },
        "required": ["id", "values", "edge_case", "note"],
    }
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "category_system",
            "strict": True,
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "dimensions": {"type": "array", "items": dimension},
                    "primary_dimension": string,
                    "labels": {"type": "array", "items": label},
                    "findings": {"type": "array", "items": string},
                    "approaches": {"type": "array", "items": string},
                },
                "required": ["dimensions", "primary_dimension", "labels", "findings", "approaches"],
            },
        },
    }


def get_system_from_content(
    content: str,
    blind_map: dict[str, str],
    system_id: str,
    coder: str,
    lens: str,
    set_id: str,
) -> tuple[CategorySystem | None, list[str]]:
    """Parse and validate a reply into a ``CategorySystem`` keyed by real passage ids. Pure.

    Returns the system (None when invalid) and every validation error found:
    unknown, repeated or missing ids, values outside their dimension,
    missing dimensions, signed values without a sign, and edge cases
    without a note.
    """
    errors: list[str] = []
    try:
        data = json.loads(content)
        dimensions = [Dimension.model_validate(d) for d in data["dimensions"]]
    except (ValueError, KeyError, TypeError) as exc:
        return None, [f"{type(exc).__name__}: {str(exc)[:300]}"]
    allowed = {d.name: {v.value for v in d.values} for d in dimensions}
    labels: dict[str, PassageLabel] = {}
    for row in data.get("labels", []):
        neutral = row.get("id")
        if neutral not in blind_map:
            errors.append(f"unknown id {neutral!r}")
            continue
        real = blind_map[neutral]
        if real in labels:
            errors.append(f"id {neutral} labeled twice")
            continue
        values: dict[str, str] = {}
        for pair in row.get("values", []):
            name, value = pair.get("dimension"), pair.get("value")
            if name not in allowed:
                errors.append(f"{neutral}: unknown dimension {name!r}")
            elif value not in allowed[name]:
                errors.append(f"{neutral}: {value!r} is not a value of {name!r}")
            elif name in values:
                errors.append(f"{neutral}: dimension {name!r} given twice")
            else:
                values[name] = value
        if set(values) != set(allowed):
            errors.append(f"{neutral}: missing dimensions {sorted(set(allowed) - set(values))}")
            continue
        if row.get("edge_case") and not str(row.get("note", "")).strip():
            errors.append(f"{neutral}: edge case without a note")
        labels[real] = PassageLabel(
            values=values, edge_case=bool(row.get("edge_case")), note=str(row.get("note", ""))
        )
    missing = sorted(set(blind_map.values()) - set(labels))
    if missing:
        errors.append(f"{len(missing)} passages unlabeled")
    if errors:
        return None, errors
    try:
        system = CategorySystem(
            system_id=system_id,
            coder=coder,
            lens=lens,
            set_id=set_id,
            primary_dimension=data["primary_dimension"],
            dimensions=dimensions,
            labels=labels,
            findings=[str(f) for f in data.get("findings", [])],
            approaches=[str(a) for a in data.get("approaches", [])],
        )
    except ValueError as exc:
        return None, [f"{type(exc).__name__}: {str(exc)[:300]}"]
    return system, []


def run_reasoner_pass(
    client: Any,
    model: str,
    reasoning_effort: str,
    max_completion_tokens: int,
    lens: str,
    rows: list[dict[str, str]],
    blind_map: dict[str, str],
    system_id: str,
    set_id: str,
    max_attempts: int = 3,
) -> tuple[CategorySystem | None, list[dict[str, Any]]]:
    """Run one reasoner call, retrying while the reply fails validation.

    Returns the validated system (None after ``max_attempts`` invalid
    replies) and one log entry per attempt (reply text, ids, model version,
    token use, validation errors). Side effects: calls the OpenAI API.
    """
    request = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": get_reasoner_prompt(lens, rows)},
        ],
        "max_completion_tokens": max_completion_tokens,
        "reasoning_effort": reasoning_effort,
        "response_format": get_reasoner_format(),
    }
    logs: list[dict[str, Any]] = []
    for attempt in range(1, max_attempts + 1):
        response = client.chat.completions.create(**request)
        content = response.choices[0].message.content or ""
        system, errors = get_system_from_content(
            content, blind_map, system_id, f"{model}:{lens}", lens, set_id
        )
        logs.append(
            {
                "attempt": attempt,
                "response_id": response.id,
                "reported_model": response.model,
                "system_fingerprint": getattr(response, "system_fingerprint", None),
                "finish_reason": response.choices[0].finish_reason,
                "content": content,
                "validation_errors": errors[:50],
                **get_usage(response),
            }
        )
        if system is not None:
            return system, logs
    return None, logs
