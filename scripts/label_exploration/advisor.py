"""E11: independent GPT analysis and recommendations.

Two kinds of pass, both returning strict JSON:

- **analyst passes** read a sample of passages labelled with source and year
  and judge, on their own, whether one source's language corresponds to the
  other's in a systematic way (lens ``correspondence``) or whether the two
  change together over time (lens ``change``), saying why or why not;
- a **recommendation round**: advisors see the factual results but not
  Claude's recommendations; adversaries see both sets and attack them; one
  consensus pass states what survives.

Exports: ``ANALYST_LENSES``, ``ADVISOR_LENSES``, ``ADVERSARY_LENSES``,
``get_sample_prompt``, ``get_schema``, ``run_structured``.
"""

from __future__ import annotations

import json
from typing import Any

from label_discovery.codebooks import get_usage

SYSTEM = (
    "You are an independent senior methodologist advising a dissertation chapter that "
    "introduces REAP, a method that builds a stable topic map of text embeddings by averaging "
    "distances over many random runs, places new text on the map with a learned projection, "
    "and flags placements that do not fit. Be direct and specific, give reasons, and say when "
    "the evidence is too thin. No em dashes and no emoji."
)

ANALYST_LENSES: dict[str, str] = {
    "correspondence": (
        "These passages come from two sources, US presidential documents and corporate "
        "sustainability or annual reports, each labelled with its source and year. Embeddings "
        "separate the two sources almost perfectly. Look for systematic correspondences between "
        "how presidents and companies talk about the same topics: is there a reliable "
        "transformation that would map one source's language onto the other's (for example, "
        "presidential policy announcements showing up as corporate compliance or risk language)? "
        "Say which correspondences you see, how strong they are, which topics have no "
        "counterpart, and whether such a mapping would be defensible to use in a methods paper, "
        "and why or why not."
    ),
    "change": (
        "These passages come from two sources, US presidential documents and corporate "
        "sustainability or annual reports, each labelled with its source and year (a corporate "
        "report year usually describes the previous calendar year). Describe how each source's "
        "climate and energy language changes over time, and whether changes in one source are "
        "matched by changes in the other, at the same time, earlier or later. Say how reliable "
        "any such pattern is given these samples, what would confound it (which companies "
        "report each year, document types, events), and whether comparing change within each "
        "source is a defensible way to relate the two sources, and why or why not."
    ),
}

ADVISOR_LENSES: dict[str, str] = {
    "methods_reviewer": (
        "Act as a demanding reviewer for a top methods venue. Judge which next steps would make "
        "the third case study defensible and which would invite rejection."
    ),
    "domain_scholar": (
        "Act as a climate and energy policy scholar. Judge which next steps would let the case "
        "study say something substantively valuable about presidential and corporate climate "
        "language, within what the method can support."
    ),
    "feasibility": (
        "Act as a research designer for a dissertation due in December 2026. Judge which next "
        "steps are worth their time and cost and which should be cut or deferred."
    ),
}

ADVERSARY_LENSES: dict[str, str] = {
    "validity": (
        "Attack on validity: circularity between labels and the map, leakage, selection, and "
        "whether proposed measures measure what they claim."
    ),
    "overreach": (
        "Attack on overreach: claims the data cannot carry, causal language, small samples, "
        "and findings that would not survive human labels."
    ),
    "cost": (
        "Attack on cost and sequencing: steps that are expensive, slow or premature, and what "
        "should come first instead."
    ),
}


def get_sample_prompt(lens_text: str, rows: list[dict[str, str]]) -> str:
    """User prompt for an analyst pass over rows {'id', 'source', 'year', 'text'}. Pure."""
    body = "\n\n".join(f"[{r['id']} | {r['source']} | {r['year']}] {r['text']}" for r in rows)
    return f"{lens_text}\n\nCite passage ids as evidence.\n\nPassages ({len(rows)}):\n\n{body}"


def get_schema(kind: str) -> dict[str, Any]:
    """Strict JSON-schema response format for 'analyst', 'advisor', 'adversary' or 'consensus'.

    Pure. Raises ``KeyError`` on an unknown kind.
    """
    s = {"type": "string"}
    arr = lambda item: {"type": "array", "items": item}  # noqa: E731

    def obj(props: dict[str, Any]) -> dict[str, Any]:
        return {
            "type": "object",
            "additionalProperties": False,
            "properties": props,
            "required": list(props),
        }

    action = obj({"action": s, "why": s})
    schemas = {
        "analyst": obj(
            {
                "verdict": obj(
                    {"supported": {"type": "string", "enum": ["yes", "partly", "no"]}, "why": s}
                ),
                "patterns": arr(
                    obj(
                        {
                            "pattern": s,
                            "evidence_ids": arr(s),
                            "strength": {"type": "string", "enum": ["strong", "moderate", "weak"]},
                            "why_or_why_not": s,
                        }
                    )
                ),
                "no_counterpart": arr(s),
                "confounds": arr(s),
                "do": arr(action),
                "dont": arr(action),
            }
        ),
        "advisor": obj(
            {
                "on_transformation_idea": s,
                "on_change_over_time_idea": s,
                "do": arr(action),
                "dont": arr(action),
                "biggest_risk": s,
            }
        ),
        "adversary": obj(
            {
                "objections": arr(
                    obj(
                        {
                            "target": {"type": "string", "enum": ["claude", "gpt", "both"]},
                            "recommendation": s,
                            "objection": s,
                            "severity": {"type": "string", "enum": ["high", "medium", "low"]},
                        }
                    )
                ),
                "what_survives": arr(s),
            }
        ),
        "consensus": obj(
            {
                "final_do": arr(
                    obj(
                        {
                            "action": s,
                            "why": s,
                            "supported_by": {"type": "string", "enum": ["claude", "gpt", "both"]},
                        }
                    )
                ),
                "final_dont": arr(
                    obj(
                        {
                            "action": s,
                            "why": s,
                            "supported_by": {"type": "string", "enum": ["claude", "gpt", "both"]},
                        }
                    )
                ),
                "disagreements": arr(obj({"issue": s, "claude": s, "gpt": s, "resolution": s})),
                "verdict": s,
            }
        ),
    }
    return {
        "type": "json_schema",
        "json_schema": {"name": kind, "strict": True, "schema": schemas[kind]},
    }


def run_structured(
    client: Any,
    model: str,
    kind: str,
    user_prompt: str,
    reasoning_effort: str = "high",
    max_completion_tokens: int = 32000,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """One structured call; on empty or invalid content, one retry at medium effort with a
    larger budget. Returns the parsed object (None if both fail) and the call log.
    Side effects: calls the OpenAI API.
    """
    logs = []
    for attempt, (effort, budget) in enumerate(
        [(reasoning_effort, max_completion_tokens), ("medium", max_completion_tokens + 16000)],
        start=1,
    ):
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": user_prompt},
            ],
            max_completion_tokens=budget,
            reasoning_effort=effort,
            response_format=get_schema(kind),
        )
        content = response.choices[0].message.content or ""
        error = ""
        data = None
        try:
            data = json.loads(content)
        except ValueError as exc:
            error = f"{type(exc).__name__}: {str(exc)[:200]}"
        logs.append(
            {
                "kind": kind,
                "attempt": attempt,
                "reasoning_effort": effort,
                "response_id": response.id,
                "reported_model": response.model,
                "finish_reason": response.choices[0].finish_reason,
                "content": content,
                "error": error,
                **get_usage(response),
            }
        )
        if data is not None:
            return data, logs
    return None, logs
