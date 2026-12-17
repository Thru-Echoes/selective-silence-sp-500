"""E10: text-space transformation of passages by a language model.

Each passage is rewritten three ways: a neutral plain statement of what it
claims (no voice, names or style), the same content in the register of a US
presidential statement, and the same content in the register of a corporate
sustainability report. Embedding the rewrites tests whether a text-space
transformation lines the two sources up by topic where embeddings of the
original text do not.

The rewrite is a measurement intervention: it changes the object being
embedded, so any gain has to be weighed against the risk that the model
imposes its own categories. The prompts forbid adding claims and require the
same subject, claims and stance.

Exports: ``MODES``, ``Rewrite``, ``get_rewrite_request``, ``get_rewrite_from_content``,
``run_rewrites``.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from label_discovery.codebooks import get_usage
from pydantic import BaseModel, ConfigDict, Field

_SYSTEM = (
    "You rewrite short passages for a text-analysis study. Keep the subject, every claim and "
    "the stance of the original. Never add facts, figures, names, judgements or claims that "
    "are not in the original. Reply in JSON."
)
MODES: dict[str, str] = {
    "neutral": (
        "Restate plainly and neutrally what this passage says: its subject, its claims and any "
        "position it takes, in two to four sentences. Remove the speaker's voice and style: no "
        "first person, no names of people, organizations, products or places, no rhetoric."
    ),
    "presidential": (
        "Rewrite this passage as the same content would appear in a statement or remarks by a "
        "US president. Keep the same subject, claims and stance, and a similar length. Do not "
        "name any real person."
    ),
    "corporate": (
        "Rewrite this passage as the same content would appear in a company's sustainability "
        "report. Keep the same subject, claims and stance, and a similar length. Do not name "
        "any real company or person."
    ),
}


class Rewrite(BaseModel):
    """One validated rewrite of one passage."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    passage_id: str = Field(..., description="Original passage id.")
    mode: str = Field(..., description="Rewrite mode.")
    text: str = Field(..., min_length=20, description="The rewrite.")


def get_rewrite_request(
    model: str, mode: str, text: str, max_completion_tokens: int
) -> dict[str, Any]:
    """The chat-completions request for one rewrite. Pure. Raises ``KeyError`` on a bad mode."""
    return {
        "model": model,
        "messages": [
            {"role": "system", "content": _SYSTEM},
            {"role": "user", "content": f"{MODES[mode]}\n\nPassage:\n{text}"},
        ],
        "max_completion_tokens": max_completion_tokens,
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "rewrite",
                "strict": True,
                "schema": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {"rewrite": {"type": "string"}},
                    "required": ["rewrite"],
                },
            },
        },
    }


def get_rewrite_from_content(
    content: str, passage_id: str, mode: str
) -> tuple[Rewrite | None, str]:
    """Parse and check a reply: non-empty, at least 20 characters, at most 450 words. Pure."""
    try:
        text = str(json.loads(content)["rewrite"]).strip()
    except (ValueError, KeyError, TypeError) as exc:
        return None, f"{type(exc).__name__}: {str(exc)[:200]}"
    if len(text) < 20:
        return None, "rewrite too short"
    if len(text.split()) > 450:
        return None, "rewrite too long"
    return Rewrite(passage_id=passage_id, mode=mode, text=text), ""


def run_rewrites(
    client: Any,
    model: str,
    mode: str,
    passages: list[tuple[str, str]],
    max_workers: int = 12,
    max_completion_tokens: int = 4000,
    max_attempts: int = 3,
) -> tuple[list[Rewrite], list[dict[str, Any]]]:
    """Rewrite every (passage id, text) pair in one mode, concurrently.

    Returns the valid rewrites (in input order) and one log row per attempt.
    A passage with no valid reply after ``max_attempts`` is left out and its
    failure stays in the log. Side effects: calls the OpenAI API.
    """

    def one(item: tuple[str, str]) -> tuple[Rewrite | None, list[dict[str, Any]]]:
        pid, text = item
        logs = []
        for attempt in range(1, max_attempts + 1):
            response = client.chat.completions.create(
                **get_rewrite_request(model, mode, text, max_completion_tokens)
            )
            content = response.choices[0].message.content or ""
            rewrite, error = get_rewrite_from_content(content, pid, mode)
            logs.append(
                {
                    "passage_id": pid,
                    "mode": mode,
                    "attempt": attempt,
                    "response_id": response.id,
                    "reported_model": response.model,
                    "finish_reason": response.choices[0].finish_reason,
                    "error": error,
                    **get_usage(response),
                }
            )
            if rewrite is not None:
                return rewrite, logs
        return None, logs

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        results = list(pool.map(one, passages))
    rewrites = [r for r, _ in results if r is not None]
    logs = [row for _, rows in results for row in rows]
    return rewrites, logs
