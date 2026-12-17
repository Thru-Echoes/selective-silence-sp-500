"""The claim-level relevance label (rule ``c3-relevance-v2.1``). EXPLORATORY.

The first build asked a model whether a passage was "mainly about" climate or
energy, so a results update that contained a net-zero commitment was dropped.
This rule asks whether any part of the passage makes a statement about the
subject, however brief, and records how much of the passage that statement
takes up instead of using it as a filter. Ordinary energy business is its own
subject next to climate; other environmental matters are a third, separate
layer. A passage is read with the end of what came just before it.

Version 2.1 adds one line to version 2. On the audit sample the two model
coders of version 2 disagreed mostly on one kind of passage: general business
talk by an energy company (strategy, earnings, acquisitions) with nothing
said about energy itself, which the stronger coder counted as energy and the
other did not. Version 2.1 says it does not count: what is said decides, not
who says it.

Exports: ``RULE_ID``, ``RULE_TEXT``, ``SYSTEM``, ``EXTENTS``, ``KINDS``, ``Label``, ``get_prompt``,
``get_format``, ``get_normal``, ``get_labels``, ``run_batch``, ``get_agreement``.
"""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from label_discovery.codebooks import get_usage

RULE_ID = "c3-relevance-v2.1"
EXTENTS = ("central", "part", "passing", "none")
KINDS = ("commitment", "action", "claim", "question", "none")
EVIDENCE_WORDS = 15
SYSTEM = (
    "You are a careful research coder. You apply a written coding rule to passages exactly as written, "
    "one passage at a time, and return only the requested JSON."
)
RULE_TEXT = """You label passages from US presidential documents, corporate earnings calls and corporate sustainability reports, for a study of how presidents and companies talk about climate change and energy.

For each passage, decide whether ANY PART of it makes a statement about a subject below. A statement is an identifiable claim, description, commitment or target, decision or action, or question. One sentence or one clause inside a passage that is mostly about something else is enough. How much of the passage the statement takes up is recorded separately and never decides whether it counts.

Subjects (a passage can have none, one, two or all three):
- climate: climate change and the response to it. Greenhouse gas or carbon emissions and cutting them; targets such as net zero or carbon neutrality; climate policy, rules, treaties and disclosure; carbon pricing, credits, capture or offsets; clean energy, electrification or efficiency presented as a way to cut emissions or as an energy transition; climate risk; physical effects tied to a changing climate (more severe storms, drought, wildfire, heat, sea level) and adapting to them.
- energy: energy as a system or a business, whether or not climate is mentioned. Finding, producing, moving, selling, buying or using oil, gas, coal, fuels, electricity, nuclear, wind, solar, hydro, hydrogen or batteries; energy prices and costs, including fuel or power as a cost of doing business; power plants, grids, pipelines, refineries, drilling, leasing and permitting; electric vehicles and charging; energy efficiency; energy policy and regulation; the energy sector as a customer or a market.
- other_environment: environmental matters other than climate and energy. Water, waste, recycling, plastics, air or water pollution other than greenhouse gases, toxic substances, biodiversity, land, forests and oceans, conservation, and weather or natural disasters with no stated tie to a changing climate.

Not a statement about a subject:
- the word used in another sense: "business climate", "pricing environment", "energy drinks", "the energy in the room", "carbon steel", a "pipeline" of deals or drugs, "headwinds", "fuel growth";
- a bare name with nothing said about the subject: a segment, product, office, law or person named in passing ("the Secretary of Energy is with us"). But a statement about the business of an energy or climate segment or customer (its demand, orders, prices, projects) does count;
- general business talk by an energy company that says nothing about energy itself: its strategy, earnings, guidance, acquisitions, financing or returns. Who is speaking never makes a passage an energy statement; what is said does. A utility on what a rate case means for its earnings is not energy; a utility on demand for power, its plants, fuel costs or the grid is.
Weather given only as the reason for a period's sales or costs is other_environment, not climate, unless a changing climate is mentioned.

Fields for each passage:
- climate, energy, other_environment: true or false.
- extent: how much of the passage the climate or energy statement takes up. "central": most of the passage. "part": a distinct part, a sentence or more. "passing": a clause, a list item or one short sentence. "none": neither climate nor energy is true.
- kind: what the main climate or energy statement does. "commitment": a target, pledge or plan for the speaker's own future action. "action": a decision made, or an action taken or under way (orders, rules, investments, results achieved). "claim": a description, explanation, opinion, forecast or argument. "question": it asks. "none": extent is "none".
- boilerplate: true when the passage is standard legal or procedural text (forward-looking-statement and safe-harbor notices, risk-factor lists, operator instructions, index or assurance tables); else false.
- evidence: the words of the passage that carry the climate or energy statement, copied exactly from the passage, at most 15 words in a row. "" when extent is "none".

Context: a passage may come with a "Context" line, the end of what was said just before it (for an answer, the end of the question). Use it only to understand what the passage refers to. Label the passage, never the context. If a short passage only makes sense with its context (an answer "Yes, we expect to get there by 2030" to a question about an emissions target), label what the passage says given that context."""


class Label(BaseModel):
    """One passage's label under ``c3-relevance-v2`` and later versions."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(..., description="Passage id.")
    climate: bool = Field(..., description="A statement about climate change or the response to it.")
    energy: bool = Field(..., description="A statement about energy as a system or a business.")
    other_environment: bool = Field(..., description="A statement about other environmental matters.")
    extent: str = Field(..., description="central, part, passing or none: how much of the passage the climate or energy statement takes up.")
    kind: str = Field(..., description="commitment, action, claim, question or none.")
    boilerplate: bool = Field(..., description="Standard legal or procedural text.")
    evidence: str = Field(..., description="Words of the passage that carry the statement (never committed for company text).")
    evidence_found: bool = Field(..., description="Whether the evidence is found word for word in the passage.")
    consistent: bool = Field(..., description="Whether extent and kind are 'none' exactly when neither climate nor energy is true.")

    @property
    def in_scope(self) -> bool:
        """A climate or energy statement of any extent."""
        return self.climate or self.energy


def get_prompt(rows: list[dict[str, str]]) -> str:
    """The user prompt for labelling ``rows`` (dicts with id, text, context). Pure."""
    parts = []
    for r in rows:
        context = f"Context: {r['context']}\n" if r.get("context") else ""
        parts.append(f"[{r['id']}]\n{context}Passage: {r['text']}")
    return f"{RULE_TEXT}\n\nPassages ({len(rows)}):\n\n" + "\n\n".join(parts)


def get_format() -> dict[str, Any]:
    """Strict JSON-schema response format for the labels. Pure."""
    label = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "id": {"type": "string"},
            "climate": {"type": "boolean"},
            "energy": {"type": "boolean"},
            "other_environment": {"type": "boolean"},
            "extent": {"type": "string", "enum": list(EXTENTS)},
            "kind": {"type": "string", "enum": list(KINDS)},
            "boilerplate": {"type": "boolean"},
            "evidence": {"type": "string"},
        },
        "required": ["id", "climate", "energy", "other_environment", "extent", "kind", "boilerplate", "evidence"],
    }
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "passage_labels",
            "strict": True,
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "properties": {"labels": {"type": "array", "items": label}},
                "required": ["labels"],
            },
        },
    }


def get_normal(text: str) -> str:
    """Lower-case letters and digits of ``text`` with single spaces, for word-for-word checks. Pure."""
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def get_labels(content: str, texts: dict[str, str]) -> tuple[dict[str, Label], list[str]]:
    """Parse and check a reply: every id of ``texts`` once, no unknown ids. Pure.

    ``texts`` maps the ids shown to the model to the passage texts. Each label records whether
    its evidence is found in the passage and whether its fields are consistent; neither is an
    error here (the caller decides whether to ask again).
    """
    try:
        rows = json.loads(content)["labels"]
    except (ValueError, KeyError, TypeError) as exc:
        return {}, [f"{type(exc).__name__}: {str(exc)[:200]}"]
    out: dict[str, Label] = {}
    errors = []
    for r in rows:
        rid = r.get("id")
        if rid not in texts:
            errors.append(f"unknown id {rid!r}")
        elif rid in out:
            errors.append(f"id {rid} labelled twice")
        else:
            scope = bool(r["climate"] or r["energy"])
            evidence = str(r["evidence"]).strip()
            found = (not evidence and not scope) or (bool(evidence) and get_normal(evidence) in get_normal(texts[rid]))
            consistent = (r["extent"] != "none") == scope and (r["kind"] != "none") == scope
            out[rid] = Label(
                id=rid, climate=bool(r["climate"]), energy=bool(r["energy"]), other_environment=bool(r["other_environment"]),
                extent=str(r["extent"]), kind=str(r["kind"]), boilerplate=bool(r["boilerplate"]), evidence=evidence,
                evidence_found=found, consistent=consistent,
            )
    missing = len(set(texts) - set(out))
    if missing:
        errors.append(f"{missing} passages unlabelled")
    return out, errors


def run_batch(
    client: Any, model: str, reasoning_effort: str, rows: list[dict[str, str]], max_attempts: int = 3
) -> tuple[dict[str, Label] | None, list[dict[str, Any]]]:
    """Label one batch, asking again while the reply is invalid. Side effects: calls the OpenAI API.

    ``rows`` are dicts with id, text and context. The model sees short ids (``p01``, ...) it cannot
    miscopy; labels come back keyed by the rows' own ids. A reply with inconsistent fields is asked
    for once more; if it stays inconsistent the labels are kept with ``consistent`` false. Output:
    the labels (None when no valid reply came) and one log entry per attempt (ids, tokens; no text).
    """
    short = {f"p{i + 1:02d}": r for i, r in enumerate(rows)}
    shown = [{"id": k, "text": r["text"], "context": r.get("context", "")} for k, r in short.items()]
    texts = {k: r["text"] for k, r in short.items()}
    logs: list[dict[str, Any]] = []
    best: dict[str, Label] | None = None
    for attempt in range(1, max_attempts + 1):
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": get_prompt(shown)}],
            max_completion_tokens=32000,
            reasoning_effort=reasoning_effort,
            response_format=get_format(),
        )
        content = response.choices[0].message.content or ""
        labels, errors = get_labels(content, texts)
        inconsistent = sum(not v.consistent for v in labels.values())
        logs.append({
            "attempt": attempt, "response_id": response.id, "reported_model": response.model,
            "finish_reason": response.choices[0].finish_reason, "validation_errors": errors[:20],
            "inconsistent": inconsistent, **get_usage(response),
        })
        if not errors:
            best = labels
            if not inconsistent or attempt >= 2:
                break
    if best is None:
        return None, logs
    return {short[k]["id"]: v.model_copy(update={"id": short[k]["id"]}) for k, v in best.items()}, logs


def get_agreement(a: dict[str, Label], b: dict[str, Label]) -> dict[str, float]:
    """Agreement of two coders on shared ids. Pure.

    Output: n; share agreeing on in scope (climate or energy) against not; Cohen's kappa of that;
    share in scope for each coder; among passages both put in scope, the share agreeing on
    climate, on extent and on kind; share agreeing on other_environment and on boilerplate.
    Extent and kind are compared only where both coders gave one (a person may leave them blank).
    """
    ids = sorted(set(a) & set(b))
    if not ids:
        return {"n": 0}
    n = len(ids)
    sa, sb = [a[i].in_scope for i in ids], [b[i].in_scope for i in ids]
    agree = sum(x == y for x, y in zip(sa, sb)) / n
    pa, pb = sum(sa) / n, sum(sb) / n
    expected = pa * pb + (1 - pa) * (1 - pb)
    both = [i for i in ids if a[i].in_scope and b[i].in_scope]

    def share(f: Any, among: list[str]) -> float:
        return round(sum(f(a[i]) == f(b[i]) for i in among) / len(among), 4) if among else 0.0

    return {
        "n": n, "in_scope_agreement": round(agree, 4),
        "in_scope_kappa": round((agree - expected) / (1 - expected), 4) if expected < 1 else 1.0,
        "in_scope_share_a": round(pa, 4), "in_scope_share_b": round(pb, 4), "both_in_scope": len(both),
        "climate_agreement_among_both": share(lambda x: x.climate, both),
        "extent_agreement_among_both": share(lambda x: x.extent, [i for i in both if a[i].extent and b[i].extent]),
        "kind_agreement_among_both": share(lambda x: x.kind, [i for i in both if a[i].kind and b[i].kind]),
        "other_environment_agreement": share(lambda x: x.other_environment, ids),
        "boilerplate_agreement": share(lambda x: x.boilerplate, ids),
    }
