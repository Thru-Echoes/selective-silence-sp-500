"""Packets for reviewing how the case-3 text is selected. EXPLORATORY.

Each packet shows a reader passages from three piles per source group, with
the source of every passage: kept by the current rule, dropped by the
relevance label after matching the keyword list, and dropped by the keyword
list. Report passages that matched the list but never went to the model form
their own pile. Passes draw disjoint passages, so their judgments rest on
different text.

Exports: ``GROUP_NAMES``, ``GROUP_TAGS``, ``PILES``, ``GENERAL_PLAN``,
``DEEP_PLANS``, ``ADJACENT_TERMS``, ``SYSTEM``, ``TASK``, ``PacketRecord``,
``get_pile``, ``get_cells``, ``get_draw``, ``get_packet``, ``get_adjacent_counts``,
``get_climate_word_labels``, ``get_long_quotes``.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

GROUP_NAMES = {
    "pres_speech": "Presidential speech",
    "pres_written": "Presidential written acts",
    "calls_management": "Earnings calls: management",
    "calls_questions": "Earnings calls: analyst questions",
    "reports": "Company sustainability reports",
}
GROUP_TAGS = {"pres_speech": "PS", "pres_written": "PW", "calls_management": "CM", "calls_questions": "CQ", "reports": "CR"}
PILES = {
    "kept": ("K", "Kept by the current rule (matched the word list and labelled climate, energy or both)"),
    "label_dropped": ("L", "Matched the word list, then dropped by the relevance label (neither or cannot tell)"),
    "matched_unlabelled": ("M", "Matched the word list but never went to the relevance label (label unknown)"),
    "word_dropped": ("W", "Dropped by the word list (no keyword in the passage)"),
}
TERM_NAMES = {"obama": "Obama (second term)", "trump_1": "Trump (first term)", "biden": "Biden", "trump_2": "Trump (second term)"}
RELEVANT = frozenset({"climate", "energy", "both"})
# Passages per source group and pile in a general pass (about 200 in all).
GENERAL_PLAN = {
    g: ({"kept": 10, "matched_unlabelled": 12, "word_dropped": 18} if g == "reports"
        else {"kept": 10, "label_dropped": 12, "word_dropped": 18})
    for g in GROUP_NAMES
}
# Passages per source group and pile in each deep pass (about 400 in all).
DEEP_PLANS = {
    "presidential": {g: {"kept": 40, "label_dropped": 60, "word_dropped": 100} for g in ("pres_speech", "pres_written")},
    "calls": {
        "calls_management": {"kept": 48, "label_dropped": 72, "word_dropped": 120},
        "calls_questions": {"kept": 32, "label_dropped": 48, "word_dropped": 80},
    },
    "reports": {"reports": {"kept": 80, "matched_unlabelled": 120, "word_dropped": 200}},
}
# Crude word patterns for subjects next to climate and energy, counted in the dropped passages.
ADJACENT_TERMS = {
    "environment": r"\benvironment(?:al|ally)?\b|\bpollut\w*|\bconservation\b|\becosystems?\b|\bbiodiversity\b|\bepa\b",
    "sustainability": r"\bsustainab\w*|\besg\b|\brecycl\w*|\bwaste\b",
    "weather_disasters": r"\bweather\b|\bstorms?\b|\bhurricanes?\b|\bfloods?\b|\bflooding\b|\bdisasters?\b|\bresilien\w*",
    "water": r"\bwater\b",
    "regulation": r"\bregulat\w*|\bderegulat\w*|\bpermit(?:s|ting)?\b|\bmandates?\b",
    "trade_industry": r"\btariffs?\b|\bsupply chains?\b|\bmanufactur\w*|\binfrastructure\b",
    "economy": r"\binflation\b|\bjobs\b|\btax(?:es)?\b|\bprices?\b",
}
_ADJACENT = {k: re.compile(v, re.IGNORECASE) for k, v in ADJACENT_TERMS.items()}
# Keyword ids of the list that name climate change or emissions (not energy, not weather hazards).
CLIMATE_WORDS = frozenset({"climate", "global_warming", "greenhouse", "carbon", "co2", "emissions", "net_zero",
                           "decarbonization", "methane", "climate_treaties"})
_QUOTE = re.compile(r"[\"“]([^\"“”]{20,})[\"”]")

SYSTEM = (
    "You are an independent senior methodologist in computational text analysis and environmental policy discourse. "
    "You think for yourself, are concrete and specific, and say what you actually recommend, including when that "
    "means telling the researcher that an earlier choice was wrong or that it was right. Write plain markdown. "
    "Never use em dashes or emoji."
)

TASK = """# Your task

Read the brief and every passage in the packet. Then judge, in your own way, whether this data is selected and
prepared the right way for what the research is trying to do. There is no length limit and no fixed format.
Reason it through and say what you think. Please make sure these are covered somewhere:

1. **Can the data and the maps be used as they are?** For what, and for what not. Be direct.
2. **Each limit in section 2 of the brief** (the held-back half of documents and companies, the 100-company
   sample, the cap of 10 per call, the cap of 15 per company and year, the draw of 691 and the match to 265, forming
   the map from written text only, the passage cut): keep, change or drop. Give the strongest reason for it and the
   strongest reason against it, then your call.
3. **What should be in scope?** The researcher finds "only climate and energy" too narrow and wants a much less
   strict rule. Say what the rule should be for these research aims, in words a model or a person could apply.
   Weigh the alternatives: a wider subject; keeping the passages around a match; keeping whole documents that have
   a match; no subject filter at all; labelling every passage and deleting nothing. Name the passages in your packet
   that the current rule dropped and you would keep, and the kept ones you would drop, by id, with a few words on
   why. From your packet, estimate roughly what share of each pile your rule would keep.
4. **What the selection does to interpretation.** Which things seen so far (section 3) could be produced by the
   selection itself, and which should survive a change.
5. **What to do next, in order.** Start with what is cheap and tells the most. Say what can be reused and what has
   to be rebuilt.
6. Anything else you notice in the passages or the design that the researcher should know.

When you cite a passage use its id. Quote company report or call text at most eight words at a time; presidential
text may be quoted at any length."""


class PacketRecord(BaseModel):
    """Which passages one pass was shown (ids only)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(..., description="Pass name.")
    kind: str = Field(..., description="'general' or the source a deep pass covers.")
    ids: dict[str, str] = Field(..., description="Packet id to passage id.")
    counts: dict[str, int] = Field(..., description="Passages shown per 'group|pile'.")
    words: int = Field(..., description="Words of passage text in the packet.")


def get_pile(keywords: str, relevance: str) -> str:
    """Pile of one passage from its keyword matches and relevance label. Pure."""
    if not keywords:
        return "word_dropped"
    if relevance in RELEVANT:
        return "kept"
    if relevance == "not_labelled":
        return "matched_unlabelled"
    return "label_dropped"


def get_cells(rows: list[dict[str, Any]], order: dict[str, float]) -> dict[tuple[str, str], list[dict[str, Any]]]:
    """Rows per (group, pile), each list in the order of ``order`` (passage id to hash value). Pure."""
    cells: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in rows:
        cells.setdefault((r["group"], get_pile(r["keywords"], r["relevance"])), []).append(r)
    return {k: sorted(v, key=lambda r: (order[r["id"]], r["id"])) for k, v in cells.items()}


def get_draw(
    cells: dict[tuple[str, str], list[dict[str, Any]]], plan: dict[str, dict[str, int]], used: dict[tuple[str, str], int]
) -> dict[tuple[str, str], list[dict[str, Any]]]:
    """The next ``plan`` rows of every cell after the ``used`` ones. Mutates ``used``.

    Raises ValueError when a cell has too few rows left, so that no pass is silently short.
    """
    out = {}
    for group, piles in plan.items():
        for pile, n in piles.items():
            start = used.get((group, pile), 0)
            got = cells.get((group, pile), [])[start : start + n]
            if len(got) < n:
                raise ValueError(f"{group}|{pile}: {len(got)} passages left, {n} needed")
            used[(group, pile)] = start + n
            out[(group, pile)] = got
    return out


def get_packet(name: str, kind: str, draw: dict[tuple[str, str], list[dict[str, Any]]]) -> tuple[str, PacketRecord]:
    """Markdown packet of one pass and its record. Pure."""
    parts = ["# Packet of passages", ""]
    ids: dict[str, str] = {}
    counts: dict[str, int] = {}
    words = 0
    for group in GROUP_NAMES:
        piles = [p for p in PILES if (group, p) in draw]
        if not piles:
            continue
        parts += [f"## {GROUP_NAMES[group]}", ""]
        for pile in piles:
            tag, text = PILES[pile]
            parts += [f"### {text}", ""]
            for i, r in enumerate(draw[(group, pile)], start=1):
                pid = f"{GROUP_TAGS[group]}-{tag}-{i:02d}"
                ids[pid] = r["id"]
                meta = [TERM_NAMES.get(r["term"], r["term"]), str(r["year"]), str(r["stratum"]).replace("_", " ")]
                if r["owner"] != "president":
                    meta.insert(0, f"company {r['owner']}")
                if r["keywords"]:
                    meta.append(f"keywords: {r['keywords'].replace(';', ', ')}")
                if pile in ("kept", "label_dropped"):
                    meta.append(f"label: {r['relevance']}")
                parts += [f"**[{pid}]** {' | '.join(meta)}", "", r["text"], ""]
                words += len(r["text"].split())
            counts[f"{group}|{pile}"] = len(draw[(group, pile)])
    return "\n".join(parts), PacketRecord(name=name, kind=kind, ids=ids, counts=counts, words=words)


def get_adjacent_counts(texts: list[str]) -> dict[str, int]:
    """Passages matching each ``ADJACENT_TERMS`` pattern, any of the first four, and any at all. Pure."""
    out = {k: 0 for k in ADJACENT_TERMS} | {"any_environment_side": 0, "any": 0, "passages": len(texts)}
    env = ("environment", "sustainability", "weather_disasters", "water")
    for t in texts:
        hit = {k for k, p in _ADJACENT.items() if p.search(t)}
        for k in hit:
            out[k] += 1
        out["any_environment_side"] += bool(hit & set(env))
        out["any"] += bool(hit)
    return out


def get_climate_word_labels(rows: Iterable[tuple[str, str, str]]) -> dict[str, dict[str, int]]:
    """Per group: how the passages that contain a climate word were labelled. Pure.

    ``rows`` holds (group, keywords joined by ';', relevance label) of keyword-matched passages.
    Output per group: passages with a climate word, and their count per label ('not_labelled'
    when the passage never went to the model).
    """
    out: dict[str, dict[str, int]] = {}
    for group, keywords, relevance in rows:
        if not CLIMATE_WORDS & set(keywords.split(";")):
            continue
        c = out.setdefault(group, {"with_climate_word": 0})
        c["with_climate_word"] += 1
        c[relevance] = c.get(relevance, 0) + 1
    return dict(sorted(out.items()))


def get_long_quotes(output: str, company_texts: list[str], max_words: int = 8) -> list[str]:
    """Quoted spans of ``output`` longer than ``max_words`` words that occur in a company passage. Pure."""
    norm = [" ".join(t.split()).lower() for t in company_texts]
    hits = []
    for m in _QUOTE.finditer(output):
        q = " ".join(m.group(1).split())
        if len(q.split()) > max_words and any(q.lower().strip(" .,;:") in t for t in norm):
            hits.append(q)
    return hits
