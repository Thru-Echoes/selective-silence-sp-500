"""Step PL of the call pilot: code checks on turn-level calls, call and presidential passages,
and the generation, labelling and author-reference sets.

Call passages come from turn-level calls of the pilot companies that pass the
P1 code checks; presidential passages come from explore-side spoken documents
of the existing passage pool that no earlier model or person read. The two
sets share no parent document or call event and no 8-word run, and are drawn
by salted hashes. Passage text never enters the repository.

Exports: ``ROLE_SECTIONS``, ``PRES_TERMS``, ``QUOTAS``, ``COMPANY_ALIASES``,
``CallCheck``, ``get_plain``, ``get_call_check``, ``get_call_passages``, ``get_set_draw``,
``get_author_reference``, ``get_neutral_id``.
"""

from __future__ import annotations

import hashlib
import re

import pandas as pd
from label_discovery.passages import (
    ChunkingRule,
    get_keyword_matches,
    get_normalized_words,
    get_paragraphs,
    get_passages,
    get_text_sha256,
    get_word_ngrams,
)
from label_exploration.passages import get_reserve_value
from pydantic import BaseModel, ConfigDict, Field

ROLE_SECTIONS = ("management_prepared", "management_answer", "analyst_question")
PRES_TERMS = ("obama", "trump_1", "biden", "trump_2")
# Passages per stratum: generation and labelling sets, presidential by term, calls by
# role and section (labelling calls also split by high-exposure sector, 17/17/16 each).
QUOTAS = {
    "generation": {"presidential": 30, "call": 40},
    "labelling": {"presidential": 25, "call": {True: (17, 17, 16), False: (17, 17, 16)}},
}
MAX_PER_PARENT = 3
NGRAM = 8
# Names a pilot company's own calls use in their opening (current and former names).
COMPANY_ALIASES: dict[str, tuple[str, ...]] = {
    "DD": ("dupont", "du pont", "dowdupont"),
    "ITW": ("illinois tool works", "itw"),
    "DE": ("deere",),
    "XRX": ("xerox",),
    "D": ("dominion",),
    "VTR": ("ventas",),
    "TSLA": ("tesla",),
    "SNPS": ("synopsys",),
    "PEP": ("pepsico", "pepsi"),
    "UBER": ("uber",),
}


class CallCheck(BaseModel):
    """P1 code checks on one turn-level call, over its full text."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    native_key: str = Field(..., description="Row key in the turn-level dataset.")
    company_unit: str = Field(..., description="Company unit.")
    n_chars: int = Field(..., ge=0, description="Characters of the full transcript.")
    n_turns: int = Field(..., ge=0, description="Speaker turns (not header lines).")
    turn_coverage: float = Field(..., ge=0, description="Share of characters inside turns.")
    qa_found: bool = Field(..., description="Whether any turn is in the Q&A section.")
    repeated_paragraphs: int = Field(
        ..., ge=0, description="Paragraphs of 40+ characters seen twice."
    )
    name_in_opening: bool = Field(
        ..., description="Company name or alias in the first 2,000 characters."
    )
    passed: bool = Field(..., description="Name found, at least 10 turns, coverage at least 0.8.")


def get_plain(text: str) -> str:
    """Lower-case text without dots, apostrophes and exclamation marks, spaces collapsed. Pure."""
    import unicodedata

    t = unicodedata.normalize("NFKD", text.lower())
    t = "".join(c for c in t if not unicodedata.combining(c))
    t = re.sub(r"[.!'’`]", "", t)
    return re.sub(r"\s+", " ", t)


def get_call_check(
    native_key: str,
    unit: str,
    content: str,
    turns: list[dict],
    aliases: tuple[str, ...] | None = None,
    ticker: str | None = None,
    plain: bool = False,
    opening_at: int = 0,
) -> CallCheck:
    """Run the P1 code checks on one call. Pure.

    A call passes when its company's name (or a recorded former name; the
    given ``aliases``, else ``COMPANY_ALIASES``) is in the opening 2,000
    characters, it has at least 10 speaker turns, and at
    least 80% of its characters fall inside speaker turns. With ``plain``,
    names are compared without punctuation (so "D.R. Horton" matches
    "dr horton" and "McDonald’s" matches "mcdonalds"); with ``ticker``, the
    ticker in capitals also counts as the name; ``opening_at`` moves the
    opening to where the speech starts (after web metadata).
    """
    speech = [t for t in turns if t.get("role") not in ("header", None)]
    inside = sum(len(t.get("text") or "") for t in speech)
    n = len(content)
    paras = [
        p.strip() for t in speech for p in (t.get("text") or "").split("\n") if len(p.strip()) >= 40
    ]
    repeated = len(paras) - len(set(paras))
    if aliases is None:
        aliases = COMPANY_ALIASES.get(unit, (unit.lower(),))
    head = content[opening_at : opening_at + 2000]
    opening = head.lower()
    if plain:
        opening = get_plain(opening)
        aliases = tuple(get_plain(a) for a in aliases)
    named = any(re.search(rf"\b{re.escape(a)}", opening) for a in aliases if a)
    if ticker and len(ticker) >= 2:
        named = named or bool(re.search(rf"\b{re.escape(ticker)}\b", head))
    coverage = inside / n if n else 0.0
    return CallCheck(
        native_key=native_key,
        company_unit=unit,
        n_chars=n,
        n_turns=len(speech),
        turn_coverage=round(coverage, 4),
        qa_found=any(t.get("section") == "qa" for t in speech),
        repeated_paragraphs=repeated,
        name_in_opening=named,
        passed=named and len(speech) >= 10 and coverage >= 0.8,
    )


def _role_section(turn: dict) -> str | None:
    role, section = turn.get("role"), turn.get("section")
    if role == "management" and section == "prepared":
        return "management_prepared"
    if role == "management" and section == "qa":
        return "management_answer"
    if role == "analyst" and section == "qa":
        return "analyst_question"
    return None


def get_call_passages(
    native_key: str, group_id: str, unit: str, turns: list[dict], rule: ChunkingRule
) -> list[dict]:
    """Keyword-matched passages of one call's management and analyst turns. Pure.

    Each turn is cut into passages with the presidential pool's chunking rule
    (line breaks inside a turn are paragraph breaks) and kept when a keyword
    of the pool's list matches. Output: dicts with passage_id, parent
    (the call event), company_unit, stratum (role and section), text,
    text_sha256, n_words, keywords.
    """
    out = []
    for t in turns:
        rs = _role_section(t)
        if rs is None or not t.get("text"):
            continue
        paras = get_paragraphs((t["text"] or "").replace("\n", "\n\n"))
        for k, text in enumerate(get_passages(paras, rule)):
            kw = get_keyword_matches(text)
            if not kw:
                continue
            out.append(
                {
                    "passage_id": f"{native_key}|t{t['i']}|p{k}",
                    "parent": group_id,
                    "company_unit": unit,
                    "stratum": rs,
                    "text": text,
                    "text_sha256": get_text_sha256(text),
                    "n_words": len(text.split()),
                    "keywords": ";".join(kw),
                }
            )
    return out


def get_neutral_id(passage_id: str) -> str:
    """A neutral id that reveals nothing about the passage. Pure."""
    return "x" + hashlib.sha256(f"pl-neutral-v0:{passage_id}".encode()).hexdigest()[:10]


def get_set_draw(candidates: pd.DataFrame, high_units: set[str]) -> pd.DataFrame:
    """Draw the generation and labelling sets. Pure.

    Inputs: candidate passages (columns passage_id, source, stratum, parent,
    company_unit, text), and the company units in high-exposure sectors.
    Each parent (presidential document or call event) goes to one set by a
    salted hash; inside a set, passages are taken in salted-hash order up to
    each stratum's quota, at most ``MAX_PER_PARENT`` per parent, skipping any
    passage that shares an 8-word run with a passage already taken (in
    either set). Output: the taken passages with a ``set`` column.

    Raises
    ------
    ValueError : If any quota cannot be met.
    """
    c = candidates.copy()
    c["set"] = [
        "generation" if get_reserve_value("pl-parent-v0", p) < 0.5 else "labelling"
        for p in c["parent"]
    ]
    c["order"] = [get_reserve_value("pl-order-v0", p) for p in c["passage_id"]]
    c = c.sort_values("order")
    grams = {
        pid: get_word_ngrams(get_normalized_words(t), NGRAM)
        for pid, t in zip(c["passage_id"], c["text"])
    }
    taken: list[str] = []
    seen: set[tuple[str, ...]] = set()
    per_parent: dict[tuple[str, str], int] = {}

    def _fill(pool: pd.DataFrame, n: int, label: str) -> None:
        got = 0
        for pid, parent, set_name in zip(pool["passage_id"], pool["parent"], pool["set"]):
            if got == n:
                break
            if per_parent.get((set_name, parent), 0) >= MAX_PER_PARENT or grams[pid] & seen:
                continue
            taken.append(pid)
            seen.update(grams[pid])
            per_parent[(set_name, parent)] = per_parent.get((set_name, parent), 0) + 1
            got += 1
        if got < n:
            raise ValueError(f"quota not met for {label}: {got} of {n}")

    for set_name in ("generation", "labelling"):
        s = c.loc[c["set"] == set_name]
        pres_quota = QUOTAS[set_name]["presidential"]
        for term in PRES_TERMS:
            pool = s.loc[(s["source"] == "presidential") & (s["stratum"] == term)]
            _fill(pool, int(pres_quota), f"{set_name} presidential {term}")  # type: ignore[arg-type]
        call_quota = QUOTAS[set_name]["call"]
        calls = s.loc[s["source"] == "call"]
        if isinstance(call_quota, int):
            for rs in ROLE_SECTIONS:
                _fill(calls.loc[calls["stratum"] == rs], call_quota, f"{set_name} call {rs}")
        else:
            for high, counts in call_quota.items():
                part = calls.loc[calls["company_unit"].isin(sorted(high_units)) == high]
                for rs, n in zip(ROLE_SECTIONS, counts):
                    label = f"{set_name} call {rs} high_exposure={high}"
                    _fill(part.loc[part["stratum"] == rs], n, label)
    out = c.loc[c["passage_id"].isin(taken)].drop(columns=["order"])
    return pd.DataFrame(out)


def get_author_reference(sets: pd.DataFrame, n_per_source: int = 30) -> set[str]:
    """The author-reference passages: per source, the first ``n_per_source`` labelling-set
    passages in salted-hash order. Pure."""
    lab = sets.loc[sets["set"] == "labelling"]
    chosen: set[str] = set()
    for source in ("presidential", "call"):
        ids = sorted(
            lab.loc[lab["source"] == source, "passage_id"],
            key=lambda p: get_reserve_value("pl-author-v0", p),
        )
        if len(ids) < n_per_source:
            raise ValueError(f"only {len(ids)} {source} passages for the author reference")
        chosen.update(ids[:n_per_source])
    return chosen
