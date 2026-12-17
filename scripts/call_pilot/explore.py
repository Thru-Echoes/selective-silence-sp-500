"""Exploration: do a passage's nearest neighbours come from the same dataset, source or company?

EXPLORATORY. Passages are drawn from every dataset on hand: presidential
spoken documents, the three call datasets, and the existing corporate report
passages. Two call datasets have no parser yet, so this module carries a
minimal turn splitter for each (speaker turns only, no role or section),
good enough to cut keyword-matched passages for an exploration and labelled
as such. For each encoder setup, a table gives, for passages of each label
value, the share of their nearest neighbours carrying each label value, next
to the share expected from the sample's make-up.

Exports: ``FLAT_SPEAKER_RE``, ``FOOL_SPEAKER_RE``, ``get_flat_turns``,
``get_fool_turns``, ``get_turn_passages``, ``get_neighbor_table``,
``get_family_shares``, ``get_centered``, ``get_distinctive_words``,
``get_composition``.
"""

from __future__ import annotations

import re

import numpy as np
from label_discovery.passages import (
    ChunkingRule,
    get_keyword_matches,
    get_paragraphs,
    get_passages,
    get_text_sha256,
)

# "Name : " after the start or a sentence end (the flat S&P 500 transcripts).
FLAT_SPEAKER_RE = re.compile(
    r"(?:^|(?<=[.?!\"'’”\]\)])\s)([A-Z][\w.'’\-]*(?:\s[A-Z][\w.'’\-]*){0,4})\s:\s"
)
# A line holding only "Name:" (the Fool transcripts).
FOOL_SPEAKER_RE = re.compile(r"^([A-Z][^\n:]{0,60}):[ \t]*$", re.MULTILINE)
_FOOL_END_RE = re.compile(
    r"\n(?:Call participants:|More [A-Z][\w.]* analysis|All earnings call transcripts)"
)


def get_flat_turns(text: str) -> list[dict[str, str]]:
    """Speaker turns of a transcript with inline "Name : " labels. Pure.

    Output: dicts with ``speaker`` and ``text``, in order; text before the
    first label is dropped.
    """
    text = text.lstrip("\ufeff").strip()
    marks = list(FLAT_SPEAKER_RE.finditer(text))
    turns = []
    for m, nxt in zip(marks, marks[1:] + [None]):
        body = text[m.end() : nxt.start() if nxt else len(text)].strip()
        if body:
            turns.append({"speaker": m.group(1).strip(), "text": body})
    return turns


_FOOL_SECTIONS = {"Prepared Remarks:": "prepared", "Questions & Answers:": "qa"}


def _get_fool_legacy_turns(text: str) -> list[dict[str, str]]:
    """Turns of an older Fool record: section headers, then a speaker's name on its own
    line (optionally followed by "--" and a title), then the speech. Speaker names come from
    the participant list at the end ("Name", "--", "Title"), plus "Operator". Pure.
    """
    lines = text.split("\n")
    names = {"Operator"}
    for i in range(len(lines) - 1):
        if lines[i + 1].strip() == "--" and lines[i].strip():
            names.add(lines[i].strip())
    start = text.find("Prepared Remarks:")
    end = _FOOL_END_RE.search(text, start)
    body = text[start : end.start() if end else len(text)].split("\n")
    turns: list[dict[str, str]] = []
    section, speaker, buf, skip = "", "", [], 0
    for i, raw in enumerate(body):
        line = raw.strip()
        if skip:
            skip -= 1
            continue
        if line in _FOOL_SECTIONS or line in names:
            if speaker and "".join(buf).strip():
                turns.append(
                    {"speaker": speaker, "section": section, "text": "\n".join(buf).strip()}
                )
            buf = []
            if line in _FOOL_SECTIONS:
                section, speaker = _FOOL_SECTIONS[line], ""
            else:
                speaker = line
                if i + 2 < len(body) and body[i + 1].strip() == "--":
                    skip = 2  # the "--" line and the title
            continue
        if speaker:
            buf.append(line)
    if speaker and "".join(buf).strip():
        turns.append({"speaker": speaker, "section": section, "text": "\n".join(buf).strip()})
    return turns


def get_fool_turns(text: str) -> list[dict[str, str]]:
    """Speaker turns of a Fool transcript, in either of its two layouts. Pure.

    Older records have "Prepared Remarks:" and "Questions & Answers:" headers
    and speaker names on their own lines (``_get_fool_legacy_turns``); newer
    ones put "Name:" on its own line. Web metadata before the first speaker
    and the participant list after the end markers are dropped.
    """
    if "Prepared Remarks:" in text:
        return _get_fool_legacy_turns(text)
    end = _FOOL_END_RE.search(text)
    body = text[: end.start()] if end else text
    marks = list(FOOL_SPEAKER_RE.finditer(body))
    turns = []
    for m, nxt in zip(marks, marks[1:] + [None]):
        part = body[m.end() : nxt.start() if nxt else len(body)].strip()
        if part:
            turns.append({"speaker": m.group(1).strip(), "text": part})
    return turns


def get_turn_passages(
    native_key: str, group_id: str, unit: str, dataset: str, turns: list[dict], rule: ChunkingRule
) -> list[dict]:
    """Keyword-matched passages of a call's speaker turns, operator turns left out. Pure.

    Line breaks inside a turn are paragraph breaks, as for the turn-level
    dataset. Output: dicts with passage_id, parent (the call event), company
    unit, dataset, stratum ('unknown': no role or section), text and hash,
    words and keywords.
    """
    out = []
    for i, t in enumerate(turns):
        if t["speaker"].lower() == "operator" or not t["text"]:
            continue
        paras = get_paragraphs(t["text"].replace("\n", "\n\n"))
        for k, text in enumerate(get_passages(paras, rule)):
            kw = get_keyword_matches(text)
            if not kw:
                continue
            out.append(
                {
                    "passage_id": f"{dataset}|{native_key}|t{i}|p{k}",
                    "parent": group_id,
                    "company_unit": unit,
                    "dataset": dataset,
                    "stratum": "unknown",
                    "text": text,
                    "text_sha256": get_text_sha256(text),
                    "n_words": len(text.split()),
                    "keywords": ";".join(kw),
                }
            )
    return out


def get_neighbor_table(
    nbrs: np.ndarray, labels: list[str], parents: list[str]
) -> dict[str, dict[str, dict[str, float]]]:
    """For passages of each label value, where their neighbours come from. Pure.

    Inputs: neighbour indices (same-parent passages already excluded),
    each passage's label and parent. Output: for each label value ``a``,
    ``observed[b]`` (mean share of a passage's neighbours with label ``b``)
    and ``expected[b]`` (mean share of passages of other parents with label
    ``b``, the make-up a neighbour drawn at random would have).
    """
    lab = np.asarray(labels)
    par = np.asarray(parents)
    values = sorted(set(labels))
    out: dict[str, dict[str, dict[str, float]]] = {}
    for a in values:
        rows = np.flatnonzero(lab == a)
        obs, exp = {}, {}
        for b in values:
            obs[b] = round(float((lab[nbrs[rows]] == b).mean()), 4)
            shares = []
            for r in rows:
                other = par != par[r]
                shares.append((lab[other] == b).mean())
            exp[b] = round(float(np.mean(shares)), 4)
        out[a] = {"n": {"passages": int(len(rows))}, "observed": obs, "expected": exp}
    return out


def get_family_shares(families: list[set[str]], groups: list[str]) -> dict[str, dict[str, float]]:
    """Share of each group's passages that match each keyword family. Pure."""
    out: dict[str, dict[str, float]] = {}
    g = np.asarray(groups)
    names = sorted(set().union(*families))
    for value in sorted(set(groups)):
        rows = np.flatnonzero(g == value)
        out[value] = {n: round(float(np.mean([n in families[r] for r in rows])), 4) for n in names}
    return out


def get_centered(emb: np.ndarray, groups: list[str]) -> np.ndarray:
    """Embeddings with each group's mean vector subtracted, then L2-normalized. Pure."""
    g = np.asarray(groups)
    out = emb.astype(np.float64).copy()
    for value in set(groups):
        m = g == value
        out[m] -= out[m].mean(axis=0)
    return (out / np.linalg.norm(out, axis=1, keepdims=True)).astype(np.float32)


def get_distinctive_words(
    texts: list[str], in_cluster: np.ndarray, top: int = 12, min_count: int = 5
) -> list[str]:
    """Words most over-represented in a cluster against the rest (smoothed log ratio). Pure.

    English stop words, numbers and words seen fewer than ``min_count`` times
    in the cluster are left out.
    """
    from collections import Counter

    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

    def words(t: str) -> list[str]:
        return [
            w
            for w in re.findall(r"[a-z][a-z'\-]+", t.lower())
            if w not in ENGLISH_STOP_WORDS and len(w) > 2
        ]

    inside, outside = Counter(), Counter()
    for t, m in zip(texts, in_cluster):
        (inside if m else outside).update(words(t))
    n_in, n_out = sum(inside.values()) or 1, sum(outside.values()) or 1
    score = {
        w: np.log((c + 1) / n_in) - np.log((outside[w] + 1) / n_out)
        for w, c in inside.items()
        if c >= min_count
    }
    return [w for w, _ in sorted(score.items(), key=lambda x: (-x[1], x[0]))[:top]]


def get_composition(values: list[str], rows: np.ndarray) -> dict[str, float]:
    """Shares of each value among ``rows``, largest first. Pure."""
    v = np.asarray(values)[rows]
    names, counts = np.unique(v, return_counts=True)
    order = np.argsort(-counts)
    return {str(names[i]): round(float(counts[i] / len(v)), 3) for i in order}
