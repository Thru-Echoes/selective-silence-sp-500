"""Speaker-turn parsers for the two call datasets without turn structure (step P1).

The turn-level dataset already gives each turn a speaker, a role and a
section. The flat S&P 500 transcripts put "Name : " labels inline; the Fool
transcripts come in two layouts: older records with "Prepared Remarks:" and
"Questions & Answers:" headers, each speaker's name on its own line with a
title line, and a participant list at the end; newer records with "Name:"
on its own line. Every parser returns turns in the turn-level dataset's
shape (``i``, ``speaker``, ``role``, ``section``, ``text``), so the same
passage rule applies to all three datasets.

Roles and sections, where the layout does not state them, follow fixed
rules: the questions-and-answers section starts at the first operator turn
that mentions a question after someone else has spoken; in it, a speaker
who first speaks right after an operator turn and did not speak in the
prepared remarks is an analyst; everyone else but the operator is
management. ``get_role_agreement`` checks these rules against the
turn-level dataset on call events held in both.

Exports: ``get_flat_turns``, ``get_fool_turns``, ``set_roles_and_sections``,
``get_name_key``, ``get_role_agreement``, ``get_company_aliases``,
``VERSION_PREFERENCE``.
"""

from __future__ import annotations

import re

# One version per call event: the first dataset in this order that holds it.
VERSION_PREFERENCE = ("sp500_call_turns", "sp500_transcripts", "fool_transcripts")

_FLAT_SPEAKER_RE = re.compile(
    r"(?:^|(?<=[.?!\"'’”\]\)])\s)([A-Z][\w.'’\-]*(?:\s[A-Z][\w.'’\-]*){0,4})\s:\s"
)
_FOOL_SPEAKER_RE = re.compile(r"^([A-Z][^\n:]{0,60}):[ \t]*$", re.MULTILINE)
_FOOL_END_RE = re.compile(
    r"\n(?:Call participants:|More [A-Z][\w.]* analysis|All earnings call transcripts)"
)
_SECTIONS = {"Prepared Remarks:": "prepared", "Questions & Answers:": "qa"}


def _is_operator(name: str) -> bool:
    return name.strip().lower() in ("operator", "conference operator", "moderator")


def set_roles_and_sections(turns: list[dict]) -> list[dict]:
    """Give turns without stated roles a role and a section by the fixed rules. Pure.

    Input: turns with ``speaker`` and ``text`` (``section`` kept when already
    stated). Output: new dicts with ``i``, ``speaker``, ``role`` (operator,
    management, analyst) and ``section`` (prepared, qa).
    """
    qa_start = len(turns)
    if not any(t.get("section") for t in turns):
        seen_other = False
        for i, t in enumerate(turns):
            if _is_operator(t["speaker"]):
                if seen_other and "question" in t["text"].lower():
                    qa_start = i
                    break
            else:
                seen_other = True
    sections = [
        t.get("section") or ("qa" if i >= qa_start else "prepared") for i, t in enumerate(turns)
    ]
    prepared_names = {
        get_name_key(t["speaker"])
        for t, s in zip(turns, sections)
        if s == "prepared" and not _is_operator(t["speaker"])
    }
    analysts: set[str] = set()
    for i, (t, s) in enumerate(zip(turns, sections)):
        if s != "qa" or _is_operator(t["speaker"]) or i == 0:
            continue
        key = get_name_key(t["speaker"])
        if _is_operator(turns[i - 1]["speaker"]) and key not in prepared_names:
            analysts.add(key)
    out = []
    for i, (t, s) in enumerate(zip(turns, sections)):
        key = get_name_key(t["speaker"])
        role = t.get("role") or (
            "operator"
            if _is_operator(t["speaker"])
            else "analyst"
            if key in analysts
            else "management"
        )
        out.append({"i": i, "speaker": t["speaker"], "role": role, "section": s, "text": t["text"]})
    return out


def get_flat_turns(text: str) -> list[dict]:
    """Turns of a flat transcript with inline "Name : " labels, with roles and sections. Pure."""
    text = text.lstrip("\ufeff").strip()
    marks = list(_FLAT_SPEAKER_RE.finditer(text))
    raw = []
    for m, nxt in zip(marks, marks[1:] + [None]):
        body = text[m.end() : nxt.start() if nxt else len(text)].strip()
        if body:
            raw.append({"speaker": m.group(1).strip(), "text": body})
    return set_roles_and_sections(raw)


def _get_fool_legacy(text: str) -> list[dict]:
    lines = text.split("\n")
    titles: dict[str, str] = {"Operator": "Operator"}
    for i in range(len(lines) - 2):
        if lines[i + 1].strip() == "--" and lines[i].strip():
            titles.setdefault(lines[i].strip(), lines[i + 2].strip())
    start = text.find("Prepared Remarks:")
    end = _FOOL_END_RE.search(text, start)
    body = text[start : end.start() if end else len(text)].split("\n")
    raw: list[dict] = []
    section, speaker, buf, skip = "", "", [], 0

    def _flush() -> None:
        if speaker and "".join(buf).strip():
            title = titles.get(speaker, "")
            role = (
                "operator"
                if _is_operator(speaker)
                else "analyst"
                if title.lower().endswith("analyst")
                else "management"
            )
            raw.append(
                {
                    "speaker": speaker,
                    "role": role,
                    "section": section,
                    "text": "\n".join(buf).strip(),
                }
            )

    for i, line_raw in enumerate(body):
        line = line_raw.strip()
        if skip:
            skip -= 1
            continue
        if line in _SECTIONS or line in titles:
            _flush()
            buf = []
            if line in _SECTIONS:
                section, speaker = _SECTIONS[line], ""
            else:
                speaker = line
                if i + 2 < len(body) and body[i + 1].strip() == "--":
                    skip = 2
            continue
        if speaker:
            buf.append(line)
    _flush()
    return [{"i": i, **t} for i, t in enumerate(raw)]


def get_fool_turns(text: str) -> list[dict]:
    """Turns of a Fool transcript in either layout, with roles and sections. Pure.

    Older records state sections and titles (an analyst's title ends in
    "Analyst"); newer ones get roles and sections by the fixed rules.
    """
    if "Prepared Remarks:" in text:
        return _get_fool_legacy(text)
    end = _FOOL_END_RE.search(text)
    body = text[: end.start()] if end else text
    marks = list(_FOOL_SPEAKER_RE.finditer(body))
    raw = []
    for m, nxt in zip(marks, marks[1:] + [None]):
        part = body[m.end() : nxt.start() if nxt else len(body)].strip()
        if part:
            raw.append({"speaker": m.group(1).strip(), "text": part})
    return set_roles_and_sections(raw)


def get_name_key(name: str) -> str:
    """A key that matches one person's name across providers: first initial and surname. Pure.

    Titles in parentheses, middle names and initials, punctuation and suffixes
    (Jr., Sr., II, III) are ignored.
    """
    n = re.sub(r"\(.*?\)", " ", name.lower())
    parts = [
        p for p in re.findall(r"[a-z][a-z'\-]*", n) if p not in ("jr", "sr", "ii", "iii", "iv")
    ]
    if not parts:
        return ""
    return f"{parts[0][0]} {parts[-1]}" if len(parts) > 1 else parts[0]


def get_role_agreement(reference: list[dict], parsed: list[dict]) -> dict[str, int]:
    """Agreement of parsed roles with a reference version of the same call. Pure.

    Each parsed turn whose speaker's name key has a single role in the
    reference (operator and header turns left out) is compared with that
    role. Output: counts of turns compared and agreeing, overall and for
    reference management and analysts.
    """
    ref_roles: dict[str, set[str]] = {}
    for t in reference:
        if t.get("role") in ("management", "analyst"):
            ref_roles.setdefault(get_name_key(t.get("speaker") or ""), set()).add(t["role"])
    out = {
        "compared": 0,
        "agree": 0,
        "ref_management": 0,
        "ref_management_agree": 0,
        "ref_analyst": 0,
        "ref_analyst_agree": 0,
    }
    for t in parsed:
        roles = ref_roles.get(get_name_key(t["speaker"]))
        if not roles or len(roles) != 1 or t["role"] == "operator":
            continue
        ref = next(iter(roles))
        ok = int(t["role"] == ref)
        out["compared"] += 1
        out["agree"] += ok
        out[f"ref_{ref}"] += 1
        out[f"ref_{ref}_agree"] += ok
    return out


_NAME_SUFFIXES = {
    "inc",
    "incorporated",
    "corp",
    "corporation",
    "company",
    "co",
    "holdings",
    "holding",
    "group",
    "plc",
    "ltd",
    "limited",
    "the",
    "nv",
    "sa",
    "ag",
    "lp",
    "llc",
    "trust",
}
_GENERIC_FIRST = {
    "american",
    "general",
    "first",
    "united",
    "national",
    "international",
    "global",
    "southern",
    "northern",
    "western",
    "eastern",
    "public",
    "new",
    "royal",
    "central",
}


def get_company_aliases(names: list[str]) -> tuple[str, ...]:
    """Lower-case names a company's own calls use in their opening, from its listed names. Pure.

    For each name: the name without legal suffixes ("Inc.", "Corp.",
    "Holdings" and so on), and its first word when that word has at least
    four letters and is not a generic word such as "American" or "General".
    """
    out: list[str] = []
    for name in names:
        plain = re.sub(r"[.!'’`]", "", name.lower())
        words = [w for w in re.findall(r"[a-z0-9&\-]+", plain) if w not in _NAME_SUFFIXES]
        words = [w for w in words if w != "&"] if words and words[-1] == "&" else words
        if not words:
            continue
        full = " ".join(words).strip(" &")
        if full and full not in out:
            out.append(full)
        first = words[0]
        if len(first) >= 4 and first not in _GENERIC_FIRST and first not in out:
            out.append(first)
    return tuple(out)
