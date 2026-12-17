"""Who is speaking: repairs to presidential remarks and to call roles. EXPLORATORY.

Two error classes found when the first selection was reviewed:

1. **Presidential remarks.** GovInfo marks most speaker labels in its HTML, and
   ``presidential.get_president_paragraphs`` keeps the president's turns from
   those marks. Some labels are printed without the mark: a guest's first turn
   opens with the full title and name ("... Chief Executive Officer James D.
   Taiclet. Thank you ..."), and everything up to the next marked label was
   kept as the president's. Rule ``c3-pres-speakers-v2`` also closes the
   president's turn at an unmarked label: a capitalised run ending in a
   surname and a period at the start of a paragraph, when the words after it
   address the president, or when the surname is a marked speaker elsewhere
   in the document (or named in an editorial note as continuing their
   remarks), the words after it do not read as the president acknowledging
   that person, and another label follows within a few paragraphs. An unmarked
   "The President." at the start of a paragraph opens his turn again.

2. **Call roles.** Two of the three call datasets come as flat text and their
   roles were inferred. Rule ``c3-call-roles-v1`` repairs three things in
   those two datasets only: an analyst label printed with the firm
   ("Name - Firm : question") inside a management turn becomes a turn of its
   own; a supposed analyst who speaks in three or more question blocks is
   management; and a call left with no analyst turn is flagged, so its text
   stays out of analyses that compare prepared remarks, answers and questions.

Exports: ``PRES_RULE_ID``, ``CALL_RULE_ID``, ``PARSED_DATASETS``, ``get_unmarked_label``,
``get_president_turns``, ``get_president_paragraphs_v2``, ``get_split_turns``, ``get_repaired_turns``, ``get_role_check``.
"""

from __future__ import annotations

import re
from typing import Any

from call_pilot.clean import get_clean_president_text_v3
from call_pilot.parsers import get_name_key
from source_combinations.presidential import OWN_LABELS

PRES_RULE_ID = "c3-pres-speakers-v2"
CALL_RULE_ID = "c3-call-roles-v1"
PARSED_DATASETS = frozenset({"sp500_transcripts", "fool_transcripts"})
TURN_SPAN = 6  # a guest's unmarked turn is closed by a label within this many paragraphs
MANY_BLOCKS = 3  # an analyst asks in one block, now and then two; three or more is an executive

_CAP = r"[A-Z][\w'’\-]*\.?,?"
_JOIN = r"(?:of|the|and|for|to|in|on|at|de|la|del|van|von|der|&)"
_LABEL_RE = re.compile(rf"^((?:{_CAP})(?: (?:{_CAP}|{_JOIN})){{1,24}})\. (?=\S)")
_ADDRESS_RE = re.compile(r"^(?:Thank you(?: very much| so much)?,? |Well, thank you,? |Thanks,? )?(?:Mr\.|Madam|Madame) (?:Vice )?President\b")
_ACK_RE = re.compile(r"^(?:He|She|They|He's|She's|They're|Great|What a|Where|Who|A great|One of|My friend|And|Stand up|Please stand)\\b")
_LABEL_TITLES = frozenset(
    "mr mrs ms dr sen rep gov lt cmdr gen col sgt capt maj adm the of and for to in on at secretary director president "
    "minister prime senator representative congressman congresswoman governor mayor chairman chairwoman chair chief "
    "executive officer administrator ambassador general attorney deputy vice first lady second coach judge justice "
    "speaker leader majority minority house white national council association inc co corp corporation company".split()
)
_OWN_RE = re.compile(r"^(The President|President [A-Z][a-z]+)\. (?=\S)")
_NOTE_RE = re.compile(r"\[[^\]]*\bcontinued (?:his|her|their) remarks[^\]]*\]")
_NOTE_WORDS = frozenset(
    "at this point continued his her their remarks concluding as follows the president mr ms mrs secretary and in of".split()
)
_SUFFIXES = frozenset({"jr", "sr", "ii", "iii", "iv"})
_TITLE_WORDS = re.compile(
    r"\b(?:ceo|cfo|coo|cto|chief|president|officer|chairman|chairwoman|chair|vp|evp|svp|vice|director|treasurer|"
    r"controller|investor relations|head of|general counsel|founder|manager|secretary)\b", re.IGNORECASE)
_INLINE_RE = re.compile(
    r"(?<=[.?!\"”’)\]] )([A-Z][\w.'’\-]*(?: [A-Z][\w.'’\-]*){1,3}) [-–—] ([^:\n]{2,70}?) : ")


def _get_surname(label: str) -> str:
    words = [w for w in re.findall(r"[A-Za-z][A-Za-z'’\-]*", label) if w.lower() not in _SUFFIXES]
    return words[-1].lower() if words else ""


def get_unmarked_label(paragraph: str, surnames: set[str], noted: set[str]) -> str:
    """The unmarked label of another speaker that opens ``paragraph``, or ''. Pure.

    ``surnames`` holds the lower-case surnames of the document's marked speakers other than the
    president; ``noted`` the lower-case words of its editorial notes that say someone continued
    their remarks. A label is a capitalised run of at least two words ending in a period. It is
    accepted when the words after it address the president, or when its surname is in
    ``surnames`` or ``noted`` and those words do not read as the president acknowledging the
    person (naming them again, or speaking of them in the third person).
    """
    m = _LABEL_RE.match(paragraph)
    if not m:
        return ""
    label = m.group(1)
    surname = _get_surname(label)
    if not surname or label.upper() in {"THE PRESIDENT"}:
        return ""
    rest = paragraph[m.end():]
    if _ADDRESS_RE.match(rest):
        return label
    if surname not in surnames and surname not in noted:
        return ""
    names = {w.lower() for w in re.findall(r"[A-Za-z][A-Za-z'’\-]+", label)} - _LABEL_TITLES
    opening = [w.lower() for w in re.findall(r"[A-Za-z][A-Za-z'’\-]*", rest)[:12]]
    if names & set(opening) or _ACK_RE.match(rest):
        return ""
    return label


def _get_label_soon(paragraphs: list[str], speakers: list[str], i: int, own: set[str]) -> bool:
    """Whether a marked label, or an unmarked label of the president, follows paragraph ``i`` within
    ``TURN_SPAN`` paragraphs: a guest's turn ends at the next label, an acknowledgment inside a long
    speech is followed by none."""
    for j in range(i + 1, min(i + 1 + TURN_SPAN, len(paragraphs))):
        m = _OWN_RE.match(paragraphs[j])
        if speakers[j] or (m and m.group(1).upper() in own):
            return True
    return False


def get_president_turns(doc: dict[str, Any], term: str) -> tuple[list[tuple[str, list[str]]], dict[str, int]]:
    """The sitting president's turns in a spoken DCPD document, and repair counts. Pure.

    Output: (lead-in, paragraphs) per turn. The lead-in is the last paragraph another speaker said
    before the turn ('' when the president opens the document). As
    ``presidential.get_president_paragraphs`` (marked labels open turns; headings dropped; label
    text cut; cp-clean-v3 notes removed), with rule ``c3-pres-speakers-v2``: inside the president's
    turn, a paragraph that opens with an unmarked label of another speaker closes the turn until
    the next label; an unmarked "The President." at the start of a paragraph opens his turn again.
    Counts: ``unmarked_labels`` found, ``unmarked_own_labels`` that reopened the president's turn,
    ``paragraphs_dropped`` after unmarked labels, and ``notes_in_kept`` (editorial "continued
    their remarks" notes still inside kept text, a sign of a label the rule missed).
    """
    paragraphs, speakers, headings = doc["paragraphs"], doc["speakers"], doc["headings"]
    if len(speakers) != len(paragraphs) or len(headings) != len(paragraphs):
        raise ValueError(f"{doc['package_id']}: cue lists do not match the paragraphs")
    own = OWN_LABELS[term]
    labels = [s for s in speakers if s]
    surnames = {_get_surname(s) for s in labels if s.upper() not in own} - {"", "president", "q"}
    noted = {w.lower() for p in paragraphs for n in _NOTE_RE.findall(p) for w in re.findall(r"[A-Za-z][A-Za-z'’\-]+", n)}
    noted -= _NOTE_WORDS
    current = "" if not labels or labels[0].upper().startswith("Q") else "OTHER-LEAD"
    counts = {"unmarked_labels": 0, "unmarked_own_labels": 0, "paragraphs_dropped": 0, "notes_in_kept": 0}
    turns: list[tuple[str, list[str]]] = []
    last_other, was_own = "", False
    for i, (para, label, heading) in enumerate(zip(paragraphs, speakers, headings)):
        if heading:
            continue
        text, opened = para, False
        m = _OWN_RE.match(para)
        if label:
            current, opened = label.upper(), True
            text = para[len(label):].lstrip(" .")
        elif m and m.group(1).upper() in own:
            if not (current == "" or current in own):
                counts["unmarked_own_labels"] += 1
            current, opened = m.group(1).upper(), True
            text = para[m.end():]
        elif (current == "" or current in own) and get_unmarked_label(para, surnames, noted) and _get_label_soon(
            paragraphs, speakers, i, own
        ):
            current = "OTHER-UNMARKED"
            counts["unmarked_labels"] += 1
        if current == "OTHER-UNMARKED":
            counts["paragraphs_dropped"] += 1
        if current == "" or current in own:
            if _NOTE_RE.search(text):
                counts["notes_in_kept"] += 1
            cleaned = get_clean_president_text_v3(text).strip()
            if cleaned:
                if opened or not was_own or not turns:
                    turns.append((last_other, []))
                turns[-1][1].append(cleaned)
            was_own = True
        else:
            last_other, was_own = get_clean_president_text_v3(text).strip() or last_other, False
    return [t for t in turns if t[1]], counts


def get_president_paragraphs_v2(doc: dict[str, Any], term: str) -> tuple[list[str], dict[str, int]]:
    """The president's own paragraphs of ``get_president_turns``, in one list, and its counts. Pure."""
    turns, counts = get_president_turns(doc, term)
    return [p for _, paras in turns for p in paras], counts


def get_split_turns(turn: dict[str, Any]) -> list[dict[str, Any]]:
    """One flat-transcript turn split at inline "Name - Affiliation : " labels. Pure.

    The text before the first label stays with the turn's speaker. Each label opens a new turn:
    an analyst when the affiliation is a firm, management when it reads as a job title. New turns
    carry ``part`` (1, 2, ...) and the original turn index ``i``; the first piece has ``part`` 0.
    """
    text = turn.get("text") or ""
    marks = list(_INLINE_RE.finditer(text))
    if not marks:
        return [turn | {"part": 0}]
    out = []
    head = text[: marks[0].start()].strip()
    if head:
        out.append(turn | {"text": head, "part": 0})
    for n, (m, nxt) in enumerate(zip(marks, marks[1:] + [None]), 1):
        body = text[m.end(): nxt.start() if nxt else len(text)].strip()
        if not body:
            continue
        role = "management" if _TITLE_WORDS.search(m.group(2)) else "analyst"
        out.append(turn | {"speaker": m.group(1).strip(), "role": role, "text": body, "part": n, "split": True})
    return out


def get_repaired_turns(dataset: str, turns: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Turns of one call with rule ``c3-call-roles-v1`` applied, and repair counts. Pure.

    Turns of the turn-level dataset come back unchanged (with ``part`` 0). In the two parsed
    datasets: inline analyst labels are split out (``get_split_turns``), and a speaker labelled
    analyst who asks in ``MANY_BLOCKS`` or more question blocks (runs of turns between operator
    turns) becomes management. Counts: ``split_turns``, ``analysts_made_management``.
    """
    counts = {"split_turns": 0, "analysts_made_management": 0}
    if dataset not in PARSED_DATASETS:
        return [t | {"part": 0} for t in turns], counts
    out: list[dict[str, Any]] = []
    for t in turns:
        if t.get("role") in ("management", "analyst", "unknown"):
            pieces = get_split_turns(t)
            counts["split_turns"] += sum(1 for p in pieces if p.get("split"))
            out.extend(pieces)
        else:
            out.append(t | {"part": 0})
    block, blocks_of = 0, {}
    for t in out:
        if t.get("role") == "operator":
            block += 1
        elif t.get("role") == "analyst":
            blocks_of.setdefault(get_name_key(t.get("speaker") or ""), set()).add(block)
    firm = {get_name_key(t.get("speaker") or "") for t in out if t.get("split") and t.get("role") == "analyst"}
    busy = {k for k, b in blocks_of.items() if k and k not in firm and len(b) >= MANY_BLOCKS}
    fixed = []
    for t in out:
        if t.get("role") == "analyst" and get_name_key(t.get("speaker") or "") in busy:
            fixed.append(t | {"role": "management"})
        else:
            fixed.append(t)
    counts["analysts_made_management"] = len(busy)
    return fixed, counts


def get_role_check(turns: list[dict[str, Any]]) -> str:
    """'ok', or why a call's roles cannot be trusted. Pure.

    'no_analyst': a call with at least ten speaking turns and no analyst turn (questions were
    filed as management). 'no_management': no management turn at all.
    """
    roles = [t.get("role") for t in turns if t.get("role") in ("management", "analyst", "unknown")]
    if "management" not in roles:
        return "no_management"
    if len(roles) >= 10 and "analyst" not in roles:
        return "no_analyst"
    return "ok"
