"""Cleaning and speaker selection for the frozen REAP input (overnight runs).

One content standard for both sources: verified editorial and publisher
material is removed (stage directions such as "(Laughter.)", transcription
notes such as "[inaudible]", bracketed operator instructions, time stamps,
"END" lines and editorial "NOTE" paragraphs); spoken wording is kept,
including spoken greetings, thanks and disclaimers. Who may speak is a
selection rule, the same in spirit for both sources: on calls, management and
analyst turns (operators left out); in presidential documents, the
president's own turns. A White House document with speaker labels keeps
only turns labelled "THE PRESIDENT" or the sitting president's name; a
document with no labels is one speaker's remarks and is kept whole.

Rule ``cp-clean-v1`` (``get_clean_text``) built the frozen input of
2026-11-20. Rule ``cp-clean-v2`` (``get_clean_text_v2``) applies the same
standard and also catches the forms v1 missed: markers with spaces inside
the brackets ("[ Laughter ]"), "(overtalk)" and "(indiscernible)" in round
brackets, "[ph]" and "(sic)" transcriber notes, time stamps inside a line
("[00:12:34]", "(01:23)"), descriptions of the room ("[ Several reporters
spoke at once. ]", "[ At this point, ... ]"), and editorial corrections
("[air; White House correction]", which follows the word actually spoken).
v1 stays unchanged so its outputs stay reproducible.

Rule ``cp-clean-v3`` (``get_clean_text_v3``, ``get_president_turns_v3``) fixes
what a scan of every v1 pool passage found. Presidential speaker turns now
end at period-style labels of other speakers ("Prime Minister Renzi. Thank
you") and at bracketed notes that hand them the floor, so their words are no
longer kept as the president's; a label counts only with evidence, since
presidents name people at the start of sentences. Presidential text also
loses the Presidency Project page text, news-conference subject headings
and every square-bracket note. Both sources lose the call notes v2 missed
("[Author ID1: ...]" edit stamps, "[Multiple Speakers]", "(?)", time
ranges).

Exports: ``CLEANING_RULE_ID``, ``CLEANING_RULE_ID_V2``, ``CLEANING_RULE_ID_V3``,
``MARKER_KINDS_V2``, ``MARKER_KINDS_V3``, ``PRESIDENT_NAMES``, ``get_clean_text``,
``get_clean_text_v2``, ``get_clean_text_v3``, ``get_marker_counts_v2``,
``get_marker_counts_v3``, ``get_page_body``, ``get_is_heading``,
``get_clean_president_text_v3``, ``get_speaker_marks_v3``, ``get_president_turns``,
``get_president_turns_v3``.
"""

from __future__ import annotations

import re

CLEANING_RULE_ID = "cp-clean-v1"
CLEANING_RULE_ID_V2 = "cp-clean-v2"
CLEANING_RULE_ID_V3 = "cp-clean-v3"
# The surname a sitting president's turns carry in interview transcripts, by term.
PRESIDENT_NAMES = {"obama": "OBAMA", "trump_1": "TRUMP", "biden": "BIDEN", "trump_2": "TRUMP"}

_MARKER_RE = re.compile(
    r"\((?:applause|laughter|cheers|booing|inaudible|crosstalk|audience[^)]*|music[^)]*)[^)]*\)"
    r"|\[(?:applause|laughter|cheers|inaudible|indiscernible|crosstalk|unintelligible|"
    r"operator instructions|technical difficulty|audio gap|foreign language)[^\]]*\]",
    re.IGNORECASE,
)
_TIME_LINE_RE = re.compile(
    r"(?m)^\s*(?:END\s+)?\d{1,2}:\d{2}\s*[AP]\.?\s?M\.?(?:\s+[A-Z]{2,4})?\.?\s*$|^\s*END\s*$"
)
# A speaker label at the start of a line: one to five words that each start with a capital
# letter, then a colon ("THE PRESIDENT:", "The President:", "Bret Baier:", "MS. JEAN-PIERRE:"),
# or "Q." and "The President." with a period. A sentence ending in a colon ("Let me close with
# this:") has lower-case words and is not a label.
_LABEL_RE = re.compile(
    r"(?m)^[ \t]*(?:((?:[A-Z][\w.'’\-]*)(?:[ \t]+[A-Z][\w.'’\-]*){0,4})[ \t]*:(?=\s)"
    r"|(Q|The President|THE PRESIDENT)\.(?=\s))"
)
_EDITORIAL = {"NOTE"}
_QUESTION = {"Q"}


def get_clean_text(text: str) -> str:
    """Text with verified editorial and transcription material removed. Pure.

    Removes stage directions and transcription notes in brackets or
    parentheses, lines holding only a time stamp or "END", and collapses the
    whitespace left behind within lines. Spoken words are never removed.
    """
    t = _MARKER_RE.sub(" ", text)
    t = _TIME_LINE_RE.sub("", t)
    lines = [re.sub(r"[ \t]{2,}", " ", line).strip() for line in t.split("\n")]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


# Forms cp-clean-v1 missed, by kind. Each matches a whole bracketed note; the words inside are
# never speech. "ph" and "sic" need a word boundary so "(phase two)" and "(sick days)" stay.
_V2_SPACE = r"[ \t]*"
MARKER_KINDS_V2: dict[str, re.Pattern[str]] = {
    "stage_direction": re.compile(
        r"[\[(]" + _V2_SPACE + r"(?:applause|laughter|laughs?|cheers|booing|crosstalk|overtalk)"
        r"\b[ \t.!]*[\])]",
        re.IGNORECASE,
    ),
    "transcription_note": re.compile(
        r"[\[(]" + _V2_SPACE + r"(?:inaudible|indiscernible|unintelligible|ph|sic)\b[ \t.?]*[\])]",
        re.IGNORECASE,
    ),
    "room_description": re.compile(
        r"\[" + _V2_SPACE + r"(?:several reporters spoke at once|at this point,)[^\]\n]{0,120}\]",
        re.IGNORECASE,
    ),
    "inline_time_stamp": re.compile(r"[\[(]\d{1,2}:\d{2}(?::\d{2})?(?:\.\d+)?[\])]"),
    "editorial_correction": re.compile(
        r"\[[^\]\n]{0,80};[ \t]*White House correction[ \t.]*\]", re.IGNORECASE
    ),
}


def get_marker_counts_v2(text: str) -> dict[str, int]:
    """How many notes of each ``MARKER_KINDS_V2`` kind a text holds after v1 cleaning. Pure."""
    t = _MARKER_RE.sub(" ", text)
    return {kind: len(pat.findall(t)) for kind, pat in MARKER_KINDS_V2.items()}


def get_clean_text_v2(text: str) -> str:
    """Text cleaned by rule ``cp-clean-v2``: v1, then the ``MARKER_KINDS_V2`` notes. Pure.

    Spoken words are never removed; an editorial correction is removed whole,
    so the word actually spoken stays.
    """
    t = _MARKER_RE.sub(" ", text)
    for pat in MARKER_KINDS_V2.values():
        t = pat.sub(" ", t)
    return get_clean_text(t)


def get_president_turns(text: str, term: str) -> tuple[list[str], dict[str, int]]:
    """The sitting president's own speech in one White House document. Pure.

    Inputs: the document text and the term (``PRESIDENT_NAMES`` key). Speaker
    labels are found by ``_LABEL_RE``; "NOTE" paragraphs are editorial and
    always left out. With speaker labels, turns labelled "THE PRESIDENT",
    "PRESIDENT <NAME>" or the president's surname (in any case) are kept and
    every other speaker's turns (reporters, interviewers, guests) are left
    out; text before the first label is kept only when the first label is a
    reporter's "Q" (the president's opening statement), and is otherwise
    left out. With no speaker labels other than "NOTE", the document is one
    speaker's remarks and is kept whole. Output: the kept turns' cleaned
    texts, and counts (labelled turns, kept turns, characters kept and left
    out).
    """
    name = PRESIDENT_NAMES[term]
    own = {"THE PRESIDENT", name, f"PRESIDENT {name}", f"MR. {name}"}
    marks = list(_LABEL_RE.finditer(text))
    labels = [
        re.sub(r"\s+", " ", m.group(1) or m.group(2)).strip().rstrip(".").upper() for m in marks
    ]
    speakers = [lab for lab in labels if lab not in _EDITORIAL]
    if not speakers:
        body = text[: marks[0].start()] if marks else text
        cleaned = get_clean_text(body)
        return ([cleaned] if cleaned else []), {
            "labelled_turns": 0,
            "kept_turns": 1 if cleaned else 0,
            "chars_kept": len(cleaned),
            "chars_dropped": len(text) - len(body),
        }
    kept, dropped = [], 0
    lead = get_clean_text(text[: marks[0].start()])
    if speakers[0] in _QUESTION and labels[0] in _QUESTION and lead:
        kept.append(lead)
    else:
        dropped += marks[0].start()
    for m, lab, nxt in zip(marks, labels, marks[1:] + [None]):
        part = text[m.end() : nxt.start() if nxt else len(text)]
        if lab in own:
            cleaned = get_clean_text(part)
            if cleaned:
                kept.append(cleaned)
        else:
            dropped += len(part)
    return kept, {
        "labelled_turns": len(speakers),
        "kept_turns": len(kept),
        "chars_kept": sum(len(k) for k in kept),
        "chars_dropped": dropped,
    }


# --- Rule cp-clean-v3 -------------------------------------------------------------------------
# Call notes cp-clean-v2 missed, by kind (found by scanning every passage of the v1 pool).
MARKER_KINDS_V3: dict[str, re.Pattern[str]] = {
    "edit_stamp": re.compile(r"\[Author ID\d*:[^\]\n]{0,80}\]", re.IGNORECASE),
    "audio_note": re.compile(
        r"[\[(]" + _V2_SPACE + r"(?:multiple speakers|technical difficult(?:y|ies|ly)|"
        r"video presentation|break in audio|audio (?:dip|skip|gap|cut)|translation|phonetics?|sp)"
        r"[ \t.]*[\])]",
        re.IGNORECASE,
    ),
    "uncertain_mark": re.compile(r"[\[(][ \t]*\?+[ \t]*[\])]"),
    "time_range": re.compile(
        r"[\[(]\d{1,2}:\d{2}(?::\d{2})?[ \t]*[-–][ \t]*\d{1,2}:\d{2}(?::\d{2})?[\])]"
    ),
}
# Text of the saved Presidency Project page around a document: the navigation line at the top,
# and the citation line with the footer after it.
_PAGE_NAV_RE = re.compile(r"(?m)^[ \t]*About Search[ \t]*$")
_PAGE_TAIL_RE = re.compile(
    r"(?m)^[^\n]*Online by Gerhard Peters and John T\. Woolley, The American Presidency Project"
    r"|^[ \t]*The American Presidency Project John Woolley and Gerhard Peters Contact"
)
# Editorial lines starting with "***" ("*** Per the White House, the President misspoke ...").
_STARRED_NOTE_RE = re.compile(r"(?m)^[ \t]*\*{3}.*$")
# Square brackets in White House transcripts hold only editorial insertions: stage directions,
# reporters' names and outlets, notes on the room or on other speakers, inserted words.
_SQUARE_NOTE_RE = re.compile(r"\[[^\[\]\n]{0,400}\]")
# A bracketed note that hands the floor to someone ("[At this point, Prime Minister Renzi
# spoke in English as follows.]", "[Ms. Knapp continued her remarks, concluding as follows.]").
_FLOOR_NOTE_RE = re.compile(
    r"\[[ \t]*(?:At this point,[ \t]*)?(?P<subject>[^\[\]\n]{1,120}?)[ \t]+"
    r"(?:spoke|continued|made|asked|began|read|delivered|answered|responded|sang|introduced)\b"
    r"(?P<rest>[^\[\]\n]{0,300})\]",
    re.IGNORECASE,
)
_FLOOR_WORDS = re.compile(r"as follows|remarks|question|spoke (?:in|via|briefly|to)", re.IGNORECASE)
# A period-style speaker label at the start of a line ("Prime Minister Renzi. Thank you",
# "Ms. Knapp. Thank you", "President Trump . Thank you", "Audience members. Obama!"), counted
# only in documents that label the president or a reporter that way. Names are two to six words
# that each start with a capital letter (abbreviations, initials and name particles allowed);
# single role words are listed. A space may come before the period.
_ABBREVIATION = r"(?:Mr|Ms|Mrs|Dr|Gov|Sen|Rep|Lt|Gen|Col|Adm|Sgt|Capt|Jr|Sr|St|Hon|Rev|[A-Z])\."
_CAPITAL_WORD = r"[A-ZÀ-Þ][\w'’\-]*"
_NAME_WORD = (
    r"(?:"
    + _ABBREVIATION
    + r"|"
    + _CAPITAL_WORD
    + r"|de|da|del|della|der|van|von|bin|al|la|le|di|du|of)"
)
_PERIOD_LABEL_RE = re.compile(
    r"(?m)^[ \t]*(?P<label>(?:" + _ABBREVIATION + r"|" + _CAPITAL_WORD + r")"
    r"(?:[ \t]+" + _NAME_WORD + r"){1,8}"
    r"|Moderator|Participants?|Interpreter|Audience members?|Audience|Reporters?|Students?"
    r"|Attendees?|Panelists?|Narrator|Announcer|Questioner|Unidentified speaker)"
    r"[ \t]*\.[ \t]+(?=\S)"
)
# Line starts that look like a label but are speech, and first words that start a sentence,
# not a name: a label equal to the first or starting with the second is speech.
_NOT_LABELS = frozenset(
    {
        "GOD BLESS AMERICA",
        "HAPPY NEW YEAR",
        "HELLO EVERYBODY",
        "HI EVERYBODY",
    }
)
_NOT_LABEL_FIRST = frozenset(
    """AND BUT SO NOW THEN WELL YES NO OKAY OK OH THANK THANKS BECAUSE IF WHEN THIS THAT THESE
    THOSE TODAY TONIGHT LAST DURING AFTER BEFORE IN ON AT FOR WITH OUR MY WE I YOU IT HE SHE
    THEY AS ALL ONE TWO GOD HAPPY GOOD HELLO HI DEAR LADIES FOLKS PLEASE LET LOOK LISTEN ANYWAY
    AGAIN ALSO FIRST THIRD FINALLY NEXT OF TO A AN WHAT WHY HOW WHERE WHO HERE THERE
    EVERYBODY EVERYONE SOME MANY MOST MERRY THE THAT'S IT'S HERE'S THERE'S REMEMBER
    NUMBER""".split()
)
# Labels that start with "The" and name a speaker.
_THE_LABELS = frozenset(
    {
        "THE PRESIDENT",
        "THE FIRST LADY",
        "THE VICE PRESIDENT",
        "THE SECOND GENTLEMAN",
        "THE PRIME MINISTER",
        "THE MODERATOR",
        "THE INTERPRETER",
    }
)
# Line starts followed by a colon that are speech: the president naming an agency or a topic.
_COLON_SPEECH = frozenset({"REMEMBER", "NUMBER ONE", "NUMBER TWO", "QUESTION", "ANSWER"})
_PERIOD_STYLE_RE = re.compile(
    r"(?m)^[ \t]*(?:Q|The President|President " + _CAPITAL_WORD + r")[ \t]*\.[ \t]"
)
_SMALL_WORDS = frozenset(
    "a an and as at by de for from in into of on or over the to under vs vs. with".split()
)


def get_clean_text_v3(text: str) -> str:
    """Text cleaned by rule ``cp-clean-v3`` for any source: v2, then the ``MARKER_KINDS_V3``
    notes, closing the space a removed note leaves before punctuation. Pure. Spoken words are
    never removed."""
    t = _MARKER_RE.sub(" ", text)
    for pat in (*MARKER_KINDS_V2.values(), *MARKER_KINDS_V3.values()):
        t = pat.sub(" ", t)
    return get_clean_text(re.sub(r"[ \t]+([.,;:?!])", r"\1", t))


def get_marker_counts_v3(text: str) -> dict[str, int]:
    """How many notes of each v1, v2 and v3 kind a text holds. Pure.

    Output keys: ``v1_marker``, the ``MARKER_KINDS_V2`` kinds and the ``MARKER_KINDS_V3``
    kinds. A text cleaned by ``get_clean_text_v3`` counts zero everywhere.
    """
    out = {"v1_marker": len(_MARKER_RE.findall(text))}
    t = _MARKER_RE.sub(" ", text)
    for kind, pat in (*MARKER_KINDS_V2.items(), *MARKER_KINDS_V3.items()):
        out[kind] = len(pat.findall(t))
        t = pat.sub(" ", t)
    return out


def get_page_body(text: str) -> str:
    """A saved Presidency Project page without its navigation line, its citation line and
    footer, and its "***" editorial lines. Pure."""
    t = _PAGE_NAV_RE.sub("", text)
    tail = _PAGE_TAIL_RE.search(t)
    if tail:
        t = t[: tail.start()]
    return _STARRED_NOTE_RE.sub("", t)


def get_is_heading(line: str) -> bool:
    """Whether one line is an editorial subject heading ("Situation in Libya",
    "Market-Based Carbon Emissions Reduction Policies"). Pure.

    A heading has 1 to 14 words, no closing punctuation, and at least 80% of its words other
    than short function words start with a capital letter or a digit.
    """
    s = line.strip()
    words = s.split()
    if not 1 <= len(words) <= 14 or re.search(r"[.?!:;,\"”’)\]—–\-]$", s):
        return False
    content = [w for w in words if w.lower() not in _SMALL_WORDS]
    capital = sum(w[0].isupper() or w[0].isdigit() for w in content)
    return bool(content) and capital / len(content) >= 0.8


def get_clean_president_text_v3(text: str) -> str:
    """One kept presidential turn cleaned by rule ``cp-clean-v3``. Pure.

    Removes editorial subject headings (``get_is_heading``, line by line) and every
    square-bracket note, closes the space a removed note leaves before punctuation, then
    applies ``get_clean_text_v3``.
    """
    lines = [line for line in text.split("\n") if not get_is_heading(line)]
    return get_clean_text_v3(_SQUARE_NOTE_RE.sub(" ", "\n".join(lines)))


def _get_own_labels(term: str) -> set[str]:
    name = PRESIDENT_NAMES[term]
    return {"THE PRESIDENT", name, f"PRESIDENT {name}", f"MR. {name}"}


def _is_own_label(label: str, term: str) -> bool:
    """A label of the sitting president: an own label, or "PRESIDENT <first names> <SURNAME>"
    ("PRESIDENT JOE BIDEN", "PRESIDENT DONALD J. TRUMP")."""
    words = label.split()
    return label in _get_own_labels(term) or (
        len(words) >= 2 and words[0] == "PRESIDENT" and words[-1] == PRESIDENT_NAMES[term]
    )


def _is_own_subject(subject: str, term: str) -> bool:
    s = re.sub(r"\s+", " ", subject).strip().upper()
    return s in {"THE PRESIDENT", "PRESIDENT"} or _is_own_label(s, term)


# The opening of a turn that addresses someone, as a speaker taking the floor does ("Thank you,
# Mr. President", "Well, ...", "Yes, sir"). Checked on the first 25 characters of the turn.
_ADDRESS_RE = re.compile(
    r"Mr\.|Madam|Ms\.|President|Sir\b|sir\b|Hello|Well,|Yes|Sure|It'?s an honor|"
    r"I'?m (?:delighted|honored|pleased|grateful)|Dear\b|"
    r"(?i:thank you|excellency|ladies and gentlemen|good (?:morning|afternoon|evening))"
)
# A turn that hands over a question, as a press secretary does at a joint news conference.
_HANDOVER_RE = re.compile(r"(?i:question[^.]{0,40}\b(?:from|will|comes|goes)\b)")
_LABEL_EVIDENCE_TURN = 1500  # characters: a short turn the president answers next is a turn


def get_speaker_marks_v3(text: str, term: str, title: str = "") -> list[tuple[int, int, str, str]]:
    """Every speaker label and floor note of one White House document, in order. Pure.

    Output: (start, end, label, kind) with kind ``own`` (the sitting president), ``other``
    (anyone else), ``question`` (a reporter's "Q") or ``editorial`` ("NOTE", "APP Note").
    Candidates are the colon and "Q."/"The President." labels of v1 (``_LABEL_RE``), every
    other period-style label in documents that use them (``_PERIOD_LABEL_RE``), and bracketed
    notes that hand the floor to someone (``_FLOOR_NOTE_RE``; own when the president takes
    it). Line starts that begin a sentence ("Remember:", "On Portland:", "The Inflation
    Reduction Act.") are never labels. The president often names people at the start of a
    sentence ("Interior Secretary Doug Burgum. And, Doug..."), so a period-style label of
    someone else, or a one-word colon label ("FEMA:", "NATO:"), counts only with evidence in at
    least one of its uses in the document: a space before the period ("Rubio . Well"), a turn
    whose first 25 characters address someone (``_ADDRESS_RE``; not "Thank you, Mike" after a
    label naming Mike, which is the president thanking him), a turn that hands over a
    question (``_HANDOVER_RE``), a turn shorter than ``_LABEL_EVIDENCE_TURN`` characters that
    the president answers next, or a surname that the document's ``title`` (for example its
    file name, "..._news_conference_with_prime_minister_shinzo_abe_of_japan") or one of its
    floor notes names. Role words ("Moderator.", "Audience members.") and press secretaries'
    labels always count.
    """
    found: list[tuple[int, int, str, str, str]] = []  # start, end, label, kind, form

    def _kind(label: str) -> str:
        if _is_own_label(label, term):
            return "own"
        if label in _EDITORIAL or label.endswith(" NOTE"):
            return "editorial"
        return "question" if label in _QUESTION else "other"

    def _speech_start(label: str) -> bool:
        first = label.split()[0]
        return label in _NOT_LABELS or (first in _NOT_LABEL_FIRST and label not in _THE_LABELS)

    for m in _LABEL_RE.finditer(text):
        lab = re.sub(r"\s+", " ", m.group(1) or m.group(2)).strip().rstrip(".").upper()
        kind = _kind(lab)
        if kind == "other" and (_speech_start(lab) or lab in _COLON_SPEECH):
            continue
        form = "colon_word" if m.group(1) and " " not in lab else "label"
        found.append((m.start(), m.end(), lab, kind, form))
    if _PERIOD_STYLE_RE.search(text):
        taken = [(a, b) for a, b, *_ in found]
        for m in _PERIOD_LABEL_RE.finditer(text):
            lab = re.sub(r"\s+", " ", m.group("label")).strip().rstrip(".").upper()
            if _speech_start(lab) or any(a <= m.start() < b for a, b in taken):
                continue
            kind = _kind(lab)
            role = (
                " " not in lab
                or lab.startswith("AUDIENCE")
                or lab == "UNIDENTIFIED SPEAKER"
                or bool(re.search(r"PRESS (?:SECRETARY|ATTACHE)", lab))
            )
            spaced = bool(re.search(r"[ \t]\.[ \t]*$", m.group(0)))
            form = "label" if kind != "other" or role else ("spaced" if spaced else "period")
            found.append((m.start(), m.end(), lab, kind, form))
    for m in _FLOOR_NOTE_RE.finditer(text):
        if _FLOOR_WORDS.search(m.group(0)):
            subject = m.group("subject")
            kind = "own" if _is_own_subject(subject, term) else "other"
            found.append((m.start(), m.end(), f"[{subject.strip()}]", kind, "label"))
    found.sort()
    named = set(re.findall(r"[A-ZÀ-Þ]{3,}", title.upper())) | {
        w for _, _, lab, _, _ in found if lab.startswith("[") for w in lab[1:-1].upper().split()
    }
    evidence: set[str] = set()
    for i, (_, end, lab, _, form) in enumerate(found):
        nxt = found[i + 1] if i + 1 < len(found) else None
        turn = text[end : nxt[0] if nxt else len(text)]
        answered = nxt is not None and nxt[3] == "own" and len(turn) < _LABEL_EVIDENCE_TURN
        opening = turn.lstrip()[:25]
        thanked = re.match(r"Thank you,?[ \t]+([\w'’\-]+)", opening)
        thanks_the_named = bool(thanked) and thanked.group(1).upper() in lab.split()
        addresses = bool(_ADDRESS_RE.search(opening)) and not thanks_the_named
        handover = bool(_HANDOVER_RE.search(turn.lstrip()[:60]))
        surname = re.sub(r"[^\wÀ-Þ]", "", lab.split()[-1])
        if form == "spaced" or addresses or handover or answered or surname in named:
            evidence.add(lab)
    return [
        (a, b, lab, kind)
        for a, b, lab, kind, form in found
        if form in ("label", "spaced") or lab in evidence
    ]


def get_president_turns_v3(
    text: str, term: str, title: str = ""
) -> tuple[list[str], dict[str, int]]:
    """The sitting president's own speech in one White House document, by rule ``cp-clean-v3``.
    Pure.

    Inputs: the saved document text, the term (``PRESIDENT_NAMES`` key) and the document's
    title or file name (evidence for speaker labels, ``get_speaker_marks_v3``). The page text is
    removed first (``get_page_body``). Speaker turns come from ``get_speaker_marks_v3``; a turn
    runs from its mark to the next mark. The president's turns are kept; other speakers' turns
    and editorial notes are left out. Text before the first mark is kept when the first mark is
    a reporter's "Q" (the president's opening statement) or when the document has no speaker
    label at all (one speaker's remarks, possibly with floor notes). Each kept turn is cleaned
    by ``get_clean_president_text_v3``. Output: the kept turns' texts, and counts (labelled
    turns, kept turns, characters kept and left out, floor notes).
    """
    body = get_page_body(text)
    marks = get_speaker_marks_v3(body, term, title)
    speakers = [m for m in marks if m[3] != "editorial"]
    labels = [m for m in speakers if not m[2].startswith("[")]
    if not speakers:
        lead = body[: marks[0][0]] if marks else body
        cleaned = get_clean_president_text_v3(lead)
        return ([cleaned] if cleaned else []), {
            "labelled_turns": 0,
            "kept_turns": 1 if cleaned else 0,
            "chars_kept": len(cleaned),
            "chars_dropped": len(text) - len(lead),
            "floor_notes": 0,
        }
    kept, dropped = [], len(text) - len(body)
    lead = body[: marks[0][0]]
    if marks[0][3] == "question" or not labels:
        cleaned = get_clean_president_text_v3(lead)
        if cleaned:
            kept.append(cleaned)
    else:
        dropped += len(lead)
    for (_, end, _, kind), nxt in zip(marks, marks[1:] + [None]):
        part = body[end : nxt[0] if nxt else len(body)]
        if kind == "own":
            cleaned = get_clean_president_text_v3(part)
            if cleaned:
                kept.append(cleaned)
        else:
            dropped += len(part)
    return kept, {
        "labelled_turns": len(labels),
        "kept_turns": len(kept),
        "chars_kept": sum(len(k) for k in kept),
        "chars_dropped": dropped,
        "floor_notes": len(speakers) - len(labels),
    }
