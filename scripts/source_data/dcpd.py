"""Parse documents from the Daily Compilation of Presidential Documents (DCPD).

The DCPD is the official compilation of presidential documents published by
the US Government Publishing Office on GovInfo. Each document has a text page
at ``https://www.govinfo.gov/content/pkg/<id>/html/<id>.htm`` that carries the
title, the date, the text, an editorial note, and index lines (categories,
locations, names, subjects). GovInfo publishes a sitemap of document ids per
year.

Exports:
    DcpdDocument          one parsed document (frozen pydantic model)
    get_package_ids       document ids from a GovInfo sitemap
    get_package_url       text-page URL for a document id
    get_dcpd_document     parse a text page (newer or older GovInfo layout) into a
                          DcpdDocument, with per-paragraph speaker labels and heading flags
    get_mods_date         document date from a DCPD metadata record
    get_doc_type          map a DCPD category to the American Presidency Project
                          document types used by the passage pool, or None
    get_title_key         normalised title used to match the same document across sources

All functions are pure.
"""

from __future__ import annotations

import re
from datetime import date, datetime
from html.parser import HTMLParser

from pydantic import BaseModel, ConfigDict, Field

DATE_RE = re.compile(r"^([A-Z][a-z]+ \d{1,2}, \d{4})$")
ID_RE = re.compile(r"DCPD-(\d{9})")
INDEX_PREFIXES = ("Categories:", "Locations:", "Names:", "Subjects:", "DCPD Number:")
NOTE_RE = re.compile(r"^N\s?OTE\s?:")
SENTENCE_END = tuple('.!?:;"”’)]')

# DCPD category (the part before " : ") to the American Presidency Project
# document type the passage pool already uses. Categories without a clear
# counterpart map to None and are kept with their raw category. "Letters and
# Messages" (mostly formal notices to Congress) stays unmapped because the
# presidential tree behind the pool does not collect messages. "Interviews With
# the News Media" also covers exchanges with reporters, which the tree holds far
# fewer of; the census reports it separately so the shift is visible.
DOC_TYPES: dict[str, str] = {
    "Addresses and Remarks": "spoken_remarks",
    "Addresses to the Nation": "spoken_remarks",
    "Statements by the President": "statements",
    "Proclamations": "proclamations",
    "Executive Orders": "executive_orders",
    "Interviews With the News Media": "interviews",
    "News Conferences": "news_conferences",
    "Letters": "letters",
}


class DcpdDocument(BaseModel):
    """One document from the Daily Compilation of Presidential Documents."""

    model_config = ConfigDict(frozen=True)

    package_id: str = Field(..., description="GovInfo package id, for example DCPD-202600699.")
    url: str = Field(..., description="Text-page URL the document was parsed from.")
    administration: str = Field(..., description="Header line, e.g. 'Administration of ..., 2026'.")
    title: str = Field(..., description="Document title.")
    doc_date: date = Field(..., description="Document date as printed under the title.")
    category: str = Field(..., description="Full DCPD category line without its label.")
    category_main: str = Field(..., description="DCPD category before ' : '.")
    doc_type: str | None = Field(..., description="Matching passage-pool document type, if any.")
    subjects: list[str] = Field(..., description="DCPD subject index terms.")
    paragraphs: list[str] = Field(..., description="Body paragraphs, page breaks rejoined.")
    speakers: list[str] = Field(
        default_factory=list,
        description="Per paragraph: the speaker label GovInfo marks at its start (italic or "
        "before the speech span), without the period; '' when unmarked.",
    )
    headings: list[bool] = Field(
        default_factory=list, description="Per paragraph: whether it is a subject heading."
    )
    note: str = Field(..., description="Editorial note, empty when absent.")


class _BlockParser(HTMLParser):
    """Collect the text of every <p> and <h1> element, in order, with its markup cues.

    For each block it keeps the paragraph class and its text segments, each
    flagged as italic (inside <i>) and as speech (inside <span class="p">).
    GovInfo marks speaker labels structurally: in older pages the label is an
    italic run that opens the paragraph (``<i>The President.</i> ...``); in
    newer pages it is the text before the first ``<span class="p">``.
    """

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.blocks: list[tuple[str, str]] = []
        self.cues: list[tuple[str, list[tuple[str, bool, bool]]]] = []
        self._tag: str | None = None
        self._buf: list[str] = []
        self._cls = ""
        self._segs: list[tuple[str, bool, bool]] = []
        self._italic = 0
        self._span_p = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in ("p", "h1"):
            self._flush()
            self._tag = tag
            self._cls = dict(attrs).get("class") or ""
        elif tag == "i":
            self._italic += 1
        elif tag == "span" and (dict(attrs).get("class") or "") == "p":
            self._span_p += 1

    def handle_endtag(self, tag: str) -> None:
        if tag == self._tag:
            self._flush()
        elif tag == "i":
            self._italic = max(0, self._italic - 1)
        elif tag == "span":
            self._span_p = max(0, self._span_p - 1)

    def handle_data(self, data: str) -> None:
        if self._tag:
            self._buf.append(data)
            self._segs.append((data, self._italic > 0, self._span_p > 0))

    def _flush(self) -> None:
        if self._tag:
            text = re.sub(r"\s+", " ", "".join(self._buf)).strip()
            if text:
                self.blocks.append((self._tag, text))
                self.cues.append((self._cls, self._segs))
        self._tag, self._buf, self._cls, self._segs = None, [], "", []
        self._span_p = 0


LABEL_MAX_CHARS = 80


def _get_cue(cls: str, segs: list[tuple[str, bool, bool]]) -> tuple[str, bool]:
    """(speaker label or '', is a heading) for one block from its markup cues. Pure.

    A label is the opening italic run, or the text before the first speech span,
    when it is at most LABEL_MAX_CHARS long and the block has text after it. A
    heading is a block that is entirely italic with no label, or a newer-page
    paragraph of class "s1" (the class GovInfo gives the date line and the
    subject headings inside exchanges).
    """
    texts = [t for t, _, _ in segs]
    full = re.sub(r"\s+", " ", "".join(texts)).strip()
    if any(sp for _, _, sp in segs):
        first = next(i for i, (_, _, sp) in enumerate(segs) if sp)
        lead = re.sub(r"\s+", " ", "".join(texts[:first])).strip()
        if lead and len(lead) <= LABEL_MAX_CHARS:
            return lead.rstrip(". ").strip(), False
    lead_parts = []
    for t, it, _ in segs:
        if it:
            lead_parts.append(t)
        elif t.strip():
            break
        else:
            lead_parts.append(t)
    lead = re.sub(r"\s+", " ", "".join(lead_parts)).strip()
    if lead and len(lead) < len(full) and len(lead) <= LABEL_MAX_CHARS and lead.endswith("."):
        return lead.rstrip(". ").strip(), False
    if lead and lead == full:
        return "", True
    return "", cls == "s1"


def _get_blocks(html: str) -> list[tuple[str, str]]:
    """Return (tag, text) for each paragraph and heading in a page. Pure."""
    return [b for b, _ in _get_blocks_with_cues(html)]


def _get_blocks_with_cues(html: str) -> list[tuple[tuple[str, str], tuple[str, bool]]]:
    """((tag, text), (speaker label, is heading)) for each block of a page. Pure."""
    parser = _BlockParser()
    parser.feed(html)
    parser.close()
    parser._flush()
    return [(b, _get_cue(cls, segs)) for b, (cls, segs) in zip(parser.blocks, parser.cues)]


def get_package_ids(sitemap_xml: str) -> list[str]:
    """Return the unique DCPD package ids in a GovInfo sitemap, in numeric order."""
    return sorted({f"DCPD-{m}" for m in ID_RE.findall(sitemap_xml)})


def get_package_url(package_id: str) -> str:
    """Return the GovInfo text-page URL for a package id."""
    return f"https://www.govinfo.gov/content/pkg/{package_id}/html/{package_id}.htm"


def get_doc_type(category_main: str) -> str | None:
    """Map a DCPD main category to a passage-pool document type, or None."""
    return DOC_TYPES.get(category_main.strip())


def _rejoin(paragraphs: list[str]) -> list[str]:
    """Rejoin paragraphs split by a page break: no sentence end, next starts lower case."""
    return [p for p, _ in _rejoin_with_cues([(p, ("", False)) for p in paragraphs])]


def _rejoin_with_cues(items: list[tuple[str, tuple[str, bool]]]) -> list[tuple[str, tuple[str, bool]]]:
    """``_rejoin`` carrying each paragraph's cue; a joined paragraph keeps the first one's. Pure."""
    out: list[tuple[str, tuple[str, bool]]] = []
    for p, cue in items:
        if out and not out[-1][0].endswith(SENTENCE_END) and p[:1].islower():
            out[-1] = (f"{out[-1][0]} {p}", out[-1][1])
        else:
            out.append((p, cue))
    return out


def get_mods_date(mods_xml: str) -> date | None:
    """Document date from a DCPD metadata record (``dateIssued``), or None. Pure."""
    m = re.search(r"<dateIssued[^>]*>(\d{4}-\d{2}-\d{2})<", mods_xml)
    return date.fromisoformat(m.group(1)) if m else None


def _get_index_field(tail: str, label: str) -> str:
    """Text after ``label`` up to the next index label or the end. Pure."""
    others = "|".join(re.escape(x) for x in INDEX_PREFIXES if x != label)
    m = re.search(re.escape(label) + r"\s*(.*?)\s*(?=" + others + r"|$)", tail)
    return m.group(1).strip() if m else ""


def get_dcpd_document(
    html: str, package_id: str, fallback_date: date | None = None
) -> DcpdDocument:
    """Parse a DCPD text page.

    Inputs: the page HTML, its package id, and the date from the document's
    metadata record, used only when the page prints no date line under the
    title. Output: a DcpdDocument. Raises ValueError when the title, a date or
    the category is missing, so a malformed page is never silently kept.
    """
    with_cues = _get_blocks_with_cues(html)
    blocks = [b for b, _ in with_cues]
    cues = [c for _, c in with_cues]
    lines = [text for _, text in blocks]
    title = next((text for tag, text in blocks if tag == "h1"), "")
    if not title and len(lines) > 1 and lines[0].startswith("Administration of"):
        title = lines[1]  # older pages: no <h1>; the bold line after the header is the title
    if not title:
        raise ValueError(f"{package_id}: no title")
    start = lines.index(title) if title in lines else 1
    administration = lines[0] if lines and lines[0].startswith("Administration of") else ""
    date_idx = next(
        (i for i in range(start + 1, min(start + 4, len(lines))) if DATE_RE.match(lines[i])), None
    )
    if date_idx is not None:
        doc_date = datetime.strptime(lines[date_idx], "%B %d, %Y").date()
        body_start = date_idx + 1
    elif fallback_date is not None:
        doc_date, body_start = fallback_date, start + 1
    else:
        raise ValueError(f"{package_id}: no date line after the title")
    body: list[tuple[str, tuple[str, bool]]] = []
    rest: list[str] = []
    for line, cue in zip(lines[body_start:], cues[body_start:]):
        ends_body = (
            NOTE_RE.match(line)
            or line.startswith("[Filed with")
            or any(label in line for label in INDEX_PREFIXES)
        )
        if rest or ends_body:
            rest.append(line)
        else:
            body.append((line, cue))
    joined = _rejoin_with_cues(body)
    tail = " ".join(rest)
    category = _get_index_field(tail, "Categories:").rstrip(". ").strip()
    if not category:
        raise ValueError(f"{package_id}: no category line")
    first_index = min(
        (tail.find(label) for label in INDEX_PREFIXES if label in tail), default=len(tail)
    )
    note = NOTE_RE.sub("", tail[:first_index].strip()).strip()
    note = re.sub(r"^.*?N\s?OTE\s?:\s*", "", note) if "OTE" in note[:200] else note
    category_main = category.split(" : ")[0].strip()
    subjects = [
        x.strip(" .") for x in _get_index_field(tail, "Subjects:").split(";") if x.strip(" .")
    ]
    return DcpdDocument(
        package_id=package_id,
        url=get_package_url(package_id),
        administration=administration,
        title=title,
        doc_date=doc_date,
        category=category,
        category_main=category_main,
        doc_type=get_doc_type(category_main),
        subjects=subjects,
        paragraphs=[p for p, _ in joined],
        speakers=[c[0] for _, c in joined],
        headings=[c[1] for _, c in joined],
        note=note,
    )


def get_title_key(title: str) -> str:
    """Lower-case letters and digits only, so the same title matches across sources. Pure."""
    return re.sub(r"[^a-z0-9]+", "", title.lower().replace("\u2014", " ").replace("-", " "))
