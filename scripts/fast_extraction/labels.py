"""GPT labels by block id, then passages and measures built from those labels.

The model sees numbered blocks and returns, for each block id, a kind (body,
heading, header or footer, table, ...) and topics (climate, energy, other
environment, social, governance, none). It never returns text, so every
passage stays the source's own words. For reports, the first window also
asks for the title, publication date and reporting period, each with a quote
that code then looks for in the blocks.

Exports: ``WINDOW_WORDS``, ``WINDOW_BLOCKS``, ``get_windows``,
``get_label_prompt``, ``get_label_format``, ``get_document_labels``,
``get_document_passages``, ``get_document_measures``.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from typing import Any

from label_discovery.passages import (
    CHUNKING_RULE_ID,
    KEYWORD_LIST_ID,
    ChunkingRule,
    get_keyword_matches,
    get_passages,
)

from fast_extraction.model import get_cached_call
from fast_extraction.schemas import (
    CALL_KINDS,
    REPORT_KINDS,
    TOPICS,
    Block,
    BlockLabel,
    DocumentBlocks,
    DocumentFacts,
    DocumentLabels,
    DocumentMeasures,
    DocumentPassages,
    ModelCall,
    Passage,
    SourceDocument,
)

WINDOW_WORDS = 9000  # words of block text per call
WINDOW_BLOCKS = 350  # blocks per call, which bounds the output length

_TOPIC_HELP = (
    "Topics (give every topic that applies; 'none' only alone):\n"
    "- climate: climate change, greenhouse gases, emissions, carbon, net zero, "
    "decarbonization, climate risk, adaptation, climate targets.\n"
    "- energy: energy use and efficiency, renewables, fuels, power generation, energy "
    "markets, when not framed as climate (give both when it is).\n"
    "- environment_other: water, waste, packaging, recycling, biodiversity, pollution, "
    "materials, chemicals, land use, environmental management.\n"
    "- social: employees, diversity and inclusion, health and safety, human rights, "
    "community, customers, product safety, supply-chain labour, philanthropy.\n"
    "- governance: board, ethics, compliance, risk management, ESG oversight, executive "
    "pay, political spending, data privacy, cybersecurity.\n"
    "- none: no topic above (for example a page number, a contact address, finance only)."
)
_REPORT_KINDS_HELP = (
    "Kinds:\n"
    "- body: running prose a reader would read, including bullet points and quotes.\n"
    "- heading: a section or subsection title.\n"
    "- header_footer: text repeated at the top or bottom of pages (report name, section "
    "name, website).\n"
    "- page_number: a page number alone.\n"
    "- table_of_contents: contents entries.\n"
    "- index_table: GRI, SASB, TCFD or other framework index entries.\n"
    "- data_table: cells of a data table or chart labels and values.\n"
    "- caption: a photo or figure caption, or a callout statistic.\n"
    "- footnote: a footnote or source note.\n"
    "- legal_notice: forward-looking statements, disclaimers, copyright.\n"
    "- cover: cover-page text other than the title.\n"
    "- other: anything else."
)
_CALL_KINDS_HELP = (
    "Kinds:\n"
    "- body: substantive speech by executives or analysts.\n"
    "- operator: the operator's instructions and introductions.\n"
    "- safe_harbor: the forward-looking-statement notice and its references to filings.\n"
    "- pleasantry: greetings, thanks and hand-offs with no content.\n"
    "- other: anything else."
)


def get_windows(blocks: list[Block]) -> list[list[Block]]:
    """Split blocks into consecutive windows under WINDOW_WORDS and WINDOW_BLOCKS. Pure."""
    windows: list[list[Block]] = []
    cur: list[Block] = []
    words = 0
    for b in blocks:
        if cur and (words + b.words > WINDOW_WORDS or len(cur) >= WINDOW_BLOCKS):
            windows.append(cur)
            cur, words = [], 0
        cur.append(b)
        words += b.words
    if cur:
        windows.append(cur)
    return windows


def _block_line(b: Block) -> str:
    if b.page is not None:
        return f"[{b.block_id} | page {b.page} | {b.position}] {b.text}"
    return f"[{b.block_id} | {b.role} | {b.section}] {b.text}"


def get_label_prompt(doc: SourceDocument, window: list[Block], first: bool, n_windows: int, i: int) -> str:
    """The instruction and numbered blocks for one labelling call. Pure."""
    if doc.kind == "report":
        intro = (
            f"Below are text blocks extracted from a PDF report published by company "
            f"{doc.company_id} (reporting year {doc.reporting_year}). This is part {i + 1} of "
            f"{n_windows}. Each line is one block: [id | page | position on page] text."
        )
        kinds = _REPORT_KINDS_HELP
    else:
        intro = (
            f"Below are pieces of an earnings call of company {doc.company_id} on "
            f"{doc.call_date}. This is part {i + 1} of {n_windows}. Each line is one piece: "
            f"[id | speaker role | call section] text."
        )
        kinds = _CALL_KINDS_HELP
    facts = (
        "\nAlso give the report's title, its publication date (YYYY-MM, or YYYY when only the "
        "year is stated; '' when not stated) and the reporting period it covers, as printed. "
        "For each, copy a short quote exactly as it appears in the blocks that shows it "
        "('' when not stated). Do not guess."
        if first and doc.kind == "report"
        else "\nLeave every facts field as ''."
    )
    return (
        f"{intro}\n\nFor every block id, return its kind and topics. Label every id exactly "
        f"once and skip none. Return ids and labels only; never rewrite text.\n\n{kinds}\n\n"
        f"{_TOPIC_HELP}\n{facts}\n\n---\n" + "\n".join(_block_line(b) for b in window) + "\n---"
    )


def get_label_format(kind: str) -> dict[str, Any]:
    """Strict JSON schema of the labelling answer. Pure."""
    kinds = list(REPORT_KINDS if kind == "report" else CALL_KINDS)
    fact_keys = ["title", "title_quote", "publication_date", "publication_quote", "period", "period_quote"]
    return {
        "type": "json_schema",
        "name": "block_labels",
        "strict": True,
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["labels", "facts"],
            "properties": {
                "labels": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["id", "kind", "topics"],
                        "properties": {
                            "id": {"type": "string"},
                            "kind": {"type": "string", "enum": kinds},
                            "topics": {"type": "array", "items": {"type": "string", "enum": list(TOPICS)}},
                        },
                    },
                },
                "facts": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": fact_keys,
                    "properties": {k: {"type": "string"} for k in fact_keys},
                },
            },
        },
    }


def _squash(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def _get_quote_found(quote: str, haystack: str) -> bool:
    q = _squash(quote).strip(" .\"'“”")
    return bool(q) and q in haystack


def _get_topics(raw: list[str]) -> list[str]:
    kept = sorted({t for t in raw if t in TOPICS and t != "none"})
    return kept or ["none"]


def get_document_labels(
    client: Any, doc: SourceDocument, blocks: DocumentBlocks, blocks_sha256: str, model: str, effort: str
) -> tuple[DocumentLabels, list[ModelCall], int]:
    """Label every block of one document. Side effects: OpenAI calls (cached).

    Ids the model skips are asked for once more in a second call holding only
    those blocks; ids still missing are labelled 'unlabelled' and listed in
    ``problems``. Returns (labels, call records, new calls made).
    """
    windows = get_windows(blocks.blocks)
    fmt = get_label_format(doc.kind)
    got: dict[str, BlockLabel] = {}
    problems: list[str] = []
    calls: list[ModelCall] = []
    new = 0
    facts_raw: dict[str, str] = {}
    pending = [(f"w{i}", w, i == 0, i) for i, w in enumerate(windows)]
    retried = False
    while pending:
        part, window, first, i = pending.pop(0)
        prompt = get_label_prompt(doc, window, first, len(windows), i)
        text, call, cached = get_cached_call(client, model, effort, prompt, fmt, "label", doc.doc_id, part)
        calls.append(call)
        new += 0 if cached else 1
        if call.error:
            problems.append(f"{part}: call failed: {call.error}")
            continue
        try:
            answer = json.loads(text)
        except json.JSONDecodeError:
            problems.append(f"{part}: answer is not JSON")
            continue
        if first:
            facts_raw = answer.get("facts", {})
        valid = {b.block_id for b in window}
        for item in answer.get("labels", []):
            bid = item.get("id")
            if bid not in valid:
                problems.append(f"{part}: unknown id {bid}")
            elif bid in got:
                problems.append(f"{part}: id {bid} labelled twice; first kept")
            else:
                got[bid] = BlockLabel(block_id=bid, kind=item["kind"], topics=_get_topics(item["topics"]))
        if not pending and not retried:
            missing = [b for b in blocks.blocks if b.block_id not in got]
            if missing:
                retried = True
                problems.append(f"{len(missing)} ids missing after first pass; asked again")
                pending = [(f"retry{j}", w, False, j) for j, w in enumerate(get_windows(missing))]
    labels = []
    for b in blocks.blocks:
        if b.block_id not in got:
            problems.append(f"{b.block_id}: never labelled")
        labels.append(got.get(b.block_id) or BlockLabel(block_id=b.block_id, kind="unlabelled", topics=["none"]))
    facts = None
    if doc.kind == "report":
        hay = _squash(" ".join(b.text for b in blocks.blocks))
        f = {k: str(facts_raw.get(k, "")) for k in
             ("title", "title_quote", "publication_date", "publication_quote", "period", "period_quote")}
        facts = DocumentFacts(
            **f,
            title_quote_found=_get_quote_found(f["title_quote"], hay),
            publication_quote_found=_get_quote_found(f["publication_quote"], hay),
            period_quote_found=_get_quote_found(f["period_quote"], hay),
        )
    out = DocumentLabels(
        doc_id=doc.doc_id,
        blocks_sha256=blocks_sha256,
        model=model,
        windows=len(windows),
        labels=labels,
        facts=facts,
        problems=problems,
        call_keys=[c.key for c in calls],
    )
    return out, calls, new


def _get_groups(blocks: DocumentBlocks, labels: DocumentLabels, kind: str) -> list[tuple[str, list[Block]]]:
    """Body blocks grouped by section (reports) or by turn (calls). Pure."""
    by_id = {lab.block_id: lab for lab in labels.labels}
    groups: list[tuple[str, list[Block]]] = []
    heading = ""
    cur: list[Block] = []
    last_turn: int | None = None
    for b in blocks.blocks:
        k = by_id[b.block_id].kind
        if kind == "report":
            if k == "heading":
                if cur:
                    groups.append((heading, cur))
                    cur = []
                heading = b.text
            elif k == "body":
                cur.append(b)
        else:
            if b.turn != last_turn and cur:
                groups.append(("", cur))
                cur = []
            last_turn = b.turn
            if k == "body" and b.role in ("management", "analyst"):
                cur.append(b)
    if cur:
        groups.append((heading, cur))
    return groups


_CLOSERS = "\"'”’)"


def _get_token_key(token: str) -> str:
    return token.strip(_CLOSERS) or token


def _get_sublist_at(hay: list[str], want: list[str], start: int) -> int:
    """First index >= start where ``want`` occurs in ``hay``, else -1. Pure."""
    n = len(want)
    for i in range(start, len(hay) - n + 1):
        if hay[i : i + n] == want:
            return i
    return -1


def get_document_passages(
    blocks: DocumentBlocks, labels: DocumentLabels, kind: str, labels_sha256: str
) -> DocumentPassages:
    """Passages under cp-chunk-v1 within each section or turn, mapped back to blocks. Pure.

    Raises
    ------
    ValueError : If a passage's words cannot be found in its blocks (a bug).
    """
    rule = ChunkingRule()
    topics_of = {lab.block_id: lab.topics for lab in labels.labels}
    out: list[Passage] = []
    for heading, group in _get_groups(blocks, labels, kind):
        # Source tokens with the block each came from. cp-chunk-v1 can drop a
        # closing quote or bracket after a sentence end when it splits a long
        # paragraph, so tokens are matched with those characters stripped and
        # the passage text is rebuilt from the source tokens (verbatim).
        tokens: list[tuple[str, Block]] = [(t, b) for b in group for t in b.text.split()]
        keys = [_get_token_key(t) for t, _ in tokens]
        cursor = 0
        for chunk in get_passages([b.text for b in group], rule):
            want = [_get_token_key(t) for t in chunk.split()]
            at = _get_sublist_at(keys, want, cursor)
            if at < 0:
                raise ValueError(f"{blocks.doc_id}: passage not found in its blocks")
            end = at + len(want)
            cursor = end
            text = " ".join(t for t, _ in tokens[at:end])
            src: list[Block] = []
            for _, b in tokens[at:end]:
                if not src or src[-1].block_id != b.block_id:
                    src.append(b)
            topics = _get_topics([t for b in src for t in topics_of[b.block_id]])
            out.append(
                Passage(
                    passage_id=f"{blocks.doc_id}:{len(out)}",
                    doc_id=blocks.doc_id,
                    block_ids=[b.block_id for b in src],
                    pages=sorted({b.page for b in src if b.page is not None}),
                    heading=heading,
                    speaker=src[0].speaker,
                    role=src[0].role,
                    section=src[0].section,
                    text=text,
                    words=len(text.split()),
                    topics=topics,
                    keyword_ids=get_keyword_matches(text),
                )
            )
    return DocumentPassages(
        doc_id=blocks.doc_id,
        chunking_rule=CHUNKING_RULE_ID,
        keyword_list=KEYWORD_LIST_ID,
        labels_sha256=labels_sha256,
        passages=out,
    )


# Tracked terms in body text. Acronyms are matched case-sensitively.
TERMS: dict[str, re.Pattern[str]] = {
    "ESG": re.compile(r"\bESG\b"),
    "DEI": re.compile(r"\bDEI\b|\bDE&I\b|diversity, equity,? (?:and|&) inclusion", re.I),
    "diversity": re.compile(r"\bdiversity\b", re.I),
    "climate": re.compile(r"\bclimate\b", re.I),
    "climate change": re.compile(r"\bclimate change\b", re.I),
    "net zero": re.compile(r"\bnet[- ]zero\b", re.I),
    "decarbonization": re.compile(r"\bdecarboni[sz]", re.I),
    "energy transition": re.compile(r"\benergy transition\b", re.I),
    "sustainability": re.compile(r"\bsustainab", re.I),
    "resilience": re.compile(r"\bresilien", re.I),
    "GRI": re.compile(r"\bGRI\b"),
    "SASB": re.compile(r"\bSASB\b"),
    "TCFD": re.compile(r"\bTCFD\b"),
    "ISSB": re.compile(r"\bISSB\b|\bIFRS S2\b"),
    "CDP": re.compile(r"\bCDP\b"),
    "SBTi": re.compile(r"\bSBTi\b|science[- ]based targets?", re.I),
}


def get_document_measures(
    doc: SourceDocument, blocks: DocumentBlocks, labels: DocumentLabels, passages: DocumentPassages
) -> DocumentMeasures:
    """Counts for one document. Pure."""
    lab = {x.block_id: x for x in labels.labels}
    by_kind: Counter[str] = Counter()
    by_topic: Counter[str] = Counter()
    body: list[str] = []
    for b in blocks.blocks:
        k = lab[b.block_id]
        by_kind[k.kind] += b.words
        if k.kind == "body":
            body.append(b.text)
            for t in k.topics:
                by_topic[t] += b.words
    body_text = "\n".join(body)
    p_topic: Counter[str] = Counter(t for p in passages.passages for t in p.topics)
    model_kept = [bool({"climate", "energy"} & set(p.topics)) for p in passages.passages]
    kw_kept = [bool(p.keyword_ids) for p in passages.passages]
    return DocumentMeasures(
        doc_id=doc.doc_id,
        kind=doc.kind,
        company_id=doc.company_id,
        term=doc.term,
        publication_year=doc.publication_year,
        pages=blocks.pages,
        empty_pages=len(blocks.empty_pages),
        words_total=sum(b.words for b in blocks.blocks),
        words_by_kind=dict(sorted(by_kind.items())),
        body_words_by_topic=dict(sorted(by_topic.items())),
        passages=len(passages.passages),
        passages_by_topic=dict(sorted(p_topic.items())),
        climate_or_energy_model=sum(model_kept),
        keyword_kept=sum(kw_kept),
        model_and_keyword=sum(m and k for m, k in zip(model_kept, kw_kept)),
        model_only=sum(m and not k for m, k in zip(model_kept, kw_kept)),
        keyword_only=sum(k and not m for m, k in zip(model_kept, kw_kept)),
        term_counts={name: len(rx.findall(body_text)) for name, rx in TERMS.items()},
        title=labels.facts.title if labels.facts else "",
    )


def get_sha256_of(model: Any) -> str:
    """SHA-256 of a model's canonical JSON. Pure."""
    return hashlib.sha256(model.model_dump_json().encode()).hexdigest()


# --- fx-label-v2: compact answers --------------------------------------------
# The answer is plain text: facts lines, then one line per block or per run of
# blocks with the same labels, "<n> <kind code> <topic codes>" or
# "<first>-<last> <kind code> <topic codes>". Output tokens were most of the
# cost of fx-label-v1's JSON answers; this format writes about a tenth as much.

LABEL_RULE_V2 = "fx-label-v2"
REPORT_KIND_CODES = {
    "B": "body", "H": "heading", "F": "header_footer", "N": "page_number",
    "T": "table_of_contents", "I": "index_table", "D": "data_table", "C": "caption",
    "O": "footnote", "L": "legal_notice", "V": "cover", "X": "other",
}
CALL_KIND_CODES = {"B": "body", "P": "operator", "S": "safe_harbor", "G": "pleasantry", "X": "other"}
TOPIC_CODES = {"c": "climate", "e": "energy", "n": "environment_other", "s": "social", "g": "governance"}
# Topic codes may be written with spaces between them ("s cen") or left out
# (taken as none); any character that is not a topic code is ignored.
_LINE = re.compile(r"^\s*(\d+)(?:\s*-\s*(\d+))?\s+([A-Z])(?:\s+(.*?))?\s*$")
_FACT = re.compile(r"^\s*(TITLE|TITLE_QUOTE|DATE|DATE_QUOTE|PERIOD|PERIOD_QUOTE)\s*:\s*(.*)$")
_FACT_KEYS = {"TITLE": "title", "TITLE_QUOTE": "title_quote", "DATE": "publication_date",
              "DATE_QUOTE": "publication_quote", "PERIOD": "period", "PERIOD_QUOTE": "period_quote"}


def get_compact_prompt(doc: SourceDocument, window: list[tuple[int, Block]], first: bool, n_windows: int, i: int) -> str:
    """Instruction and numbered blocks for one fx-label-v2 call. Pure."""
    lo, hi = window[0][0], window[-1][0]
    if doc.kind == "report":
        intro = (f"Below are text blocks extracted from a PDF report published by company {doc.company_id} "
                 f"(reporting year {doc.reporting_year}), part {i + 1} of {n_windows}. "
                 f"Each line is one block: [number | page | position on page] text.")
        kinds = _REPORT_KINDS_HELP
        codes = REPORT_KIND_CODES
    else:
        intro = (f"Below are pieces of an earnings call of company {doc.company_id} on {doc.call_date}, part "
                 f"{i + 1} of {n_windows}. Each line is one piece: [number | speaker role | call section] text.")
        kinds = _CALL_KINDS_HELP
        codes = CALL_KIND_CODES
    kind_codes = ", ".join(f"{c} = {k}" for c, k in codes.items())
    facts = (
        "First write these six lines, copying quotes exactly as they appear in the blocks "
        "(leave a value empty when the report does not state it; do not guess):\n"
        "TITLE: <report title>\nTITLE_QUOTE: <short quote showing the title>\n"
        "DATE: <publication date as YYYY-MM, or YYYY>\nDATE_QUOTE: <quote stating it>\n"
        "PERIOD: <reporting period covered>\nPERIOD_QUOTE: <quote stating it>\n"
        "Then write the label lines.\n" if first and doc.kind == "report" else "Write only the label lines.\n"
    )
    return (
        f"{intro}\n\nLabel every block from {lo} to {hi}. Write one line per block, or one line for a "
        f"run of consecutive blocks that share the same labels:\n"
        f"<number> <kind code> <topic codes>   or   <first>-<last> <kind code> <topic codes>\n"
        f"Kind codes: {kind_codes}.\n"
        f"Topic codes, joined without spaces when several apply (for example 'ce'): "
        f"c = climate, e = energy, n = environment_other, s = social, g = governance, - = none.\n"
        f"Example lines: '12 B ce' and '13-40 D -'.\nCover every number exactly once.\n\n"
        f"{kinds}\n\n{_TOPIC_HELP}\n\n{facts}---\n"
        + "\n".join(f"[{n} | " + _block_line(b).split(" | ", 1)[1] for n, b in window)
        + "\n---"
    )


def get_compact_answer(text: str, kind: str, valid: set[int]) -> tuple[dict[int, tuple[str, list[str]]], dict[str, str], list[str]]:
    """Parse an fx-label-v2 answer into labels by number, facts, and problems. Pure."""
    codes = REPORT_KIND_CODES if kind == "report" else CALL_KIND_CODES
    labels: dict[int, tuple[str, list[str]]] = {}
    facts: dict[str, str] = {}
    problems: list[str] = []
    for line in text.splitlines():
        if not line.strip() or line.strip() == "---":
            continue
        f = _FACT.match(line)
        if f:
            facts[_FACT_KEYS[f.group(1)]] = f.group(2).strip().strip('"“”')
            continue
        m = _LINE.match(line)
        if not m or m.group(3) not in codes:
            problems.append(f"unreadable line: {line[:80]}")
            continue
        a = int(m.group(1))
        b = int(m.group(2)) if m.group(2) else a
        topics = sorted({TOPIC_CODES[c] for c in (m.group(4) or "") if c in TOPIC_CODES}) or ["none"]
        for n in range(a, b + 1):
            if n not in valid:
                problems.append(f"number {n} not in this part")
            elif n in labels:
                problems.append(f"number {n} labelled twice; first kept")
            else:
                labels[n] = (codes[m.group(3)], topics)
    return labels, facts, problems


def get_document_labels_v2(
    client: Any, doc: SourceDocument, blocks: DocumentBlocks, blocks_sha256: str, model: str, effort: str,
    service_tier: str = "default",
) -> tuple[DocumentLabels, list[ModelCall], int]:
    """Label every block with the compact fx-label-v2 format. Side effects: OpenAI calls (cached).

    Numbers the model skips are asked for once more; numbers still missing are
    labelled 'unlabelled' and listed in ``problems``.
    """
    numbered = list(enumerate(blocks.blocks))
    windows: list[list[tuple[int, Block]]] = []
    start = 0
    for w in get_windows(blocks.blocks):  # windows are consecutive, so their positions follow
        windows.append(numbered[start : start + len(w)])
        start += len(w)
    got: dict[int, tuple[str, list[str]]] = {}
    problems: list[str] = []
    calls: list[ModelCall] = []
    facts_raw: dict[str, str] = {}
    new = 0
    pending = [(f"w{i}", w, i == 0, i, len(windows)) for i, w in enumerate(windows)]
    retried = False
    while pending:
        part, window, first, i, n_win = pending.pop(0)
        prompt = get_compact_prompt(doc, window, first, n_win, i)
        text, call, cached = get_cached_call(client, model, effort, prompt, None, "label", doc.doc_id, part, service_tier)
        calls.append(call)
        new += 0 if cached else 1
        if call.error:
            problems.append(f"{part}: call failed: {call.error}")
        else:
            labels, facts, probs = get_compact_answer(text, doc.kind, {n for n, _ in window})
            problems += [f"{part}: {p}" for p in probs]
            if first:
                facts_raw = facts
            for n, lab in labels.items():
                got.setdefault(n, lab)
        if not pending and not retried:
            missing = [(n, b) for n, b in numbered if n not in got]
            if missing:
                retried = True
                problems.append(f"{len(missing)} blocks missing after first pass; asked again")
                chunks = [missing[k : k + WINDOW_BLOCKS] for k in range(0, len(missing), WINDOW_BLOCKS)]
                pending = [(f"retry{j}", c, False, j, len(chunks)) for j, c in enumerate(chunks)]
    out_labels = []
    for n, b in numbered:
        if n in got:
            out_labels.append(BlockLabel(block_id=b.block_id, kind=got[n][0], topics=got[n][1]))
        else:
            problems.append(f"{b.block_id}: never labelled")
            out_labels.append(BlockLabel(block_id=b.block_id, kind="unlabelled", topics=["none"]))
    facts = None
    if doc.kind == "report":
        hay = _squash(" ".join(b.text for b in blocks.blocks))
        f = {k: facts_raw.get(k, "") for k in _FACT_KEYS.values()}
        facts = DocumentFacts(
            **f,
            title_quote_found=_get_quote_found(f["title_quote"], hay),
            publication_quote_found=_get_quote_found(f["publication_quote"], hay),
            period_quote_found=_get_quote_found(f["period_quote"], hay),
        )
    return (
        DocumentLabels(rule_id=LABEL_RULE_V2, doc_id=doc.doc_id, blocks_sha256=blocks_sha256, model=model,
                       windows=len(windows), labels=out_labels, facts=facts, problems=problems,
                       call_keys=[c.key for c in calls]),
        calls,
        new,
    )
