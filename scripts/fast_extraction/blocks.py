"""Text blocks from report PDFs (PyMuPDF text layer) and from call turns.

Report blocks are PyMuPDF's text blocks in the PDF's own content order, one
per block, with the page and a coarse vertical position (top, middle, bottom)
that helps tell running headers and footers from body text. Call blocks are
speaker turns split at sentence boundaries into pieces of at most
``CALL_PIECE_WORDS`` words, so a long answer is labelled piece by piece.

Report text is cleaned by rule ``fx-blocks-v2`` and is otherwise verbatim:

- Unicode NFKC (typographic ligatures read as letters).
- Letter-spaced lines ("C E O  M E S S A G E", a design style for headings)
  are rebuilt: on a line where most tokens are single characters, a run of
  two or more spaces is a word break and single spaces are removed.
- A hyphen at a line end is resolved per document: the halves are joined
  when the joined word occurs elsewhere in the same document; the hyphen is
  kept when both halves occur as words on their own and the joined word does
  not ("low-to-moderate", "seed-stage"); otherwise the halves are joined (the
  pool rule's behaviour). A line-end hyphen before anything other than a
  lowercase letter is kept ("COVID-19").
- Whitespace runs collapse to one space.

Call text keeps the pool's normalization (``get_paragraphs``), since calls
have no line breaks from page layout.

Exports: ``CALL_PIECE_WORDS``, ``LOW_TEXT_WORDS``, ``get_letter_spacing_fixed``,
``get_vocabulary``, ``get_hyphens_resolved``, ``get_report_blocks``,
``get_call_blocks``, ``get_page_texts``, ``get_blocks_sha256``.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

from label_discovery.passages import _get_sentence_pieces, get_paragraphs  # pyright: ignore[reportPrivateUsage]

from fast_extraction.schemas import BLOCKS_RULE, Block, DocumentBlocks

CALL_PIECE_WORDS = 120
LOW_TEXT_WORDS = 20  # a page with fewer text-layer words may hold its text as an image
_TOP, _BOTTOM = 0.08, 0.92  # share of page height for 'top' and 'bottom' blocks
_LINE_END_HYPHEN = re.compile(r"(\w+)-[ \t]*\n[ \t]*(\S+)")
_WORD = re.compile(r"[a-z]+")


def _get_clean(raw: str) -> str:
    return " ".join(get_paragraphs(raw))


def get_letter_spacing_fixed(text: str) -> str:
    """Rebuild letter-spaced lines; other lines are returned unchanged. Pure.

    A line is letter-spaced when it has at least four tokens and at least 60%
    of them are single characters. Such lines separate letters with one space
    and words with two or more, so the line is split at runs of two or more
    spaces and the single spaces inside each word are removed. Pairs of
    letters set without a space ("S TA K E") join correctly too.
    """
    out = []
    for line in text.split("\n"):
        toks = line.split()
        if len(toks) >= 4 and sum(len(t) == 1 for t in toks) / len(toks) >= 0.6:
            words = [w.replace(" ", "") for w in re.split(r" {2,}", line.strip())]
            out.append(" ".join(w for w in words if w))
        else:
            out.append(line)
    return "\n".join(out)


def get_vocabulary(texts: list[str]) -> Counter[str]:
    """Lowercase letter-only words of a document, excluding halves split by a line-end hyphen. Pure."""
    vocab: Counter[str] = Counter()
    for t in texts:
        t = _LINE_END_HYPHEN.sub(" ", t.lower())
        vocab.update(_WORD.findall(t))
    return vocab


def get_hyphens_resolved(text: str, vocab: Counter[str]) -> str:
    """Resolve line-end hyphens with the document's own vocabulary (see module docstring). Pure."""

    def fix(m: re.Match[str]) -> str:
        left, right = m.group(1), m.group(2)
        if not right[:1].islower():
            return f"{left}-{right}"
        lw = _WORD.findall(left.lower())
        rw = _WORD.findall(right.lower())
        if not lw or not rw:
            return f"{left}{right}"
        joined = lw[-1] + rw[0]
        if vocab[joined]:
            return f"{left}{right}"
        if vocab[lw[-1]] and vocab[rw[0]] and len(lw[-1]) > 1:
            return f"{left}-{right}"
        return f"{left}{right}"

    return _LINE_END_HYPHEN.sub(fix, text)


def _get_report_clean(raw: str, vocab: Counter[str]) -> str:
    return " ".join(get_hyphens_resolved(raw, vocab).split())


def get_report_blocks(doc_id: str, pdf: Path, sha256: str) -> DocumentBlocks:
    """Read every text block of a PDF. Side effects: reads the PDF.

    Run it in a separate process when reading many PDFs: PyMuPDF is not
    thread-safe.
    """
    import fitz  # PyMuPDF

    raw_blocks: list[tuple[int, str, str]] = []  # page, position, raw text
    with fitz.open(pdf) as doc:
        n_pages = doc.page_count
        for i in range(n_pages):
            page = doc[i]
            height = page.rect.height or 1.0
            for b in page.get_text("blocks"):
                _x0, y0, _x1, y1, raw, _no, btype = b[:7]
                if btype != 0:
                    continue
                mid = (float(y0) + float(y1)) / 2 / height
                pos = "top" if mid < _TOP else "bottom" if mid > _BOTTOM else "middle"
                text = get_letter_spacing_fixed(unicodedata.normalize("NFKC", str(raw)))
                raw_blocks.append((i + 1, pos, text))
    vocab = get_vocabulary([t for _, _, t in raw_blocks])
    blocks: list[Block] = []
    words_on: Counter[int] = Counter()
    for page_no, pos, raw in raw_blocks:
        text = _get_report_clean(raw, vocab)
        if not text:
            continue
        n_words = len(text.split())
        words_on[page_no] += n_words
        blocks.append(
            Block(
                block_id=f"b{len(blocks):05d}",
                page=page_no,
                position=pos,
                text=text,
                words=n_words,
            )
        )
    return DocumentBlocks(
        rule_id=BLOCKS_RULE,
        doc_id=doc_id,
        source_sha256=sha256,
        pages=n_pages,
        empty_pages=[p for p in range(1, n_pages + 1) if not words_on[p]],
        low_text_pages=[p for p in range(1, n_pages + 1) if words_on[p] < LOW_TEXT_WORDS],
        blocks=blocks,
    )


def get_call_blocks(doc_id: str, turns: list[dict[str, Any]], sha256: str) -> DocumentBlocks:
    """Split call turns into blocks of at most CALL_PIECE_WORDS words. Pure."""
    blocks: list[Block] = []
    for t in turns:
        text = _get_clean(str(t.get("text") or ""))
        if not text:
            continue
        for piece in _get_sentence_pieces(text, CALL_PIECE_WORDS):
            blocks.append(
                Block(
                    block_id=f"b{len(blocks):05d}",
                    page=None,
                    position="",
                    turn=int(t["i"]),
                    speaker=str(t.get("speaker") or ""),
                    role=str(t.get("role") or ""),
                    section=str(t.get("section") or ""),
                    text=piece,
                    words=len(piece.split()),
                )
            )
    return DocumentBlocks(doc_id=doc_id, source_sha256=sha256, pages=0, empty_pages=[], blocks=blocks)


def get_page_texts(blocks: DocumentBlocks) -> dict[int, str]:
    """Our text of each page: its blocks joined by blank lines. Pure."""
    pages: dict[int, list[str]] = {p: [] for p in range(1, blocks.pages + 1)}
    for b in blocks.blocks:
        if b.page is not None:
            pages[b.page].append(b.text)
    return {p: "\n\n".join(v) for p, v in pages.items()}


def get_blocks_sha256(blocks: DocumentBlocks) -> str:
    """SHA-256 of the blocks' canonical JSON. Pure."""
    return hashlib.sha256(blocks.model_dump_json().encode()).hexdigest()
