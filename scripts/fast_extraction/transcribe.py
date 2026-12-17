"""GPT transcription of report PDFs, for comparison with our block text only.

The PDF is split into pieces of ``PAGES_PER_CALL`` pages (so no answer runs
into the output limit), each piece is sent as a PDF file, and the model is
asked to transcribe every page verbatim, starting each page with a marker
line. The transcription is stored separately and is never used as passage
text.

Exports: ``PAGES_PER_CALL``, ``TRANSCRIBE_RULE``, ``get_pdf_pieces``,
``get_transcribe_prompt``, ``get_transcribe_input``, ``get_pages_from_output``,
``get_merged_blocks``, ``get_pdf_page``.
"""

from __future__ import annotations

import base64
import re
from pathlib import Path

from fast_extraction.schemas import Block, DocumentBlocks

PAGES_PER_CALL = 8
TRANSCRIBE_RULE = "fx-transcribe-v1"
_MARK = re.compile(r"^=== PAGE (\d+) ===[ \t]*$", re.M)


def get_pdf_pieces(pdf: Path, pages_per_call: int = PAGES_PER_CALL) -> list[tuple[int, int, bytes]]:
    """Split a PDF into (first page, last page, PDF bytes) pieces, 1-based.

    Side effects: reads the PDF. Run in one process at a time (PyMuPDF is not
    thread-safe).
    """
    import fitz

    out: list[tuple[int, int, bytes]] = []
    with fitz.open(pdf) as src:
        n = src.page_count
        for a in range(0, n, pages_per_call):
            b = min(a + pages_per_call, n) - 1
            piece = fitz.open()
            piece.insert_pdf(src, from_page=a, to_page=b)
            out.append((a + 1, b + 1, piece.tobytes(garbage=3, deflate=True)))
            piece.close()
    return out


def get_pdf_page(pdf: Path, page: int) -> bytes:
    """One page of a PDF as a PDF of its own, 1-based. Side effects: reads the PDF."""
    import fitz

    with fitz.open(pdf) as src:
        piece = fitz.open()
        piece.insert_pdf(src, from_page=page - 1, to_page=page - 1)
        data = piece.tobytes(garbage=3, deflate=True)
        piece.close()
    return data


def get_transcribe_prompt(first: int, last: int) -> str:
    """Instruction for one transcription call. Pure."""
    return (
        f"The attached PDF holds pages {first} to {last} of a company report, in order. "
        f"Transcribe all text on every page exactly as printed. Start each page with a line "
        f"'=== PAGE n ===', numbering the pages {first} to {last} in the order they appear "
        f"in the file (not the page numbers printed on them). Include every piece of text: "
        f"titles, headings, body text, running headers and footers, page numbers, captions, "
        f"callouts, footnotes, and table cells (one table row per line, cells separated by "
        f"' | '). Do not summarize, shorten, paraphrase, correct, reorder or add anything. "
        f"If a page has no text, write [no text] under its marker. Return only the "
        f"transcription."
    )


def get_transcribe_input(first: int, last: int, data: bytes, doc_id: str) -> list[dict[str, object]]:
    """The Responses API input for one piece. Pure."""
    b64 = base64.b64encode(data).decode()
    return [
        {
            "role": "user",
            "content": [
                {
                    "type": "input_file",
                    "filename": f"{doc_id}_p{first}-{last}.pdf",
                    "file_data": f"data:application/pdf;base64,{b64}",
                },
                {"type": "input_text", "text": get_transcribe_prompt(first, last)},
            ],
        }
    ]


def get_pages_from_output(text: str, first: int, last: int) -> tuple[dict[int, str], list[str]]:
    """Split a transcription at its page markers. Pure.

    Returns (page -> text for pages first..last, text outside any valid marker).
    """
    pages: dict[int, str] = {}
    stray: list[str] = []
    marks = list(_MARK.finditer(text))
    head = text[: marks[0].start()] if marks else text
    if head.strip():
        stray.append(head.strip())
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(text)
        body = text[m.end() : end].strip()
        n = int(m.group(1))
        if first <= n <= last and n not in pages:
            pages[n] = "" if body == "[no text]" else body
        elif body:
            stray.append(body)
    return pages, stray


def get_merged_blocks(blocks: DocumentBlocks, page_texts: dict[int, str]) -> DocumentBlocks:
    """Replace the blocks of each given page with blocks from a model transcription. Pure.

    Each blank-line-separated paragraph of a page's transcription becomes one
    block with id 'm<page>_<n>' and origin 'model_transcription'; the page's
    text-layer blocks (fewer than LOW_TEXT_WORDS words) are dropped. Pages
    whose transcription is empty keep their text-layer blocks.
    """
    replace = {p for p, t in page_texts.items() if t.strip()}
    out: list[Block] = []
    done: set[int] = set()

    def add_model_page(p: int) -> None:
        for n, para in enumerate(x for x in re.split(r"\n\s*\n", page_texts[p]) if x.strip()):
            text = " ".join(para.split())
            out.append(Block(block_id=f"m{p:04d}_{n:02d}", origin="model_transcription", page=p, position="", text=text, words=len(text.split())))
        done.add(p)

    for b in blocks.blocks:
        assert b.page is not None
        for p in sorted(x for x in replace if x < b.page and x not in done):
            add_model_page(p)
        if b.page in replace:
            continue
        out.append(b)
    for p in sorted(x for x in replace if x not in done):
        add_model_page(p)
    return blocks.model_copy(update={"blocks": out, "model_pages": sorted(replace)})
