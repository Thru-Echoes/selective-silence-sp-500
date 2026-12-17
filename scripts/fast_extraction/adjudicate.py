"""Pick pages where our text and a transcription disagree, and render them for a reader.

For each compared report, the pages with the lowest order-free agreement and
one page drawn at random are chosen; each is rendered to PNG with both texts'
differing spans beside it, so a reader (Claude inline, or a person) can say
which text matches the printed page. The reader's verdicts are recorded as
``PageVerdict`` rows.

Exports: ``PageVerdict``, ``get_pages_to_check``, ``set_page_image``.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from fast_extraction.schemas import PageComparison, TranscriptionComparison


class PageVerdict(BaseModel):
    """A reader's verdict on one page, after looking at the page image."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    doc_id: str = Field(..., description="Document.")
    page: int = Field(..., ge=1, description="1-based page.")
    why_chosen: str = Field(..., description="'lowest agreement' or 'random'.")
    reader: str = Field(..., description="Who judged, e.g. 'claude-opus-5-5 inline'.")
    ours_errors: list[str] = Field(..., description="Errors in our text against the image: missing, garbled or extra words.")
    model_errors: list[str] = Field(..., description="Errors in the transcription against the image.")
    differences_order_only: bool = Field(..., description="True when the texts differ only in reading order.")
    better: Literal["ours", "model", "same", "both_flawed"] = Field(..., description="Which text matches the page better.")
    note: str = Field(default="", description="Anything else.")


def get_pages_to_check(cmp: TranscriptionComparison, n_low: int, seed: int) -> list[tuple[int, str]]:
    """Pages with the lowest order-free agreement, plus one random page. Pure."""

    def score(p: PageComparison) -> float:
        denom = max(p.words_ours, p.words_model)
        return 1.0 if denom == 0 else p.matched_any_order / denom

    pages = [p for p in cmp.pages if max(p.words_ours, p.words_model) >= 20]
    low = sorted(pages, key=score)[:n_low]
    chosen = [(p.page, "lowest agreement") for p in low]
    rest = [p.page for p in pages if p.page not in {c for c, _ in chosen}]
    if rest:
        chosen.append((random.Random(f"{seed}:{cmp.doc_id}").choice(rest), "random"))
    return chosen


def set_page_image(pdf: Path, page: int, out: Path, dpi: int = 110) -> None:
    """Render one page to PNG. Side effects: reads the PDF; writes ``out``."""
    import fitz

    with fitz.open(pdf) as doc:
        doc[page - 1].get_pixmap(dpi=dpi).save(str(out))
