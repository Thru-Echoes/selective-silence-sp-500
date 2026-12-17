"""Word-level comparison of two texts of the same PDF pages.

Both texts are reduced to lowercase alphanumeric words
(``label_discovery.passages.get_normalized_words``), so spacing, line breaks,
punctuation and table separators do not count as differences. Two agreement
counts are kept per page: words matched in order (difflib), which drops when
the two texts read columns or boxes in a different order, and words matched
in any order (multiset overlap), which does not. The differing spans are
returned too, so a person can check them against the page image.

Exports: ``NORMALIZATION``, ``get_page_comparison``, ``get_diff_spans``.
"""

from __future__ import annotations

from collections import Counter
from difflib import SequenceMatcher

from label_discovery.passages import get_normalized_words

from fast_extraction.schemas import PageComparison

NORMALIZATION = "label_discovery.passages.get_normalized_words (NFKC, lowercase, alphanumeric words)"


def get_page_comparison(page: int, ours: str, theirs: str) -> PageComparison:
    """Agreement of two texts of one page. Pure."""
    a, b = get_normalized_words(ours), get_normalized_words(theirs)
    sm = SequenceMatcher(None, a, b, autojunk=False)
    in_order = sum(m.size for m in sm.get_matching_blocks())
    any_order = sum((Counter(a) & Counter(b)).values())
    return PageComparison(
        page=page,
        words_ours=len(a),
        words_model=len(b),
        matched_in_order=in_order,
        matched_any_order=any_order,
    )


def get_diff_spans(ours: str, theirs: str, min_words: int = 1) -> list[dict[str, object]]:
    """Spans where the two texts differ, in order (ours, theirs, operation). Pure."""
    a, b = get_normalized_words(ours), get_normalized_words(theirs)
    sm = SequenceMatcher(None, a, b, autojunk=False)
    out: list[dict[str, object]] = []
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal" or max(i2 - i1, j2 - j1) < min_words:
            continue
        out.append({"op": op, "ours": " ".join(a[i1:i2]), "model": " ".join(b[j1:j2])})
    return out
