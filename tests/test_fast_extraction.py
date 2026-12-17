"""Tests of the fast extraction on real report blocks and on fixed texts.

Real-data tests use the stage-0 blocks under ``$REAP_DATA/extraction/blocks``
and skip when that folder is absent (the data are not in the repository).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from fast_extraction.compare import get_diff_spans, get_page_comparison  # noqa: E402
from fast_extraction.labels import get_document_passages, get_label_format, get_windows  # noqa: E402
from fast_extraction.schemas import BlockLabel, DocumentBlocks, DocumentLabels  # noqa: E402
from fast_extraction.store import get_model  # noqa: E402
from fast_extraction.transcribe import get_pages_from_output  # noqa: E402

BLOCKS = Path(os.environ.get("REAP_DATA", str(Path.home() / "reap-data"))).expanduser() / "extraction" / "blocks"


def _real_blocks() -> list[DocumentBlocks]:
    files = sorted(BLOCKS.glob("rc-*.json.gz"))
    if not files:
        pytest.skip("no extracted blocks on this machine")
    return [get_model(f, DocumentBlocks) for f in files[:4]]


def _labels(blocks: DocumentBlocks, every: int) -> DocumentLabels:
    """All body, with a heading every ``every`` blocks."""
    labs = [
        BlockLabel(block_id=b.block_id, kind="heading" if i % every == 0 else "body", topics=["climate"] if i % 3 == 0 else ["none"])
        for i, b in enumerate(blocks.blocks)
    ]
    return DocumentLabels(doc_id=blocks.doc_id, blocks_sha256="x", model="test", windows=1, labels=labs, facts=None, problems=[], call_keys=[])


def test_windows_cover_every_block_once() -> None:
    for blocks in _real_blocks():
        ids = [b.block_id for w in get_windows(blocks.blocks) for b in w]
        assert ids == [b.block_id for b in blocks.blocks]


def test_passages_are_verbatim_and_mapped_to_their_blocks() -> None:
    for blocks in _real_blocks():
        out = get_document_passages(blocks, _labels(blocks, 7), "report", "x")
        text_of = {b.block_id: b.text for b in blocks.blocks}
        assert out.passages
        for p in out.passages:
            joined = " ".join(text_of[i] for i in p.block_ids)
            assert " ".join(p.text.split()) in joined
            assert all(text_of[i] for i in p.block_ids)
            assert p.words >= 40


def test_headings_and_skipped_kinds_never_enter_passages() -> None:
    blocks = _real_blocks()[0]
    labels = _labels(blocks, 2)
    heading_ids = {lab.block_id for lab in labels.labels if lab.kind == "heading"}
    for p in get_document_passages(blocks, labels, "report", "x").passages:
        assert not heading_ids & set(p.block_ids)


def test_page_markers_split_output() -> None:
    text = "=== PAGE 3 ===\nHello\n=== PAGE 4 ===\n[no text]\n=== PAGE 9 ===\nstray"
    pages, stray = get_pages_from_output(text, 3, 5)
    assert pages == {3: "Hello", 4: ""}
    assert stray == ["stray"]


def test_comparison_ignores_spacing_and_counts_reordering() -> None:
    same = get_page_comparison(1, "Net-zero by 2040.\n\nOur plan", "net zero by 2040 | our plan")
    assert same.matched_in_order == same.words_ours == same.words_model
    swapped = get_page_comparison(1, "alpha beta gamma delta", "gamma delta alpha beta")
    assert swapped.matched_any_order == 4 and swapped.matched_in_order < 4
    assert get_diff_spans("a b c", "a x c") == [{"op": "replace", "ours": "b", "model": "x"}]


def test_label_format_is_strict() -> None:
    fmt = get_label_format("report")
    assert fmt["strict"] is True
    item = fmt["schema"]["properties"]["labels"]["items"]
    assert item["additionalProperties"] is False and set(item["required"]) == {"id", "kind", "topics"}


def test_passage_keeps_closing_quotes_that_the_chunker_drops() -> None:
    from fast_extraction.schemas import Block

    text = "alpha " * 60 + 'we said "climate matters." Then (we acted.) ' + "word " * 300
    b = Block(block_id="b00000", page=1, position="middle", text=text.strip(), words=len(text.split()))
    blocks = DocumentBlocks(doc_id="t", source_sha256="x", pages=1, empty_pages=[], blocks=[b])
    out = get_document_passages(blocks, _labels(blocks, 10**6).model_copy(update={"labels": [BlockLabel(block_id="b00000", kind="body", topics=["climate"])]}), "report", "x")
    assert 'we said "climate matters." Then (we acted.)' in out.passages[0].text


def test_letter_spaced_lines_are_rebuilt_and_others_left_alone() -> None:
    from fast_extraction.blocks import get_letter_spacing_fixed

    assert get_letter_spacing_fixed("B Y  E N G A G I N G  S TA K E H O L D E R S") == "BY ENGAGING STAKEHOLDERS"
    normal = "We cut emissions by 5 % in 2022 and a lot more"
    assert get_letter_spacing_fixed(normal) == normal


def test_line_end_hyphens_use_the_document_vocabulary() -> None:
    from fast_extraction.blocks import get_hyphens_resolved, get_vocabulary

    texts = ["our sustainable goals", "low income up to moderate income", "seed funds at an early stage"]
    vocab = get_vocabulary(texts)
    assert get_hyphens_resolved("sus-\ntainable", vocab) == "sustainable"
    assert get_hyphens_resolved("low-to-\nmoderate", vocab) == "low-to-moderate"
    assert get_hyphens_resolved("a seed-\nstage fund", vocab) == "a seed-stage fund"
    assert get_hyphens_resolved("COVID-\n19", vocab) == "COVID-19"
    assert get_hyphens_resolved("environ-\nmental", get_vocabulary(["mental", "environ"])) == "environ-mental"
    assert get_hyphens_resolved("environ-\nmental", get_vocabulary(["environmental", "mental"])) == "environmental"


def test_model_pages_replace_only_their_own_page_in_order() -> None:
    from fast_extraction.schemas import Block
    from fast_extraction.transcribe import get_merged_blocks

    def blk(i: int, page: int, text: str) -> Block:
        return Block(block_id=f"b{i:05d}", page=page, position="middle", text=text, words=len(text.split()))

    blocks = DocumentBlocks(doc_id="t", source_sha256="x", pages=3, empty_pages=[2], blocks=[blk(0, 1, "one"), blk(1, 3, "three")])
    merged = get_merged_blocks(blocks, {2: "Cover title\n\nSecond para", 3: ""})
    assert [b.block_id for b in merged.blocks] == ["b00000", "m0002_00", "m0002_01", "b00001"]
    assert merged.model_pages == [2]
    assert merged.blocks[1].origin == "model_transcription"


def test_compact_answers_tolerate_spaced_or_missing_topic_codes() -> None:
    from fast_extraction.labels import get_compact_answer

    text = "TITLE: Report 2023\n3 B ce\n4-5 B s cen\n6 H\n7 D -\n8 Q c\nnonsense"
    labels, facts, problems = get_compact_answer(text, "report", set(range(3, 9)))
    assert facts["title"] == "Report 2023"
    assert labels[3] == ("body", ["climate", "energy"])
    assert labels[5] == ("body", ["climate", "energy", "environment_other", "social"])
    assert labels[6] == ("heading", ["none"]) and labels[7] == ("data_table", ["none"])
    assert 8 not in labels and len(problems) == 2
