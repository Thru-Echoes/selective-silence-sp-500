"""Every record the fast extraction writes, as frozen Pydantic models.

Each saved file holds exactly one of these models (or JSON lines of one), is
validated when written and when read, and carries ``schema_version``. Text
that comes from a source document is stored verbatim; model output is stored
only as labels keyed to block ids, or, for the transcription comparison, as a
separately stored transcription that is never used as passage text.

Exports: ``SCHEMA_VERSION``, ``BLOCKS_RULE``, ``LABEL_RULE``, ``REPORT_KINDS``,
``CALL_KINDS``, ``TOPICS``, ``SourceDocument``, ``Block``, ``DocumentBlocks``,
``ModelCall``, ``BlockLabel``, ``DocumentFacts``, ``DocumentLabels``,
``Passage``, ``DocumentPassages``, ``DocumentMeasures``, ``Transcription``,
``PageComparison``, ``TranscriptionComparison``, ``StepRecord``,
``SampleRecord``.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

SCHEMA_VERSION = "fx-1"
BLOCKS_RULE = "fx-blocks-v2"
LABEL_RULE = "fx-label-v1"

# Kinds of text block. A report block is body text or one of the things a
# reader skips; a call block is speech or call boilerplate.
REPORT_KINDS = (
    "body",
    "heading",
    "header_footer",
    "page_number",
    "table_of_contents",
    "index_table",
    "data_table",
    "caption",
    "footnote",
    "legal_notice",
    "cover",
    "other",
)
CALL_KINDS = ("body", "operator", "safe_harbor", "pleasantry", "other")
TOPICS = ("climate", "energy", "environment_other", "social", "governance", "none")


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class SourceDocument(_Frozen):
    """One report or call chosen for extraction, with its reserve side."""

    schema_version: str = Field(default=SCHEMA_VERSION, description="Record schema version.")
    doc_id: str = Field(..., description="Document id: 'rc-' + 12 hex of the PDF SHA-256, or 'call-<company>-<date>'.")
    kind: Literal["report", "call"] = Field(..., description="Source type.")
    company_id: str = Field(..., description="Company id of the collection sample (ticker).")
    sector: str = Field(..., description="Sector as the call data records it; '' when unknown.")
    exposure: Literal["high", "low"] = Field(..., description="High: utilities, energy, basic materials, industrials.")
    sha256: str = Field(..., description="SHA-256 of the source file (report PDF) or of the call's turn text.")
    reporting_year: int | None = Field(..., description="Year a report covers; None for calls.")
    publication_year: int = Field(..., description="Year published (report) or held (call).")
    publication_year_basis: str = Field(..., description="'stated' (GPT reading of the report), 'assumed' (reporting year + 1) or 'call_date'.")
    call_date: str = Field(default="", description="Call date and time as the call data gives it.")
    fiscal_year: int | None = Field(default=None, description="Fiscal year of a call.")
    fiscal_quarter: int | None = Field(default=None, description="Fiscal quarter of a call.")
    term: str = Field(..., description="Presidential term of the publication date or year.")
    source_url: str = Field(default="", description="Where the report was downloaded from.")
    pages: int = Field(default=0, ge=0, description="PDF pages (reports).")
    side: Literal["explore", "reserve"] = Field(..., description="Side under cp-reserve-v1.")
    side_basis: str = Field(..., description="How the side was set: committed split of an earlier corpus, or the hash rule.")


class Block(_Frozen):
    """One text block: a PDF text block, or a piece of a call turn."""

    block_id: str = Field(..., description="Id unique within the document: 'b00012' (text layer) or 'm0119_03' (model transcription of page 119).")
    origin: Literal["text_layer", "model_transcription"] = Field(default="text_layer", description="Where the text comes from: the PDF's own text, or a model's transcription of a page image.")
    page: int | None = Field(..., description="1-based PDF page; None for calls.")
    position: str = Field(..., description="'top', 'middle' or 'bottom' of the page; '' for calls.")
    turn: int | None = Field(default=None, description="Turn index within a call.")
    speaker: str = Field(default="", description="Speaker name (calls).")
    role: str = Field(default="", description="Speaker role from the call data: management, analyst, operator.")
    section: str = Field(default="", description="Call section: 'prepared' or 'qa'.")
    text: str = Field(..., description="Verbatim text, NFKC-normalized, line-end hyphens rejoined, whitespace collapsed.")
    words: int = Field(..., ge=0, description="Whitespace word count of ``text``.")


class DocumentBlocks(_Frozen):
    """All blocks of one document, in reading order as the source gives it."""

    schema_version: str = Field(default=SCHEMA_VERSION, description="Record schema version.")
    rule_id: str = Field(default=BLOCKS_RULE, description="Block extraction rule.")
    doc_id: str = Field(..., description="Document id.")
    source_sha256: str = Field(..., description="SHA-256 of the source file or turn text.")
    pages: int = Field(..., ge=0, description="Pages read (reports); 0 for calls.")
    empty_pages: list[int] = Field(..., description="Pages with no text-layer words.")
    low_text_pages: list[int] = Field(default_factory=list, description="Pages with fewer than LOW_TEXT_WORDS text-layer words: candidates for model transcription.")
    model_pages: list[int] = Field(default_factory=list, description="Pages whose blocks come from a model transcription.")
    blocks: list[Block] = Field(..., description="Blocks in source order.")


class ModelCall(_Frozen):
    """One model call, cached by its key so a rerun never pays twice."""

    key: str = Field(..., description="SHA-256 of model, settings and full input.")
    purpose: str = Field(..., description="What the call was for, e.g. 'label' or 'transcribe'.")
    doc_id: str = Field(..., description="Document the call is about.")
    part: str = Field(..., description="Window or page range within the document.")
    model: str = Field(..., description="Model id.")
    reasoning_effort: str = Field(..., description="Reasoning effort setting.")
    service_tier: str = Field(default="default", description="OpenAI processing tier: 'default' or 'flex' (half price, slower).")
    input_tokens: int = Field(..., ge=0, description="Input tokens billed.")
    output_tokens: int = Field(..., ge=0, description="Output tokens billed.")
    cost_usd: float = Field(..., ge=0, description="Token cost at the listed prices in report_collection.guards.")
    seconds: float = Field(..., ge=0, description="Wall time.")
    error: str = Field(default="", description="Error text when the call failed.")
    at: str = Field(..., description="UTC time of the call.")


class BlockLabel(_Frozen):
    """A model's label for one block."""

    block_id: str = Field(..., description="Block labelled.")
    kind: str = Field(..., description="One of REPORT_KINDS or CALL_KINDS, or 'unlabelled' if the model gave none.")
    topics: list[str] = Field(..., description="Topics from TOPICS; ['none'] when the block has no topic.")


class DocumentFacts(_Frozen):
    """Facts a model read from the first pages, each with a verbatim quote."""

    title: str = Field(..., description="Report title as printed.")
    title_quote: str = Field(..., description="Quote from the text that shows the title.")
    title_quote_found: bool = Field(..., description="Whether the quote occurs in the block text (checked by code).")
    publication_date: str = Field(..., description="'YYYY-MM' or 'YYYY' if stated, else ''.")
    publication_quote: str = Field(..., description="Quote that states the date, or ''.")
    publication_quote_found: bool = Field(..., description="Whether that quote occurs in the block text.")
    period: str = Field(..., description="Reporting period as stated, e.g. 'fiscal year ended 30 June 2022', or ''.")
    period_quote: str = Field(..., description="Quote that states the period, or ''.")
    period_quote_found: bool = Field(..., description="Whether that quote occurs in the block text.")


class DocumentLabels(_Frozen):
    """Labels for every block of one document."""

    schema_version: str = Field(default=SCHEMA_VERSION, description="Record schema version.")
    rule_id: str = Field(default=LABEL_RULE, description="Labelling prompt and rule version.")
    doc_id: str = Field(..., description="Document id.")
    blocks_sha256: str = Field(..., description="SHA-256 of the blocks file the labels refer to.")
    model: str = Field(..., description="Model id.")
    windows: int = Field(..., ge=1, description="Number of model calls the blocks were split into.")
    labels: list[BlockLabel] = Field(..., description="One label per block, in block order.")
    facts: DocumentFacts | None = Field(..., description="Title and dates (reports only).")
    problems: list[str] = Field(..., description="Anything that went wrong: missing ids, retries, invalid values.")
    call_keys: list[str] = Field(..., description="Keys of the model calls used.")


class Passage(_Frozen):
    """One passage under cp-chunk-v1, built from body blocks of one section or turn."""

    passage_id: str = Field(..., description="'<doc_id>:<n>'.")
    doc_id: str = Field(..., description="Document id.")
    block_ids: list[str] = Field(..., description="Blocks the passage's words come from.")
    pages: list[int] = Field(..., description="PDF pages covered (reports).")
    heading: str = Field(..., description="Nearest heading before the passage (reports); '' if none.")
    speaker: str = Field(default="", description="Speaker (calls).")
    role: str = Field(default="", description="Speaker role (calls).")
    section: str = Field(default="", description="Call section (calls).")
    text: str = Field(..., description="Passage text, verbatim from the blocks.")
    words: int = Field(..., ge=0, description="Word count.")
    topics: list[str] = Field(..., description="Union of the blocks' topics, 'none' dropped unless it is the only one.")
    keyword_ids: list[str] = Field(..., description="cp-keywords-v1 ids matching the text.")


class DocumentPassages(_Frozen):
    """All passages of one document."""

    schema_version: str = Field(default=SCHEMA_VERSION, description="Record schema version.")
    doc_id: str = Field(..., description="Document id.")
    chunking_rule: str = Field(..., description="Chunking rule id (cp-chunk-v1).")
    keyword_list: str = Field(..., description="Keyword list id (cp-keywords-v1).")
    labels_sha256: str = Field(..., description="SHA-256 of the labels file used.")
    passages: list[Passage] = Field(..., description="Passages in document order.")


class DocumentMeasures(_Frozen):
    """Counts per document, from blocks, labels and passages."""

    schema_version: str = Field(default=SCHEMA_VERSION, description="Record schema version.")
    doc_id: str = Field(..., description="Document id.")
    kind: str = Field(..., description="'report' or 'call'.")
    company_id: str = Field(..., description="Company.")
    term: str = Field(..., description="Presidential term.")
    publication_year: int = Field(..., description="Publication or call year.")
    pages: int = Field(..., ge=0, description="PDF pages (reports).")
    empty_pages: int = Field(..., ge=0, description="Pages without any text block.")
    words_total: int = Field(..., ge=0, description="Words in all blocks.")
    words_by_kind: dict[str, int] = Field(..., description="Words per block kind.")
    body_words_by_topic: dict[str, int] = Field(..., description="Body words per topic (a block counts for each of its topics).")
    passages: int = Field(..., ge=0, description="Passages.")
    passages_by_topic: dict[str, int] = Field(..., description="Passages per topic.")
    climate_or_energy_model: int = Field(..., ge=0, description="Passages the model labels climate or energy.")
    keyword_kept: int = Field(..., ge=0, description="Passages matching any cp-keywords-v1 id.")
    model_and_keyword: int = Field(..., ge=0, description="Passages both routes keep.")
    model_only: int = Field(..., ge=0, description="Kept by the model only.")
    keyword_only: int = Field(..., ge=0, description="Kept by keywords only.")
    term_counts: dict[str, int] = Field(..., description="Occurrences of tracked terms in body text.")
    title: str = Field(default="", description="Report title read by the model.")


class Transcription(_Frozen):
    """A model's transcription of a PDF, page by page. Never used as passage text."""

    schema_version: str = Field(default=SCHEMA_VERSION, description="Record schema version.")
    doc_id: str = Field(..., description="Document id.")
    source_sha256: str = Field(..., description="SHA-256 of the PDF.")
    model: str = Field(..., description="Model id.")
    pages_per_call: int = Field(..., ge=1, description="PDF pages sent per call.")
    pages: dict[int, str] = Field(..., description="1-based page number to transcribed text.")
    unmarked_text: list[str] = Field(..., description="Output text that could not be assigned to a page.")
    call_keys: list[str] = Field(..., description="Keys of the model calls used.")
    problems: list[str] = Field(..., description="Calls that failed or pages missing from the output.")


class PageComparison(_Frozen):
    """Word-level agreement of two texts of one page."""

    page: int = Field(..., ge=1, description="1-based page.")
    words_ours: int = Field(..., ge=0, description="Normalized words in our text.")
    words_model: int = Field(..., ge=0, description="Normalized words in the model's text.")
    matched_in_order: int = Field(..., ge=0, description="Words matched in order (difflib).")
    matched_any_order: int = Field(..., ge=0, description="Multiset overlap of words, order ignored.")


class TranscriptionComparison(_Frozen):
    """Our block text against a model transcription, per page and overall."""

    schema_version: str = Field(default=SCHEMA_VERSION, description="Record schema version.")
    doc_id: str = Field(..., description="Document id.")
    model: str = Field(..., description="Transcribing model.")
    normalization: str = Field(..., description="How words were normalized before comparing.")
    pages: list[PageComparison] = Field(..., description="Per page.")
    words_ours: int = Field(..., ge=0, description="Total normalized words, ours.")
    words_model: int = Field(..., ge=0, description="Total normalized words, model.")
    matched_in_order: int = Field(..., ge=0, description="Total in-order matches.")
    matched_any_order: int = Field(..., ge=0, description="Total order-free matches.")
    pages_missing_in_model: list[int] = Field(..., description="Pages with our text but no model text.")
    pages_missing_in_ours: list[int] = Field(..., description="Pages with model text but none of ours.")


class StepRecord(_Frozen):
    """One run of one step: what went in, what came out, what it cost."""

    schema_version: str = Field(default=SCHEMA_VERSION, description="Record schema version.")
    step: str = Field(..., description="Step name.")
    run_name: str = Field(..., description="Run the step belongs to, e.g. 'stage0'.")
    started: str = Field(..., description="UTC start.")
    finished: str = Field(..., description="UTC end.")
    code_commit: str = Field(..., description="REAP-research commit.")
    code_dirty: bool = Field(..., description="Uncommitted tracked changes at run time.")
    settings: dict[str, str] = Field(..., description="Arguments and rule ids.")
    documents_in: int = Field(..., ge=0, description="Documents the step was asked to process.")
    documents_done: int = Field(..., ge=0, description="Documents with a valid output (new or cached).")
    documents_cached: int = Field(..., ge=0, description="Documents whose output already existed.")
    failures: dict[str, str] = Field(..., description="Document id to failure reason.")
    model_calls: int = Field(default=0, ge=0, description="New model calls made.")
    cost_usd: float = Field(default=0.0, ge=0, description="Token cost of the new calls.")


class SampleRecord(_Frozen):
    """The documents chosen for one run, and how they were chosen."""

    schema_version: str = Field(default=SCHEMA_VERSION, description="Record schema version.")
    run_name: str = Field(..., description="Run name.")
    seed: int = Field(..., description="Random seed of the draw.")
    rule: str = Field(..., description="Plain description of the selection rule.")
    documents: list[SourceDocument] = Field(..., description="Chosen documents.")
    transcribe_doc_ids: list[str] = Field(..., description="Reports also sent for model transcription.")
    eligible_reports: int = Field(..., ge=0, description="Explore-side reports that met the rule.")
    reserve_reports_excluded: int = Field(..., ge=0, description="Eligible reports left out because they are on the reserve side.")
