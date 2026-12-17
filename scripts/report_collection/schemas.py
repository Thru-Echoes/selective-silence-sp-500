"""Records of the report collection: companies, candidate links, fetches, verifications.

Exports: ``Company``, ``Candidate``, ``FetchRecord``, ``Verification``,
``ACCEPTED_TYPES``, ``get_accepted``.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

FoundBy = Literal[
    "gpt_search",
    "gpt_retry",
    "claude_search",
    "page_harvest",
    "year_probe",
    "dataset_link",
    "known",
    "manual_download",
]
DocType = Literal[
    "sustainability_report",
    "esg_report",
    "csr_report",
    "climate_report",
    "impact_report",
    "integrated_annual_report",
    "annual_report",
    "sec_filing",
    "data_supplement",
    "index_or_summary",
    "other",
]
ACCEPTED_TYPES: frozenset[str] = frozenset(
    {
        "sustainability_report",
        "esg_report",
        "csr_report",
        "climate_report",
        "impact_report",
        "integrated_annual_report",
    }
)


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Company(_Frozen):
    """One company in the collection frame."""

    company_id: str = Field(
        ..., description="Ticker when listed, else the extractor's company slug."
    )
    name: str = Field(..., description="Company name.")
    sector: str = Field(..., description="Sector, or '' when unknown.")
    frame: str = Field(..., description="Which frame the company comes from.")
    indexed_years: list[int] = Field(..., description="Years with a report in the S&P 500 index.")
    last_call_year: int | None = Field(
        ..., description="Last fiscal year with an earnings call in the S&P 500 call set, if any."
    )


class Candidate(_Frozen):
    """A link that may lead to a company's report for some year."""

    company_id: str = Field(..., description="Company.")
    url: str = Field(..., description="Link, normalised (no tracking parameters).")
    claimed_year: int | None = Field(..., description="Reporting year the finder claims, if any.")
    title: str = Field(..., description="Title given by the finder, or ''.")
    kind: Literal["pdf", "page"] = Field(
        ..., description="A report file or a page listing reports."
    )
    found_by: FoundBy = Field(..., description="How the link was found.")
    found_at: str = Field(..., description="UTC time the link was recorded.")


FetchStatus = Literal[
    "ok", "not_pdf", "blocked_by_robots", "http_error", "network_error", "too_large"
]


class FetchRecord(_Frozen):
    """One attempt to fetch a candidate link."""

    url: str = Field(..., description="Candidate link.")
    status: FetchStatus = Field(..., description="Outcome.")
    via: Literal["live", "wayback", "manual", "none"] = Field(
        ..., description="Where the bytes came from."
    )
    final_url: str = Field(..., description="URL the bytes came from, or ''.")
    http_status: int | None = Field(..., description="HTTP status of the last request, if any.")
    sha256: str | None = Field(..., description="SHA-256 of the PDF when status is ok.")
    bytes: int = Field(..., ge=0, description="Size of the PDF.")
    fetched_at: str = Field(..., description="UTC time.")


VERIFY_RULE = "verify-v2"


class Verification(_Frozen):
    """Fixed checks and a model's reading of one PDF (rule ``verify-v2``)."""

    rule_version: str = Field(..., description="Version of the verification rule.")
    sha256: str = Field(..., description="PDF.")
    company_id: str = Field(..., description="Company the PDF was fetched for.")
    source_url: str = Field(
        ..., description="Link the PDF was fetched from (original, not archive)."
    )
    pages: int = Field(..., ge=0, description="Page count; 0 when the PDF could not be read.")
    text_chars: int = Field(..., ge=0, description="Characters of text on the first ten pages.")
    name_hits: int = Field(
        ..., ge=0, description="Pages naming the company anywhere in the document."
    )
    host_matches: bool = Field(..., description="The link's website carries the company's name.")
    model: str = Field(..., description="Model that read the document, or '' when not run.")
    company_relation: str | None = Field(
        ..., description="Model: this_company, unclear or other_company."
    )
    document_type: str | None = Field(..., description="Model: document type.")
    reporting_year: int | None = Field(..., description="Model: year the report covers.")
    publication_year: int | None = Field(..., description="Model: year the report was published.")
    is_main_report: bool | None = Field(
        ..., description="Model: the main report, not a supplement."
    )
    confidence: float | None = Field(..., description="Model: confidence 0 to 1.")
    reason: str = Field(..., description="Model: short reason, or why the model was not run.")
    accepted: bool = Field(..., description="Passes the fixed checks and the model's reading.")


def get_accepted(
    pages: int,
    text_chars: int,
    company_relation: str | None,
    host_matches: bool,
    name_hits: int,
    document_type: str | None,
    reporting_year: int | None,
    is_main_report: bool | None,
    confidence: float | None,
) -> bool:
    """The acceptance rule for a collected report (``verify-v2``). Pure.

    At least 4 pages and 2,000 characters of text on the first ten pages; the
    model reads it as the main report of an accepted type for a stated
    reporting year with confidence of at least 0.6; and the publisher is this
    company: either the model says so, or the model finds the excerpt unclear
    while the link's website carries the company's name or the document names
    the company on at least three pages.
    """
    company_ok = company_relation == "this_company" or (
        company_relation == "unclear" and (host_matches or name_hits >= 3)
    )
    return bool(
        pages >= 4
        and text_chars >= 2000
        and company_ok
        and is_main_report
        and document_type in ACCEPTED_TYPES
        and reporting_year is not None
        and (confidence or 0.0) >= 0.6
    )


ManualAction = Literal["imported", "held_out", "skipped", "already_imported"]


class ManualImport(_Frozen):
    """What happened to one PDF a person downloaded by hand (``import-local``).

    Only ``imported`` files enter the report records (candidates and fetches)
    and so the report corpus. ``held_out`` files are kept in the content store
    under their own document type but stay out of the corpus; ``skipped``
    files are not stored.
    """

    file_name: str = Field(..., description="File name in the download folder.")
    sha256: str = Field(..., description="SHA-256 of the file.")
    company_id: str = Field(..., description="Company of the matched list row.")
    list_save_as: str = Field(..., description="'save_as' name of the matched list row.")
    url: str = Field(..., description="Link of the matched list row.")
    reporting_year: int = Field(..., description="Reporting year recorded for the file.")
    stated_publication: str | None = Field(
        ...,
        description="Publication month as YYYY-MM, stated by the person who downloaded "
        "the file (a month-year suffix on the file name), or None.",
    )
    document_type: str = Field(
        ..., description="'sustainability_report', 'cdp_climate_response' or 'fragment'."
    )
    action: ManualAction = Field(..., description="What the import did with the file.")
    note: str = Field(..., description="Reason for an override or hold, or ''.")
    imported_at: str = Field(..., description="UTC time.")
