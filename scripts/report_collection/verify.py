"""Verifying collected PDFs: text extracted once, fixed checks, and a model's reading.

Exports: ``VERIFY_SCHEMA``, ``extract_pages``, ``get_pages_text``, ``get_name_tokens``,
``get_excerpt``, ``get_name_hits``, ``get_host_matches``, ``get_verify_prompt``,
``get_verification``. ``extract_pages`` and ``get_pages_text`` read PDFs and the
text cache; the rest are pure.
"""

from __future__ import annotations

import gzip
import json
import re
from pathlib import Path

from report_collection.schemas import Verification, get_accepted
from report_collection.store import get_text_path, write_atomic

DOC_TYPES = [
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
VERIFY_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "company_relation",
        "company_name_found",
        "document_type",
        "reporting_year",
        "publication_year",
        "is_main_report",
        "language",
        "confidence",
        "reason",
    ],
    "properties": {
        "company_relation": {
            "type": "string",
            "enum": ["this_company", "unclear", "other_company"],
        },
        "company_name_found": {"type": "string"},
        "document_type": {"type": "string", "enum": DOC_TYPES},
        "reporting_year": {"type": ["integer", "null"]},
        "publication_year": {"type": ["integer", "null"]},
        "is_main_report": {"type": "boolean"},
        "language": {"type": "string"},
        "confidence": {"type": "number"},
        "reason": {"type": "string"},
    },
}
_STOP = {
    "inc",
    "corp",
    "corporation",
    "company",
    "co",
    "the",
    "group",
    "holdings",
    "plc",
    "ltd",
    "limited",
    "and",
    "of",
    "sa",
    "ag",
    "nv",
    "llc",
    "international",
    "technologies",
}


def extract_pages(pdf: Path, root: Path, sha256: str) -> tuple[bool, str]:
    """Extract every page's text once into the cache; return (ok, error).

    Side effects: reads the PDF and writes the cache. Run in a separate
    process: the PDF library is not thread-safe.
    """
    cache = get_text_path(root, sha256)
    if cache.is_file():
        return True, ""
    try:
        import pymupdf

        with pymupdf.open(pdf) as doc:
            pages = [str(page.get_text("text")) for page in doc]
    except Exception as exc:  # noqa: BLE001 - an unreadable PDF is recorded, not fatal
        return False, f"{type(exc).__name__}: {exc}"[:200]
    write_atomic(
        cache, gzip.compress(json.dumps({"sha256": sha256, "pages": pages}).encode("utf-8"))
    )
    return True, ""


def get_pages_text(pdf: Path, root: Path, sha256: str) -> list[str]:
    """Text of every page, read once and cached by content hash; [] when unreadable.

    Side effects: extracts and caches the text the first time (see
    ``extract_pages``); later calls read the cache only.
    """
    cache = get_text_path(root, sha256)
    if not cache.is_file():
        ok, _ = extract_pages(pdf, root, sha256)
        if not ok:
            return []
    with gzip.open(cache, "rt", encoding="utf-8") as f:
        return json.load(f)["pages"]


def get_name_tokens(name: str) -> list[str]:
    """Distinctive lower-case tokens of a company name (3 letters or more). Pure."""
    return [t for t in re.findall(r"[a-z0-9]+", name.lower()) if len(t) >= 3 and t not in _STOP]


def get_excerpt(pages: list[str], max_pages: int = 8, max_chars: int = 12000) -> str:
    """The first pages that carry text, joined, up to a length limit. Pure."""
    kept = [p.strip() for p in pages if len(p.strip()) >= 40][:max_pages]
    return "\n\n".join(kept)[:max_chars]


def get_name_hits(name: str, pages: list[str]) -> int:
    """Pages on which every distinctive token of the company name appears. Pure."""
    tokens = get_name_tokens(name)
    if not tokens:
        return 0
    return sum(1 for p in pages if all(t in p.lower() for t in tokens))


def get_host_matches(name: str, url: str) -> bool:
    """Whether the link's website carries a distinctive token of the company name. Pure."""
    from urllib.parse import urlparse

    host = urlparse(url).netloc.lower().replace("-", "")
    return any(len(t) >= 4 and t in host for t in get_name_tokens(name))


def get_verify_prompt(name: str, ticker: str, url: str, name_hits: int, excerpt: str) -> str:
    """Instruction for reading a candidate report. Pure."""
    from urllib.parse import urlparse

    return (
        f"Below are the first text pages of a PDF found while collecting sustainability "
        f"reports of {name} (ticker {ticker}). It was downloaded from the website "
        f"{urlparse(url).netloc}, and the company's name appears on {name_hits} of its pages. "
        f"Say whether it is published by this company (or its earlier name): 'this_company' "
        f"when the text or context identifies it, 'other_company' when it is clearly another "
        f"publisher, 'unclear' when the excerpt does not say. Say what kind of document it is, "
        f"which year it reports on, which year it was published, and whether it is the "
        f"company's main report rather than a summary, presentation, index, data supplement, "
        f"questionnaire or chapter.\n\n---\n{excerpt}\n---"
    )


def get_verification(
    sha256: str,
    company_id: str,
    name: str,
    url: str,
    pages: list[str] | None,
    model: str,
    answer: dict[str, object] | None,
    reason_if_skipped: str = "",
) -> Verification:
    """Combine the fixed checks with a model's answer (or its absence). Pure."""
    from report_collection.schemas import VERIFY_RULE

    pages = pages or []
    text_chars = sum(len(p.strip()) for p in pages[:10])
    name_hits = get_name_hits(name, pages)
    host = get_host_matches(name, url)
    a = answer or {}
    v_rel, v_main, v_type = (
        a.get("company_relation"),
        a.get("is_main_report"),
        a.get("document_type"),
    )
    v_conf, v_rep, v_pub = a.get("confidence"), a.get("reporting_year"), a.get("publication_year")
    relation = v_rel if isinstance(v_rel, str) else None
    main = v_main if isinstance(v_main, bool) else None
    doc_type = v_type if isinstance(v_type, str) else None
    confidence = float(v_conf) if isinstance(v_conf, (int, float)) else None
    reporting_year = v_rep if isinstance(v_rep, int) and not isinstance(v_rep, bool) else None
    publication_year = v_pub if isinstance(v_pub, int) and not isinstance(v_pub, bool) else None
    return Verification(
        rule_version=VERIFY_RULE,
        sha256=sha256,
        company_id=company_id,
        source_url=url,
        pages=len(pages),
        text_chars=text_chars,
        name_hits=name_hits,
        host_matches=host,
        model=model if answer else "",
        company_relation=relation,
        document_type=doc_type,
        reporting_year=reporting_year,
        publication_year=publication_year,
        is_main_report=main,
        confidence=confidence,
        reason=str(a.get("reason", "")) if answer else reason_if_skipped,
        accepted=get_accepted(
            len(pages),
            text_chars,
            relation,
            host,
            name_hits,
            doc_type,
            reporting_year,
            main,
            confidence,
        ),
    )
