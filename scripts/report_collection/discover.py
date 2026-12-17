"""Finding candidate report links: a GPT web search, archive-page harvesting, year probes.

Exports: ``DISCOVERY_SCHEMA``, ``get_discovery_prompt``, ``get_retry_prompt``,
``get_clean_url``, ``is_mirror``, ``get_wayback_raw``, ``get_candidates_from_discovery``,
``get_pdf_links``,
``get_next_year_urls``, ``get_year_shifted_url``, ``get_missing_years``.
All functions are pure.
"""

from __future__ import annotations

import re
from html.parser import HTMLParser
from urllib.parse import parse_qsl, urlencode, urljoin, urlparse, urlunparse

from report_collection.schemas import Candidate, FoundBy

YEAR_RE = re.compile(r"(?<!\d)(20[0-2]\d)(?!\d)")
NOT_REPORT_WORDS = re.compile(
    r"polic(y|ies)|code[-_ ]?of[-_ ]?(business[-_ ]?)?conduct|charter|proxy|10[-_ ]?k|20[-_ ]?f|"
    r"10[-_ ]?q|bylaws|privacy|cookie|terms[-_ ]?(of|and)|application[-_ ]?form|"
    r"safety[-_ ]?data[-_ ]?sheet|\bsds\b|product[-_ ]?(data|spec)|brochure|menu",
    re.I,
)
MAX_LINKS_PER_PAGE = 60
# Third-party sites that copy or index reports (user uploads, aggregators, or
# sites that forbid automated downloads): never used as sources.
MIRROR_HOSTS = (
    "responsibilityreports.com",
    "sustainabilityreports.com",
    "companiesmarketcap.com",
    "studylib.net",
    "paperzz.com",
    "device.report",
    "scribd.com",
    "yumpu.com",
    "issuu.com",
    "dokumen.pub",
    "pdfcoffee.com",
    "documents.pub",
    "fdocuments.net",
    "slideshare.net",
)
_WAYBACK_RE = re.compile(r"^(https?://web\.archive\.org/web/)(\d{4,14})(?:[a-z_]{2,3}_)?/(.+)$")


def is_mirror(url: str) -> bool:
    """Whether a link is on a third-party report mirror or aggregator. Pure."""
    host = urlparse(url).netloc.lower()
    return any(host == h or host.endswith("." + h) for h in MIRROR_HOSTS)


def get_wayback_raw(url: str) -> str:
    """An Internet Archive link in raw-file form (``<timestamp>id_``); others unchanged. Pure."""
    m = _WAYBACK_RE.match(url)
    return f"{m.group(1)}{m.group(2)}id_/{m.group(3)}" if m else url


REPORT_WORDS = re.compile(
    r"sustainab|esg|csr|responsib|impact|climate|environment|citizenship|tcfd|purpose|"
    r"stewardship|corporate[-_ ]?report|integrated",
    re.I,
)
_TRACKING = re.compile(r"^(utm_|fbclid|gclid|mc_)", re.I)
_CITATION = re.compile(r"\s*\(\[[^\]]*\]\([^)]*\)\)")

DISCOVERY_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["archive_pages", "reports"],
    "properties": {
        "archive_pages": {"type": "array", "items": {"type": "string"}},
        "reports": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["reporting_year", "url", "title"],
                "properties": {
                    "reporting_year": {"type": ["integer", "null"]},
                    "url": {"type": "string"},
                    "title": {"type": "string"},
                },
            },
        },
    },
}


def get_discovery_prompt(name: str, ticker: str, first_year: int, last_year: int) -> str:
    """Instruction for one company's web search."""
    return (
        f"Find the official sustainability, ESG, corporate responsibility, impact or climate "
        f"reports published by {name} (ticker {ticker}), one main report per reporting year "
        f"from {first_year} to {last_year}, including the newest available. Give direct PDF "
        f"links on the company's own website where possible, the reporting year each report "
        f"covers, and the company's page that lists its reports. Do not include SEC filings, "
        f"proxy statements, data supplements or summaries. Prefer the company's own website; "
        f"do not give links on responsibilityreports.com, which does not allow automated "
        f"downloads. Only list links you found."
    )


def get_retry_prompt(
    name: str, ticker: str, missing_years: list[int], known_links: list[str]
) -> str:
    """Instruction for a second search aimed at the reporting years still missing. Pure."""
    known = "\n".join(f"- {u}" for u in known_links[:15]) or "- (none yet)"
    years = ", ".join(str(y) for y in missing_years)
    return (
        f"Find the official sustainability, ESG, corporate responsibility, impact or climate "
        f"report published by {name} (ticker {ticker}) for each of these reporting years: "
        f"{years}. Reports are often published the following year and may have been renamed "
        f"(for example corporate responsibility, citizenship, ESG, impact). Look for the "
        f"company's report archive page, older versions of its website, and copies kept by "
        f"the Internet Archive (web.archive.org) of links on the company's own website. "
        f"Links already found for other years, which show where the company keeps its "
        f"reports:\n{known}\nGive one main report per year with a direct PDF link where "
        f"possible: a link on the company's own website, or a web.archive.org copy of a link "
        f"that was on the company's own website. Do not give SEC filings, proxy statements, "
        f"data supplements or summaries, and do not give links on third-party sites that copy "
        f"or index reports (such as responsibilityreports.com, sustainabilityreports.com, "
        f"companiesmarketcap.com, studylib.net, paperzz.com, scribd.com, issuu.com). If no "
        f"such link exists for a year, leave that year out. Only list links you found."
    )


def get_clean_url(url: str) -> str:
    """Drop tracking query parameters and fragments; keep everything else. Pure."""
    p = urlparse(url.strip())
    query = urlencode(
        [(k, v) for k, v in parse_qsl(p.query, keep_blank_values=True) if not _TRACKING.match(k)]
    )
    return urlunparse((p.scheme, p.netloc, p.path, p.params, query, ""))


def _is_pdf_url(url: str) -> bool:
    return urlparse(url).path.lower().endswith(".pdf")


def get_candidates_from_discovery(
    company_id: str, output: dict[str, object], found_by: FoundBy, found_at: str
) -> list[Candidate]:
    """Candidates from a discovery answer (archive pages and report links). Pure."""
    out: dict[str, Candidate] = {}
    for page in output.get("archive_pages", []) or []:  # type: ignore[union-attr]
        url = get_clean_url(str(page))
        if url.startswith("http") and not is_mirror(url):
            out.setdefault(
                url,
                Candidate(
                    company_id=company_id,
                    url=url,
                    claimed_year=None,
                    title="",
                    kind="page",
                    found_by=found_by,
                    found_at=found_at,
                ),
            )
    for rep in output.get("reports", []) or []:  # type: ignore[union-attr]
        if not isinstance(rep, dict):
            continue
        url = get_wayback_raw(get_clean_url(str(rep.get("url", ""))))
        if not url.startswith("http") or is_mirror(url):
            continue
        year = rep.get("reporting_year")
        out[url] = Candidate(
            company_id=company_id,
            url=url,
            claimed_year=year if isinstance(year, int) else None,
            title=_CITATION.sub("", str(rep.get("title", ""))).strip(),
            kind="pdf" if _is_pdf_url(url) else "page",
            found_by=found_by,
            found_at=found_at,
        )
    return list(out.values())


class _Links(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.links: list[tuple[str, str]] = []
        self._href: str | None = None
        self._text: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "a":
            self._href = dict(attrs).get("href")
            self._text = []

    def handle_data(self, data: str) -> None:
        if self._href is not None:
            self._text.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._href:
            self.links.append((self._href, " ".join("".join(self._text).split())))
            self._href = None


def get_pdf_links(html: str, base_url: str) -> list[tuple[str, str]]:
    """Report-like PDF links on a page as (absolute URL, link text). Pure.

    A PDF link is kept when its file name or link text has a report word
    (sustainability, ESG, responsibility, impact, climate and similar) or a
    year, or when it sits in a different folder whose path has a report word.
    The page's own folder does not count, so unrelated files next to a
    sustainability page are not kept. Links naming a document that is plainly
    not a report (policies, codes of conduct, charters, SEC forms, proxies,
    product sheets) are dropped. At most ``MAX_LINKS_PER_PAGE`` links are
    kept, report words and years first.
    """
    parser = _Links()
    parser.feed(html)
    page_dir = urlparse(base_url).path.rsplit("/", 1)[0]
    seen: dict[str, str] = {}
    for href, text in parser.links:
        url = get_wayback_raw(get_clean_url(urljoin(base_url, href)))
        if not _is_pdf_url(url) or not url.startswith("http") or is_mirror(url):
            continue
        path = urlparse(url).path
        folder, name = path.rsplit("/", 1)
        own = name + " " + text
        if NOT_REPORT_WORDS.search(own):
            continue
        if (
            REPORT_WORDS.search(own)
            or YEAR_RE.search(own)
            or (folder != page_dir and REPORT_WORDS.search(folder))
        ):
            seen.setdefault(url, text)
    ranked = sorted(
        seen.items(),
        key=lambda kv: (
            not REPORT_WORDS.search(kv[0].rsplit("/", 1)[-1] + " " + kv[1]),
            not YEAR_RE.search(kv[0].rsplit("/", 1)[-1] + " " + kv[1]),
        ),
    )
    return ranked[:MAX_LINKS_PER_PAGE]


def get_next_year_urls(url: str, steps: int = 1) -> list[str]:
    """Guesses at the next edition's link: every year token moved forward. Pure.

    ``.../2025/04/2024-Report.pdf`` becomes ``.../2026/04/2025-Report.pdf`` for
    one step. Returns nothing when the link has no year.
    """
    if not YEAR_RE.search(url):
        return []
    return [YEAR_RE.sub(lambda m: str(int(m.group(1)) + s), url) for s in range(1, steps + 1)]


def get_year_shifted_url(url: str, delta: int) -> str | None:
    """The link with every year token moved by ``delta`` years, or None without a year. Pure."""
    if not YEAR_RE.search(url) or delta == 0:
        return None
    return YEAR_RE.sub(lambda m: str(int(m.group(1)) + delta), url)


def get_missing_years(covered: set[int], first_year: int, last_year: int) -> list[int]:
    """Reporting years in the range without a verified report. Pure."""
    return [y for y in range(first_year, last_year + 1) if y not in covered]
