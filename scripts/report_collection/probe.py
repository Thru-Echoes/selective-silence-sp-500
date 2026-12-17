"""Guessing links to missing report years from a company's own verified report links.

Many companies name their reports the same way every year
(``.../2025/04/2024-Sustainability-Report.pdf``). For each reporting year a
company still lacks, every year token of a verified report link on the
company's own website is moved by the difference in years, and the guess is
kept when the live site serves a PDF there or the Internet Archive holds a
capture of it. Links on third-party report archives are not used as bases;
links that the site's robots rules disallow are not tried.

Exports: ``THIRD_PARTY_HOSTS``, ``ProbeResult``, ``get_probe_base``, ``get_probe_guesses``,
``run_probe_guesses``.
``get_probe_guesses`` is pure; ``run_probe_guesses`` makes network requests
through the functions it is given.
"""

from __future__ import annotations

from collections.abc import Callable

from pydantic import BaseModel, ConfigDict, Field

from report_collection.discover import get_year_shifted_url

# Report archives run by third parties: their links name their own files, so
# moving the year in them guesses nothing about the company's own reports.
THIRD_PARTY_HOSTS = (
    "responsibilityreports.com",
    "sustainabilityreports.com",
    "web.archive.org",
    "annualreports.com",
    "companiesmarketcap.com",
)


def get_probe_base(url: str) -> bool:
    """Whether a verified link may serve as the base for year-shifted guesses. Pure."""
    from urllib.parse import urlparse

    host = urlparse(url).netloc.lower()
    return not any(host == h or host.endswith("." + h) for h in THIRD_PARTY_HOSTS)


class ProbeResult(BaseModel):
    """Outcome of one guessed link."""

    model_config = ConfigDict(frozen=True)

    company_id: str = Field(..., description="Company.")
    url: str = Field(..., description="Guessed link.")
    target_year: int = Field(..., description="Reporting year the guess is for.")
    base_url: str = Field(..., description="Verified link the guess was made from.")
    outcome: str = Field(..., description="live, archived, not_found or blocked_by_robots.")


def get_probe_guesses(
    company_id: str,
    known: list[tuple[str, int]],
    missing_years: list[int],
    tried: set[str],
    per_year: int = 3,
) -> list[tuple[str, int, str]]:
    """Guesses (url, target year, base url) for one company. Pure.

    ``known`` holds (verified link on the company's own site, reporting year).
    At most ``per_year`` guesses per missing year; links already tried are
    skipped.
    """
    out: list[tuple[str, int, str]] = []
    seen: set[str] = set(tried)
    for year in missing_years:
        n = 0
        for base, base_year in known:
            guess = get_year_shifted_url(base, year - base_year)
            if guess and guess not in seen:
                out.append((guess, year, base))
                seen.add(guess)
                n += 1
            if n >= per_year:
                break
    return out


def run_probe_guesses(
    company_id: str,
    guesses: list[tuple[str, int, str]],
    allowed: Callable[[str], bool],
    live: Callable[[str], bool],
    archived: Callable[[str], bool],
) -> list[ProbeResult]:
    """Check each guess: robots rules, then the live site, then the archive.

    Side effects: whatever the given functions do (network requests).
    """
    results = []
    for url, year, base in guesses:
        if not allowed(url):
            outcome = "blocked_by_robots"
        elif live(url):
            outcome = "live"
        elif archived(url):
            outcome = "archived"
        else:
            outcome = "not_found"
        results.append(
            ProbeResult(
                company_id=company_id, url=url, target_year=year, base_url=base, outcome=outcome
            )
        )
    return results
