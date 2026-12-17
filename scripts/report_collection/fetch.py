"""Fetching candidate PDFs: robots rules first, the live site, then the Wayback Machine.

A link whose site's robots rules disallow our user agent is never fetched,
from the site or from an archive. Robots files follow RFC 9309: a missing
file (4xx) allows everything; an unreachable one (5xx, network error) allows
nothing. When the live site refuses the request in another way (an HTTP
error, a bot challenge, an HTML page where a PDF was expected), the Internet
Archive's stored copy of the same link is used if it has one.

Exports: ``USER_AGENT``, ``RobotsRules``, ``RobotsCache``, ``get_robots_rules``,
``fetch_pdf``, ``get_session``, ``get_archived``, ``get_live_pdf``.
Side effects of ``fetch_pdf``: network requests; writes the PDF under the data
root.
"""

from __future__ import annotations

import hashlib
import re
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

import requests

from report_collection.schemas import FetchRecord, FetchStatus
from report_collection.store import get_pdf_path, write_atomic

AGENT_TOKEN = "REAP-research"
USER_AGENT = "REAP-research report collector (academic research)"
MAX_BYTES = 250 * 1024 * 1024
WAYBACK = "https://web.archive.org/web/2id_/"
CDX = "https://web.archive.org/cdx/search/cdx"


class RobotsRules:
    """Robots rules for one site under RFC 9309: groups by user agent, * and $ patterns.

    The group whose user-agent token is a case-insensitive prefix of ours is
    used, else the ``*`` group. The longest matching pattern decides; on a tie
    ``Allow`` wins. No matching rule means allowed.
    """

    def __init__(self, rules: list[tuple[bool, str]]) -> None:
        self.rules = rules

    def can_fetch(self, url: str) -> bool:
        """Whether the path (with query) of ``url`` may be fetched. Pure."""
        p = urlparse(url)
        path = (p.path or "/") + (f"?{p.query}" if p.query else "")
        best: tuple[int, bool] | None = None
        for allow, pattern in self.rules:
            if not pattern:
                continue
            regex = re.escape(pattern).replace(r"\*", ".*")
            if regex.endswith(r"\$"):
                regex = regex[:-2] + "$"
            if re.match(regex, path):
                key = (len(pattern), allow)
                if best is None or key > best:
                    best = key
        return True if best is None else best[1]


def _parse_robots(text: str, agent_token: str) -> list[tuple[bool, str]]:
    """Rules of the group that applies to ``agent_token``. Pure."""
    groups: list[tuple[list[str], list[tuple[bool, str]]]] = []
    agents: list[str] = []
    rules: list[tuple[bool, str]] = []
    last_was_agent = False
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if ":" not in line:
            continue
        key, value = (x.strip() for x in line.split(":", 1))
        key = key.lower()
        if key == "user-agent":
            if not last_was_agent and (agents or rules):
                groups.append((agents, rules))
                agents, rules = [], []
            agents.append(value.lower())
            last_was_agent = True
        elif key in ("allow", "disallow"):
            rules.append((key == "allow", value))
            last_was_agent = False
        else:
            last_was_agent = False
    if agents or rules:
        groups.append((agents, rules))
    token = agent_token.lower()
    named = [r for a, r in groups if any(x != "*" and token.startswith(x) for x in a)]
    if named:
        return [rule for r in named for rule in r]
    return [rule for a, r in groups if "*" in a for rule in r]


def get_robots_rules(status: int | None, text: str) -> RobotsRules:
    """Robots rules from a robots file's status and text, under RFC 9309. Pure.

    A missing file (4xx) allows everything; an unreachable one (``status``
    None, or 5xx) allows nothing.
    """
    if status is not None and 400 <= status < 500:
        return RobotsRules([])
    if status is None or status >= 500:
        return RobotsRules([(False, "/")])
    return RobotsRules(_parse_robots(text, AGENT_TOKEN))


class RobotsCache:
    """Robots rules per site, fetched once. Side effect: network requests."""

    def __init__(self, session: requests.Session) -> None:
        self._session = session
        self._rules: dict[str, RobotsRules] = {}
        self._lock = threading.Lock()

    def allowed(self, url: str) -> bool:
        """Whether our user agent may fetch ``url``."""
        p = urlparse(url)
        site = f"{p.scheme}://{p.netloc}"
        with self._lock:
            rules = self._rules.get(site)
        if rules is None:
            try:
                r = self._session.get(site + "/robots.txt", timeout=(10, 30))
                rules = get_robots_rules(r.status_code, r.text)
            except requests.RequestException:
                rules = get_robots_rules(None, "")
            with self._lock:
                self._rules[site] = rules
        return rules.can_fetch(url)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _get_pdf_bytes(
    session: requests.Session, url: str
) -> tuple[int | None, bytes | None, FetchStatus]:
    """GET a URL; return (status, PDF bytes or None, reason). Side effect: network."""
    try:
        with session.get(url, timeout=(15, 120), stream=True, allow_redirects=True) as r:
            if r.status_code != 200:
                return r.status_code, None, "http_error"
            chunks, size = [], 0
            for chunk in r.iter_content(1 << 16):
                size += len(chunk)
                if size > MAX_BYTES:
                    return r.status_code, None, "too_large"
                chunks.append(chunk)
            body = b"".join(chunks)
            return (
                r.status_code,
                (body if body[:5] == b"%PDF-" else None),
                ("ok" if body[:5] == b"%PDF-" else "not_pdf"),
            )
    except requests.RequestException:
        return None, None, "network_error"


def fetch_pdf(
    session: requests.Session,
    robots: RobotsCache,
    url: str,
    root: Path,
    delay: float = 1.0,
    wayback_prefix: str = WAYBACK,
) -> FetchRecord:
    """Fetch one candidate PDF and store it by content. Side effects: network, files."""
    if not robots.allowed(url):
        return FetchRecord(
            url=url,
            status="blocked_by_robots",
            via="none",
            final_url="",
            http_status=None,
            sha256=None,
            bytes=0,
            fetched_at=_now(),
        )
    status, body, reason = _get_pdf_bytes(session, url)
    via, final = "live", url
    if body is None and reason != "too_large":
        time.sleep(delay)
        w_status, w_body, _ = _get_pdf_bytes(session, wayback_prefix + url)
        if w_body is not None:
            status, body, reason, via, final = (
                w_status,
                w_body,
                "ok",
                "wayback",
                wayback_prefix + url,
            )
    time.sleep(delay)
    if body is None:
        return FetchRecord(
            url=url,
            status=reason,
            via="none",
            final_url="",
            http_status=status,
            sha256=None,
            bytes=0,
            fetched_at=_now(),
        )
    sha = hashlib.sha256(body).hexdigest()
    path = get_pdf_path(root, sha)
    if not path.exists():
        write_atomic(path, body)
    return FetchRecord(
        url=url,
        status="ok",
        via=via,
        final_url=final,
        http_status=status,
        sha256=sha,
        bytes=len(body),
        fetched_at=_now(),
    )


def get_session() -> requests.Session:
    """A requests session with our user agent. Pure (no network until used)."""
    s = requests.Session()
    s.headers.update(
        {"User-Agent": USER_AGENT, "Accept": "application/pdf,text/html;q=0.9,*/*;q=0.5"}
    )
    return s


def get_archived(session: requests.Session, url: str, cdx_url: str = CDX) -> bool:
    """Whether the Internet Archive holds a successful capture of exactly ``url``.

    Side effect: one request to the archive's capture index. Network errors
    count as not archived.
    """
    try:
        r = session.get(
            cdx_url,
            params={"url": url, "output": "json", "limit": "1", "filter": "statuscode:200"},
            timeout=(10, 60),
        )
        if r.status_code != 200 or not r.text.strip():
            return False
        rows = r.json()
        return isinstance(rows, list) and len(rows) > 1
    except (requests.RequestException, ValueError):
        return False


def get_live_pdf(session: requests.Session, url: str) -> bool:
    """Whether the live site answers a HEAD request for ``url`` with a PDF.

    Side effect: one request. Errors count as no.
    """
    try:
        r = session.head(url, timeout=(10, 30), allow_redirects=True)
        ctype = r.headers.get("content-type", "").lower()
        return r.status_code == 200 and ("pdf" in ctype or "octet-stream" in ctype)
    except requests.RequestException:
        return False
