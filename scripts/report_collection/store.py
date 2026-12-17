"""Where collected reports and their records live.

Binary files and extracted text live under ``$REAP_REPORTS_DATA`` (outside the
repository), addressed by content so the same PDF is stored once and text is
extracted once:

    pdf/<sha256[:2]>/<sha256>.pdf
    text/<sha256[:2]>/<sha256>.json.gz      pages of text, extracted once

The records that point to them live in the repository under
``results/corporate_presidential/source_updates/report_collection/`` as
append-only JSON-lines files (candidates, fetches, verifications, model calls).

Exports: ``RECORDS``, ``get_data_root``, ``get_pdf_path``, ``get_text_path``,
``append_jsonl``, ``read_jsonl``, ``write_atomic``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
# The records folder; REAP_COLLECTION_RECORDS overrides it (used by tests).
RECORDS = Path(
    os.environ.get(
        "REAP_COLLECTION_RECORDS",
        str(REPO / "results" / "corporate_presidential" / "source_updates" / "report_collection"),
    )
)


def get_data_root() -> Path:
    """Root for PDFs and text; raise when ``REAP_REPORTS_DATA`` is unset."""
    env = os.environ.get("REAP_REPORTS_DATA")
    if not env:
        raise SystemExit("set REAP_REPORTS_DATA; report files never go into the repository")
    return Path(env).expanduser()


def get_pdf_path(root: Path, sha256: str) -> Path:
    """Content-addressed location of a PDF. Pure."""
    return root / "pdf" / sha256[:2] / f"{sha256}.pdf"


def get_text_path(root: Path, sha256: str) -> Path:
    """Content-addressed location of a PDF's extracted text. Pure."""
    return root / "text" / sha256[:2] / f"{sha256}.json.gz"


def write_atomic(path: Path, data: bytes) -> None:
    """Write through a temporary file and rename. Side effect: writes ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def append_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    """Append rows to a JSON-lines file. Side effect: appends to ``path``."""
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """All rows of a JSON-lines file, or an empty list when it does not exist."""
    if not path.is_file():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
