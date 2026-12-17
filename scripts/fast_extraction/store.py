"""Where fast-extraction outputs live, and how they are written and read.

Large outputs that hold source text (blocks, passages, transcriptions) and the
model-call cache live under ``$REAP_DATA/extraction/`` (outside the
repository: report text is copyrighted and large). Records without source
text (samples, labels, measures, comparisons, step records, model-call logs)
live in the repository under ``results/corporate_presidential/extraction/<run>/``.

Every file is one validated Pydantic model (``set_model`` / ``get_model``) or
JSON lines of one (``append_rows`` / ``get_rows``), written atomically.

Exports: ``REPO``, ``get_data_dir``, ``get_records_dir``, ``get_file_sha256``,
``set_model``, ``get_model``, ``append_rows``, ``get_rows``, ``set_text``,
``get_now``.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from collections.abc import Sequence
from typing import TypeVar

from pydantic import BaseModel

REPO = Path(__file__).resolve().parents[2]
M = TypeVar("M", bound=BaseModel)


def get_now() -> str:
    """Current UTC time, ISO format to the second. Side effects: reads the clock."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def get_data_dir(sub: str) -> Path:
    """``$REAP_DATA/extraction/<sub>``, created if missing. Side effects: makes folders.

    Raises
    ------
    SystemExit : If ``REAP_DATA`` is not set (no silent fallback).
    """
    root = os.environ.get("REAP_DATA", "").strip()
    if not root:
        raise SystemExit("REAP_DATA is not set; see DATA_CATALOG.md")
    path = Path(root).expanduser() / "extraction" / sub
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_records_dir(run_name: str) -> Path:
    """Committed records folder for a run, created if missing. Side effects: makes folders."""
    path = REPO / "results" / "corporate_presidential" / "extraction" / run_name
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_file_sha256(path: Path) -> str:
    """SHA-256 of a file's bytes. Side effects: reads the file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def set_text(path: Path, text: str) -> None:
    """Write text atomically. Side effects: writes ``path``."""
    _write_atomic(path, text.encode("utf-8"))


def set_model(path: Path, model: BaseModel) -> None:
    """Write one model as JSON (gzip when the name ends in .gz), atomically.

    Side effects: writes ``path``.
    """
    data = (model.model_dump_json(indent=None if path.suffix == ".gz" else 1) + "\n").encode()
    _write_atomic(path, gzip.compress(data, mtime=0) if path.suffix == ".gz" else data)


def get_model(path: Path, cls: type[M]) -> M:
    """Read and validate one model. Side effects: reads ``path``.

    Raises
    ------
    FileNotFoundError, pydantic.ValidationError : Missing or invalid file.
    """
    raw = path.read_bytes()
    if path.suffix == ".gz":
        raw = gzip.decompress(raw)
    return cls.model_validate_json(raw)


def append_rows(path: Path, rows: Sequence[BaseModel]) -> None:
    """Append models as JSON lines. Side effects: appends to ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for r in rows:
            f.write(r.model_dump_json() + "\n")


def get_rows(path: Path, cls: type[M]) -> list[M]:
    """Read and validate JSON lines; a missing file is an empty list. Side effects: reads."""
    if not path.is_file():
        return []
    return [cls.model_validate(json.loads(x)) for x in path.read_text("utf-8").splitlines() if x]
