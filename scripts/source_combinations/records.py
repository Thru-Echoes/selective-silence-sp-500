"""Exploratory record files for the source-combination steps.

Each step writes ``record.json`` beside its committed outputs: step, the
label EXPLORATORY, the driver, the code commit and whether the tree had
uncommitted changes, inputs and outputs with SHA-256 and row counts, the
seeds used (manifest id, positions, values), parameters, and the Python,
platform and library versions. Inputs outside the repository are named by
their path under $REAP_DATA, never by a machine path.

Exports: ``FileRef``, ``StepRecord``, ``get_sha256``, ``get_file_ref``,
``get_code_state``, ``get_versions``, ``set_record``.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

LIBRARIES = ("numpy", "pandas", "scikit-learn", "sentence-transformers", "torch", "openai", "pydantic")


class FileRef(BaseModel):
    """A file read or written by a step."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    role: str = Field(..., description="What the file is for the step.")
    path: str = Field(..., description="Repository-relative path, or $REAP_DATA/<path> outside it.")
    sha256: str = Field(..., description="SHA-256 of the file bytes; for a folder, of its sorted file list.")
    n_rows: int | None = Field(default=None, description="Lines or rows, when meaningful.")


class StepRecord(BaseModel):
    """The record file of one exploratory step."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_id: str = Field(default="source-combinations-record/1.0", description="Record schema id.")
    step: str = Field(..., description="Step name.")
    citability: str = Field(default="exploratory", description="Always 'exploratory' here.")
    script: str = Field(..., description="Driver that wrote the record.")
    code_commit: str = Field(..., description="REAP-research commit of the code.")
    code_dirty: bool = Field(..., description="Whether tracked files had uncommitted changes.")
    inputs: list[FileRef] = Field(..., description="Files read.")
    outputs: list[FileRef] = Field(..., description="Files written.")
    seeds: dict[str, Any] = Field(..., description="Seed manifest id, positions and values used.")
    parameters: dict[str, Any] = Field(..., description="Every parameter the outputs depend on.")
    environment: dict[str, str] = Field(..., description="Python, platform, library versions.")
    created_at_utc: str = Field(..., description="When the record was written.")
    notes: list[str] = Field(default_factory=list, description="Plain-language caveats.")


def get_sha256(path: Path) -> str:
    """SHA-256 of a file's bytes. Reads the file."""
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def get_file_ref(role: str, path: Path, repo: Path, data_root: Path | None, n_rows: int | None = None) -> FileRef:
    """FileRef with a portable path. Reads the file (or lists the folder)."""
    p = path.resolve()
    if p.is_relative_to(repo.resolve()):
        shown = p.relative_to(repo.resolve()).as_posix()
    elif data_root is not None and p.is_relative_to(data_root.resolve()):
        shown = "$REAP_DATA/" + p.relative_to(data_root.resolve()).as_posix()
    else:
        shown = "<external>/" + p.name
    if p.is_dir():
        listing = "\n".join(sorted(x.relative_to(p).as_posix() for x in p.rglob("*") if x.is_file()))
        digest = hashlib.sha256(listing.encode()).hexdigest()
    else:
        digest = get_sha256(p)
    return FileRef(role=role, path=shown, sha256=digest, n_rows=n_rows)


def get_code_state(repo: Path) -> tuple[str, bool]:
    """(HEAD commit, whether tracked files differ from it). Runs git."""
    commit = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    dirty = bool(
        subprocess.run(
            ["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    )
    return commit, dirty


def get_versions() -> dict[str, str]:
    """Python, platform and library versions. Reads package metadata."""
    out = {"python": sys.version.split()[0], "platform": platform.platform()}
    for lib in LIBRARIES:
        try:
            out[lib] = metadata.version(lib)
        except metadata.PackageNotFoundError:
            out[lib] = "not installed"
    return out


def set_record(out_dir: Path, record: StepRecord, name: str = "record.json") -> Path:
    """Write the record file ``name`` atomically. Side effect: writes one file."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / (name + ".tmp")
    tmp.write_text(json.dumps(record.model_dump(), indent=1) + "\n")
    final = out_dir / name
    tmp.replace(final)
    return final


def get_now() -> str:
    """Current UTC time, ISO format. Reads the clock."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
