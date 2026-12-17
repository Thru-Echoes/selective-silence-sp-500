"""The ``bundle.json`` record file for every step of the call pilot.

Same contract as the label-exploration record: which code produced the
artifact, every input with its SHA-256, every setting, seeds, models, the
software environment, every output with its SHA-256, and whether the step
finished. Strict and frozen: an unknown, missing or mistyped field fails on
write and on read. Every pilot artifact is exploratory and never citable.

Exports: ``PILOT_SCHEMA``, ``TRACKED_PACKAGES``, ``PilotRecord``,
``get_start_code_state``, ``set_pilot_record``, ``get_pilot_record``.
"""

from __future__ import annotations

import importlib.metadata
import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from label_discovery.files import set_text
from label_discovery.records import CodeState, FileDigest, ModelUse
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, JsonValue, model_validator

PILOT_SCHEMA = "call-pilot-record/1.0"

# Libraries whose versions can change a pilot number.
TRACKED_PACKAGES = ("numpy", "pandas", "pyarrow", "scikit-learn", "scipy", "openai", "pydantic")


class PilotRecord(BaseModel):
    """The record file stored as ``bundle.json`` next to every pilot artifact."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_id: Literal["call-pilot-record/1.0"] = Field(
        default=PILOT_SCHEMA, description="Record format."
    )
    step: Literal["P0", "P0-sample", "P1", "P2", "PL", "PREP", "EXPLORE", "P3"] = Field(
        ...,
        description="Pilot step (PREP: the preprocessing review of the REAP input; EXPLORE: "
        "exploratory looks at the input).",
    )
    run_id: str = Field(..., min_length=1, description="Artifact id.")
    citability: Literal["exploratory"] = Field(
        default="exploratory", description="Pilot artifacts are never citable as paper numbers."
    )
    script: str = Field(..., min_length=1, description="Repository-relative driver path.")
    code: CodeState = Field(..., description="Commit and working-tree state.")
    inputs: list[FileDigest] = Field(..., description="Every file read.")
    outputs: list[FileDigest] = Field(..., min_length=1, description="Every file written.")
    config: dict[str, JsonValue] = Field(..., description="Every setting.")
    seeds: list[int] = Field(..., description="Every random seed used; empty when none.")
    models: list[ModelUse] = Field(..., description="Language models used; empty when none.")
    python_version: str = Field(..., min_length=1, description="Python version.")
    platform: str = Field(..., min_length=1, description="Platform string.")
    packages: dict[str, str] = Field(..., description="Versions of the tracked libraries.")
    run_status: Literal["completed", "failed"] = Field(..., description="Whether it finished.")
    failure_reason: str | None = Field(default=None, description="Required when failed.")
    started_at: AwareDatetime = Field(..., description="Start, timezone-aware.")
    finished_at: AwareDatetime = Field(..., description="End, timezone-aware.")

    @model_validator(mode="after")
    def _check_status(self) -> PilotRecord:
        """Enforce status/reason pairing and time order."""
        if (self.run_status == "failed") != bool(self.failure_reason):
            raise ValueError("failure_reason is required exactly when the step failed")
        if self.finished_at < self.started_at:
            raise ValueError("finished_at is earlier than started_at")
        return self


def _get_versions() -> tuple[str, str, dict[str, str]]:
    """Python version, platform and tracked package versions. Side effects: reads metadata."""
    packages = {}
    for name in TRACKED_PACKAGES:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = "not installed"
    return platform.python_version(), platform.platform(), packages


def get_start_code_state(repo_root: Path) -> CodeState:
    """Commit and working-tree state at the start of a step. Side effects: runs git."""
    from label_discovery.records import get_code_state

    return get_code_state(repo_root, "REAP-research")


def set_pilot_record(
    *,
    repo_root: Path,
    step: str,
    run_id: str,
    script: str,
    out_dir: Path,
    inputs: list[FileDigest],
    outputs: list[FileDigest],
    config: dict[str, Any],
    seeds: list[int],
    models: list[ModelUse],
    started_at: datetime,
    code: CodeState,
) -> PilotRecord:
    """Validate and write ``out_dir/bundle.json``.

    Inputs: the step's identity, every input and output digest, settings,
    seeds, models, start time, and the code state read when the step started
    (before it wrote anything, so its own outputs do not count as uncommitted
    changes). Output: the validated record.
    Side effects: reads package metadata; writes a file.
    """
    python_version, platform_name, packages = _get_versions()
    record = PilotRecord(
        step=step,  # type: ignore[arg-type]
        run_id=run_id,
        script=script,
        code=code,
        inputs=inputs,
        outputs=outputs,
        config=json.loads(json.dumps(config)),
        seeds=seeds,
        models=models,
        python_version=python_version,
        platform=platform_name,
        packages=packages,
        run_status="completed",
        started_at=started_at,
        finished_at=datetime.now(timezone.utc),
    )
    set_text(out_dir / "bundle.json", record.model_dump_json(indent=2) + "\n")
    return record


def get_pilot_record(path: Path) -> PilotRecord:
    """Read and validate a record file; fails closed on any defect. Side effects: reads ``path``."""
    return PilotRecord.model_validate_json(path.read_text(encoding="utf-8"))
