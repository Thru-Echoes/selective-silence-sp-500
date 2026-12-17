"""Writing and reading exploration record files (``bundle.json``).

Exports: ``TRACKED_PACKAGES``, ``get_exploration_versions``,
``set_exploration_record``, ``get_exploration_record``.
"""

from __future__ import annotations

import importlib.metadata
import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from label_discovery.files import set_text
from label_discovery.records import FileDigest, ModelUse, get_code_state

from label_exploration.schemas import CacheFile, ExplorationRecord

# Libraries whose versions can change an exploration number.
TRACKED_PACKAGES = (
    "numpy",
    "scikit-learn",
    "scipy",
    "torch",
    "transformers",
    "sentence-transformers",
    "openai",
    "pydantic",
)


def get_exploration_versions() -> tuple[str, str, dict[str, str]]:
    """Python version, platform, and tracked package versions. Side effects: reads metadata."""
    packages = {}
    for name in TRACKED_PACKAGES:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = "not installed"
    return platform.python_version(), platform.platform(), packages


def set_exploration_record(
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
    cache_inputs: list[CacheFile] | None = None,
    cache_outputs: list[CacheFile] | None = None,
) -> ExplorationRecord:
    """Validate and write ``out_dir/bundle.json``. Side effects: reads git state; writes a file."""
    python_version, platform_name, packages = get_exploration_versions()
    record = ExplorationRecord(
        step=step,  # type: ignore[arg-type]
        run_id=run_id,
        script=script,
        code=get_code_state(repo_root, "REAP-research"),
        inputs=inputs,
        cache_inputs=cache_inputs or [],
        outputs=outputs,
        cache_outputs=cache_outputs or [],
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


def get_exploration_record(path: Path) -> ExplorationRecord:
    """Read and validate a record file. Side effects: reads ``path``."""
    return ExplorationRecord.model_validate_json(path.read_text(encoding="utf-8"))
