"""Tests for the REAP run orchestrator's pure helpers."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import run_reap_overnight as ro  # noqa: E402


def test_time_facts_from_macos_time_output() -> None:
    err = (
        "        12.50 real        30.00 user         1.00 sys\n"
        "          2711601152  maximum resident set size\n"
        "          2936818568  peak memory footprint\n"
    )
    f = ro.get_time_facts(err)
    assert f == {"wall_seconds": 12.5, "peak_memory_gb": 2.937, "max_rss_gb": 2.712}
    assert ro.get_time_facts("nothing") == {
        "wall_seconds": None,
        "peak_memory_gb": None,
        "max_rss_gb": None,
    }


def test_reap_root_fails_closed(tmp_path: Path, monkeypatch) -> None:
    import pytest

    monkeypatch.setenv("REAP_ROOT", str(tmp_path))
    with pytest.raises(SystemExit, match="REAP checkout not found"):
        ro.get_reap_root()
