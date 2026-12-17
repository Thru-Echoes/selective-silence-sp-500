"""Check that the third case's Chapter 2 benchmark reproduces under a released REAP version.

The committed benchmark (``results/corporate_presidential/case3_rebuild/benchmark/``) was run at a
development commit of REAP. This re-runs one stage and seed set with the REAP checkout as it is
(which must be clean and at a release tag) into the local data folder, and compares every array
and table the stage writes with the committed one, file by file. Nothing committed is changed.

Subcommands:
- ``harness``: REAP on Korean seed set A and the default-head check, against the committed files
  (as ``run_chapter2_case3_benchmark.py harness-check``, but writing only the comparison here).
- ``stage <seed_agreement|full|parametric> <A|B|C>``: one seed set of one stage.

Side effects: runs REAP; writes runs under ``$REAP_DATA/chapter2_additions/reap_release_check/``
and the comparison to ``results/corporate_presidential/case3_rebuild/benchmark/reap_release_check/``.
Exports: ``get_file_comparison``, ``get_cell_comparison``, ``main``.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_chapter2_case3_benchmark as bm  # noqa: E402
from chapter2_additions import reference as rf  # noqa: E402
from source_combinations import records as rc  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OUT = bm.BENCH / "reap_release_check"
ARRAYS = ("consensus_labels.npy", "consensus_embedding.npy", "seed_labels.npy")
TABLES = ("per_seed.csv", "s2s_ari.csv", "s2c.csv")
# Columns that record when or how long a run took, not what it computed.
TIME_COLUMNS = {"seconds", "wall_seconds", "elapsed_s", "runtime_s", "fit_seconds"}


def get_file_comparison(new: Path, old: Path) -> dict[str, Any]:
    """Whether two result files hold the same values. Arrays: identical, and the largest absolute
    difference. Tables: identical after dropping timing columns, and the largest absolute numeric
    difference. Raises FileNotFoundError when either is missing. Reads two files."""
    if new.suffix == ".npy":
        a, b = np.load(new), np.load(old)
        same_shape = a.shape == b.shape
        diff = float(np.abs(a.astype(float) - b.astype(float)).max()) if same_shape and a.size else 0.0
        return {"identical": bool(same_shape and np.array_equal(a, b)), "max_abs_difference": diff if same_shape else None}
    ta, tb = pd.read_csv(new), pd.read_csv(old)
    drop = [c for c in ta.columns if c in TIME_COLUMNS]
    ta, tb = ta.drop(columns=drop), tb.drop(columns=[c for c in drop if c in tb.columns])
    if list(ta.columns) != list(tb.columns) or ta.shape != tb.shape:
        return {"identical": False, "max_abs_difference": None, "note": "columns or shape differ"}
    num = ta.select_dtypes("number").columns
    diff = float(np.abs(ta[num].to_numpy(float) - tb[num].to_numpy(float)).max()) if len(num) else 0.0
    return {"identical": bool(ta.equals(tb)), "max_abs_difference": diff, "timing_columns_ignored": drop}


def get_cell_comparison(new_cell: Path, old_cell: Path) -> dict[str, Any]:
    """Every array and table of one method's seed-set folder, compared. Pure apart from reading."""
    files = [f for f in (*ARRAYS, *TABLES) if (old_cell / f).exists()]
    if not files:
        raise FileNotFoundError(f"no committed result files in {old_cell}")
    out = {f: get_file_comparison(new_cell / f, old_cell / f) for f in files}
    return {"files": out, "identical": all(v["identical"] for v in out.values())}


def _state(reap: Path) -> dict[str, str]:
    state = bm.set_clean_checked(reap, REPO)
    try:
        tag = bm._git(reap, "describe", "--tags", "--exact-match", "HEAD")
    except Exception as e:
        raise SystemExit("the REAP checkout is not at a release tag") from e
    return state | {"reap_release": tag}


def _write(name: str, obj: dict[str, Any]) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = OUT / f"{name}.tmp"
    tmp.write_text(json.dumps(obj, indent=1, default=float) + "\n")
    tmp.replace(OUT / name)
    return OUT / name


def run_stage(stage: str, seed_set: str) -> Path:
    """One seed set of one stage, compared with the committed one. Side effects: see module."""
    reap, data = bm.get_reap_root(), bm.get_data()
    state = _state(reap)
    ref = rf.get_case3_reference(REPO, data)
    seeds = rf.get_benchmark_seed_sets(reap, rf.get_research_seeds(REPO))[seed_set]
    folder, methods = bm.STAGES[stage]
    root = data / "chapter2_additions/reap_release_check" / state["reap_release"] / folder
    for m in methods:
        cell = root / rf.DATASET / m / f"set_{seed_set}"
        if cell.exists():
            shutil.rmtree(cell)
    timing = bm.set_stage_run(reap, ref, seeds, seed_set, root, methods)
    committed = bm.BENCH / folder / rf.DATASET
    cells = {m: get_cell_comparison(root / rf.DATASET / m / f"set_{seed_set}", committed / m / f"set_{seed_set}") for m in methods}
    return _write(f"{stage}_set_{seed_set}.json", {
        "schema_version": "1.0", "stage": stage, "seed_set": seed_set, "methods": methods,
        "identical": all(c["identical"] for c in cells.values()), "cells": cells, "timing": timing,
        **state, "committed_reap_commit": "c81e08406344cd99efe64ea1babcd77ba33ee82b",
        "environment": bm._versions(), "created_at_utc": rc.get_now(),
        "script": "scripts/check_case3_reap_release.py"})


def run_harness() -> Path:
    """The Korean harness check under the release. Side effects: see module."""
    reap, data = bm.get_reap_root(), bm.get_data()
    state = _state(reap)
    res = bm.get_harness_check(reap, data / "chapter2_additions/reap_release_check" / state["reap_release"])
    return _write("harness.json", {"schema_version": "1.0", **res, **state, "environment": bm._versions(),
                                   "created_at_utc": rc.get_now(), "script": "scripts/check_case3_reap_release.py"})


def main() -> None:
    """Command line; see the module docstring."""
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("harness")
    s = sub.add_parser("stage")
    s.add_argument("stage", choices=["seed_agreement", "full", "parametric"])
    s.add_argument("set", choices=["A", "B", "C"])
    a = ap.parse_args()
    path = run_harness() if a.cmd == "harness" else run_stage(a.stage, a.set)
    r = json.loads(path.read_text())
    print(path.name, "identical:", r.get("identical", r.get("verdict")))


if __name__ == "__main__":
    main()
