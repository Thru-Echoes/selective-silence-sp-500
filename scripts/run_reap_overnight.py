"""Run REAP's benchmark driver on the calls-and-presidential snapshots, in parallel processes.

This script computes nothing itself: it launches REAP's own driver
(``REAP/scripts/run_paper_benchmark.py``) as one process per encoder and
seed set, so the single-threaded seeded UMAP runs share the machine's cores,
measures each process's wall time and peak memory with ``/usr/bin/time -l``,
and, once every set of an encoding has finished, runs the driver's
between-set reliability and paired tests. REAP writes its own record per
method and set; this script writes a run log and a pilot record per run.

Subcommands:

- ``smoke``: both encoders at 1,000 and 2,000 passages, 5 seeds of set A,
  four processes at once, to size the full runs.
- ``full``: both encoders on the full sample, seed sets A, B and C, one
  process per encoder and set, then reliability and paired tests.

Side effects: launches subprocesses; reads the REAP cache; writes results
under ``results/corporate_presidential/reap_runs/<run>``.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from call_pilot.records import get_start_code_state, set_pilot_record  # noqa: E402
from label_discovery.files import get_file_sha256, set_json, set_text  # noqa: E402
from label_discovery.records import FileDigest  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "corporate_presidential" / "reap_runs"
SCRIPT = "scripts/run_reap_overnight.py"
ENCODERS = ("e5", "openai")


def get_reap_root() -> Path:
    """The REAP checkout: REAP_ROOT, else the sibling folder; fails closed. Reads the disk."""
    root = Path(os.environ.get("REAP_ROOT", ROOT.parent / "REAP")).expanduser()
    if not (root / "scripts" / "run_paper_benchmark.py").is_file():
        raise SystemExit(f"REAP checkout not found at {root}; set REAP_ROOT")
    return root


def get_reap_state(reap: Path) -> dict:
    """Commit, branch and dirty flag of the REAP checkout. Side effects: runs git."""

    def git(*a: str) -> str:
        return subprocess.run(
            ["git", "-C", str(reap), *a], capture_output=True, text=True, check=True
        ).stdout.strip()

    return {
        "commit": git("rev-parse", "HEAD"),
        "branch": git("branch", "--show-current"),
        "dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
    }


def get_time_facts(stderr: str) -> dict:
    """Wall seconds and peak memory from ``/usr/bin/time -l`` output (macOS). Pure."""
    wall = re.search(r"([\d.]+) real", stderr)
    peak = re.search(r"(\d+)\s+peak memory footprint", stderr)
    rss = re.search(r"(\d+)\s+maximum resident set size", stderr)
    return {
        "wall_seconds": float(wall.group(1)) if wall else None,
        "peak_memory_gb": round(int(peak.group(1)) / 1e9, 3) if peak else None,
        "max_rss_gb": round(int(rss.group(1)) / 1e9, 3) if rss else None,
    }


def run_job(reap: Path, dataset: str, sets: str, quick: bool, out_dir: Path, log: Path) -> dict:
    """Run REAP's driver for one dataset and seed sets; return status and time facts.

    Side effects: launches a subprocess; writes its log.
    """
    cmd = [
        "/usr/bin/time",
        "-l",
        sys.executable,
        str(reap / "scripts" / "run_paper_benchmark.py"),
        "--dataset",
        dataset,
        "--seed-sets",
        sets,
        "--skip-reliability",
        "--output-dir",
        str(out_dir),
    ] + (["--quick"] if quick else [])
    start = time.monotonic()
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=reap)
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(proc.stdout + "\n" + proc.stderr)
    return {
        "dataset": dataset,
        "sets": sets,
        "quick": quick,
        "returncode": proc.returncode,
        "elapsed_seconds": round(time.monotonic() - start, 1),
        **get_time_facts(proc.stderr),
    }


def run_reliability(reap: Path, out_dir: Path, dataset: str, sets: list[str]) -> None:
    """Between-set reliability and paired tests of one dataset, with REAP's own functions.

    Side effects: imports REAP's driver and writes its dataset-level tables.
    """
    import importlib

    sys.path.insert(0, str(reap / "scripts"))
    rpb = importlib.import_module("run_paper_benchmark")  # REAP's driver, loaded from its checkout

    methods = list(rpb.ALL_METHODS)
    root = out_dir / dataset
    present = [m for m in methods if all((root / m / f"set_{s}").is_dir() for s in sets)]
    rpb.compute_between_set_reliability(root, present, sets)
    rpb.compute_pairwise_tests(root, present, sets, reference="reap")


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and run. Side effects: those of the chosen run."""
    p = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    p.add_argument("run", choices=("smoke", "full"))
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--sets", default="A,B,C", help="seed sets of the full run")
    args = p.parse_args(argv)
    started = datetime.now(timezone.utc)
    code = get_start_code_state(ROOT)
    reap = get_reap_root()
    reap_state = get_reap_state(reap)
    if reap_state["dirty"]:
        raise SystemExit("the REAP checkout has uncommitted changes; refusing to run")
    out = OUT / args.run
    if args.run == "smoke":
        jobs = [
            (f"calls_presidential_{e}_smoke{n}", "A", True) for n in (1000, 2000) for e in ENCODERS
        ]
    else:
        sets = [s.strip() for s in args.sets.split(",") if s.strip()]
        jobs = [(f"calls_presidential_{e}", s, False) for e in ENCODERS for s in sets]
    results: list[dict] = []

    def _go(job: tuple[str, str, bool]) -> dict:
        dataset, sets_, quick = job
        r = run_job(reap, dataset, sets_, quick, out, out / "logs" / f"{dataset}_{sets_}.log")
        print(json.dumps(r), flush=True)
        return r

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        results = list(ex.map(_go, jobs))
    failed = [r for r in results if r["returncode"] != 0]
    if args.run == "full" and not failed:
        for e in ENCODERS:
            run_reliability(reap, out, f"calls_presidential_{e}", sets)
    log = {
        "run": args.run,
        "reap": reap_state,
        "jobs": results,
        "failed": len(failed),
        "finished_at": datetime.now(timezone.utc).isoformat(),
    }
    set_json(out / "run_log.json", log)
    set_text(out / "README.md", README.format(run=args.run))
    set_pilot_record(
        repo_root=ROOT,
        step="P3",
        run_id=f"corporate_presidential/reap_runs/{args.run}",
        script=SCRIPT,
        out_dir=out,
        inputs=[
            FileDigest(
                role="reap_driver",
                path=f"reap:{reap_state['commit']}:scripts/run_paper_benchmark.py",
                sha256=get_file_sha256(reap / "scripts" / "run_paper_benchmark.py"),
            )
        ],
        outputs=[
            FileDigest(
                role="run_log",
                path=str((out / "run_log.json").relative_to(ROOT)),
                sha256=get_file_sha256(out / "run_log.json"),
            )
        ],
        config={
            "jobs": [list(j) for j in jobs],
            "workers": args.workers,
            "reap_branch": reap_state["branch"],
            "reap_commit": reap_state["commit"],
            "protocol": "v1.7 amendment pending ratification (REAP PR #27)",
        },
        seeds=[],
        models=[],
        started_at=started,
        code=code,
    )
    return 1 if failed else 0


README = """# REAP benchmark runs on the calls-and-presidential snapshots ({run})

EXPLORATORY until the protocol v1.7 amendment is ratified. Orchestrated by
`scripts/run_reap_overnight.py {run}`, which runs REAP's own driver
(`REAP/scripts/run_paper_benchmark.py`) once per encoder and seed set, in
parallel. `run_log.json` gives the REAP commit and branch, and each
process's status, wall time and peak memory. Under each dataset folder,
REAP writes its per-method, per-set outputs and record files (`bundle.json`)
in the protocol's layout; consensus distance matrices are not committed.
"""


if __name__ == "__main__":
    raise SystemExit(main())
