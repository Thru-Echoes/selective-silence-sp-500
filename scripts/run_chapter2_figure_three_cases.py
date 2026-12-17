"""Figure 2.2 with the third case as a third panel, written as a separate file; the two-panel
figure stays as it is.

Reads the between-set ARI of the two completed studies (checked against Table 2.4 by
``run_chapter2_figures.get_between_set_means``) and of the third case's benchmark, whose means are
checked against ``tables/benchmark_between_set.csv``.

Usage: python scripts/run_chapter2_figure_three_cases.py [--out DIR]
Side effects: writes ``fig2-2-between-set-agreement-three-cases.{png,pdf,svg}`` and
``MANIFEST_three_cases.json`` into the Chapter 2 figure folder.
Exports: ``THIRD``, ``get_three_case_rows``, ``set_three_case_figure``, ``main``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_chapter2_figures as fig  # noqa: E402

REPO = fig.REPO
BENCH = REPO / "results/corporate_presidential/case3_rebuild/benchmark"
THIRD = "Presidents and companies"
THIRD_CSV = BENCH / "full/presidential_env_core/between_set_reliability.csv"
STEM = "fig2-2-between-set-agreement-three-cases"


def get_three_case_rows() -> pd.DataFrame:
    """Rows case, method, pair, ari for the three cases (54 rows). Raises ValueError when the third
    case lacks a method or a pair, or its means differ from the benchmark table. Reads files."""
    two = fig.get_between_set_means(fig.BETWEEN_SET)
    d = pd.read_csv(THIRD_CSV)
    methods = [m for m, _ in fig.METHODS]
    d = pd.DataFrame(d[d.method.isin(methods)])
    if len(d) != 18 or bool(d.groupby("method").size().ne(3).to_numpy().any()):
        raise ValueError(f"{THIRD_CSV}: expected six methods by three pairs, got {len(d)} rows")
    table = pd.read_csv(BENCH / "tables/benchmark_between_set.csv").drop_duplicates("method")
    want = dict(zip(table["method"], table["mean_ari"].round(3)))
    for m in methods:
        mean = round(float(d.loc[d.method == m, "ari"].mean()), 3)
        if abs(mean - float(want[m])) > 1e-9:
            raise ValueError(
                f"third case {m}: mean {mean} differs from the benchmark table {want[m]}"
            )
    third = pd.DataFrame(
        {"case": THIRD, "method": d.method, "pair": d.set_a + d.set_b, "ari": d.ari}
    )
    return pd.concat([two, third], ignore_index=True)


def set_three_case_figure(out: Path) -> fig.SavedFigure:
    """Draw the three-panel figure. Side effect: writes three files under ``out``."""
    fig.set_style()
    return fig.set_figure_agreement(
        get_three_case_rows(), out, cases=[*fig.BETWEEN_SET, THIRD], stem=STEM
    )


def main(argv: list[str] | None = None) -> None:
    """Draw the figure and write its manifest. Side effect: writes four files."""
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--out", type=Path, default=fig.OUT)
    out = ap.parse_args(argv).out
    saved = set_three_case_figure(out)
    inputs = [*fig.BETWEEN_SET.values(), THIRD_CSV, BENCH / "tables/benchmark_between_set.csv"]
    manifest = {
        "schema_version": "1.0",
        "script": "scripts/run_chapter2_figure_three_cases.py",
        **fig.get_commit(),
        "figure": {
            "stem": STEM,
            **saved.model_dump(),
            "inputs": [
                {"path": str(p.relative_to(REPO)), "sha256": fig.get_sha256(p)} for p in inputs
            ],
        },
    }
    tmp = out / "MANIFEST_three_cases.json.tmp"
    tmp.write_text(json.dumps(manifest, indent=1) + "\n")
    tmp.replace(out / "MANIFEST_three_cases.json")
    print("wrote", ", ".join(saved.files))


if __name__ == "__main__":
    main()
