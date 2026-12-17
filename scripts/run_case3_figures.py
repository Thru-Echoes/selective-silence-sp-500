"""Pictures of the case-3 counts for the chapter, drawn from the committed record of topic counts.
EXPLORATORY.

Subcommands:
    timing   share of spoken presidential documents and of company calls with a climate statement,
             by calendar quarter, with the changes of administration marked

Reads results/corporate_presidential/case3_rebuild/counts/topic_metrics.json; writes a PNG beside
it. No passage text is read.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
COUNTS = REPO / "results/corporate_presidential/case3_rebuild/counts"
SERIES = (("pres_speech", "Presidential speech", "#0072B2"), ("calls", "Company calls", "#D55E00"))  # two colours that stay apart for colour-blind readers
STARTS = ((2017, "Trump"), (2021, "Biden"), (2025, "Trump"))


def get_timing(metrics: dict) -> tuple[list[str], dict[str, list[float | None]]]:
    """(quarters in order, share in percent of documents with a climate statement by kind). Pure.
    Only quarters that have calls are kept, so that a last quarter with a handful of presidential
    documents and no calls is not drawn. A kind with no documents in a quarter gets None there."""
    by = {(q["kind"], q["quarter"]): q for q in metrics["quarters"]}
    quarters = sorted({k[1] for k in by if k[0] == "calls"})
    return quarters, {kind: [100 * by[(kind, x)]["with_climate"] / by[(kind, x)]["documents"] if (kind, x) in by and by[(kind, x)]["documents"] else None
                             for x in quarters] for kind, _, _ in SERIES}


def set_timing_figure(path: Path) -> None:
    """Draw the timing figure. Side effect: writes a PNG at ``path``."""
    quarters, shares = get_timing(json.loads((COUNTS / "topic_metrics.json").read_text()))
    fig, ax = plt.subplots(figsize=(10, 4.6), dpi=200)
    for kind, name, colour in SERIES:
        points = [(i, v) for i, v in enumerate(shares[kind]) if v is not None]
        ax.plot([i for i, _ in points], [v for _, v in points], color=colour, linewidth=2, marker="o", markersize=3.5, label=name)
        ax.annotate(name, (points[-1][0], points[-1][1]), xytext=(8, 0), textcoords="offset points", va="center", fontsize=9, color="#333333")
    top = max(v for kind in shares for v in shares[kind] if v is not None)
    ax.text(0.2, top * 1.04, "Obama", fontsize=9, color="#555555")
    for year, name in STARTS:
        x = quarters.index(f"{year}Q1") - 0.5
        ax.axvline(x, color="#999999", linewidth=0.8, linestyle=(0, (4, 3)))
        ax.text(x + 0.4, top * 1.04, name, fontsize=9, color="#555555")
    ticks = [i for i, q in enumerate(quarters) if q.endswith("Q1")]
    ax.set_xticks(ticks, [quarters[i][:4] for i in ticks], fontsize=8)
    ax.set_xlim(-0.8, len(quarters) + 7)
    ax.set_ylim(0, top * 1.12)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.tick_params(axis="y", labelsize=8)
    ax.grid(axis="y", color="#e3e3e3", linewidth=0.6)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.set_title("Documents with at least one climate statement, by calendar quarter", fontsize=10.5, loc="left")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, -0.1), ncol=2, frameon=False, fontsize=8.5)
    fig.text(0.01, 0.005, "Spoken presidential documents and earnings calls of 430 companies, quarters with calls. Counts are lower bounds. Dashed lines: change of administration. EXPLORATORY.",
             fontsize=7, color="#555555")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    tmp = path.with_name(path.stem + ".tmp.png")
    fig.savefig(tmp)
    plt.close(fig)
    tmp.replace(path)


def main() -> None:
    """Command-line entry point."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_subparsers(dest="cmd", required=True).add_parser("timing")
    p.parse_args()
    set_timing_figure(COUNTS / "timing_by_quarter.png")
    print(COUNTS / "timing_by_quarter.png")


if __name__ == "__main__":
    main()
