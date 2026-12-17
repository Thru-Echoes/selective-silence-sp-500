"""Draw the four figures of dissertation Chapter 2 (REAP) from committed results.

Pictures only: every value drawn is read from a committed result file, and nothing is computed
beyond means of committed values and counts of committed rows. No passage text is read or written.
The style follows the Chapter 1 figures (Arial bold, dark green ink, one green accent, text drawn at
print size, no title inside the image).

Figures (stem names under ``manuscript/figures/chapter2/``):
    fig2-1-reap-pipeline                       schematic of the REAP pipeline, no data
    fig2-2-between-set-agreement               between-set ARI by method and case study
    fig2-3-presidential-map-company-passages   company passages placed on the presidential map
    fig2-3b-presidential-map-by-speaker        the same map coloured by kind of document and term
    fig2-a1-speech-map-before-after-centring   the first build's speech map, before and after
                                               centring

Each is written as PNG (300 dpi), PDF (TrueType fonts embedded) and SVG (text kept as text), and
``MANIFEST.json`` beside them records the script, the code commit, and the SHA-256 of every input.

Before drawing, the script checks the inputs against the values the Chapter 2 draft (version 11)
prints, and stops with an error on any mismatch: the Table 2.4 means, the 2,174 reference units and
their 12 cluster sizes (Table 2.7), and the 11,218 placed company passages by source.

Usage:
    python scripts/run_chapter2_figures.py [--out DIR]

Exports: get_between_set_means, get_reference_map, get_placed_company, get_first_build_maps,
set_style, set_save, get_smallest_text_pt, set_figure_* (one per figure), main.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
from matplotlib.text import Text  # noqa: E402
from PIL import Image  # noqa: E402
from pydantic import BaseModel, ConfigDict, Field  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "manuscript/figures/chapter2"
CP = REPO / "results/corporate_presidential/case3_rebuild"
BETWEEN_SET = {
    "AI-art discourse": REPO / "results/ai_art/between_set_reliability.csv",
    "Korean forest plans": REPO / "results/korean_forest/between_set_reliability.csv",
}
MAP_POSITIONS = CP / "head/env_pres_unit_core_centred/map_positions.npz"
MAP_CLUSTERS = (
    CP / "speech_map/env_pres_unit_core_centred/clusters_by_rule.csv"
)  # rule_now is the 12-cluster k-means cut
MAP_LABELS = CP / "speech_map/env_pres_unit_core_centred/clusters.csv"
PLACED = CP / "cut_exploration/placed.csv.gz"
PLACED_POSITIONS = CP / "head/env_pres_unit_core_centred/placed_by_rule.csv.gz"
FIRST_BUILD = CP / "ARCHIVE/2026-11-23_earlier-3200-passage-maps/speech_map"

# Chapter 1 palette (TRACE-research chapter1/figures/rubric.py), so the chapters read as one set.
INK, KELP, LICHEN, SLATE, BAND, GRID = (
    "#14302A",
    "#1E8A6E",
    "#B7791F",
    "#5C6B66",
    "#EEF2F0",
    "#E3E8E5",
)
GREY_MARK, GREY_REF = "#8E9A96", "#CDD5D2"
# Okabe-Ito colours, chosen to stay apart for colour-blind readers, for groups of four.
FOUR = ("#0072B2", "#E69F00", "#009E73", "#D55E00")
WIDTH_IN = 7.0  # Chapter 1 width: about the 6.5 in text block and the 183 mm journal double column
SMALLEST_PT = 9.0  # Chapter 1's smallest text size at full width
TEXT_WIDTH_IN = 6.5  # dissertation text block: US Letter with one-inch margins
MIN_PRINTED_PT = 6.5  # Chapter 1 export rule: no text below 6.5 pt at the text width

METHODS = (
    ("reap", "REAP"),
    ("best_of_n", "Best of N"),
    ("bertopic", "BERTopic"),
    ("procrustes", "Procrustes"),
    ("parametric_umap", "Parametric UMAP"),
    ("naive_average", "Naive coordinate averaging"),
)
# Means printed in Table 2.4 of the Chapter 2 draft, version 11 (AI-art, Korean plans).
# The figure must equal them.
TABLE_2_4 = {
    "reap": (0.915, 0.810),
    "best_of_n": (0.859, 0.740),
    "bertopic": (0.841, 0.715),
    "procrustes": (0.834, 0.694),
    "parametric_umap": (0.744, 0.673),
    "naive_average": (0.670, 0.397),
}
SOURCES = (
    ("calls_prepared", "Prepared remarks", 738),
    ("calls_answers", "Management's answers", 471),
    ("calls_questions", "Analysts' questions", 156),
    ("reports", "Reports", 9853),
)  # counts from the draft
CLUSTER_SIZES = (351, 364, 497, 123, 173, 304, 107, 63, 120, 27, 26, 19)  # Table 2.7
CLUSTER_NAMES = (
    "clean-energy investment and jobs",
    "unscripted talk on the environment",
    "climate change as a global problem",
    "landscapes in monument proclamations",
    "conservation and public lands",
    "executive-order and regulatory language",
    "management clauses of monument proclamations",
    "lead pipes and drinking water",
    "climate disasters and extreme weather",
    "burn pits and toxic exposure of veterans",
    "international wildlife trade",
    "the Flint water crisis",
)  # short names of Table 2.7
TERMS = (("obama", "Obama II"), ("trump_1", "Trump I"), ("biden", "Biden"), ("trump_2", "Trump II"))
PLACED_BY_CLUSTER = (
    2539,
    1892,
    3018,
    290,
    812,
    1970,
    132,
    182,
    229,
    34,
    47,
    73,
)  # Table 2.7, last column
SPEECH_GROUPS = (
    ("pres_speech", "Presidential speech"),
    ("calls_prepared", "Prepared remarks"),
    ("calls_answers", "Management's answers"),
    ("calls_questions", "Analysts' questions"),
)
DRAW_ORDER_SEED = 0  # shuffles only the order points are drawn in, so no group always sits on top


class ReferenceMap(BaseModel):
    """The presidential reference map: flat viewing layout, 12-cluster cut, speaker labels."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)
    xy: np.ndarray = Field(..., description="(n, 2) flat layout for viewing only")
    cluster: np.ndarray = Field(..., description="(n,) cluster of the 12-cluster k-means cut")
    group: np.ndarray = Field(..., description="(n,) pres_speech or pres_written")
    term: np.ndarray = Field(..., description="(n,) presidential term of the passage date")


def get_between_set_means(paths: dict[str, Path]) -> pd.DataFrame:
    """Read the between-set ARI rows and check their means against Table 2.4.

    Input: case name -> CSV path (columns method, set_a, set_b, ari). Output: DataFrame with columns
    case, method, pair, ari (18 rows per case). Raises ValueError if a case does not have exactly
    the six methods by three pairs, or a mean differs from Table 2.4 at three decimals. Reads files
    only."""
    rows = []
    for i, (case, path) in enumerate(paths.items()):
        d = pd.read_csv(path)
        if (
            len(d) != 18
            or set(d["method"]) != {m for m, _ in METHODS}
            or bool(d.groupby("method").size().ne(3).to_numpy().any())
        ):
            raise ValueError(
                f"{path}: expected six methods by three pairs of seed sets, got {len(d)} rows"
            )
        for method, _ in METHODS:
            mean = round(float(d.loc[d.method == method, "ari"].mean()), 3)
            if abs(mean - TABLE_2_4[method][i]) > 1e-9:
                raise ValueError(
                    f"{case} {method}: mean {mean:.3f} differs from Table 2.4 "
                    f"({TABLE_2_4[method][i]:.3f})"
                )
        rows.append(
            pd.DataFrame(
                {"case": case, "method": d.method, "pair": d.set_a + d.set_b, "ari": d.ari}
            )
        )
    return pd.concat(rows, ignore_index=True)


def get_reference_map() -> ReferenceMap:
    """Read the core presidential map, its 12-cluster cut and speaker labels, aligned by unit id.

    Output: ReferenceMap. Raises ValueError unless there are 2,174 units with the Table 2.7 cluster
    sizes and every id matches across the three files. Reads files only."""
    z = np.load(MAP_POSITIONS)
    ids = z["ids"]
    cuts = pd.read_csv(MAP_CLUSTERS).set_index("id")
    labels = pd.read_csv(MAP_LABELS).set_index("id")
    if len(ids) != 2174 or set(ids) != set(cuts.index) or set(ids) != set(labels.index):
        raise ValueError(
            "reference map: ids differ between the positions, the cut and the labels, "
            "or there are not 2,174"
        )
    cluster = cuts.loc[ids, "rule_now"].to_numpy()
    sizes = tuple(int(n) for n in np.bincount(cluster, minlength=12))
    if sizes != CLUSTER_SIZES:
        raise ValueError(
            f"reference map: cluster sizes {sizes} differ from Table 2.7 {CLUSTER_SIZES}"
        )
    if not (labels.loc[ids, "group"].to_numpy() == z["group"]).all():
        raise ValueError(
            "reference map: kind of document differs between the positions and the labels"
        )
    return ReferenceMap(
        xy=z["flat"].astype(float),
        cluster=cluster,
        group=z["group"],
        term=labels.loc[ids, "term"].to_numpy(),
    )


def get_placed_company() -> pd.DataFrame:
    """Company passages placed by the neighbour vote with the background comparison.

    Company control passages are left out.

    Output: DataFrame with columns group, x, y, cluster. Raises ValueError unless the counts by
    source equal the draft's (738, 471, 156, 9,853; 11,218 in all), the counts by cluster equal
    Table 2.7, and every placed passage has a cluster. Reads files only."""
    placed = pd.read_csv(PLACED)
    pos = pd.read_csv(PLACED_POSITIONS)[["id", "neighbour_x", "neighbour_y"]]
    if not (placed.id.to_numpy() == pos.id.to_numpy()).all():
        raise ValueError(
            "placed passages: rows of the cut table and the positions are not aligned by id"
        )
    keep = (placed["kind"] == "out_of_sample") & placed["passes"].astype(bool)
    d = pd.DataFrame(
        {
            "group": placed.group[keep],
            "x": pos.neighbour_x[keep],
            "y": pos.neighbour_y[keep],
            "cluster": placed.kmeans_12__neighbour[keep],
        }
    )
    counts = d.group.value_counts().to_dict()
    expected = {g: n for g, _, n in SOURCES}
    by_cluster = tuple(int(n) for n in np.bincount(d["cluster"].clip(lower=0)))
    if by_cluster != PLACED_BY_CLUSTER:
        raise ValueError(f"placed passages by cluster {by_cluster} differ from Table 2.7")
    if (
        counts != expected
        or bool((d["cluster"] < 0).any())
        or bool(d[["x", "y"]].isna().to_numpy().any())
    ):
        raise ValueError(
            f"placed passages: counts {counts} differ from the draft {expected}, "
            "or a passage lacks a cluster or position"
        )
    return d


def get_first_build_maps() -> dict[str, pd.DataFrame]:
    """The first build's speech map, uncentred and centred: flat layout and kind of speech.

    Output: {"speech": df, "speech_centred": df}, columns x, y, group. Raises ValueError unless each
    holds 3,200 passages, 800 per kind of speech, with layout and labels aligned. Reads files
    only."""
    out = {}
    for name in ("speech", "speech_centred"):
        lay = pd.read_csv(FIRST_BUILD / name / "layout.csv")
        lab = pd.read_csv(FIRST_BUILD / name / "clusters.csv")
        if not (lay.id == lab.id).all() or lab.group.value_counts().to_dict() != {
            g: 800 for g, _ in SPEECH_GROUPS
        }:
            raise ValueError(
                f"first build {name}: layout and labels not aligned, "
                "or not 800 passages per kind of speech"
            )
        out[name] = pd.DataFrame({"x": lay.x, "y": lay.y, "group": lab.group})
    return out


def set_style() -> None:
    """Set the Chapter 1 matplotlib style. Side effect: mutates matplotlib rcParams."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.weight": "bold",
            "font.size": SMALLEST_PT,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "text.color": INK,
            "axes.facecolor": "white",
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "svg.hashsalt": "chapter2",  # fixed SVG ids, so a rebuild writes identical files
        }
    )


def get_smallest_text_pt(fig: Figure) -> float:
    """Smallest font size, in points, of any visible text in the figure. Pure."""
    sizes = [
        t.get_fontsize() for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()
    ]
    return float(min(sizes))


class SavedFigure(BaseModel):
    """What was written for one figure, and how its text prints at the dissertation text width."""

    model_config = ConfigDict(frozen=True)
    files: list[str] = Field(..., description="file names written, PNG, PDF and SVG")
    width_in: float = Field(..., description="width of the cropped figure in inches, as drawn")
    png_pixels: tuple[int, int] = Field(..., description="PNG width and height in pixels")
    smallest_text_pt_at_text_width: float = Field(
        ..., description="smallest text size in points when the figure is printed 6.5 in wide"
    )


def set_save(fig: Figure, out: Path, stem: str) -> SavedFigure:
    """Save fig as PNG, PDF and SVG, cropped to its content, then close it.

    Fonts are TrueType in the PDF and text in the SVG. The PNG gets at least 300 dpi when printed
    6.5 in wide. Raises ValueError if any text is drawn below the Chapter 1 size, or would print
    below 6.5 pt at the 6.5 in text width (the Chapter 1 export rule).
    Side effect: writes three files under ``out``."""
    smallest = get_smallest_text_pt(fig)
    if smallest < SMALLEST_PT:
        raise ValueError(f"{stem}: smallest text {smallest} pt is below {SMALLEST_PT} pt")
    fig.canvas.draw()
    width_in = fig.get_tightbbox().width + 2 * plt.rcParams["savefig.pad_inches"]
    printed = smallest * min(1.0, TEXT_WIDTH_IN / width_in)
    if printed < MIN_PRINTED_PT:
        raise ValueError(f"{stem}: text would print at {printed:.1f} pt at {TEXT_WIDTH_IN} in wide")
    png_dpi = 300 * max(1.0, 1.02 * TEXT_WIDTH_IN / width_in)  # 2% margin: the crop is estimated
    out.mkdir(parents=True, exist_ok=True)
    names = []
    with plt.rc_context({"pdf.fonttype": 42, "svg.fonttype": "none"}):
        for ext in ("png", "pdf", "svg"):
            fig.savefig(
                out / f"{stem}.{ext}",
                dpi=png_dpi if ext == "png" else 300,
                facecolor="white",
                bbox_inches="tight",
                metadata={"Date": None}
                if ext == "svg"
                else ({"CreationDate": None} if ext == "pdf" else None),
            )
            names.append(f"{stem}.{ext}")
    plt.close(fig)
    with Image.open(out / f"{stem}.png") as im:
        pixels = (int(im.size[0]), int(im.size[1]))
    return SavedFigure(
        files=names,
        width_in=round(width_in, 2),
        png_pixels=pixels,
        smallest_text_pt_at_text_width=round(printed, 1),
    )


def set_box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    note: str,
    edge: str = SLATE,
    fill: str = BAND,
) -> None:
    """Draw one pipeline box with a bold title over a regular note; either may hold a line break.
    Side effect: adds artists to ax."""
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0,rounding_size=0.05", fc=fill, ec=edge, lw=1.2
        )
    )
    if not note:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=9.5)
        return
    ax.text(x + w / 2, y + h * 0.56, title, ha="center", va="bottom", fontsize=9.5, linespacing=1.1)
    ax.text(
        x + w / 2,
        y + h * 0.47,
        note,
        ha="center",
        va="top",
        fontsize=9,
        fontweight="normal",
        color=SLATE,
        linespacing=1.1,
    )


def set_arrow(ax, xy_from: tuple[float, float], xy_to: tuple[float, float]) -> None:
    """Draw a straight arrow. Side effect: adds an artist to ax."""
    ax.annotate(
        "",
        xy=xy_to,
        xytext=xy_from,
        arrowprops={
            "arrowstyle": "-|>",
            "color": INK,
            "lw": 1.1,
            "shrinkA": 0,
            "shrinkB": 0,
            "mutation_scale": 9,
        },
    )


def set_figure_pipeline(out: Path) -> SavedFigure:
    """Figure 2.1: the REAP pipeline, two rows, no data. Side effect: writes three files."""
    height = 3.9
    fig, ax = plt.subplots(figsize=(WIDTH_IN, height))
    margin = 0.04  # keeps the outlines of the end boxes inside the axes, so they are not clipped
    ax.set_xlim(-margin, WIDTH_IN + margin)
    ax.set_ylim(0, height)
    ax.axis("off")
    w, h, gap = 1.07, 0.98, 0.116  # h leaves room for two-line titles over two-line notes
    xs = [i * (w + gap) for i in range(6)]
    top, bottom = 2.55, 0.3
    ax.text(0, top + h + 0.14, "Building the reference", fontsize=9.5, color=SLATE)
    for x, (t, n) in zip(
        xs,
        [
            ("Passages", "reference\ncorpus"),
            ("Encoder", "one vector\neach"),
            ("UMAP", "S layouts,\none per seed"),
            ("Distances", "averaged\nover runs"),
            ("Final UMAP", "one map from\nthe average"),
            ("Clusters", "K by a\nstated rule"),
        ],
    ):
        set_box(ax, x, top, w, h, t, n, edge=KELP if t == "Clusters" else SLATE)
    for a, b in zip(xs[:-1], xs[1:]):
        set_arrow(ax, (a + w, top + h / 2), (b, top + h / 2))
    ax.text(0, bottom + h + 0.14, "Placing a second source", fontsize=9.5, color=SLATE)
    for x, (t, n) in zip(
        xs[:5],
        [
            ("Passages", "second\nsource"),
            ("Encoder", "the same\none"),
            ("Projection\nhead", "vector to\nposition"),
            ("Placed", "a point on\nthe map"),
            ("Coverage\nfilter", "covered\nor not"),
        ],
    ):
        set_box(ax, x, bottom, w, h, t, n)
    for a, b in zip(xs[:4], xs[1:5]):
        set_arrow(ax, (a + w, bottom + h / 2), (b, bottom + h / 2))
    half = (h - 0.1) / 2
    set_box(ax, xs[5], bottom + h - half, w, half, "Kept", "", edge=KELP, fill="white")
    set_box(ax, xs[5], bottom, w, half, "Flagged", "", edge=LICHEN, fill="white")
    for yy in (bottom + h - half / 2, bottom + half / 2):
        set_arrow(ax, (xs[4] + w, bottom + h / 2), (xs[5], yy))
    # The finished reference trains the head and sets the filter's threshold; the reference
    # itself does not move.
    mid = (top + bottom + h) / 2 + 0.12
    cx = xs[5] + w / 2
    ax.plot([cx, cx, xs[2] + w / 2], [top, mid, mid], color=INK, lw=1.1)
    for x, label in ((xs[2] + w / 2, "trains"), (xs[4] + w / 2, "sets the threshold")):
        set_arrow(ax, (x, mid), (x, bottom + h))
        ax.text(x + 0.06, mid - 0.2, label, fontsize=9, fontweight="normal", color=SLATE)
    return set_save(fig, out, "fig2-1-reap-pipeline")


def set_figure_agreement(
    rows: pd.DataFrame,
    out: Path,
    cases: list[str] | None = None,
    stem: str = "fig2-2-between-set-agreement",
) -> SavedFigure:
    """Figure 2.2: between-set ARI by method, one panel per case. ``cases`` defaults to the two
    completed studies; a third case gives a separate three-panel file under ``stem``.
    Side effect: writes 3 files."""
    shown = cases or list(BETWEEN_SET)
    fig, axes = plt.subplots(
        1, len(shown), figsize=(WIDTH_IN, 3.0), sharey=True, gridspec_kw={"wspace": 0.12}
    )
    for ax, case in zip(axes, shown):
        d = rows[rows.case == case]
        for i, (method, _) in enumerate(METHODS):
            y = len(METHODS) - 1 - i
            v = d.loc[d.method == method, "ari"].to_numpy()
            colour = KELP if method == "reap" else GREY_MARK
            if method == "reap":
                ax.axhspan(y - 0.45, y + 0.45, color=BAND, zorder=0, lw=0)
            ax.scatter(
                [v.mean()],
                [y],
                s=55,
                color=colour if method == "reap" else SLATE,
                zorder=3,
                marker="D",
            )
            ax.scatter(
                v, [y] * len(v), s=22, facecolor="none", edgecolor=colour, linewidth=1.3, zorder=4
            )
            ax.text(
                1.05,
                y,
                f"{v.mean():.3f}",
                va="center",
                fontsize=9,
                color=KELP if method == "reap" else INK,
            )
        ax.text(1.05, len(METHODS) - 0.4, "mean", va="bottom", fontsize=9, color=SLATE)
        ax.set_xlim(0, 1.22)
        ax.spines["bottom"].set_bounds(0, 1)
        ax.spines["left"].set_visible(False)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "0.25", "0.5", "0.75", "1"], fontsize=9)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color=GRID, lw=1)
        ax.set_axisbelow(True)
        ax.set_title(case, fontsize=9.5, color=SLATE, loc="left", fontweight="bold")
    axes[0].set_yticks(range(len(METHODS)), [name for _, name in METHODS][::-1], fontsize=9.5)
    fig.supxlabel(
        "Agreement between seed sets (adjusted Rand index)",
        fontsize=9,
        color=SLATE,
        fontweight="normal",
        y=-0.02,
    )
    pair = plt.Line2D(
        [],
        [],
        marker="o",
        ls="",
        mfc="white",
        mec=SLATE,
        mew=1.3,
        ms=5.5,
        label="one pair of seed sets",
    )
    mean = plt.Line2D([], [], marker="D", ls="", color=SLATE, ms=7, label="mean of the three pairs")
    fig.legend(
        handles=[pair, mean],
        loc="lower center",
        bbox_to_anchor=(0.55, -0.16),
        ncol=2,
        frameon=False,
        fontsize=9,
    )
    return set_save(fig, out, stem)


def set_map_axes(ax) -> None:
    """Strip axes for a flat layout picture: no ticks, a light frame. Side effect: changes ax."""
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_visible(True)
        side.set_color(GRID)
    ax.set_aspect("equal", adjustable="datalim")


def get_draw_order(n: int) -> np.ndarray:
    """A fixed shuffle of range(n), so no group always sits on top. Pure."""
    return np.random.default_rng(DRAW_ORDER_SEED).permutation(n)


def get_label_positions(ref: ReferenceMap) -> list[tuple[int, np.ndarray, np.ndarray]]:
    """For each cluster: (cluster, the point the label marks, where the label sits). Pure.
    The marked point is the cluster's unit nearest its median, so it always lies on the cluster.
    Clusters of
    fewer than 70 units are small enough to hide under their label, so their label sits beside
    them."""
    out = []
    for k in range(12):
        p = ref.xy[ref.cluster == k]
        anchor = p[np.argmin(np.linalg.norm(p - np.median(p, axis=0), axis=1))]
        out.append((k, anchor, anchor + (np.array([-1.8, 1.6]) if len(p) < 70 else np.zeros(2))))
    return out


def set_cluster_labels(ax, ref: ReferenceMap) -> None:
    """Number each cluster on the map, with a leader line when the label is set beside it.

    Side effect: draws on ax."""
    for k, anchor, at in get_label_positions(ref):
        if not np.allclose(anchor, at):
            ax.plot([anchor[0], at[0]], [anchor[1], at[1]], color=INK, lw=0.6, zorder=3)
        ax.text(
            at[0],
            at[1],
            str(k),
            ha="center",
            va="center",
            fontsize=9,
            zorder=4,
            bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": INK, "lw": 0.6, "alpha": 0.9},
        )


def set_figure_placed(ref: ReferenceMap, placed: pd.DataFrame, out: Path) -> SavedFigure:
    """Figure 2.3: the reference map in grey with each source's placed company passages on top,
    one panel
    per source, with cluster numbers. Side effect: writes three files."""
    fig, axes = plt.subplots(
        2, 2, figsize=(WIDTH_IN, 7.4), gridspec_kw={"hspace": 0.12, "wspace": 0.04}
    )
    for ax, (group, name, n) in zip(axes.flat, SOURCES):
        ax.scatter(ref.xy[:, 0], ref.xy[:, 1], s=3, color=GREY_REF, lw=0, zorder=1, rasterized=True)
        d = placed[placed.group == group]
        alpha = 0.25 if n > 2000 else 0.6
        ax.scatter(d.x, d.y, s=3, color=KELP, alpha=alpha, lw=0, zorder=2, rasterized=True)
        set_cluster_labels(ax, ref)
        set_map_axes(ax)
        ax.set_title(
            f"{name} ({n:,} placed)", fontsize=9.5, color=SLATE, loc="left", fontweight="bold"
        )
    key = [f"{k}  {CLUSTER_NAMES[k]}" for k in range(12)]
    for col in range(2):
        fig.text(
            0.13 + 0.42 * col,
            0.075,
            "\n".join(key[col * 6 : (col + 1) * 6]),
            va="top",
            fontsize=9,
            fontweight="normal",
            linespacing=1.45,
        )
    ref_h = plt.Line2D(
        [], [], marker="o", ls="", color=GREY_REF, ms=5, label="reference units (2,174)"
    )
    pl_h = plt.Line2D([], [], marker="o", ls="", color=KELP, ms=5, label="placed company passages")
    fig.legend(
        handles=[ref_h, pl_h],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.115),
        ncol=2,
        frameon=False,
        fontsize=9,
    )
    fig.subplots_adjust(bottom=0.12)
    return set_save(fig, out, "fig2-3-presidential-map-company-passages")


def set_figure_by_speaker(ref: ReferenceMap, out: Path) -> SavedFigure:
    """Figure 2.3b: the reference map coloured by kind of document and by presidential term,
    two panels.
    Side effect: writes three files."""
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH_IN, 3.9), gridspec_kw={"wspace": 0.04})
    order = get_draw_order(len(ref.xy))
    panels = (
        (
            "Kind of document",
            ref.group,
            (("pres_speech", "Speech", KELP), ("pres_written", "Written", LICHEN)),
        ),
        ("Presidential term", ref.term, tuple((t, name, c) for (t, name), c in zip(TERMS, FOUR))),
    )
    for ax, (title, values, levels) in zip(axes, panels):
        colour = {v: c for v, _, c in levels}
        ax.scatter(
            ref.xy[order, 0],
            ref.xy[order, 1],
            s=5,
            c=[colour[v] for v in values[order]],
            lw=0,
            alpha=0.85,
            rasterized=True,
        )
        set_cluster_labels(ax, ref)
        set_map_axes(ax)
        ax.set_title(title, fontsize=9.5, color=SLATE, loc="left", fontweight="bold")
        counts = pd.Series(values).value_counts()
        handles = [
            plt.Line2D([], [], marker="o", ls="", color=c, ms=5.5, label=f"{name} ({counts[v]:,})")
            for v, name, c in levels
        ]
        ax.legend(
            handles=handles,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.02),
            ncol=2,
            frameon=False,
            fontsize=9,
            handletextpad=0.2,
            columnspacing=1.0,
        )
    return set_save(fig, out, "fig2-3b-presidential-map-by-speaker")


def set_figure_centring(maps: dict[str, pd.DataFrame], out: Path) -> SavedFigure:
    """Figure 2.A1: the first build's speech map before and after centring, one shared legend.
    Side effect: writes three files."""
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH_IN, 4.3), gridspec_kw={"wspace": 0.04})
    colour = {g: c for (g, _), c in zip(SPEECH_GROUPS, FOUR)}
    for ax, (name, title) in zip(
        axes, (("speech", "Before centring"), ("speech_centred", "After centring"))
    ):
        d = maps[name].iloc[get_draw_order(len(maps[name]))]
        ax.scatter(d.x, d.y, s=4, c=d.group.map(colour), lw=0, alpha=0.8, rasterized=True)
        set_map_axes(ax)
        ax.set_title(title, fontsize=9.5, color=SLATE, loc="left", fontweight="bold")
    handles = [
        plt.Line2D([], [], marker="o", ls="", color=colour[g], ms=5.5, label=f"{label} (800)")
        for g, label in SPEECH_GROUPS
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.02),
        ncol=2,  # two rows, so the legend is no wider than the two panels
        frameon=False,
        fontsize=9,
        handletextpad=0.2,
        columnspacing=1.0,
    )
    return set_save(fig, out, "fig2-a1-speech-map-before-after-centring")


def get_sha256(path: Path) -> str:
    """SHA-256 of a file. Reads the file only."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def get_commit() -> dict[str, object]:
    """The HEAD commit and whether the script differs from it. Runs git (read only)."""
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True, check=True
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "status", "--porcelain", "--", "scripts/run_chapter2_figures.py"],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    return {"code_commit": head, "script_differs_from_commit": bool(dirty)}


def main(argv: list[str] | None = None) -> None:
    """Check the inputs, draw every figure, write MANIFEST.json. Side effect: writes to --out."""
    ap = argparse.ArgumentParser(
        description="Draw the four figures of dissertation Chapter 2 from committed results."
    )
    ap.add_argument("--out", type=Path, default=OUT)
    out = ap.parse_args(argv).out
    set_style()
    rows, ref, placed, first = (
        get_between_set_means(BETWEEN_SET),
        get_reference_map(),
        get_placed_company(),
        get_first_build_maps(),
    )
    inputs = {
        "fig2-1-reap-pipeline": [],
        "fig2-2-between-set-agreement": list(BETWEEN_SET.values()),
        "fig2-3-presidential-map-company-passages": [
            MAP_POSITIONS,
            MAP_CLUSTERS,
            MAP_LABELS,
            PLACED,
            PLACED_POSITIONS,
        ],
        "fig2-3b-presidential-map-by-speaker": [MAP_POSITIONS, MAP_CLUSTERS, MAP_LABELS],
        "fig2-a1-speech-map-before-after-centring": [
            FIRST_BUILD / n / f
            for n in ("speech", "speech_centred")
            for f in ("layout.csv", "clusters.csv")
        ],
    }
    files = {
        "fig2-1-reap-pipeline": set_figure_pipeline(out),
        "fig2-2-between-set-agreement": set_figure_agreement(rows, out),
        "fig2-3-presidential-map-company-passages": set_figure_placed(ref, placed, out),
        "fig2-3b-presidential-map-by-speaker": set_figure_by_speaker(ref, out),
        "fig2-a1-speech-map-before-after-centring": set_figure_centring(first, out),
    }
    manifest = {
        "schema_version": "1.0",
        "script": "scripts/run_chapter2_figures.py",
        **get_commit(),
        "draw_order_seed": DRAW_ORDER_SEED,
        "figures": [
            {
                "stem": stem,
                **files[stem].model_dump(),
                "inputs": [
                    {"path": str(p.relative_to(REPO)), "sha256": get_sha256(p)}
                    for p in inputs[stem]
                ],
            }
            for stem in files
        ],
    }
    tmp = out / "MANIFEST.json.tmp"
    tmp.write_text(json.dumps(manifest, indent=1) + "\n")
    tmp.replace(out / "MANIFEST.json")
    print(f"wrote {sum(len(v.files) for v in files.values())} files and MANIFEST.json to {out}")


if __name__ == "__main__":
    main()
