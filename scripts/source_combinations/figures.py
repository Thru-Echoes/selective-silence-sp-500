"""Figures for the presidential-reference projection. EXPLORATORY.

Every figure is written as a PNG together with the CSV it was drawn from.
Colours follow a validated categorical order (blue, orange, aqua, yellow;
light surface #fcfcfb); line series also differ by dash pattern and carry
direct end labels, so identity never rests on colour alone. Heatmaps use a
single blue ramp for shares and a blue-grey-red diverging ramp for log2
enrichment.

Exports: ``SOURCE_STYLE``, ``set_line_figure``, ``set_occupancy_figure``,
``set_enrichment_figure``, ``set_map_figure``.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

SURFACE = "#fcfcfb"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SOURCE_STYLE = {
    "presidential spoken": ("#2a78d6", "-"),
    "presidential written": ("#eb6834", "--"),
    "calls": ("#1baf7a", "-."),
    "reports": ("#eda100", ":"),
    "presidential": ("#2a78d6", "-"),
    "calls: prepared remarks": ("#2a78d6", "-"),
    "calls: answers": ("#eb6834", "--"),
    "calls: analyst questions": ("#1baf7a", "-."),
}
INAUGURATIONS = {2017: "Trump 1", 2021: "Biden", 2025: "Trump 2"}
BLUES = LinearSegmentedColormap.from_list("blues", ["#f4f8fd", "#9ec5f4", "#3987e5", "#1c5cab", "#0d366b"])
DIVERGING = LinearSegmentedColormap.from_list("div", ["#1c5cab", "#86b6ef", "#f0efec", "#ef9a8f", "#b8302f"])


def _style(ax: plt.Axes) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def set_line_figure(df: pd.DataFrame, x: str, y: str, title: str, ylabel: str, out: Path) -> None:
    """Lines per source over years with inauguration markers. Side effect: writes PNG and CSV."""
    df.to_csv(out.with_suffix(".csv"), index=False)
    fig, ax = plt.subplots(figsize=(8, 4.2), facecolor=SURFACE)
    _style(ax)
    for source, g in df.groupby("source"):
        color, dash = SOURCE_STYLE.get(str(source), (INK2, "-"))
        g = g.sort_values(by=x)
        ax.plot(g[x], g[y], color=color, linestyle=dash, linewidth=2, marker="o", markersize=4, label=source)
        ax.annotate(str(source), (g[x].iloc[-1], g[y].iloc[-1]), xytext=(6, 0), textcoords="offset points",
                    fontsize=8.5, color=INK, va="center")
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + 0.12 * (hi - lo))
    for yr, name in INAUGURATIONS.items():
        ax.axvline(yr - 0.5, color=INK2, linewidth=0.8, linestyle=(0, (2, 3)))
        ax.text(yr - 0.45, ax.get_ylim()[1], name, fontsize=8, color=INK2, va="top")
    ax.set_title(title, fontsize=11, color=INK, loc="left")
    ax.set_ylabel(ylabel, fontsize=9, color=INK2)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.12),
              ncol=min(4, df["source"].nunique()))
    fig.tight_layout()
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def set_occupancy_figure(occ: pd.DataFrame, k: int, words: list[str], out: Path) -> None:
    """Small-multiple heatmaps: share of each source's passages per cluster and year. Side effect: files."""
    occ.to_csv(out.with_suffix(".csv"), index=False)
    sources = [s for s in SOURCE_STYLE if s in set(occ["source"])]
    fig, axes = plt.subplots(1, len(sources), figsize=(3.2 * len(sources) + 3, 0.28 * k + 2), facecolor=SURFACE,
                             sharey=True)
    axes = np.atleast_1d(axes)
    for ax, source in zip(axes, sources):
        sub = occ.loc[occ["source"] == source]
        wide = sub.pivot(index="cluster", columns="period", values="n").reindex(range(k), fill_value=0)
        share = wide / wide.sum(0).replace(0, np.nan)
        im = ax.imshow(share.to_numpy(), aspect="auto", cmap=BLUES, vmin=0, vmax=max(0.25, float(np.nanmax(share))))
        ax.set_xticks(range(len(share.columns)), [str(c)[2:] for c in share.columns], fontsize=7, color=INK2)
        ax.set_title(source, fontsize=10, color=INK, loc="left")
        for sp in ax.spines.values():
            sp.set_visible(False)
    axes[0].set_yticks(range(k), [f"{c}: {w[:38]}" for c, w in enumerate(words)], fontsize=7, color=INK)
    fig.colorbar(im, ax=axes, fraction=0.02, pad=0.01, label="share of the year's passages")
    fig.suptitle("Where each source falls on the presidential map, by year", fontsize=11, color=INK, x=0.01, ha="left")
    fig.savefig(out, dpi=200, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def set_enrichment_figure(enr: pd.DataFrame, words: list[str], out: Path) -> None:
    """Heatmap of log2 enrichment (probe share over reference share) per cluster. Side effect: files."""
    enr.to_csv(out.with_suffix(".csv"), index=False)
    wide = enr.pivot(index="cluster", columns="probe_set", values="log2_enrichment")
    lim = float(np.nanmax(np.abs(wide.to_numpy()))) or 1.0
    fig, ax = plt.subplots(figsize=(1.3 * wide.shape[1] + 4.5, 0.3 * len(wide) + 1.6), facecolor=SURFACE)
    im = ax.imshow(wide.to_numpy(), aspect="auto", cmap=DIVERGING, vmin=-lim, vmax=lim)
    for (i, j), v in np.ndenumerate(wide.to_numpy()):
        ax.text(j, i, f"{v:+.1f}", ha="center", va="center", fontsize=7, color=INK)
    ax.set_xticks(range(wide.shape[1]), list(wide.columns), fontsize=8, color=INK, rotation=20, ha="right")
    ax.set_yticks(range(len(wide)), [f"{c}: {words[c][:40]}" for c in wide.index], fontsize=7, color=INK)
    for sp in ax.spines.values():
        sp.set_visible(False)
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02, label="log2 (probe share / presidential share)")
    ax.set_title("Which presidential clusters corporate text over- and under-occupies", fontsize=11, color=INK, loc="left")
    fig.savefig(out, dpi=200, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def set_map_figure(xy_ref: np.ndarray, ref_labels: np.ndarray, probe_xy: dict[str, np.ndarray], out: Path) -> None:
    """Display map: reference in grey with cluster numbers, one panel per probe overlay. Side effect: files."""
    pd.DataFrame({"x": xy_ref[:, 0], "y": xy_ref[:, 1], "cluster": ref_labels}).to_csv(out.with_suffix(".csv"), index=False)
    names = list(probe_xy)
    fig, axes = plt.subplots(1, len(names), figsize=(4.2 * len(names), 4.4), facecolor=SURFACE)
    axes = np.atleast_1d(axes)
    for ax, name in zip(axes, names):
        ax.set_facecolor(SURFACE)
        ax.scatter(xy_ref[:, 0], xy_ref[:, 1], s=3, color="#c3c2b7", linewidths=0)
        color, _ = SOURCE_STYLE.get(name, ("#1baf7a", "-"))
        pts = probe_xy[name]
        ax.scatter(pts[:, 0], pts[:, 1], s=3, color=color, alpha=0.35, linewidths=0)
        for c in np.unique(ref_labels):
            cx, cy = xy_ref[ref_labels == c].mean(0)
            ax.text(cx, cy, str(c), fontsize=7, color=INK, ha="center", va="center",
                    bbox={"boxstyle": "round,pad=0.15", "fc": SURFACE, "ec": "none", "alpha": 0.8})
        ax.set_title(f"{name} on the presidential map", fontsize=10, color=INK, loc="left")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.text(0.01, 0.01, "Grey: presidential passages. Numbers: cluster centres. Layout is for display only.",
             fontsize=8, color=INK2)
    fig.savefig(out, dpi=200, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
