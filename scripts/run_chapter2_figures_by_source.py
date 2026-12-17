"""Draw the figures by source, term and year for the case study of US presidents and S&P 500
companies in dissertation Chapter 2.

Pictures only: every value drawn is read from a committed result file, and nothing is computed
beyond sums of committed values. No passage text is read or written. The style is that of
``run_chapter2_figures.py`` (the Chapter 1 look: Arial bold, dark green ink, no title inside the
image, text drawn at print size).

Figures (stem names under ``manuscript/figures/chapter2/``):
    fig2-5-environmental-share-by-year
        the share of passages about the environment by year, with its 95% interval, for
        presidential speech, presidential written documents, earnings calls and sustainability
        reports; the inaugurations of 20 January 2017, 2021 and 2025 are marked
    fig2-6-cluster-shares-by-term
        each cluster's share of the projected passages of a source in each presidential term,
        with its 95% interval, for earnings calls and for sustainability reports; the clusters
        that hold at least 5% of the projected passages of either source
    fig2-candidate-environmental-share-by-cluster-and-year
        a candidate, not asked for: the environmental share of all passages of earnings calls
        and of sustainability reports by year, split into the same clusters
    fig2-candidate-environmental-share-by-cluster-and-term
        the same split by presidential term, with the 95% interval of the whole share

Each is written as PNG (300 dpi), PDF (TrueType fonts embedded) and SVG (text kept as text), with
the values drawn in a CSV file of the same stem. ``MANIFEST_by_source.json`` records the script,
the code commit, and the SHA-256 of every input and of every values file.

Usage:
    python scripts/run_chapter2_figures_by_source.py [--out DIR]

Exports: get_yearly_shares, get_shown_clusters, get_term_shares, get_share_parts,
set_figure_yearly, set_figure_terms, set_figure_parts, set_figure_parts_by_term, main.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import get_chapter2_case3_by_source as bs  # noqa: E402
import run_chapter2_figures as cf  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "manuscript/figures/chapter2"
TABLES = bs.OUT
YEARLY = bs.BY_PART_YEAR
COVERAGE = TABLES / "coverage.json"
BY_SOURCE = TABLES / "cluster_shares_by_source.csv"
BY_TERM = TABLES / "cluster_shares_by_term.csv"
PARTS_BY_YEAR = TABLES / "environmental_share_by_cluster_and_year.csv"
PARTS_BY_TERM = TABLES / "environmental_share_by_cluster_and_term.csv"
STEMS = (
    "fig2-5-environmental-share-by-year",
    "fig2-6-cluster-shares-by-term",
    "fig2-candidate-environmental-share-by-cluster-and-year",
    "fig2-candidate-environmental-share-by-cluster-and-term",
)

MIN_SHARE = 0.05  # a cluster is drawn when it holds this share of either source's passages
PANELS = (
    ("pres_speech", "Presidential speech"),
    ("pres_written", "Presidential written documents"),
    ("calls", "Earnings calls"),
    ("reports", "Sustainability reports, by the year covered"),
)
YEARS = {"pres_speech": (2013, 2026), "pres_written": (2013, 2026), "calls": (2013, 2026)}
YEARS["reports"] = (2015, 2025)
SOURCES = (("calls", "Earnings calls"), ("reports", "Sustainability reports"))
TERM_NAMES = dict(cf.TERMS)  # short names, as in the figure of the presidential map
# 20 January sits 19 days into the year; a year's point is drawn at the year's number.
INAUGURATIONS = tuple(y - 0.5 + 19 / 365 for y in (2017, 2021, 2025))
SHORT = {
    0: "Clean-energy investment and jobs",
    1: "Unscripted talk on the environment",
    2: "Climate change as a global problem",
    4: "Conservation and public lands",
    5: "Executive-order and regulatory language",
}
# One colour and one marker per cluster, kept apart for colour-blind readers and in grey print.
STYLE = {
    2: (cf.KELP, "o"),
    0: ("#0072B2", "s"),
    1: (cf.LICHEN, "^"),
    5: ("#CC79A7", "D"),
    4: (cf.SLATE, "v"),
}
ORDER = (2, 0, 1, 5, 4)  # drawing and key order: largest share of call passages first
TINT = "#C7E2DB"  # light green of the interval band
OTHER, REST = "#CDD5D2", "#EEF2F0"
OTHER_NAME = "the seven other clusters"
REST_NAME = "environmental, not projected"


def get_yearly_shares(path: Path = YEARLY, coverage: Path = COVERAGE) -> pd.DataFrame:
    """The environmental share by source and year with its interval, and whether the year is a
    part year for the source.

    Output columns: part, year, share, lo95, hi95, passages, documents, part_year, last_date.
    Raises ValueError unless every source has every year of its range once and each share lies
    in its interval. Reads two committed files."""
    d = pd.read_csv(path)
    d = pd.DataFrame(d[d["measure"].eq("environmental").to_numpy()]).drop(columns="measure")
    cover = json.loads(coverage.read_text())
    frames = []
    for part, _ in PANELS:
        first, last = YEARS[part]
        rows = pd.DataFrame(d[d["part"].eq(part).to_numpy()]).sort_values("year")
        if rows["year"].tolist() != list(range(first, last + 1)):
            raise ValueError(f"{part}: years {rows['year'].tolist()} are not {first} to {last}")
        if cover[part]["last_year"] != last:
            raise ValueError(f"{part}: coverage.json ends in {cover[part]['last_year']}")
        last_date = str(cover[part].get("last_date", ""))
        partial = bool(last_date) and last_date < f"{last}-12-01"
        frames.append(
            rows.assign(
                part_year=[partial and int(y) == last for y in rows["year"].tolist()],
                last_date=last_date,
            )
        )
    out = pd.concat(frames, ignore_index=True)
    share, low, high = (out[c].to_numpy(float) for c in ("share", "lo95", "hi95"))
    if not bool(((low <= share) & (share <= high)).all()):
        raise ValueError("a yearly share lies outside its interval")
    return out


def get_shown_clusters(path: Path = BY_SOURCE) -> list[int]:
    """Clusters that hold at least ``MIN_SHARE`` of the projected passages of earnings calls or
    of sustainability reports, in drawing order. Raises ValueError if one has no name or style.
    Reads one committed file."""
    t = pd.read_csv(path)
    t = pd.DataFrame(t[np.isin(t["source"].to_numpy().astype(str), [s for s, _ in SOURCES])])
    large = sorted({int(c) for c, s in zip(t["cluster"], t["share"]) if float(s) >= MIN_SHARE})
    if set(large) != set(ORDER):
        raise ValueError(f"clusters above the cutoff {large} differ from those with a style")
    return [c for c in ORDER if c in large]


def get_term_shares(shown: list[int], path: Path = BY_TERM) -> pd.DataFrame:
    """Rows of the term table for the shown clusters, with the short cluster name. Raises
    ValueError unless each source, term and shown cluster has one row. Reads one file."""
    t = pd.read_csv(path)
    t = pd.DataFrame(t[np.isin(t["cluster"].to_numpy(), shown)]).reset_index(drop=True)
    if len(t) != len(SOURCES) * len(bs.TERMS) * len(shown):
        raise ValueError("the term table does not hold one row per source, term and cluster")
    return t.assign(name=[SHORT[int(c)] for c in t["cluster"].tolist()])


def get_share_parts(shown: list[int], path: Path = PARTS_BY_YEAR, by: str = "year") -> pd.DataFrame:
    """The environmental share of all passages by source and year (or term, with ``by``) in
    parts: one per shown cluster, the other clusters together, and the environmental passages not
    projected.

    Output columns: source, the ``by`` column, part, share, environmental, and the ends of the
    95% interval of the environmental share (lo95, hi95). Raises ValueError unless the parts of a
    cell add up to its environmental share within the files' rounding. Reads one file."""
    t = pd.read_csv(path)
    share: dict[tuple[str, Any], dict[str, float]] = {}
    ends: dict[tuple[str, Any], tuple[float, float]] = {}
    for r in t.to_dict("records"):
        key = (str(r["source"]), int(r[by]) if by == "year" else str(r[by]))
        share.setdefault(key, {})[str(r["measure"])] = float(r["share"])
        if r["measure"] == "environmental":
            ends[key] = (float(r["lo95"]), float(r["hi95"]))
    rows = []
    for (source, when), cell in share.items():
        parts = {SHORT[c]: cell[f"cluster_{c}"] for c in shown}
        parts[OTHER_NAME] = sum(cell[f"cluster_{c}"] for c in range(bs.K) if c not in shown)
        parts[REST_NAME] = sum(cell[m] for m in bs.NOT_PROJECTED)
        if abs(sum(parts.values()) - cell["environmental"]) > 1e-4:
            raise ValueError(f"{source} {when}: the parts do not add up to the environmental share")
        for name, value in parts.items():
            rows.append(
                {
                    "source": source,
                    by: when,
                    "part": name,
                    "share": value,
                    "environmental": cell["environmental"],
                    "lo95": ends[(source, when)][0],
                    "hi95": ends[(source, when)][1],
                }
            )
    return pd.DataFrame(rows)


def _percent_ticks(ax: Any, top: float, step: float) -> None:
    ticks = np.arange(0, top + step / 2, step)
    ax.set_ylim(0, top)
    ax.set_yticks(ticks, ["0"] + [f"{t:g}%" for t in ticks[1:]], fontsize=9)
    ax.grid(axis="y", color=cf.GRID, lw=1)
    ax.set_axisbelow(True)


def _inauguration_lines(ax: Any) -> None:
    for x in INAUGURATIONS:
        ax.axvline(x, color=cf.SLATE, lw=0.9, ls=(0, (3, 2)), zorder=1)


def _term_names(ax: Any, first: float, last: float, y: float) -> None:
    """Short term names above an axis, each centred between the lines that bound the term."""
    edges = [first, *INAUGURATIONS, last]
    for (_, name), a, b in zip(cf.TERMS, edges[:-1], edges[1:]):
        ax.text(
            (a + b) / 2,
            y,
            name,
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=9,
            color=cf.SLATE,
        )


def set_figure_yearly(rows: pd.DataFrame, out: Path, stem: str = STEMS[0]) -> cf.SavedFigure:
    """The environmental share by year, one panel per source, each on its own vertical scale.
    Side effect: writes three image files."""
    tops = {"pres_speech": (20, 10), "pres_written": (45, 15), "calls": (8, 4), "reports": (60, 30)}
    fig, axes = plt.subplots(
        len(PANELS), 1, figsize=(cf.WIDTH_IN, 6.3), sharex=True, gridspec_kw={"hspace": 0.5}
    )
    for ax, (part, title) in zip(axes, PANELS):
        d = pd.DataFrame(rows[rows["part"].eq(part).to_numpy()])
        x = d["year"].to_numpy(float)
        y, low, high = (100 * d[c].to_numpy(float) for c in ("share", "lo95", "hi95"))
        partial = d["part_year"].to_numpy(bool)
        top, step = tops[part]
        if high.max() > top:
            raise ValueError(f"{part}: an interval reaches {high.max():.1f}%, above the axis")
        ax.fill_between(x, low, high, color=TINT, lw=0, zorder=2)
        ax.plot(x, y, color=cf.KELP, lw=1.6, zorder=3)
        ax.plot(x[~partial], y[~partial], "o", color=cf.KELP, ms=4.5, zorder=4)
        ax.plot(x[partial], y[partial], "o", mfc="white", mec=cf.KELP, mew=1.4, ms=4.5, zorder=4)
        _inauguration_lines(ax)
        _percent_ticks(ax, top, step)
        ax.set_title(title, fontsize=9.5, color=cf.SLATE, loc="left", fontweight="bold", pad=4)
        ax.tick_params(axis="x", length=3)
    axes[0].set_xlim(2012.5, 2026.5)
    axes[-1].set_xticks(range(2013, 2027), [str(y) for y in range(2013, 2027)], fontsize=9)
    _term_names(axes[0], 2012.5, 2026.5, 1.22)
    fig.supylabel(
        "Share of passages about the environment",
        fontsize=9,
        color=cf.SLATE,
        fontweight="normal",
        x=0.035,
    )
    key = [
        plt.Line2D([], [], color=cf.KELP, lw=1.6, marker="o", ms=4.5, label="share in the year"),
        Patch(color=TINT, label="95% interval"),
        plt.Line2D(
            [], [], ls="", marker="o", mfc="white", mec=cf.KELP, mew=1.4, ms=4.5, label="part year"
        ),
        plt.Line2D(
            [], [], color=cf.SLATE, lw=0.9, ls=(0, (3, 2)), label="inauguration, 20 January"
        ),
    ]
    fig.legend(
        handles=key,
        loc="upper center",
        bbox_to_anchor=(0.52, 0.065),
        ncol=4,
        frameon=False,
        fontsize=9,
        handlelength=1.8,
        columnspacing=1.4,
    )
    return cf.set_save(fig, out, stem)


def set_figure_terms(rows: pd.DataFrame, out: Path, stem: str = STEMS[1]) -> cf.SavedFigure:
    """Cluster shares by presidential term, one panel per source, one line per shown cluster with
    its 95% interval. Side effect: writes three image files."""
    shown = [c for c in ORDER if c in set(rows["cluster"].tolist())]
    fig, axes = plt.subplots(
        1, len(SOURCES), figsize=(cf.WIDTH_IN, 3.5), sharey=True, gridspec_kw={"wspace": 0.07}
    )
    for ax, (source, title) in zip(axes, SOURCES):
        for j, c in enumerate(shown):
            d = pd.DataFrame(
                rows[(rows["source"].eq(source) & rows["cluster"].eq(c)).to_numpy()]
            ).set_index("term")
            d = d.loc[bs.TERMS]
            y, low, high = (
                100 * d[k].to_numpy(float) for k in ("share", "share_low", "share_high")
            )
            x = np.arange(len(bs.TERMS)) + (j - (len(shown) - 1) / 2) * 0.075
            colour, marker = STYLE[c]
            ax.plot(x, y, color=colour, lw=1.5, zorder=3)
            ax.vlines(x, low, high, color=colour, lw=1.1, zorder=3)
            ax.plot(x, y, marker, color=colour, ms=5, zorder=4)
        ax.set_xticks(range(len(bs.TERMS)), [TERM_NAMES[t] for t in bs.TERMS], fontsize=9)
        ax.set_xlim(-0.45, len(bs.TERMS) - 0.55)
        ax.tick_params(axis="x", length=0)
        _percent_ticks(ax, 60, 20)
        ax.set_title(title, fontsize=9.5, color=cf.SLATE, loc="left", fontweight="bold", pad=6)
    axes[0].set_ylabel(
        "Share of the source's projected passages\nin the term",
        fontsize=9,
        color=cf.SLATE,
        fontweight="normal",
    )
    key = [
        plt.Line2D([], [], color=STYLE[c][0], marker=STYLE[c][1], ms=5, lw=1.5, label=SHORT[c])
        for c in shown
    ]
    fig.legend(
        handles=key,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.01),
        ncol=2,
        frameon=False,
        fontsize=9,
        columnspacing=1.6,
    )
    return cf.set_save(fig, out, stem)


def set_figure_parts(
    parts: pd.DataFrame, yearly: pd.DataFrame, out: Path, stem: str = STEMS[2]
) -> cf.SavedFigure:
    """The environmental share of all passages by year for earnings calls and for sustainability
    reports, stacked by cluster. A part year is drawn paler. Side effect: writes three files."""
    shown = [c for c in ORDER if SHORT[c] in set(parts["part"].tolist())]
    names = [SHORT[c] for c in shown] + [OTHER_NAME, REST_NAME]
    colours = [STYLE[c][0] for c in shown] + [OTHER, REST]
    tops = {"calls": (6, 2), "reports": (60, 20)}
    fig, axes = plt.subplots(
        len(SOURCES), 1, figsize=(cf.WIDTH_IN, 5.0), sharex=True, gridspec_kw={"hspace": 0.32}
    )
    titles = dict(PANELS)
    for ax, (source, _) in zip(axes, SOURCES):
        title = titles[source]
        d = pd.DataFrame(parts[parts["source"].eq(source).to_numpy()])
        part_year = {
            int(y)
            for y, p, s in zip(yearly["year"], yearly["part_year"], yearly["part"])
            if bool(p) and s == source
        }
        years = sorted({int(y) for y in d["year"].tolist()})
        bottom = np.zeros(len(years))
        for name, colour in zip(names, colours):
            one = pd.DataFrame(d[d["part"].eq(name).to_numpy()]).set_index("year")
            value = 100 * one.loc[years, "share"].to_numpy(float)
            bars = ax.bar(
                years,
                value,
                0.78,
                bottom=bottom,
                color=colour,
                edgecolor="white" if name != REST_NAME else cf.GREY_MARK,
                lw=0.6,
                zorder=3,
            )
            for bar, year in zip(bars, years):
                if year in part_year:
                    bar.set_alpha(0.5)
            bottom += value
        top, step = tops[source]
        if bottom.max() > top:
            raise ValueError(f"{source}: a bar reaches {bottom.max():.1f}%, above the axis")
        _inauguration_lines(ax)
        _percent_ticks(ax, top, step)
        ax.set_title(title, fontsize=9.5, color=cf.SLATE, loc="left", fontweight="bold", pad=4)
        ax.tick_params(axis="x", length=0)
    axes[0].set_xlim(2012.4, 2026.6)
    axes[-1].set_xticks(range(2013, 2027), [str(y) for y in range(2013, 2027)], fontsize=9)
    _term_names(axes[0], 2012.4, 2026.6, 1.14)
    fig.supylabel(
        "Share of all passages of the source",
        fontsize=9,
        color=cf.SLATE,
        fontweight="normal",
        x=0.035,
    )
    key: list[Any] = [
        Patch(fc=c, ec=cf.GREY_MARK if n == REST_NAME else "white", lw=0.6, label=n)
        for n, c in zip(names, colours)
    ]
    key.append(Patch(fc=STYLE[shown[0]][0], ec="white", alpha=0.5, label="part year, drawn paler"))
    key.append(
        plt.Line2D([], [], color=cf.SLATE, lw=0.9, ls=(0, (3, 2)), label="inauguration, 20 January")
    )
    fig.legend(
        handles=key,
        loc="upper center",
        bbox_to_anchor=(0.52, 0.05),
        ncol=2,
        frameon=False,
        fontsize=9,
        columnspacing=1.6,
    )
    return cf.set_save(fig, out, stem)


def set_figure_parts_by_term(
    parts: pd.DataFrame, out: Path, stem: str = STEMS[3]
) -> cf.SavedFigure:
    """The environmental share of all passages by presidential term for earnings calls and for
    sustainability reports, stacked by cluster, with the 95% interval of the whole share drawn
    over each bar. Side effect: writes three image files."""
    shown = [c for c in ORDER if SHORT[c] in set(parts["part"].tolist())]
    names = [SHORT[c] for c in shown] + [OTHER_NAME, REST_NAME]
    colours = [STYLE[c][0] for c in shown] + [OTHER, REST]
    tops = {"calls": (5, 1), "reports": (60, 20)}
    fig, axes = plt.subplots(
        1, len(SOURCES), figsize=(cf.WIDTH_IN, 3.6), gridspec_kw={"wspace": 0.22}
    )
    x = np.arange(len(bs.TERMS))
    for ax, (source, title) in zip(axes, SOURCES):
        d = pd.DataFrame(parts[parts["source"].eq(source).to_numpy()])
        bottom = np.zeros(len(bs.TERMS))
        for name, colour in zip(names, colours):
            one = pd.DataFrame(d[d["part"].eq(name).to_numpy()]).set_index("term")
            value = 100 * one.loc[bs.TERMS, "share"].to_numpy(float)
            ax.bar(
                x,
                value,
                0.62,
                bottom=bottom,
                color=colour,
                edgecolor="white" if name != REST_NAME else cf.GREY_MARK,
                lw=0.6,
                zorder=3,
            )
            bottom += value
        whole = pd.DataFrame(d.drop_duplicates("term")).set_index("term").loc[bs.TERMS]
        low, high = (100 * whole[c].to_numpy(float) for c in ("lo95", "hi95"))
        top, step = tops[source]
        if high.max() > top:
            raise ValueError(f"{source}: an interval reaches {high.max():.1f}%, above the axis")
        ax.vlines(x, low, high, color=cf.INK, lw=1.2, zorder=5)
        ax.hlines(
            [*low, *high],
            [*x - 0.07, *x - 0.07],
            [*x + 0.07, *x + 0.07],
            color=cf.INK,
            lw=1.2,
            zorder=5,
        )
        _percent_ticks(ax, top, step)
        ax.set_xticks(x, [TERM_NAMES[t] for t in bs.TERMS], fontsize=9)
        ax.set_xlim(-0.55, len(bs.TERMS) - 0.45)
        ax.tick_params(axis="x", length=0)
        ax.set_title(title, fontsize=9.5, color=cf.SLATE, loc="left", fontweight="bold", pad=6)
    axes[0].set_ylabel(
        "Share of all passages of the source\nin the term",
        fontsize=9,
        color=cf.SLATE,
        fontweight="normal",
    )
    key: list[Any] = [
        Patch(fc=c, ec=cf.GREY_MARK if n == REST_NAME else "white", lw=0.6, label=n)
        for n, c in zip(names, colours)
    ]
    key.append(plt.Line2D([], [], color=cf.INK, lw=1.2, label="95% interval of the whole share"))
    fig.legend(
        handles=key,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.02),
        ncol=2,
        frameon=False,
        fontsize=9,
        columnspacing=1.6,
    )
    return cf.set_save(fig, out, stem)


def _write_values(frame: pd.DataFrame, out: Path, stem: str) -> Path:
    """The values a figure draws, beside it. Side effect: writes one CSV file atomically."""
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / f"{stem}.csv.tmp"
    frame.to_csv(tmp, index=False)
    tmp.replace(out / f"{stem}.csv")
    return out / f"{stem}.csv"


def get_commit() -> dict[str, object]:
    """The HEAD commit and whether this script differs from it. Runs git (read only)."""
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True, check=True
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "status", "--porcelain", "--", "scripts/run_chapter2_figures_by_source.py"],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    return {"code_commit": head, "script_differs_from_commit": bool(dirty)}


def main(argv: list[str] | None = None) -> None:
    """Check the inputs, draw the figures, write their values and the manifest. Side effect:
    writes to --out."""
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--out", type=Path, default=OUT)
    out = ap.parse_args(argv).out
    cf.set_style()
    yearly = get_yearly_shares()
    shown = get_shown_clusters()
    terms = get_term_shares(shown)
    parts = get_share_parts(shown)
    parts_by_term = get_share_parts(shown, PARTS_BY_TERM, "term")
    saved = {
        STEMS[0]: (set_figure_yearly(yearly, out), yearly, [YEARLY, COVERAGE]),
        STEMS[1]: (set_figure_terms(terms, out), terms, [BY_TERM, BY_SOURCE]),
        STEMS[2]: (
            set_figure_parts(parts, yearly, out),
            parts,
            [PARTS_BY_YEAR, BY_SOURCE, YEARLY, COVERAGE],
        ),
        STEMS[3]: (
            set_figure_parts_by_term(parts_by_term, out),
            parts_by_term,
            [PARTS_BY_TERM, BY_SOURCE],
        ),
    }
    figures = []
    for stem, (figure, values, inputs) in saved.items():
        values_path = _write_values(values, out, stem)
        figures.append(
            {
                "stem": stem,
                **figure.model_dump(),
                "values": {"path": values_path.name, "sha256": cf.get_sha256(values_path)},
                "inputs": [
                    {"path": str(p.relative_to(REPO)), "sha256": cf.get_sha256(p)} for p in inputs
                ],
            }
        )
    manifest = {
        "schema_version": "1.0",
        "script": "scripts/run_chapter2_figures_by_source.py",
        **get_commit(),
        "clusters_drawn": shown,
        "cluster_cutoff": f"at least {MIN_SHARE:.0%} of the projected passages of either source",
        "figures": figures,
    }
    tmp = out / "MANIFEST_by_source.json.tmp"
    tmp.write_text(json.dumps(manifest, indent=1) + "\n")
    tmp.replace(out / "MANIFEST_by_source.json")
    print(f"wrote {len(saved)} figures, their values and MANIFEST_by_source.json to {out}")


if __name__ == "__main__":
    main()
