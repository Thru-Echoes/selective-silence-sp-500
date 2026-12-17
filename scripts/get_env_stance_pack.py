"""Review pack of the stance charts: PNG figures and one PDF with plain-language notes.

Reads the committed stance estimates (``scripts/get_env_stance.py``) and the committed estimates
of the tranche (for the number of documents per source and year), and the notes in
``stance/NOTES.md``. Writes ``stance/figures/*.png`` and ``stance/stance_review.pdf``. A year
cell is drawn only when it has at least ``MIN_DOCS_YEAR`` documents, the rule of the status page,
and a within-label share or net direction only when the label has at least ``MIN_LABELLED``
passages in the cell.

Usage: python scripts/get_env_stance_pack.py [--tranche floor]
Exports: ``set_figures``, ``set_pdf``, ``main``.
"""

from __future__ import annotations

import argparse
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
MIN_DOCS_YEAR = 20  # as on the status page
MIN_LABELLED = 20  # labelled passages a cell needs before its within-label shares are drawn
PARTS = {"pres_speech": "Presidential speech", "pres_written": "Presidential written", "calls": "Earnings calls", "reports": "Company reports"}
PART_COLOURS = {"calls": "#2a78d6", "pres_speech": "#eb6834", "pres_written": "#1baf7a", "reports": "#eda100"}  # validated categorical slots 1-4
TERMS = {"obama": "Obama II", "trump_1": "Trump I", "biden": "Biden", "trump_2": "Trump II"}
STANCE_NAMES = {"pro_environmental": "Pro-environmental", "neutral": "Neutral",
                "non_environmental_framing": "Non-environmental framing", "anti_environmental": "Anti-environmental"}
STANCE_COLOURS = {"pro_environmental": "#2a78d6", "neutral": "#d6d4ce", "non_environmental_framing": "#ec835a",
                  "anti_environmental": "#b3261e"}  # diverging: blue pole, grey midpoint, red arm (validated)
LABEL_NAMES = {"environmental": "Environmental", "climate": "Climate", "energy": "Energy", "energy_only": "Energy only",
               "sub_air": "Air", "sub_water": "Water", "sub_waste_toxics_cleanup": "Waste, toxics, cleanup",
               "sub_land_nature": "Land and nature", "sub_environmental_justice": "Environmental justice",
               "sub_regulation_compliance": "Regulation and compliance", "sub_sustainability_esg": "Sustainability and ESG"}
INK, MUTED, GRID = "#2b2b29", "#6b6a66", "#e6e5e1"


def _style(ax: "plt.Axes", title: str, pad: float = 6) -> None:
    ax.set_title(title, fontsize=10, color=INK, loc="left", pad=pad)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bdbcb6")
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _legend(fig: "plt.Figure", keys: list[str], names: dict[str, str], colours: dict[str, str]) -> None:
    handles = [plt.Rectangle((0, 0), 1, 1, color=colours[k]) for k in keys]
    fig.legend(handles, [names[k] for k in keys], loc="lower center", ncol=len(keys), frameon=False, fontsize=8.5)


def _stacked(ax: "plt.Axes", x: list[str], parts: dict[str, np.ndarray], percent: bool) -> None:
    bottom = np.zeros(len(x))
    for st in STANCE_COLOURS:
        v = np.nan_to_num(parts[st]) * 100
        ax.bar(x, v, bottom=bottom, color=STANCE_COLOURS[st], width=0.62, edgecolor="white", linewidth=1.5)
        bottom += v
    ax.set_ylabel("% of the label's passages" if percent else "% of all passages", fontsize=8, color=MUTED)


def set_figures(term: pd.DataFrame, year: pd.DataFrame, docs_year: pd.DataFrame, out: Path) -> list[tuple[Path, str]]:
    """Draw the figures. Side effect: writes PNGs under ``out``. Output: (path, caption) pairs, in
    the order the PDF shows them."""
    out.mkdir(parents=True, exist_ok=True)
    made: list[tuple[Path, str]] = []

    def pick(df: pd.DataFrame, lab: str, version: str) -> pd.DataFrame:
        return pd.DataFrame(df.loc[(df["label"] == lab) & (df["version"] == version)])

    def save(fig: "plt.Figure", name: str, caption: str) -> None:
        path = out / f"{name}.png"
        fig.savefig(path, dpi=160)
        plt.close(fig)
        made.append((path, caption))

    for lab, n in (("environmental", 1), ("climate", 2), ("energy", 3)):
        for version, percent in (("share_all", False), ("within_label", True)):
            d = pick(term, lab, version)
            fig, axes = plt.subplots(1, 4, figsize=(12, 3.6))
            for ax, part in zip(axes, PARTS):
                sub = d.loc[d["part"] == part]
                parts = {st: np.array([float(sub.loc[(sub["term"] == t) & (sub["stance"] == st), "share"].iloc[0]) for t in TERMS]) for st in STANCE_COLOURS}
                _stacked(ax, list(TERMS.values()), parts, percent)
                _style(ax, PARTS[part], pad=16 if percent else 6)
                if percent:
                    ax.set_ylim(0, 100)
                    for i, t in enumerate(TERMS):
                        k = int(sub.loc[sub["term"] == t, "labelled_passages"].iloc[0])
                        ax.text(i, 101, f"n={k:,}", ha="center", fontsize=7, color=MUTED)
            what = "share of all passages, split by stance" if version == "share_all" else "mix of stances within the label"
            fig.suptitle(f"{LABEL_NAMES[lab]} statements by presidential term: {what}", fontsize=11, color=INK, x=0.01, ha="left")
            _legend(fig, list(STANCE_COLOURS), STANCE_NAMES, STANCE_COLOURS)
            fig.tight_layout(rect=(0, 0.08, 1, 0.93))
            name = f"{n}{'a' if version == 'share_all' else 'b'}_{lab}_{version}_by_term"
            cap = (f"Bar height is the {LABEL_NAMES[lab].lower()} share of all passages; colours split it by stance. Each panel has its own scale."
                   if version == "share_all" else
                   f"Each bar is 100% of the {LABEL_NAMES[lab].lower()} passages of that source and term; n above each bar is the number coded.")
            save(fig, name, cap)

    d = pd.DataFrame(term.loc[(term["version"] == "net") & term["label"].isin(["environmental", "climate", "energy"])])
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    for ax, lab in zip(axes, ("environmental", "climate", "energy")):
        for part in PARTS:
            sub = d.loc[(d["label"] == lab) & (d["part"] == part)].set_index("term").loc[list(TERMS)]
            ok = sub["labelled_passages"].to_numpy() >= MIN_LABELLED
            x = np.arange(len(TERMS))
            y, lo, hi = sub["share"].to_numpy(float), sub["lo95"].to_numpy(float), sub["hi95"].to_numpy(float)
            ax.fill_between(x[ok], lo[ok], hi[ok], color=PART_COLOURS[part], alpha=0.12, linewidth=0)
            ax.plot(x[ok], y[ok], color=PART_COLOURS[part], linewidth=2, marker="o", markersize=5)
        ax.axhline(0, color=MUTED, linewidth=0.8)
        ax.set_xticks(np.arange(len(TERMS)), list(TERMS.values()))
        ax.set_ylim(-1, 1)
        _style(ax, LABEL_NAMES[lab])
    axes[0].set_ylabel("pro minus anti minus framing", fontsize=8, color=MUTED)
    fig.suptitle("Net direction within each label by presidential term (1: all pro-environmental; -1: all anti-environmental or framing)", fontsize=11, color=INK, x=0.01, ha="left")
    _legend(fig, list(PARTS), PARTS, PART_COLOURS)
    fig.tight_layout(rect=(0, 0.08, 1, 0.93))
    save(fig, "4_net_direction_by_term", "Shaded bands are 95% intervals from the document bootstrap. A point is drawn only with at least 20 labelled passages.")

    years = sorted(year["year"].unique())
    for lab, n in (("environmental", 5), ("climate", 6)):
        d = pick(year, lab, "within_label")
        fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True)
        for ax, part in zip(axes, PARTS):
            sub = d.loc[d["part"] == part]
            enough_docs = set(docs_year.loc[(docs_year["part"] == part) & (docs_year["documents"] >= MIN_DOCS_YEAR), "year"])
            parts: dict[str, np.ndarray] = {}
            for st in STANCE_COLOURS:
                vals = []
                for yr in years:
                    row = sub.loc[(sub["year"] == yr) & (sub["stance"] == st)]
                    good = len(row) and yr in enough_docs and int(row["labelled_passages"].iloc[0]) >= MIN_LABELLED
                    vals.append(float(row["share"].iloc[0]) if good else np.nan)
                parts[st] = np.array(vals)
            _stacked(ax, [str(y) for y in years], parts, True)
            ax.set_ylim(0, 100)
            _style(ax, PARTS[part])
            for i, yr in enumerate(years):
                if np.isnan(parts["neutral"][i]):
                    ax.text(i, 50, "too few", ha="center", va="center", fontsize=7, color=MUTED, rotation=90)
        fig.suptitle(f"{LABEL_NAMES[lab]} statements by year: mix of stances within the label", fontsize=11, color=INK, x=0.01, ha="left")
        _legend(fig, list(STANCE_COLOURS), STANCE_NAMES, STANCE_COLOURS)
        fig.tight_layout(rect=(0, 0.04, 1, 0.96))
        save(fig, f"{n}_{lab}_within_label_by_year",
             f"Each bar is 100% of the {LABEL_NAMES[lab].lower()} passages of that source and year. 'Too few': under 20 documents or under 20 labelled passages.")

    d = pd.DataFrame(year.loc[(year["version"] == "net") & year["label"].isin(["environmental", "climate"])])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, lab in zip(axes, ("environmental", "climate")):
        for part in PARTS:
            enough_docs = set(docs_year.loc[(docs_year["part"] == part) & (docs_year["documents"] >= MIN_DOCS_YEAR), "year"])
            sub = d.loc[(d["label"] == lab) & (d["part"] == part)].set_index("year").reindex(years)
            ok = np.array([(yr in enough_docs) and (sub.loc[yr, "labelled_passages"] >= MIN_LABELLED) for yr in years])
            x = np.array(years)
            gap = np.where(ok, 1.0, np.nan)  # lines break at years left out
            ax.fill_between(x, sub["lo95"].to_numpy(float) * gap, sub["hi95"].to_numpy(float) * gap, color=PART_COLOURS[part], alpha=0.12, linewidth=0)
            ax.plot(x, sub["share"].to_numpy(float) * gap, color=PART_COLOURS[part], linewidth=2, marker="o", markersize=4)
        for yr in (2017, 2021, 2025):
            ax.axvline(yr - 0.5, color="#bdbcb6", linewidth=0.8, linestyle="--")
        ax.axhline(0, color=MUTED, linewidth=0.8)
        ax.set_ylim(-1, 1)
        _style(ax, LABEL_NAMES[lab])
    axes[0].set_ylabel("pro minus anti minus framing", fontsize=8, color=MUTED)
    fig.suptitle("Net direction by year (dashed lines: changes of administration)", fontsize=11, color=INK, x=0.01, ha="left")
    _legend(fig, list(PARTS), PARTS, PART_COLOURS)
    fig.tight_layout(rect=(0, 0.08, 1, 0.93))
    save(fig, "7_net_direction_by_year", "Bands are 95% intervals. A year is drawn only with at least 20 documents and 20 labelled passages.")

    subs = [k for k in LABEL_NAMES if k.startswith("sub_")] + ["climate"]
    d = pick(term, "environmental", "net")
    cols = [(p, t) for p in PARTS for t in TERMS]
    grid = np.full((len(subs), len(cols)), np.nan)
    ns = np.zeros((len(subs), len(cols)), dtype=int)
    for i, lab in enumerate(subs):
        sub = term.loc[(term["label"] == lab) & (term["version"] == "net")]
        for j, (p, t) in enumerate(cols):
            row = sub.loc[(sub["part"] == p) & (sub["term"] == t)]
            ns[i, j] = int(row["labelled_passages"].iloc[0])
            if ns[i, j] >= MIN_LABELLED:
                grid[i, j] = float(row["share"].iloc[0])
    fig, ax = plt.subplots(figsize=(12, 4.6))
    cmap = LinearSegmentedColormap.from_list("div", ["#b3261e", "#f0efec", "#2a78d6"])
    cmap.set_bad("#ffffff")
    ax.imshow(np.ma.masked_invalid(grid), cmap=cmap, vmin=-1, vmax=1, aspect="auto")
    for i in range(len(subs)):
        for j in range(len(cols)):
            txt = f"{grid[i, j]:+.2f}" if np.isfinite(grid[i, j]) else ("" if ns[i, j] == 0 else f"n={ns[i, j]}")
            ax.text(j, i, txt, ha="center", va="center", fontsize=7, color=INK if np.isfinite(grid[i, j]) else MUTED)
    ax.set_yticks(range(len(subs)), [LABEL_NAMES[s] for s in subs], fontsize=8)
    ax.set_xticks(range(len(cols)), [f"{TERMS[t]}" for _, t in cols], fontsize=7, rotation=90)
    for k, p in enumerate(PARTS):
        ax.text(k * 4 + 1.5, -0.9, PARTS[p], ha="center", fontsize=8.5, color=INK)
        if k:
            ax.axvline(k * 4 - 0.5, color="white", linewidth=3)
    ax.set_title("Net direction within each subtopic by source and term (blue = pro-environmental, red = anti or framing)",
                 fontsize=10.5, color=INK, loc="left", pad=22)
    fig.tight_layout()
    save(fig, "8_net_direction_by_subtopic", "Cells with fewer than 20 labelled passages show only their count; blank cells have none.")
    return made


def set_pdf(made: list[tuple[Path, str]], notes: str, path: Path) -> None:
    """Write the PDF: the notes pages, then one page per figure with its caption. Side effect:
    writes ``path``."""
    with PdfPages(path) as pdf:
        lines: list[str] = []
        for para in notes.split("\n"):
            lines += textwrap.wrap(para, 100) if para.strip() else [""]
        for start in range(0, len(lines), 52):
            fig = plt.figure(figsize=(8.5, 11))
            fig.text(0.07, 0.95, "\n".join(lines[start:start + 52]), va="top", fontsize=9, family="DejaVu Sans", color=INK, linespacing=1.45)
            pdf.savefig(fig)
            plt.close(fig)
        for png, caption in made:
            img = plt.imread(png)
            h, w = img.shape[:2]
            fig = plt.figure(figsize=(11, 11 * h / w + 1.0))
            ax = fig.add_axes((0.02, 1.0 / (11 * h / w + 1.0), 0.96, 1 - 1.0 / (11 * h / w + 1.0) - 0.01))
            ax.imshow(img)
            ax.axis("off")
            fig.text(0.03, 0.02, "\n".join(textwrap.wrap(f"{png.stem}: {caption}", 150)), fontsize=8.5, color=MUTED)
            pdf.savefig(fig)
            plt.close(fig)


def main() -> None:
    """Side effects: reads the committed estimates and notes; writes the figures and the PDF."""
    a = argparse.ArgumentParser(description="Review pack of the stance charts.")
    a.add_argument("--tranche", default="floor")
    args = a.parse_args()
    base = REPO / "results" / "corporate_presidential" / "env_coding" / args.tranche
    st = base / "stance"
    term, year = pd.read_csv(st / "by_part_term.csv"), pd.read_csv(st / "by_part_year.csv")
    docs_year = pd.read_csv(base / "estimates" / "by_part_year.csv")
    docs_year = pd.DataFrame(docs_year.loc[docs_year["measure"] == "environmental", ["part", "year", "documents"]])
    made = set_figures(term, year, docs_year, st / "figures")
    set_pdf(made, (st / "NOTES.md").read_text(), st / "stance_review.pdf")
    print("written", st / "stance_review.pdf", len(made), "figures")


if __name__ == "__main__":
    main()
