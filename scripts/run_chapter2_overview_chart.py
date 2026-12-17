"""Figures for the Chapter 2 overview: company language on the presidential map, and earnings
calls by presidential term.

Two figures, in the Chapter 1 style shared with `run_chapter2_figures.py`:

- `company_language_on_map`: the presidential reference map (crosses, six named topics coloured)
  and a random sample of the placed company passages as large as the map (seed 0) on top; each
  label gives the number of company passages drawn in that topic.
  `company_language_on_map_all` draws every placed company passage instead. Both read the same
  files as Figure 2.3 and check them the same way.
- `calls_by_term`: eight small bar panels, one per measure, one bar per presidential term.
  Phrase panels read `counts/marker_phrases.csv` (share of calls that use the phrase, counted in
  the transcripts); the analyst panel reads `counts/calls_who_raises_climate.csv`; the commitment
  panel reads `counts/topic_metrics.json` (share of climate statements in prepared remarks whose
  main statement is a target, pledge or plan; estimates from the case's labels).

Exports: get_phrase_shares, get_who_raises, get_commitment_shares, get_calls_panels,
set_calls_chart, get_company_sample, set_map_chart, main. Exploratory results.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import run_chapter2_figures as fig  # noqa: E402  # pyright: ignore[reportMissingImports]
from matplotlib.colors import to_rgb  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
COUNTS = REPO / "results/corporate_presidential/case3_rebuild/counts"
PHRASES = COUNTS / "marker_phrases.csv"
WHO = COUNTS / "calls_who_raises_climate.csv"
METRICS = COUNTS / "topic_metrics.json"
OUT = REPO / "manuscript/chapter2_overview"
TERMS = fig.TERMS  # (code, label) in time order
CODES = [c for c, _ in TERMS]
MUTED = "#C9D2CE"
BAR_COLOUR = {"obama": "#B7C6D4", "trump_1": "#DCCFB6", "biden": fig.KELP, "trump_2": "#D55E00"}
FELL = (
    ("phrase", "net zero", '"net zero"'),
    ("phrase", "climate change", '"climate change"'),
    ("phrase", "carbon neutral", '"carbon neutral"'),
    ("phrase", "energy transition", '"energy transition"'),
)
ROSE = (
    ("questions", "", "An analyst asks\nabout climate"),
    ("commitment", "", "Climate remarks that\nare a commitment*"),
    ("phrase", "tariff", '"tariff"'),
    ("phrase", "data center", '"data center"'),
)
NAMED = (  # cluster, name, mostly from (Table 2.7), label position, text alignment
    (0, "Clean-energy investment and jobs", "mostly Biden's speeches", (12.0, 29.0), "center"),
    (8, "Climate disasters and\nextreme weather", "mostly Biden's speeches", (29.0, 17.0), "left"),
    (
        2,
        "Climate change as a\nglobal problem",
        "mostly Obama's and Biden's speeches",
        (29.0, 4.0),
        "left",
    ),
    (
        1,
        "Unscripted talk on\nthe environment",
        "mostly Trump's speeches, both terms",
        (29.0, -8.0),
        "left",
    ),
    (4, "Conservation and\npublic lands", "from all four terms", (-12.0, 14.0), "right"),
    (
        5,
        "Executive-order and\nregulatory language",
        "mostly written documents",
        (-12.0, -1.0),
        "right",
    ),
)


def get_phrase_shares(path: Path = PHRASES) -> pd.DataFrame:
    """Share of earnings calls that use each phrase, by presidential term.

    Output: DataFrame indexed by phrase, one column per term code, values 0 to 1. Raises
    ValueError if a term is missing. Reads one file."""
    m = pd.read_csv(path)
    m = m[(m.kind == "calls") & (m.period_kind == "term")]
    share = m.documents_with_phrase / m.documents
    d = pd.DataFrame({"phrase": m.phrase, "term": m.period, "share": share})
    wide = d.pivot(index="phrase", columns="term", values="share")
    if not set(CODES) <= set(wide.columns):
        raise ValueError(f"{path}: a presidential term is missing")
    return pd.DataFrame(wide[CODES])


def get_who_raises(path: Path = WHO) -> pd.DataFrame:
    """Share of calls with a climate statement in the prepared remarks and in an analyst's
    question, by term.

    Output: DataFrame indexed by term code with columns calls, prepared, questions (shares 0 to
    1). Raises ValueError if a term is missing. Reads one file."""
    w = pd.read_csv(path)
    w = w[w.period_kind == "term"].set_index("period")
    if not set(CODES) <= set(w.index):
        raise ValueError(f"{path}: a presidential term is missing")
    w = w.loc[CODES]
    return pd.DataFrame(
        {
            "calls": w.calls,
            "prepared": w.climate_in_prepared / w.calls,
            "questions": w.climate_in_questions / w.calls,
        }
    )


def get_commitment_shares(path: Path = METRICS) -> pd.Series:
    """Share of climate statements in management's prepared remarks that are a commitment, by
    term (estimated counts from the case's labels).

    Output: Series indexed by term code, values 0 to 1. Raises ValueError if a term is missing.
    Reads one file."""
    rows = json.loads(path.read_text())["rows"]
    got = {
        r["period"]: r["climate_commitment"]["total"] / r["climate"]["total"]
        for r in rows
        if r["source"] == "calls_prepared" and r["period_kind"] == "term"
    }
    if not set(CODES) <= set(got):
        raise ValueError(f"{path}: a presidential term is missing for prepared remarks")
    return pd.Series([got[c] for c in CODES], index=CODES)


def get_calls_panels() -> list[tuple[str, pd.Series]]:
    """The eight panels of the calls chart, in drawing order.

    Output: list of (panel title, Series of shares indexed by term code). Raises ValueError if a
    needed phrase is missing. Reads the three count files."""
    phrases = get_phrase_shares()
    who = get_who_raises()
    commitment = get_commitment_shares()
    panels = []
    for kind, phrase, title in FELL + ROSE:
        if kind == "phrase":
            if phrase not in phrases.index:
                raise ValueError(f"phrase {phrase!r} missing from {PHRASES}")
            s = pd.Series(phrases.loc[phrase], index=CODES)
        elif kind == "questions":
            s = pd.Series(who["questions"], index=CODES)
        else:
            s = commitment
        panels.append((title, s.astype(float)))
    return panels


def set_calls_chart(panels: list[tuple[str, pd.Series]], out: Path) -> Path:
    """Draw eight bar panels, one bar per term, with each value printed on its bar.
    Side effect: writes calls_by_term.png and .pdf under out."""
    fig.set_style()
    f, axes = plt.subplots(2, 4, figsize=(7.0, 4.3), gridspec_kw={"hspace": 0.95, "wspace": 0.3})
    x = np.arange(len(CODES))
    for ax, (title, s) in zip(axes.flat, panels):
        ax.bar(x, s.to_numpy(), width=0.72, color=[BAR_COLOUR[c] for c in CODES])
        top = float(s.max())
        for xi, v in zip(x, s.to_numpy()):
            label = f"{v:.0%}" if v >= 0.095 else f"{v:.1%}"
            ax.text(xi, v + top * 0.04, label, ha="center", va="bottom", fontsize=9)
        ax.set_ylim(0, top * 1.32)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_xticks([])
        ax.set_title(title, fontsize=9.5, color=fig.INK, fontweight="bold", loc="left")
    f.text(
        0.11,
        1.0,
        "Spoken: climate words on earnings calls fell in Trump's second term",
        fontsize=10.5,
        color=fig.SLATE,
        fontweight="bold",
        va="top",
    )
    f.text(
        0.11,
        0.5,
        "Fewer climate questions and commitments; more tariffs and data centers",
        fontsize=10.5,
        color=fig.SLATE,
        fontweight="bold",
        va="top",
    )
    key = [plt.Rectangle((0, 0), 1, 1, color=BAR_COLOUR[c]) for c in CODES]
    f.legend(
        key,
        [label for _, label in TERMS],
        loc="lower center",
        bbox_to_anchor=(0.5, -0.04),
        ncol=4,
        frameon=False,
        fontsize=9.5,
        handlelength=1.2,
        columnspacing=1.6,
        title="Bars in time order",
        title_fontsize=9,
    )
    out.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"pdf.fonttype": 42}):
        for ext in ("png", "pdf"):
            f.savefig(out / f"calls_by_term.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(f)
    return out / "calls_by_term.png"


TOPIC_COLOUR = {  # one colour per named topic (Okabe-Ito); other topics stay grey
    0: "#E69F00",
    8: "#CC79A7",
    2: "#56B4E9",
    1: "#D55E00",
    4: "#009E73",
    5: "#0072B2",
}
OTHER_TOPIC = "#CFD6D3"
SAMPLE_SEED = 0  # fixed seed for the sample of company passages drawn on the map


def get_darker(colour: str, factor: float = 0.72) -> tuple[float, float, float]:
    """The colour scaled toward black, so light label text stays readable on white. Pure."""
    r, g, b = to_rgb(colour)
    return (r * factor, g * factor, b * factor)


def get_company_sample(placed: pd.DataFrame, n: int, seed: int = SAMPLE_SEED) -> pd.DataFrame:
    """A simple random sample of n placed company passages, without replacement.

    Output: DataFrame with the columns of placed. Raises ValueError if n exceeds the passages.
    Pure."""
    if n > len(placed):
        raise ValueError(f"sample of {n} from {len(placed)} placed passages")
    return pd.DataFrame(placed.sample(n=n, random_state=seed))


def set_map_chart(out: Path, sample: bool = True) -> Path:
    """Draw the presidential map with its six named topics coloured, and company passages on it.

    With sample=True only a random sample of company passages, as many as the presidential
    passages, is drawn (seed SAMPLE_SEED); the counts in the labels are always for all placed
    passages. Side effect: writes company_language_on_map[_all].png and .pdf under out."""
    fig.set_style()
    ref = fig.get_reference_map()
    placed = fig.get_placed_company()
    shown = get_company_sample(placed, len(ref.cluster)) if sample else placed
    f, ax = plt.subplots(figsize=(7.0, 5.6))
    colours = [TOPIC_COLOUR.get(int(k), OTHER_TOPIC) for k in ref.cluster]
    # Presidential passages: semi-transparent crosses in their topic colour.
    ax.scatter(
        ref.xy[:, 0],
        ref.xy[:, 1],
        s=16,
        marker="x",
        c=colours,
        linewidths=1.0,
        alpha=0.6,
        rasterized=True,
    )
    # Company passages: semi-transparent dark triangles on top; overlaps darken.
    ax.scatter(shown.x, shown.y, s=8, marker="^", color=fig.INK, lw=0, alpha=0.25, rasterized=True)
    counts = shown.cluster.value_counts()  # counts of the passages drawn on this map
    anchors = {k: a for k, a, _ in fig.get_label_positions(ref)}
    for k, name, source, (tx, ty), ha in NAMED:
        colour = TOPIC_COLOUR[k]
        if ha == "center":
            end = (tx, ty - 4.2)  # below the centred label's two detail lines
        else:
            end = (tx - 0.6 if ha == "left" else tx + 0.6, ty)
        ax.annotate(
            "",
            xy=tuple(anchors[k]),
            xytext=end,
            arrowprops={"arrowstyle": "-", "color": colour, "lw": 1.1, "shrinkA": 0, "shrinkB": 1},
        )
        ax.text(
            tx,
            ty + 0.3,
            name,
            ha=ha,
            va="bottom",
            fontsize=9.5,
            color=get_darker(colour),
            linespacing=1.05,
        )
        ax.text(
            tx,
            ty - 0.3,
            f"{counts[k]:,} company passages\n{source}",
            ha=ha,
            va="top",
            fontsize=9,
            fontweight="normal",
            color=fig.SLATE,
            linespacing=1.15,
        )
    ax.set_xlim(-27, 42)
    ax.set_ylim(-14, 33)
    ax.set_aspect("equal")
    ax.axis("off")
    company_label = (
        f"Company passages ({len(shown):,})"
        if sample
        else f"Company passages placed on it ({len(placed):,})"
    )
    handles = [
        plt.Line2D(
            [],
            [],
            marker="x",
            ls="",
            color="#0072B2",
            markeredgewidth=1.4,
            ms=7,
            label=f"Presidential passages ({len(ref.cluster):,}), colored by topic",
        ),
        plt.Line2D(
            [], [], marker="^", ls="", color=fig.INK, alpha=0.6, ms=6.5, label=company_label
        ),
    ]
    ax.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.06),
        ncol=2,
        frameon=False,
        fontsize=9,
        handletextpad=0.2,
        columnspacing=1.5,
    )
    out.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"pdf.fonttype": 42}):
        for ext in ("png", "pdf"):
            f.savefig(
                out / f"company_language_on_map{'' if sample else '_all'}.{ext}",
                dpi=300,
                bbox_inches="tight",
                facecolor="white",
            )
    plt.close(f)
    return out / f"company_language_on_map{'' if sample else '_all'}.png"


def main(argv: list[str] | None = None) -> None:
    """Draw both overview figures. Side effect: writes files under --out."""
    p = argparse.ArgumentParser(description="Chapter 2 overview figures")
    p.add_argument("--out", type=Path, default=OUT)
    a = p.parse_args(argv)
    print(set_calls_chart(get_calls_panels(), a.out))
    print(set_map_chart(a.out))
    print(set_map_chart(a.out, sample=False))


if __name__ == "__main__":
    main()
