"""Pictures and word lists of a speech map. EXPLORATORY.

A map has more dimensions than a page, so the picture is a flat layout of the
map made for viewing only: clusters are found on the map itself, never on the
picture. The same layout is drawn four times, coloured by kind of speech, by
cluster, by subject and by presidential term. Each cluster also gets the words
that set it apart from the other clusters.

Exports: ``GROUP_COLOURS``, ``GROUP_NAMES``, ``TERM_COLOURS``, ``get_display_layout``, ``get_cluster_words``,
``set_map_figure``, ``set_projection_figure``, ``set_rules_figure``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

GROUP_NAMES = {
    "pres_speech": "Presidential speech",
    "calls_prepared": "Calls: prepared remarks",
    "calls_answers": "Calls: answers",
    "calls_questions": "Calls: analyst questions",
    "pres_written": "Presidential written",
    "reports": "Company reports",
}
GROUP_COLOURS = {"pres_speech": "#0072B2", "calls_prepared": "#E69F00", "calls_answers": "#009E73", "calls_questions": "#D55E00",
                 "pres_written": "#56B4E9", "reports": "#CC79A7"}
# Every subject a map can be formed on: the case-3 labels (climate, energy only) and the
# environmental-language codes (environmental, energy only; or climate, other environmental).
SUBJECT_COLOURS = {"climate": "#009E73", "energy_only": "#999999", "environmental": "#009E73",
                   "environmental_other": "#56B4E9"}
SUBJECT_NAMES = {"climate": "Climate", "energy_only": "Energy only", "environmental": "Environmental",
                 "environmental_other": "Other environmental"}
TERM_COLOURS = {"obama": "#0072B2", "trump_1": "#D55E00", "biden": "#56B4E9", "trump_2": "#E69F00"}
TERM_NAMES = {"obama": "Obama, second term", "trump_1": "Trump, first term", "biden": "Biden", "trump_2": "Trump, second term"}
_FILLER = (
    "going think know just like really thank thanks yes okay good great lot got ve ll re don didn want say said "
    "look way kind sort maybe sure right little bit thing things question questions morning afternoon guys "
    "quarter year years people time new make let come continue continued continues actually obviously "
    "mean talk talked hi hey thank you lot of"
).split()


DISPLAY_NEIGHBOURS = 30


def get_display_layout(seed_maps: np.ndarray, seed: int) -> np.ndarray:
    """A two-dimensional layout of a map, for viewing only. Pure apart from fitting.

    The map itself has more dimensions and is tuned for clustering (often very small
    neighbourhoods and no minimum distance), which makes a poor picture. The layout is laid out
    afresh from the same consensus distances the map is built from (the average over seeds of the
    distance between each pair of passages), in two dimensions, with ``DISPLAY_NEIGHBOURS``
    neighbours and a minimum distance of 0.3. The same viewing settings are used for every map so
    that pictures can be compared.
    """
    import umap
    from reap.consensus import get_consensus_distance_matrix

    distances = get_consensus_distance_matrix(list(seed_maps))
    return np.asarray(umap.UMAP(n_components=2, n_neighbors=DISPLAY_NEIGHBOURS, min_dist=0.3, metric="precomputed",
                                random_state=seed).fit_transform(distances))


def get_cluster_words(texts: list[str], labels: np.ndarray, top: int = 12) -> dict[int, list[str]]:
    """The words and word pairs that set each cluster apart. Pure.

    A term's weight in a cluster is its share of the cluster's words times the log of how rare
    the term is across all passages (class-based tf-idf). Terms in fewer than five passages,
    common English words and conversational filler are left out.
    """
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer

    vec = CountVectorizer(stop_words=sorted(ENGLISH_STOP_WORDS | set(_FILLER)), ngram_range=(1, 2), min_df=5,
                          token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z\-]{2,}\b")
    counts = vec.fit_transform(texts)
    terms = np.array(vec.get_feature_names_out())
    clusters = sorted(set(labels.tolist()))
    per = np.vstack([np.asarray(counts[labels == c].sum(axis=0)).ravel() for c in clusters]).astype(float)
    tf = per / per.sum(axis=1, keepdims=True)
    idf = np.log(1 + per.sum() / len(clusters) / per.sum(axis=0))
    out = {}
    for row, c in zip(tf * idf, clusters):
        out[int(c)] = [str(t) for t in terms[np.argsort(-row)[:top]]]
    return out


def set_map_figure(coords: np.ndarray, sample: pd.DataFrame, labels: np.ndarray, path: Path, title: str) -> None:
    """Draw the four-panel picture of a map. Side effect: writes a PNG at ``path``.

    ``sample`` needs group, subject and term in the row order of ``coords``.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(15, 13), dpi=130)
    fig.suptitle(title, fontsize=15, y=0.995)

    def scatter(ax: "plt.Axes", colours: list[Any], name: str) -> None:
        ax.scatter(coords[:, 0], coords[:, 1], c=colours, s=5, alpha=0.65, linewidths=0)
        ax.set_title(name, fontsize=12)
        ax.set_xticks([])
        ax.set_yticks([])
        for side in ("top", "right", "left", "bottom"):
            ax.spines[side].set_color("#bbbbbb")

    def legend(ax: "plt.Axes", names: dict[str, str], colours: dict[str, str]) -> None:
        handles = [plt.Line2D([], [], marker="o", linestyle="", color=colours[k], label=v, markersize=7) for k, v in names.items()]
        ax.legend(handles=handles, loc="best", fontsize=9, frameon=True, framealpha=0.9)

    scatter(axes[0, 0], [GROUP_COLOURS[g] for g in sample["group"]], "Who is speaking")
    legend(axes[0, 0], {g: GROUP_NAMES[g] for g in GROUP_NAMES if g in set(sample["group"])}, GROUP_COLOURS)
    cmap = plt.get_cmap("tab20")
    scatter(axes[0, 1], [cmap(int(c) % 20) for c in labels], f"Clusters ({len(set(labels.tolist()))})")
    for c in sorted(set(labels.tolist())):
        centre = np.median(coords[labels == c], axis=0)
        axes[0, 1].text(centre[0], centre[1], str(c), fontsize=11, weight="bold", ha="center", va="center",
                        bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": "#555555", "alpha": 0.85})
    scatter(axes[1, 0], [SUBJECT_COLOURS[x] for x in sample["subject"]], "Subject")
    legend(axes[1, 0], {s: SUBJECT_NAMES[s] for s in SUBJECT_NAMES if s in set(sample["subject"])}, SUBJECT_COLOURS)
    scatter(axes[1, 1], [TERM_COLOURS[t] for t in sample["term"]], "Presidential term of the date")
    legend(axes[1, 1], TERM_NAMES, TERM_COLOURS)
    fig.text(0.5, 0.005, "Flat layout for viewing only; clusters are found on the map itself. EXPLORATORY.", ha="center",
             fontsize=9, color="#555555")
    fig.tight_layout(rect=(0, 0.015, 1, 0.985))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.png")
    fig.savefig(tmp)
    plt.close(fig)
    tmp.replace(path)


SAMPLE_COLOURS = {
    "pres_written": "#1F3F77", "reports": "#CC79A7", "pres_speech_other": "#0072B2", "calls_prepared_other": "#E69F00",
    "calls_answers_other": "#009E73", "calls_questions_other": "#D55E00", "unrelated": "#222222", "near_miss": "#222222",
}


def set_projection_figure(coords: np.ndarray, groups: np.ndarray, labels: np.ndarray, panels: list[dict[str, Any]], path: Path,
                          title: str) -> None:
    """Draw a map with passages projected onto it. Side effect: writes a PNG at ``path``.

    The first panel shows the map itself, coloured by who is speaking, with cluster numbers. Each
    further panel shows the map in grey and one set of projected passages on top. ``coords``,
    ``groups`` and ``labels`` describe the map passages (label -1: no cluster); ``panels`` holds one
    dict per set with ``key`` (a key of ``SAMPLE_COLOURS``), ``title`` and ``xy``, the positions of
    its placed passages. Every panel has the same axes, so positions can be compared across panels.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n_cols = 3 if len(panels) + 1 > 4 else len(panels) + 1
    n_rows = int(np.ceil((len(panels) + 1) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5.4 * n_cols, 5.5 * n_rows), dpi=130, squeeze=False)
    fig.suptitle(title, fontsize=14, y=0.995)
    pad = 0.03 * (coords.max(axis=0) - coords.min(axis=0))
    low, high = coords.min(axis=0) - pad, coords.max(axis=0) + pad
    centres = {int(c): np.median(coords[labels == c], axis=0) for c in sorted(set(labels[labels >= 0].tolist()))}

    def frame(ax: "plt.Axes", name: str, numbers_size: float) -> None:
        ax.set_title(name, fontsize=11)
        ax.set_xlim(low[0], high[0])
        ax.set_ylim(low[1], high[1])
        ax.set_xticks([])
        ax.set_yticks([])
        for side in ("top", "right", "left", "bottom"):
            ax.spines[side].set_color("#bbbbbb")
        for c, centre in centres.items():
            ax.text(centre[0], centre[1], str(c), fontsize=numbers_size, weight="bold", ha="center", va="center", color="#333333",
                    bbox={"boxstyle": "round,pad=0.12", "fc": "white", "ec": "#888888", "alpha": 0.8, "lw": 0.6}, zorder=5)

    first = axes[0, 0]
    first.scatter(coords[:, 0], coords[:, 1], c=[GROUP_COLOURS[g] for g in groups], s=4, alpha=0.6, linewidths=0)
    frame(first, f"The map: {len(coords):,} passages, {len(centres)} clusters", 8.5)
    handles = [plt.Line2D([], [], marker="o", linestyle="", color=GROUP_COLOURS[k], label=v, markersize=6) for k, v in GROUP_NAMES.items()]
    first.legend(handles=handles, loc="best", fontsize=8, frameon=True, framealpha=0.9)
    flat = axes.ravel()
    for ax, panel in zip(flat[1:], panels):
        ax.scatter(coords[:, 0], coords[:, 1], c="#d4d4d4", s=3, alpha=0.6, linewidths=0)
        xy = panel["xy"]
        ax.scatter(xy[:, 0], xy[:, 1], c=SAMPLE_COLOURS[panel["key"]], s=11, alpha=0.75, linewidths=0.3, edgecolors="white", zorder=4)
        frame(ax, panel["title"], 7)
    for ax in flat[len(panels) + 1:]:
        ax.axis("off")
    fig.text(0.5, 0.004, "Flat layout for viewing only. A projected passage is drawn at the weighted average position of its nearest "
             "map passages in the cluster it was placed in; unplaced passages are not drawn. EXPLORATORY.", ha="center", fontsize=9, color="#555555")
    fig.tight_layout(rect=(0, 0.014, 1, 0.985))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.png")
    fig.savefig(tmp)
    plt.close(fig)
    tmp.replace(path)


def set_rules_figure(rows: list[dict[str, Any]], path: Path) -> None:
    """Draw maps side by side under different cluster rules. Side effect: writes a PNG at ``path``.

    ``rows`` holds one dict per map: ``title``, ``coords``, ``groups`` and ``panels``, a list of
    (name, labels) with -1 for unassigned passages. The first column of each row shows who is
    speaking.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n_cols = 1 + max(len(r["panels"]) for r in rows)
    fig, axes = plt.subplots(len(rows), n_cols, figsize=(5.2 * n_cols, 5.4 * len(rows)), dpi=130, squeeze=False)
    cmap = plt.get_cmap("tab20")
    for i, row in enumerate(rows):
        coords = row["coords"]
        cells: list[tuple[str, Any]] = [("Who is speaking", None), *row["panels"]]
        for j, (name, labels) in enumerate(cells):
            ax = axes[i, j]
            if labels is None:
                colours: list[Any] = [GROUP_COLOURS[g] for g in row["groups"]]
            else:
                colours = [cmap(int(c) % 20) if c >= 0 else "#d9d9d9" for c in labels]
            ax.scatter(coords[:, 0], coords[:, 1], c=colours, s=4, alpha=0.7, linewidths=0)
            ax.set_title(f"{row['title']}\n{name}" if j == 0 else name, fontsize=11)
            ax.set_xticks([])
            ax.set_yticks([])
            for side in ("top", "right", "left", "bottom"):
                ax.spines[side].set_color("#bbbbbb")
            if labels is None:
                handles = [plt.Line2D([], [], marker="o", linestyle="", color=GROUP_COLOURS[k], label=v, markersize=6)
                           for k, v in GROUP_NAMES.items()]
                ax.legend(handles=handles, loc="best", fontsize=8, frameon=True, framealpha=0.9)
        for j in range(len(cells), n_cols):
            axes[i, j].axis("off")
    fig.text(0.5, 0.004, "Flat layouts for viewing only; grey points are unassigned. EXPLORATORY.", ha="center", fontsize=9,
             color="#555555")
    fig.tight_layout(rect=(0, 0.012, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.png")
    fig.savefig(tmp)
    plt.close(fig)
    tmp.replace(path)
