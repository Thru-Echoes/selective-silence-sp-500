"""Pictures and review sheets of case 3 by pairing: a cut of the map (its clusters) with a rule
that places the text that did not form the map (the neighbour rule or a projection head).
EXPLORATORY.

Plan: docs/2026-11-22-case3-map-figures-and-review-sheets.md. Everything here is pure except the
two ``set_*`` functions, which write one file each.

Exports: ``get_head_placement``, ``get_spread_order``, ``get_review_draw``, ``get_sheet_rows``,
``set_review_sheet``, ``set_pairing_figure``, ``get_cluster_colours``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

SOURCE_ORDER = ("pres_speech", "pres_written", "calls_prepared", "calls_answers", "calls_questions", "reports")
SOURCE_NAMES = {"pres_speech": "Presidential speech", "pres_written": "Presidential written", "calls_prepared": "Calls: prepared remarks",
                "calls_answers": "Calls: answers", "calls_questions": "Calls: analyst questions", "reports": "Reports"}
NO_CLUSTER = -1


class SampleSize(BaseModel):
    """How many passages a review sheet shows for each cluster."""

    model_config = ConfigDict(frozen=True)
    map_passages: int = Field(..., ge=0, description="passages that formed the map, per cluster")
    placed_passages: int = Field(..., ge=0, description="placed passages, per cluster")


def get_head_placement(y_pred: np.ndarray, y_map: np.ndarray, labels: np.ndarray, coords: np.ndarray, passes: np.ndarray,
                       k: int) -> pd.DataFrame:
    """The cluster of each predicted position under one cut, with its picture position. Pure.

    Inputs: a head's predicted positions in the map's own coordinates, the map passages' positions
    in the same coordinates, their clusters (-1: in no cluster, as for islands), their flat picture
    positions, whether each passage passes the background comparison, and the vote size. Map
    passages in no cluster are left out of the vote, as the neighbour placement does. Output, one
    row per passage: ``cluster`` (-1 unless it passes the background comparison; there is no
    minimum vote share), ``share`` (that cluster's part of the vote) and ``x``, ``y``: the mean flat position of
    the nearest voting passages that sit in the winning cluster.
    """
    from sklearn.neighbors import NearestNeighbors

    keep = labels >= 0
    lab, yk, ck = labels[keep], y_map[keep], coords[keep]
    near = NearestNeighbors(n_neighbors=k).fit(yk).kneighbors(y_pred, return_distance=False)
    votes = lab[near]
    counts = np.zeros((len(votes), int(lab.max()) + 1), dtype=int)
    np.add.at(counts, (np.arange(len(votes))[:, None], votes), 1)
    winner, share = counts.argmax(axis=1), counts.max(axis=1) / k
    weight = (votes == winner[:, None]).astype(float)
    xy = (ck[near] * weight[:, :, None]).sum(axis=1) / weight.sum(axis=1, keepdims=True)
    cluster = np.where(passes, winner, NO_CLUSTER)  # no minimum vote share, as in the placement
    return pd.DataFrame({"cluster": cluster.astype(int), "share": share, "x": xy[:, 0], "y": xy[:, 1]})


def get_spread_order(groups: pd.Series, order: tuple[str, ...], rng: np.random.Generator) -> list[int]:
    """Row labels of ``groups`` in a random order that takes the sources in turn. Pure given ``rng``.

    Each source's rows are shuffled, then the sources are visited in ``order`` (sources absent from
    ``order`` follow in name order), one row from each in turn, until all are used. The first n
    rows of the result are a draw of n spread as evenly over the sources as they allow.
    """
    present = [g for g in order if (groups == g).any()] + sorted(set(groups) - set(order))
    queues = {g: list(rng.permutation(np.asarray(groups.index[(groups == g).to_numpy()]))) for g in present}
    out: list[int] = []
    while any(queues.values()):
        for g in present:
            if queues[g]:
                out.append(queues[g].pop(0))
    return out


def get_review_draw(map_frame: pd.DataFrame, placed_frame: pd.DataFrame, size: SampleSize, map_rng: np.random.Generator,
                    placed_rng: np.random.Generator) -> pd.DataFrame:
    """The passages a review sheet shows. Pure given the two random generators.

    ``map_frame`` has one row per map passage with ``id``, ``group`` and ``cluster`` (-1: in no
    cluster, which then gets a block of map passages only); ``placed_frame`` the same for passages
    the rule placed (cluster 0 or above). For each cluster in order, up to ``size.map_passages``
    map passages and up to ``size.placed_passages`` placed passages, spread over the sources.
    Output columns: ``cluster``, ``role`` (map or placed), ``id``, ``group``. The map draw uses its
    own generator, so sheets of the same cut show the same map passages whatever the rule.
    """
    rows: list[dict[str, Any]] = []
    clusters = sorted(set(map_frame["cluster"].tolist()), key=lambda c: (c < 0, c))
    map_picks = {c: get_spread_order(map_frame.loc[map_frame["cluster"] == c, "group"], SOURCE_ORDER, map_rng)[: size.map_passages]
                 for c in clusters}
    for c in clusters:
        rows += [{"cluster": c, "role": "map", "id": map_frame.at[i, "id"], "group": map_frame.at[i, "group"]} for i in map_picks[c]]
        if c < 0:
            continue
        sub = placed_frame.loc[placed_frame["cluster"] == c, "group"]
        rows += [{"cluster": c, "role": "placed", "id": placed_frame.at[i, "id"], "group": placed_frame.at[i, "group"]}
                 for i in get_spread_order(sub, SOURCE_ORDER, placed_rng)[: size.placed_passages]]
    return pd.DataFrame(rows, columns=pd.Index(["cluster", "role", "id", "group"]))


def get_sheet_rows(draw: pd.DataFrame, info: pd.DataFrame, other: pd.Series, share: pd.Series) -> pd.DataFrame:
    """The drawn passages with what the sheet shows for each. Pure.

    ``info`` is indexed by passage id with ``term``, ``owner``, ``date``, ``context`` and ``text``;
    ``other`` gives each placed passage's cluster under the other rule at the same cut, and
    ``share`` its vote share under this rule, both indexed by id. Stops when a drawn passage has no
    text.
    """
    missing = sorted(set(draw["id"]) - set(info.index))
    if missing:
        raise ValueError(f"{len(missing)} drawn passages have no text, e.g. {missing[0]}")
    out = draw.reset_index(drop=True).copy()
    for col in ("term", "owner", "date", "context", "text"):
        out[col] = info.loc[out["id"], col].to_numpy()
    placed = out["role"] == "placed"
    out["other_rule_cluster"] = np.where(placed, pd.Series([other.get(i, NO_CLUSTER) for i in out["id"]]).astype(int), NO_CLUSTER)
    out["vote_share"] = np.where(placed, pd.Series([share.get(i, np.nan) for i in out["id"]]).astype(float), np.nan)
    out.insert(0, "n", np.arange(1, len(out) + 1))
    return out


def set_review_sheet(rows: pd.DataFrame, clusters: pd.DataFrame, title: str, other_name: str, path: Path) -> None:
    """Write one review sheet: one worksheet, a block per cluster. Side effect: writes ``path``
    (through a temporary file). The file holds passage text and belongs outside the repository.

    ``rows`` comes from ``get_sheet_rows``; ``clusters`` has one row per cluster with ``cluster``,
    ``words``, ``map_passages``, ``placed_passages`` and ``placed_by_source`` (text). Each block
    starts with a row naming the cluster, then its map passages, then its placed passages. Two
    yellow columns are left for the reader's notes.
    """
    from openpyxl import Workbook
    from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
    from openpyxl.styles import Alignment, Font, PatternFill

    def clean(value: Any) -> Any:
        if value is None or (isinstance(value, float) and value != value):
            return ""
        return ILLEGAL_CHARACTERS_RE.sub(" ", value) if isinstance(value, str) else value

    headers = ["n", "cluster", "from", "source", "term", "who", "date", "context", "text", f"cluster under {other_name}", "vote share",
               "fits the cluster? (yes / partly / no)", "notes"]
    widths = [6, 8, 9, 20, 9, 14, 11, 30, 95, 14, 8, 14, 34]
    wb = Workbook()
    ws = wb.active
    if ws is None:
        raise RuntimeError("no worksheet")
    ws.title = "passages"
    base, bold = Font(name="Arial", size=10), Font(name="Arial", size=10, bold=True)
    head_fill, block_fill, note_fill = PatternFill("solid", fgColor="D9E1F2"), PatternFill("solid", fgColor="E2EFDA"), PatternFill("solid", fgColor="FFF2CC")
    legend = [title,
              "Each block is one cluster: first passages that formed the map, then passages placed in it by this rule. 'from' says which. "
              f"For a placed passage, the column '{headers[9]}' gives its cluster when the other rule places it (-1: not placed), "
              "and 'vote share' the part of its nearest map passages that sit in this cluster. The yellow columns are for your notes. EXPLORATORY."]
    for i, text in enumerate(legend, 1):
        ws.cell(row=i, column=1, value=text).font = bold if i == 1 else base
        ws.merge_cells(start_row=i, start_column=1, end_row=i, end_column=len(headers))
        ws.cell(row=i, column=1).alignment = Alignment(wrap_text=True, vertical="top")
        ws.row_dimensions[i].height = 18 if i == 1 else 44
    for j, name in enumerate(headers, 1):
        c = ws.cell(row=3, column=j, value=name)
        c.font, c.fill, c.alignment = bold, head_fill, Alignment(wrap_text=True, vertical="top")
    r = 4
    info = clusters.set_index("cluster")
    for key, block in rows.groupby("cluster", sort=False):
        cluster = int(str(key))
        ci = info.loc[cluster]
        name = "In no cluster (HDBSCAN)" if cluster < 0 else f"Cluster {cluster}"
        line = (f"{name}: {ci['map_passages']:,} map passages" + ("" if cluster < 0 else f"; {ci['placed_passages']:,} placed ({ci['placed_by_source']})")
                + ("" if not ci["words"] else f". Words: {ci['words']}"))
        ws.cell(row=r, column=1, value=line).font = bold
        ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=len(headers))
        ws.cell(row=r, column=1).fill = block_fill
        ws.cell(row=r, column=1).alignment = Alignment(wrap_text=True, vertical="top")
        ws.row_dimensions[r].height = 30
        r += 1
        for row in block.to_dict("records"):
            placed = row["role"] == "placed"
            values = [row["n"], int(row["cluster"]), row["role"], SOURCE_NAMES.get(str(row["group"]), str(row["group"])), row["term"],
                      row["owner"], row["date"], row["context"], row["text"], int(row["other_rule_cluster"]) if placed else "",
                      round(float(row["vote_share"]), 2) if placed else "", "", ""]
            for j, value in enumerate(values, 1):
                c = ws.cell(row=r, column=j, value=clean(value))
                c.font, c.alignment = base, Alignment(wrap_text=True, vertical="top")
                if j >= 12:
                    c.fill = note_fill
            r += 1
    from openpyxl.utils import get_column_letter

    for j, width in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(j)].width = width
    ws.freeze_panes = "A4"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.xlsx")
    wb.save(tmp)
    tmp.replace(path)


def get_cluster_colours(n: int) -> list[Any]:
    """``n`` distinct colours for clusters 0 to n-1 (tab20, then tab20b for more than 20). Pure."""
    import matplotlib

    base = list(matplotlib.colormaps["tab20"].colors) + list(matplotlib.colormaps["tab20b"].colors)  # type: ignore[attr-defined]
    return [base[i % len(base)] for i in range(n)]


def set_pairing_figure(coords: np.ndarray, labels: np.ndarray, placed: pd.DataFrame, title: str, path: Path, dims: int) -> None:
    """Draw one pairing: the map by itself and with the placed text, coloured by cluster. Side
    effect: writes a PNG at ``path`` (through a temporary file).

    ``coords`` and ``labels`` describe the map passages (label -1: in no cluster, drawn grey);
    ``placed`` has one row per placed passage with ``group``, ``cluster``, ``x``, ``y``. Panels:
    the map alone; the map in grey with every placed passage; then one panel per source. All
    panels share axes. The layout is flat and for viewing only. ``dims`` is the number of
    coordinates of the map itself, named in the footnote.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = int(labels.max()) + 1
    colours = get_cluster_colours(n)
    grey = "#cfcfcf"
    fig, axes = plt.subplots(3, 3, figsize=(17, 17), dpi=120, squeeze=False)
    fig.suptitle(title, fontsize=15, y=0.995)
    pad = 0.03 * (coords.max(axis=0) - coords.min(axis=0))
    low, high = coords.min(axis=0) - pad, coords.max(axis=0) + pad
    centres = {c: np.median(coords[labels == c], axis=0) for c in range(n) if (labels == c).any()}

    def frame(ax: Any, name: str) -> None:
        ax.set_title(name, fontsize=11)
        ax.set_xlim(low[0], high[0])
        ax.set_ylim(low[1], high[1])
        ax.set_xticks([])
        ax.set_yticks([])
        for c, centre in centres.items():
            ax.text(centre[0], centre[1], str(c), fontsize=8, weight="bold", ha="center", va="center", color="#222222",
                    bbox={"boxstyle": "round,pad=0.12", "fc": "white", "ec": "#888888", "alpha": 0.8, "lw": 0.6}, zorder=6)

    flat = axes.ravel()
    on = labels >= 0
    flat[0].scatter(coords[~on, 0], coords[~on, 1], c=grey, s=4, alpha=0.7, linewidths=0)
    flat[0].scatter(coords[on, 0], coords[on, 1], c=[colours[c] for c in labels[on]], s=5, alpha=0.8, linewidths=0)
    note = f"; {int((~on).sum()):,} in no cluster (grey)" if (~on).any() else ""
    frame(flat[0], f"The map by itself: {len(coords):,} passages, {len(centres)} clusters{note}")

    def overlay(ax: Any, part: pd.DataFrame, name: str) -> None:
        ax.scatter(coords[:, 0], coords[:, 1], c=grey, s=3, alpha=0.5, linewidths=0)
        if len(part):
            ax.scatter(part["x"], part["y"], c=[colours[int(c)] for c in part["cluster"]], s=7, alpha=0.6, linewidths=0, zorder=4)
        frame(ax, name)

    overlay(flat[1], placed, f"With the placed text: {len(placed):,} passages")
    for ax, g in zip(flat[2:], SOURCE_ORDER):
        part = placed.loc[placed["group"] == g]
        overlay(ax, part, f"{SOURCE_NAMES[g]}: {len(part):,} placed")
    flat[8].axis("off")
    fig.text(0.5, 0.004, f"Flat layout for viewing only; clusters are decided in the map's own {dims} coordinates. A placed passage is drawn at the "
             "mean position of its nearest map passages in the cluster it was placed in, coloured by that cluster. EXPLORATORY.",
             ha="center", fontsize=9, color="#555555")
    fig.tight_layout(rect=(0, 0.012, 1, 0.985))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.png")
    fig.savefig(tmp)
    plt.close(fig)
    tmp.replace(path)
