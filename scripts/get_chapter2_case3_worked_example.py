"""Worked-example candidates from the third case (presidents and companies) for the worked-example
box of dissertation Chapter 2, built like the Korean sets of ``get_chapter2_worked_example.py``.

One set for each of two clusters of the chapter's 12-cluster cut where company language sits
more than presidential language under both placement rules (cluster 0, clean-energy investment
and jobs; cluster 2, climate change as a global problem). Each set has:

- ``reference``: a presidential unit of the map, drawn from the units closer to the cluster's
  centre (18-dimension consensus map) than the cluster's median;
- ``kept``: a company passage that passes the placement's background comparison, is placed in the
  cluster by the neighbour vote and by the projection head alike, with a margin above the median
  of such passages;
- ``flagged``: a company passage that fails the background comparison (it is not closer to the
  presidential map than to off-subject text by more than its source's threshold) although the vote
  among its nearest presidential units points to the cluster; drawn from those with a margin
  below the median of such passages.

Seeds: position 76 of ``seeds/analysis_seed_manifest_v2.json``.
Side effects: reads the local map, placement pool and passage text, and committed placement
files; writes ``results/corporate_presidential/case3_rebuild/worked_example/candidates.csv`` and
``record.json`` (no text), and the local
``$REAP_DATA/chapter2_additions/worked_example/case3_candidates.md`` (the text).
Exports: ``get_sets``, ``main``.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from chapter2_additions import reference as rf  # noqa: E402
from source_combinations import records as rc  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
CP = REPO / "results/corporate_presidential/case3_rebuild"
OUT = CP / "worked_example"
SEED_POSITION = 76
CLUSTERS = (0, 2)
COMPANY = ["calls_prepared", "calls_answers", "calls_questions", "reports"]


def _draw(rng: np.random.Generator, idx: np.ndarray) -> int:
    if len(idx) == 0:
        raise ValueError("no passage meets the conditions")
    return int(idx[int(rng.integers(len(idx)))])


def get_sets(
    ref_labels: np.ndarray,
    ref_y: np.ndarray,
    passes: np.ndarray,
    vote: np.ndarray,
    head: np.ndarray,
    margin: np.ndarray,
    clusters: tuple[int, ...],
    seed: int,
) -> pd.DataFrame:
    """Row positions of the three roles for each cluster. ``ref_*`` describe the map's units;
    ``passes``, ``vote`` (no minimum share, given for every passage), ``head`` (-1 when not
    placed) and ``margin`` describe the company passages. Raises ValueError when a role has no
    passage. Pure given the seed."""
    rng = np.random.default_rng(seed)
    rows = []
    for c in clusters:
        units = np.flatnonzero(ref_labels == c)
        dist = np.linalg.norm(ref_y[units] - ref_y[units].mean(axis=0), axis=1)
        near = units[dist < np.median(dist)]
        r = _draw(rng, near)
        rows.append({"cluster": c, "role": "reference", "row": r,
                     "score": float(np.linalg.norm(ref_y[r] - ref_y[units].mean(axis=0))),
                     "score_kind": "distance to the cluster's centre on the map"})
        kept = np.flatnonzero(passes & (vote == c) & (head == c))
        k = _draw(rng, kept[margin[kept] > np.median(margin[kept])])
        rows.append({"cluster": c, "role": "kept", "row": k, "score": float(margin[k]),
                     "score_kind": "background comparison margin"})
        flagged = np.flatnonzero(~passes & (vote == c))
        f = _draw(rng, flagged[margin[flagged] < np.median(margin[flagged])])
        rows.append({"cluster": c, "role": "flagged", "row": f, "score": float(margin[f]),
                     "score_kind": "background comparison margin"})
    return pd.DataFrame(rows)


def main() -> None:
    """See the module docstring for side effects."""
    import get_chapter2_comparison as cm
    import run_case3_head as hd

    data = Path(os.environ["REAP_DATA"]).expanduser()
    seed = rf.get_research_seeds(REPO)[SEED_POSITION]
    ref = hd.get_reference(rf.NAME)
    committed = rf.get_committed_reference(REPO)
    if list(committed["id"]) != list(ref["sample"]["id"]):
        raise SystemExit("the committed reference and the local map list different units")
    chapter = committed["chapter_cluster"].to_numpy()
    labels = json.loads((CP / "label_review/chapter_labels.json").read_text())["labels"]
    placed, x, _ = hd.get_pool(rf.NAME)
    comp = (placed["kind"].eq("out_of_sample") & placed["group"].isin(COMPANY)).to_numpy()
    pool = placed.loc[comp].reset_index(drop=True)
    passes = pool["passes"].astype(str).str.lower().eq("true").to_numpy()
    vote = cm.get_vote_clusters(ref["x"], ref["parents"], chapter, ref["coords"], x[comp])
    cut = pd.read_csv(CP / "cut_exploration/placed.csv.gz").set_index("id")
    head = cut.loc[pool["id"], "kmeans_12__head"].to_numpy()
    committed_vote = cut.loc[pool["id"], "kmeans_12__neighbour"].to_numpy()
    if not (np.array_equal(vote[passes], committed_vote[passes]) and (committed_vote[~passes] < 0).all()):
        raise SystemExit("the vote does not reproduce the committed placement")
    head = np.where(head >= 0, head, -1)
    margin = pool["margin"].astype(float).to_numpy()
    sets = get_sets(chapter, ref["y"], passes, vote, head, margin, CLUSTERS, seed)
    summary = json.loads((CP / "placement" / rf.NAME / "placement_summary.json").read_text())
    thresholds = summary["thresholds"]
    out = []
    for r in sets.to_dict("records"):
        is_ref = r["role"] == "reference"
        src = ref["sample"].iloc[r["row"]] if is_ref else pool.iloc[r["row"]]
        out.append({**r, "label": labels[str(r["cluster"])], "id": src["id"], "group": src["group"],
                    "term": src["term"], "year": None if is_ref else pool.iloc[r["row"]]["year"],
                    "source_threshold": None if is_ref else thresholds[str(src["group"])],
                    "vote": None if is_ref else int(vote[r["row"]]),
                    "head": None if is_ref else int(head[r["row"]])})
    cands = pd.DataFrame(out)
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = OUT / "candidates.csv.tmp"
    cands.to_csv(tmp, index=False)
    tmp.replace(OUT / "candidates.csv")
    texts_ref = pd.read_parquet(data / "case3_rebuild/speech_map" / rf.NAME / "sample.parquet", columns=["id", "text"])
    texts_pool = pd.read_parquet(data / "case3_rebuild/placement" / rf.NAME / "passages.parquet", columns=["id", "text"])
    text = dict(zip(texts_ref["id"], texts_ref["text"])) | dict(zip(texts_pool["id"], texts_pool["text"]))
    lines = ["# Worked-example candidates, presidents and companies (local, holds text)", ""]
    for r in cands.to_dict("records"):
        extra = "" if r["role"] == "reference" else (
            f"; {r['year']}; margin {r['score']:.4f} against the {r['group']} threshold "
            f"{r['source_threshold']:.4f}; vote cluster {r['vote']}, head cluster {r['head']}")
        lines += [f"## cluster {r['cluster']} ({r['label']}) / {r['role']} / {r['group']}, {r['term']}{extra}",
                  "", f"id: {r['id']}", "", str(text[r["id"]]), ""]
    local = data / "chapter2_additions/worked_example"
    local.mkdir(parents=True, exist_ok=True)
    (local / "case3_candidates.md").write_text("\n".join(lines))
    commit, dirty = rc.get_code_state(REPO)
    rc.set_record(OUT, rc.StepRecord(
        step="chapter2_case3_worked_example_candidates",
        script="scripts/get_chapter2_case3_worked_example.py",
        code_commit=commit, code_dirty=dirty,
        inputs=[rc.get_file_ref("placement", CP / "placement" / rf.NAME / "placed.csv.gz", REPO, data),
                rc.get_file_ref("cut_exploration", CP / "cut_exploration/placed.csv.gz", REPO, data),
                rc.get_file_ref("labels", CP / "label_review/chapter_labels.json", REPO, data)],
        outputs=[rc.get_file_ref("candidates", OUT / "candidates.csv", REPO, data),
                 rc.get_file_ref("local_text", local / "case3_candidates.md", REPO, data)],
        seeds={"manifest": "seeds/analysis_seed_manifest_v2.json", "positions": {"draw": SEED_POSITION},
               "values": {"draw": seed}},
        parameters={"clusters": list(CLUSTERS), "cut": "chapter's k-means at K 12",
                    "head": "reap_1024_256_d0.1", "reject_share": summary["reject_share"]},
        environment=rc.get_versions(), created_at_utc=rc.get_now(),
        notes=["Oliver chooses among the candidates. Cluster names are the chapter's, pending the "
               "cluster label review."]))
    print(cands.drop(columns=["label", "score_kind"]).to_string(index=False))


if __name__ == "__main__":
    main()
