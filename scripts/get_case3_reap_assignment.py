"""Case-3 out-of-sample assignment as in REAP's earlier case studies, beside the neighbour vote.

The AI-art case study gave every out-of-sample passage the reference cluster whose centroid is
nearest to its projected position (REAP/scripts/run_ai_art_oos_demo.py). The Korean forest study
then applied REAP's conformal filter (REAP/src/reap/filter.py, protocol section 16): a passage is
kept when it is typical of its cluster. This script does both on a case-3 presidential map, for
each placement method:
- the neighbour rule's position (similarity-weighted mean map position of the nearest map passages);
- each projection head's position.

It compares the nearest-centroid cluster with the neighbour vote's cluster. Only passages that
pass the off-subject comparison are used. EXPLORATORY.

Usage: python scripts/get_case3_reap_assignment.py --name env_pres_only_centred
Exports: ``ALPHA``, ``get_nearest_centroid``, ``main``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_case3_head as hd  # noqa: E402
import run_case3_rebuild as rb  # noqa: E402
from reap import filter as rf  # noqa: E402

ALPHA = rf.DEFAULT_ALPHA  # REAP's pre-registered level (protocol section 16), as in the Korean forest study


def get_nearest_centroid(y_probe: np.ndarray, y_ref: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """The reference cluster whose centroid (mean map position) is nearest to each probe. Pure."""
    ids = np.array(sorted(set(labels.tolist())))
    centroids = np.stack([y_ref[labels == c].mean(axis=0) for c in ids])
    d2 = ((y_probe[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
    return ids[np.argmin(d2, axis=1)]


def main() -> None:
    """Side effects: reads the map, the placement and the head results; writes
    head/<name>/reap_assignment.csv.gz and reap_assignment.json."""
    a = argparse.ArgumentParser(description="REAP's nearest-centroid assignment and conformal filter on a case-3 map.")
    a.add_argument("--name", default="env_pres_only_centred")
    args = a.parse_args()
    ref = hd.get_reference(args.name)
    placed, x, _ = hd.get_pool(args.name)
    by_rule = pd.read_csv(rb.OUT / "head" / args.name / "placed_by_rule.csv.gz", keep_default_na=False)
    if list(by_rule["id"]) != list(placed["id"]):
        raise SystemExit("the head results and the placement list different passages")
    rows = (by_rule["kind"].isin(["out_of_sample", "validation"]) & by_rule["passes"].astype(str).str.lower().eq("true")).to_numpy()
    labels = ref["labels"]
    positions = {"neighbour": hd.get_neighbour_positions(x[rows], ref["x"], ref["y"])}
    for key in hd.HEADS:
        positions[key] = np.load(rb.OUT / "head" / args.name / f"pool_positions__{key}.npz")["consensus"][rows]
    vote = by_rule.loc[rows, "neighbour__two_level"].to_numpy()
    sub = pd.DataFrame(by_rule.loc[rows, ["id", "kind", "group"]]).reset_index(drop=True)
    record: dict[str, object] = {"schema_version": "1.0", "map": args.name, "alpha": ALPHA, "passages": int(rows.sum()),
                                 "cut": "two_level", "methods": {}}
    for key, y in positions.items():
        centroid = get_nearest_centroid(y, ref["y"], labels)
        cal = rf.calibrate(ref["y"], labels, y, centroid, alpha=ALPHA)
        keep = rf.apply(y, centroid, cal)
        sub[f"{key}__centroid"], sub[f"{key}__conformal_keep"] = centroid, keep
        record["methods"][key] = {  # type: ignore[index]
            "same_cluster_as_the_neighbour_vote": round(float((centroid == vote).mean()), 4),
            "kept_by_the_conformal_filter": {str(g): round(float(keep[(sub["group"] == g).to_numpy()].mean()), 4) for g in sorted(set(sub["group"]))},
            "same_cluster_as_the_neighbour_vote_by_source": {str(g): round(float((centroid == vote)[(sub["group"] == g).to_numpy()].mean()), 4)
                                                             for g in sorted(set(sub["group"]))}}
    out = rb.OUT / "head" / args.name
    rb._write_frame(out / "reap_assignment.csv.gz", sub)
    rb._write_json(out / "reap_assignment.json", record | {"built_at_utc": rb.rc.get_now(), "code_commit": rb.rc.get_code_state(rb.REPO)[0]})
    print(pd.DataFrame({k: v["same_cluster_as_the_neighbour_vote_by_source"] for k, v in record["methods"].items()}).T.to_string())  # type: ignore[union-attr]
    print(pd.DataFrame({k: v["kept_by_the_conformal_filter"] for k, v in record["methods"].items()}).T.to_string())  # type: ignore[union-attr]


if __name__ == "__main__":
    main()
