"""Who and what sits in cluster 1 of the third case's reference map (the chapter's 12-cluster cut;
the cluster label review reads it as one speaker), for the discussion of Chapter 2.

Writes, with no passage text:
- ``cluster1_reference.csv``: the map's units in cluster 1 and in all clusters, by presidential term,
  and the share of each term's units that fall in cluster 1;
- ``cluster1_reference_detail.json``: cluster 1's units by kind of document (stratum), by source and
  by subject code;
- ``cluster1_company_by_year.csv`` and ``cluster1_company_by_term.csv``: placed company passages and
  the share placed in cluster 1, calls and reports apart, under the neighbour vote and the projection
  head.

Side effects: reads the committed reference, the committed placements and the local map sample;
writes ``results/corporate_presidential/case3_rebuild/label_review/cluster1/``.
Exports: ``get_share_table``, ``main``.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from chapter2_additions import reference as rf  # noqa: E402
from source_combinations import records as rc  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
CP = REPO / "results/corporate_presidential/case3_rebuild"
OUT = CP / "label_review/cluster1"
COMPANY = ["calls_prepared", "calls_answers", "calls_questions", "reports"]
RULES = {"vote": "kmeans_12__neighbour", "head": "kmeans_12__head"}


def get_share_table(frame: pd.DataFrame, by: list[str], flag: str) -> pd.DataFrame:
    """Rows of ``frame`` and the number and share with ``flag`` true, grouped by ``by``. Pure."""
    g = frame.groupby(by)[flag]
    return pd.DataFrame({"passages": g.size(), "in_cluster_1": g.sum(), "share": g.mean()}).reset_index()


def _write(frame: pd.DataFrame, name: str) -> Path:
    tmp = OUT / f"{name}.tmp"
    frame.to_csv(tmp, index=False)
    tmp.replace(OUT / name)
    return OUT / name


def main() -> None:
    """See the module docstring for side effects."""
    data = Path(os.environ["REAP_DATA"]).expanduser()
    local = data / "case3_rebuild/speech_map" / rf.NAME / "sample.parquet"
    ref = rf.get_committed_reference(REPO)
    sample = pd.read_parquet(local, columns=["id", "stratum"])
    if list(sample["id"]) != list(ref["id"]):
        raise SystemExit("the local map sample and the committed reference list different units")
    ref = ref.assign(stratum=sample["stratum"].to_numpy(), c1=ref["chapter_cluster"].eq(1))
    placed_path = CP / "cut_exploration/placed.csv.gz"
    years_path = CP / "placement" / rf.NAME / "placed.csv.gz"
    placed = pd.read_csv(placed_path)
    years = pd.read_csv(years_path, usecols=["id", "year"])
    comp = placed[
        placed["kind"].eq("out_of_sample")
        & placed["group"].isin(COMPANY)
        & placed[RULES["vote"]].ge(0)
    ].merge(years, on="id", how="left", validate="one_to_one")
    if len(comp) != 11218 or bool(comp["year"].isna().to_numpy().any()):
        raise SystemExit("placed company passages differ from Table 2.6 or lack a year")
    comp = comp.assign(source=comp["group"].map(lambda g: "calls" if g.startswith("calls") else "reports"))
    OUT.mkdir(parents=True, exist_ok=True)
    outputs = [_write(get_share_table(ref, ["term"], "c1"), "cluster1_reference.csv")]
    one = pd.DataFrame(ref.loc[ref["c1"]])
    detail = {
        k: {str(a): int(b) for a, b in pd.Series(one[k]).value_counts().items()}
        for k in ("stratum", "group", "subject")
    }
    (OUT / "cluster1_reference_detail.json").write_text(json.dumps({"units": int(len(one)), **detail}, indent=1) + "\n")
    outputs.append(OUT / "cluster1_reference_detail.json")
    for name, by in (("cluster1_company_by_year.csv", ["source", "year"]), ("cluster1_company_by_term.csv", ["source", "term"])):
        tables = [
            get_share_table(comp.assign(flag=comp[col].eq(1)), by, "flag").assign(rule=rule)
            for rule, col in RULES.items()
        ]
        outputs.append(_write(pd.DataFrame(pd.concat(tables, ignore_index=True)), name))
    commit, dirty = rc.get_code_state(REPO)
    rc.set_record(OUT, rc.StepRecord(
        step="chapter2_cluster1_profile", script="scripts/get_chapter2_cluster1_profile.py",
        code_commit=commit, code_dirty=dirty,
        inputs=[rc.get_file_ref("placed", placed_path, REPO, data), rc.get_file_ref("years", years_path, REPO, data),
                rc.get_file_ref("map_sample", local, REPO, data)],
        outputs=[rc.get_file_ref("table", p, REPO, data) for p in outputs],
        seeds={}, parameters={"cluster": 1, "cut": "chapter's k-means at K 12", "rules": RULES},
        environment=rc.get_versions(), created_at_utc=rc.get_now(),
        notes=["Descriptive counts; no draw."]))
    print(pd.read_csv(OUT / "cluster1_reference.csv").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
