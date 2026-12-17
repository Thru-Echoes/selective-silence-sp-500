"""Share of placed company passages that land in the all-units map's passing-mention clusters, by
source and presidential term.

The passing-mention clusters are two-level clusters 9, 10, 11, 16, 23 and 27 of
``env_pres_unit_centred`` (read in ``reading/env_pres_unit_centred__two_level.json``): clusters
where the environment is one item in a list. Counts are unweighted (no inclusion weights of the
environmental-language sample). EXPLORATORY.

Usage: python scripts/get_case3_passing_share.py
Exports: ``PASSING``, ``get_share``, ``main``.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "results" / "corporate_presidential" / "case3_rebuild"
MAP = "env_pres_unit_centred"
PASSING = (9, 10, 11, 16, 23, 27)


def get_share(placed: pd.DataFrame) -> pd.DataFrame:
    """Rows per source and term: placed passages and the share in passing-mention clusters. Pure."""
    p = pd.DataFrame(placed.loc[(placed["kind"] == "out_of_sample") & (placed["two_level_cluster"] >= 0)])
    p["passing"] = p["two_level_cluster"].isin(list(PASSING))
    g = p.groupby(["group", "term"])["passing"]
    return pd.DataFrame({"placed": g.size(), "in_passing_clusters": g.sum(), "share": g.mean().round(4)}).reset_index()


def main() -> None:
    """Side effects: reads the committed placement; writes placement/<map>/passing_share_by_term.csv."""
    placed = pd.read_csv(ROOT / "placement" / MAP / "placed.csv.gz", keep_default_na=False)
    out = get_share(placed)
    out.to_csv(ROOT / "placement" / MAP / "passing_share_by_term.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
