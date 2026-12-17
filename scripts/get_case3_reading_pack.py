"""Reading pack for interpreting the clusters of a reference map with its out-of-sample data.

For each cluster of one cut, draws up to ``--per`` passages of each reference source and of each
out-of-sample source projected into the cluster (neighbour rule, with the background comparison),
in a fixed order from a salted hash, so the same passages come back on every run. Writes the
passages with text to a local Markdown file under $REAP_DATA (text never enters the repository)
and the drawn ids, without text, to the committed review folder of the map.

Each passage is tagged with its presidential term (reference) or company and term (out-of-sample).
Top words come from cluster_profile.json and are descriptive only.

Usage: python scripts/get_case3_reading_pack.py --name env_centred [--cut two_level] [--per 8]
Exports: ``get_draw``, ``main``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_case3_rebuild as rb  # noqa: E402

OUT_OF_SAMPLE_KINDS = ("out_of_sample", "written")  # 'written' in placement files made before the split
WORDS = 90  # words shown per passage unless --words says otherwise


def get_draw(frame: pd.DataFrame, per: int, salt: str) -> pd.DataFrame:
    """Up to ``per`` rows per (cluster, group), in the order of a salted SHA-256 of the id. Pure."""
    order = frame["id"].map(lambda i: hashlib.sha256(f"{salt}|{i}".encode()).hexdigest())
    return pd.DataFrame(frame.assign(o=order).sort_values("o").groupby(["cluster", "group"], sort=True).head(per).drop(columns="o"))


def main() -> None:
    """Side effects: reads the map's committed cluster file and placement, and the local passage
    text; writes $REAP_DATA/case3_rebuild/review/<name>/reading_<cut>.md and the committed
    review/<name>/reading_<cut>_ids.csv."""
    a = argparse.ArgumentParser(description="Reading pack for the clusters of a reference map with its out-of-sample data.")
    a.add_argument("--name", required=True)
    a.add_argument("--cut", default="two_level", choices=["two_level", "islands", "islands_smaller", "rule_now"])
    a.add_argument("--per", type=int, default=8)
    a.add_argument("--words", type=int, default=WORDS)
    args = a.parse_args()
    local_map, map_out = rb._map_dirs(args.name)
    sample = pd.read_parquet(local_map / "sample.parquet")[["id", "group", "text"]]
    rules = pd.read_csv(map_out / "clusters_by_rule.csv")
    rules = pd.DataFrame({"id": rules["id"], "cluster": rules[args.cut]})
    ref = sample.merge(rules, on="id").assign(role="reference")
    ref = ref.merge(pd.read_csv(map_out / "sample.csv")[["id", "term"]], on="id").assign(tag=lambda f: f["term"])
    placed = pd.read_csv(rb.OUT / "placement" / args.name / "placed.csv.gz", keep_default_na=False)
    placed = placed.loc[placed["kind"].isin(list(OUT_OF_SAMPLE_KINDS)) & (placed[f"{args.cut}_cluster"] >= 0)]
    detail = json.loads((map_out / "cluster_profile.json").read_text())["rules"][args.cut]["clusters"]
    terms = pd.read_csv(map_out / "sample.csv")[["id", "group", "term"]].merge(rules, on="id")
    sector = dict(zip(*[pd.read_csv(rb.OUT / "extension" / "company_set.csv")[c] for c in ("company_unit", "sector")]))
    text = pd.read_parquet(rb._dd("placement", args.name) / "passages.parquet")[["id", "text"]]
    oos = pd.DataFrame({"id": placed["id"], "group": placed["group"], "cluster": placed[f"{args.cut}_cluster"],
                        "tag": placed["owner"].astype(str) + "|" + placed["term"].astype(str)}).merge(text, on="id").assign(role="out-of-sample")
    if bool(ref["cluster"].isna().any()) or len(oos) != len(placed):
        raise SystemExit("a passage has no cluster or no text")
    counts = pd.concat([ref, oos]).groupby(["cluster", "role", "group"]).size()
    draw = get_draw(pd.DataFrame(pd.concat([ref.loc[ref["cluster"] >= 0], oos], ignore_index=True)), args.per, f"c3-reading-{args.name}-{args.cut}")
    lines = [f"# Reading pack: {args.name}, cut {args.cut}, neighbour rule; up to {args.per} passages per cluster and source", ""]
    for c in sorted(set(draw["cluster"].astype(int))):
        sub = draw.loc[draw["cluster"] == c]
        n = counts.loc[c]
        pres = terms.loc[terms["cluster"] == c]
        firms = placed.loc[placed[f"{args.cut}_cluster"] == c, "owner"].map(lambda o: sector.get(o, "unknown"))
        lines += [f"## Cluster {c}", "In the cluster: " + "; ".join(f"{k[0]} {k[1]} {v}" for k, v in n.items()),
                  "Top words: " + ", ".join(detail[str(c)]["words"][:10]),
                  "Reference passages by term: " + ", ".join(f"{k} {v}" for k, v in pres["term"].value_counts().items()),
                  "Projected company passages by sector: " + ", ".join(f"{k} {v}" for k, v in firms.value_counts().head(6).items()), ""]
        for (role, group), part in sub.groupby(["role", "group"], sort=False):
            lines.append(f"### {role}: {group}")
            lines += [f"- [{g}] {' '.join(str(t).split()[:args.words])}" for g, t in zip(part["tag"], part["text"])]
            lines.append("")
    path = rb._dd("review", args.name) / f"reading_{args.cut}.md"
    path.write_text("\n".join(lines))
    rb._write_frame(rb.OUT / "review" / args.name / f"reading_{args.cut}_ids.csv", pd.DataFrame(draw[["cluster", "role", "group", "id"]]))
    print(path, len(draw), "passages")


if __name__ == "__main__":
    main()
