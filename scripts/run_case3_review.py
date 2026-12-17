"""Case 3: the map's clusters with the placed text under each pairing of a cut and a rule, as
pictures and as review sheets for reading by hand. EXPLORATORY.

Plan: docs/2026-11-22-case3-map-figures-and-review-sheets.md. Pairings: the cuts ``two_level``
(11 clusters), ``fine`` (23) and ``islands`` (HDBSCAN islands of at least 2% of the map, 9), each
with the neighbour rule and with the projection head ``reap_1024_256_d0.1``. Subcommands:

    place    the cluster of every pool passage under each pairing, with its picture position.
             The neighbour rule is run again and must reproduce the placement's clusters; the head
             votes among the nearest map passages around its kept position, leaving out map
             passages in no island, as the neighbour rule does. Writes placed_by_pairing.csv.gz
             and pairings.json.
    figure   one picture per pairing: the map by itself and with the placed text, coloured by cluster
    sheets   one review sheet (xlsx, one worksheet) per pairing under $REAP_DATA, with passage text;
             commits only the ids drawn, the counts and the seed (drawn__<cut>__<rule>.csv, sheets.json)

Committed outputs go to results/corporate_presidential/case3_rebuild/review/<map>/; none holds
passage text. Seed by position in seeds/analysis_seed_manifest_v2.json: 47, the draw of the sheets.
No rule or cut is declared better here; the sheets are for the researcher's reading.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_case3_head as hd  # noqa: E402
import run_case3_rebuild as rb  # noqa: E402
from case3_rebuild import projection as pj  # noqa: E402
from case3_rebuild import review as rv  # noqa: E402
from source_combinations import records as rc  # noqa: E402

HEAD = "reap_1024_256_d0.1"
RULES = ("neighbour", HEAD)
RULE_NAMES = {"neighbour": "the neighbour rule", HEAD: "the projection head with 1,024 and 256 units, dropout 0.1"}
CUTS = ("two_level", "fine", "islands")
CUT_KINDS = {"two_level": "two-level k-means, split cutoff 0.5", "fine": "two-level k-means, split cutoff 0.3, smallest cluster 1%", "islands": "HDBSCAN, smallest cluster 2%"}
SIZE = rv.SampleSize(map_passages=10, placed_passages=8)
SEED_POSITION = 47


def _out(name: str) -> Path:
    return rb.OUT / "review" / name


def get_cut_names(cuts: dict[str, np.ndarray]) -> dict[str, str]:
    """A name per cut with its number of clusters, e.g. 'two-level cut, 11 clusters'. Pure."""
    return {c: f"{CUT_KINDS[c]}, {len(set(v.tolist()) - {-1})} clusters" for c, v in cuts.items()}


def get_map_cuts(name: str) -> dict[str, np.ndarray]:
    """The three cuts of the map, one cluster per map passage (-1: in no island). Reads committed
    files; stops when they do not describe the map's passages in its order or the islands of the
    two cluster files differ."""
    folder = rb.OUT / "speech_map" / name
    m = np.load(rb.OUT / "head" / name / "map_positions.npz")
    rules, finer = pd.read_csv(folder / "clusters_by_rule.csv"), pd.read_csv(folder / "finer_clusters.csv")
    if list(rules["id"]) != list(m["ids"]) or list(finer["id"]) != list(m["ids"]):
        raise SystemExit("the cluster files do not match the map's passages")
    if not np.array_equal(rules["islands"].to_numpy(), finer["islands"].to_numpy()):
        raise SystemExit("the two cluster files give different islands")
    cuts = {"two_level": m["two_level"], "fine": m["fine"], "islands": rules["islands"].to_numpy()}
    if not np.array_equal(cuts["two_level"], rules["two_level"].to_numpy()) or not np.array_equal(cuts["fine"], finer[hd.CUTS["fine"]].to_numpy()):
        raise SystemExit("the map's kept cuts differ from its cluster files")
    return cuts


def get_cluster_words(name: str) -> dict[str, dict[int, str]]:
    """The words of each cluster under each cut, seven at most. Reads committed files."""
    folder = rb.OUT / "speech_map" / name
    profile = json.loads((folder / "cluster_profile.json").read_text())["rules"][hd.CUTS["two_level"]]["clusters"]
    versions = json.loads((folder / "finer_clusters.json").read_text())["versions"]
    return {"two_level": {int(c): ", ".join(v["words"][:7]) for c, v in profile.items()},
            "fine": {int(c): ", ".join(v["words"][:7]) for c, v in versions[hd.CUTS["fine"]]["clusters_detail"].items()},
            "islands": {int(c): ", ".join(v["words"][:7]) for c, v in versions["islands"]["clusters_detail"].items()}}


def run_place(args: argparse.Namespace) -> None:
    """Give every pool passage a cluster under each pairing. Side effects: reads the map and pool
    vectors from the local data folder and the committed placement and head results; writes
    placed_by_pairing.csv.gz and pairings.json. Stops when the neighbour rule does not reproduce the
    placement, or the head does not reproduce its own placement at the two-level cuts."""
    from source_combinations import placement as pl

    ref, cuts = hd.get_reference(args.name), get_map_cuts(args.name)
    head_dir = rb.OUT / "head" / args.name
    placed, x, _ = hd.get_pool(args.name)
    by_rule = pd.read_csv(head_dir / "placed_by_rule.csv.gz", keep_default_na=False)
    if list(by_rule["id"]) != list(placed["id"]):
        raise SystemExit("the head's placement and the pool do not hold the same passages")
    m = np.load(head_dir / "map_positions.npz")
    if list(m["ids"]) != list(ref["sample"]["id"]):
        raise SystemExit("the kept map positions do not match the map")
    y_head = np.load(head_dir / f"pool_positions__{HEAD}.npz")["consensus"]
    passes = placed["passes"].astype(str).str.lower().eq("true").to_numpy()
    frame = pd.DataFrame(placed[["kind", "id", "group", "term", "owner"]]).assign(passes=passes)
    checks: dict[str, str] = {}
    vote_size: dict[str, int] = {}
    for cut in CUTS:
        labels = cuts[cut]
        keep = labels >= 0
        cal = pl.get_calibration(ref["x"][keep], ref["parents"][keep], labels[keep])
        proj = pj.get_projection(x, ref["x"][keep], labels[keep], ref["coords"][keep], cal.k, -np.inf)
        vote_size[cut] = int(cal.k)
        n = np.where(passes, proj["cluster"].to_numpy(), -1)
        frame[f"neighbour__{cut}"], frame[f"neighbour__{cut}_share"] = n, np.round(proj["vote_share"].to_numpy(), 4)
        frame[f"neighbour__{cut}_x"], frame[f"neighbour__{cut}_y"] = np.round(proj["x"].to_numpy(), 4), np.round(proj["y"].to_numpy(), 4)
        h = rv.get_head_placement(y_head, m["consensus"], labels, ref["coords"], passes, hd.VOTE)
        frame[f"{HEAD}__{cut}"], frame[f"{HEAD}__{cut}_share"] = h["cluster"].to_numpy(), np.round(h["share"].to_numpy(), 4)
        frame[f"{HEAD}__{cut}_x"], frame[f"{HEAD}__{cut}_y"] = np.round(h["x"].to_numpy(), 4), np.round(h["y"].to_numpy(), 4)
        known = {"two_level": by_rule["neighbour__two_level"], "fine": by_rule["neighbour__fine"], "islands": placed["islands_cluster"]}[cut]
        if not np.array_equal(n, known.to_numpy()):
            raise SystemExit(f"the neighbour rule does not reproduce the placement at the {cut} cut")
        checks[f"neighbour__{cut}"] = "reproduces " + ("placement/<map>/placed.csv.gz" if cut == "islands" else "head/<map>/placed_by_rule.csv.gz")
        if cut != "islands":
            if not np.array_equal(h["cluster"].to_numpy(), by_rule[f"{HEAD}__{cut}"].to_numpy()):
                raise SystemExit(f"the head does not reproduce its own placement at the {cut} cut")
            checks[f"{HEAD}__{cut}"] = "reproduces head/<map>/placed_by_rule.csv.gz"
    if not np.allclose(frame["neighbour__two_level_x"], by_rule["neighbour_x"], atol=1e-4) or not np.allclose(
            frame[f"{HEAD}__two_level_x"], by_rule[f"{HEAD}_x"], atol=1e-4):
        raise SystemExit("the picture positions differ from the head's placement")
    out = _out(args.name)
    rb._write_frame(out / "placed_by_pairing.csv.gz", frame)
    real = frame["kind"].isin(list(hd.sm.PROJECTED_KINDS)).to_numpy()
    summary: dict[str, Any] = {}
    for cut in CUTS:
        a, b = frame[f"neighbour__{cut}"].to_numpy(), frame[f"{HEAD}__{cut}"].to_numpy()
        both = real & (a >= 0) & (b >= 0)
        summary[cut] = {
            "clusters": int(cuts[cut].max()) + 1, "map_passages_in_no_cluster": int((cuts[cut] < 0).sum()),
            "placed": {r: {g: int((real & (frame["group"] == g).to_numpy() & (frame[f"{r}__{cut}"].to_numpy() >= 0)).sum()) for g in rv.SOURCE_ORDER}
                       for r in RULES},
            "placed_by_both_rules": int(both.sum()), "of_those_in_the_same_cluster": int((a[both] == b[both]).sum()),
            "placed_by_the_neighbour_rule_only": int((real & (a >= 0) & (b < 0)).sum()), "placed_by_the_head_only": int((real & (a < 0) & (b >= 0)).sum())}
    rb._write_json(out / "pairings.json", {
        "schema_version": "1.0", "map": args.name, "rules": list(RULES), "cuts": {c: get_cut_names(cuts)[c] for c in CUTS},
        "what": "every passage of the placement pool given a cluster under each cut of the map with the neighbour rule and with one projection "
                "head. A passage has a cluster only when it passes the placement's background comparison and one cluster holds at least half "
                "the vote. Map passages in no island are left out of the vote under both rules. EXPLORATORY.",
        "vote_size": {"neighbour": vote_size, "head": hd.VOTE}, "checks": checks, "pool_passages": int(len(frame)),
        "eligible_passages": int(real.sum()), "results": summary, "built_at_utc": rc.get_now(), "code_commit": rc.get_code_state(rb.REPO)[0]})
    for cut in CUTS:
        v = summary[cut]
        print(f"{cut:10s} both {v['placed_by_both_rules']:6d} same {v['of_those_in_the_same_cluster']:6d} "
              f"neighbour only {v['placed_by_the_neighbour_rule_only']:5d} head only {v['placed_by_the_head_only']:5d}")


def run_figure(args: argparse.Namespace) -> None:
    """One picture per pairing. Side effects: reads committed files; writes map__<cut>__<rule>.png."""
    out = _out(args.name)
    frame = pd.read_csv(out / "placed_by_pairing.csv.gz", keep_default_na=False)
    m, cuts = np.load(rb.OUT / "head" / args.name / "map_positions.npz"), get_map_cuts(args.name)
    dims = int(json.loads((rb._map_dirs(args.name)[1] / "selection.json").read_text())["chosen"]["n_components"])
    real = frame["kind"].isin(list(hd.sm.PROJECTED_KINDS))
    for cut in CUTS:
        for rule in RULES:
            on = real & (frame[f"{rule}__{cut}"] >= 0)
            placed = pd.DataFrame({"group": frame.loc[on, "group"], "cluster": frame.loc[on, f"{rule}__{cut}"],
                                   "x": frame.loc[on, f"{rule}__{cut}_x"], "y": frame.loc[on, f"{rule}__{cut}_y"]})
            path = out / f"map__{cut}__{rule}.png"
            rv.set_pairing_figure(m["flat"], cuts[cut], placed, f"'{args.name}': {get_cut_names(cuts)[cut]}, text placed by {RULE_NAMES[rule]}", path,
                                 dims)
            print(path)


def get_passage_info(name: str) -> pd.DataFrame:
    """Term, who speaks, date, context and text of every map and pool passage, indexed by id. Reads
    the local data folder."""
    sample = pd.read_parquet(rb._dd("speech_map", name) / "sample.parquet", columns=["id", "term", "owner", "date", "context", "text"])
    pool = pd.read_parquet(rb._dd("placement", name) / "passages.parquet", columns=["id", "kind", "term", "owner", "text"])
    pool = pool.loc[pool["kind"].isin(list(hd.sm.PROJECTED_KINDS))].drop(columns="kind")
    table = pd.read_parquet(rb._dd("table") / "passages.parquet", columns=["id", "date", "context"])
    pool = pool.merge(table, on="id", how="left", validate="one_to_one")
    both = pd.concat([sample, pool], ignore_index=True)
    if both["id"].duplicated().any():
        raise SystemExit("a passage is both in the map and in the pool")
    return both.set_index("id")


def run_sheets(args: argparse.Namespace) -> None:
    """One review sheet per pairing. Side effects: reads committed files and the local passage text;
    writes the sheets under $REAP_DATA/case3_rebuild/review/<map>/ and, committed, the drawn ids
    (drawn__<cut>__<rule>.csv) and sheets.json. Stops when a sheet exists unless ``--replace``."""
    out, local = _out(args.name), rb._dd("review", args.name)
    frame = pd.read_csv(out / "placed_by_pairing.csv.gz", keep_default_na=False)
    m, cuts, words = np.load(rb.OUT / "head" / args.name / "map_positions.npz"), get_map_cuts(args.name), get_cluster_words(args.name)
    seed = rb.get_seeds()[SEED_POSITION]
    info = get_passage_info(args.name)
    real = frame.loc[frame["kind"].isin(list(hd.sm.PROJECTED_KINDS))].set_index("id")
    record: dict[str, Any] = {}
    for ci, cut in enumerate(CUTS):
        map_frame = pd.DataFrame({"id": m["ids"], "group": m["group"], "cluster": cuts[cut]})
        for ri, rule in enumerate(RULES):
            other = RULES[1 - ri]
            path = local / f"review__{cut}__{rule}.xlsx"
            if path.exists() and not args.replace:
                raise SystemExit(f"{path.name} exists; pass --replace to write it again")
            mine = real.loc[real[f"{rule}__{cut}"] >= 0]
            placed_frame = pd.DataFrame({"id": mine.index, "group": mine["group"].to_numpy(), "cluster": mine[f"{rule}__{cut}"].to_numpy()})
            draw = rv.get_review_draw(map_frame, placed_frame, SIZE, np.random.default_rng([seed, ci]), np.random.default_rng([seed, ci, ri + 1]))
            rows = rv.get_sheet_rows(draw, info, real[f"{other}__{cut}"], real[f"{rule}__{cut}_share"])
            clusters = []
            for c in sorted(set(cuts[cut].tolist()), key=lambda c: (c < 0, c)):
                sub = mine.loc[mine[f"{rule}__{cut}"] == c, "group"]
                clusters.append({"cluster": c, "words": words[cut].get(c, ""), "map_passages": int((cuts[cut] == c).sum()), "placed_passages": int(len(sub)),
                                 "placed_by_source": ", ".join(f"{rv.SOURCE_NAMES[g]} {int((sub == g).sum()):,}" for g in rv.SOURCE_ORDER if (sub == g).any())})
            rv.set_review_sheet(rows, pd.DataFrame(clusters), f"Case 3 review sheet: {get_cut_names(cuts)[cut]}, text placed by {RULE_NAMES[rule]}",
                                RULE_NAMES[other], path)
            rb._write_frame(out / f"drawn__{cut}__{rule}.csv", pd.DataFrame(rows[["n", "cluster", "role", "id", "group"]]))
            record[f"{cut}__{rule}"] = {"sheet": f"$REAP_DATA/case3_rebuild/review/{args.name}/{path.name}", "rows": int(len(rows)),
                                        "map_rows": int((rows["role"] == "map").sum()), "placed_rows": int((rows["role"] == "placed").sum()),
                                        "drawn_ids_sha256": hashlib.sha256("\n".join(rows["id"]).encode()).hexdigest()}
            print(f"{path.name}: {len(rows)} rows")
    rb._write_json(out / "sheets.json", {
        "schema_version": "1.0", "map": args.name, "seed_position": SEED_POSITION, "seed_manifest": "seeds/analysis_seed_manifest_v2.json",
        "draw": "for each cluster, up to map_passages passages that formed the map and up to placed_passages passages placed by the rule, each "
                "drawn at random and spread over the sources in turn. The map draw takes the generator [seed, cut number], so both sheets of a "
                "cut show the same map passages; the placed draw takes [seed, cut number, rule number]. Map passages in no island get a block "
                "of their own. The sheets hold text and stay in the local data folder.",
        "sample_size": SIZE.model_dump(), "cut_numbers": {c: i for i, c in enumerate(CUTS)}, "rule_numbers": {r: i + 1 for i, r in enumerate(RULES)},
        "sheets": record, "built_at_utc": rc.get_now(), "code_commit": rc.get_code_state(rb.REPO)[0]})


def main() -> None:
    p = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    for cmd in ("place", "figure", "sheets"):
        s = sub.add_parser(cmd)
        s.add_argument("--name", required=True)
        if cmd == "sheets":
            s.add_argument("--replace", action="store_true")
    args = p.parse_args()
    {"place": run_place, "figure": run_figure, "sheets": run_sheets}[args.cmd](args)


if __name__ == "__main__":
    main()
