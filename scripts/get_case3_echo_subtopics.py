"""Echo and timing tests by environmental subtopic and for energy, on a presidential reference map.

Added after the aggregate echo test and its timing check (docs/2026-11-23-case3-echo-test-plan.md,
last section). Each passage gets: its lean (closeness to Trump-term map passages minus Obama- and
Biden-term ones), its Democratic timing lean (Biden minus Obama) and Republican timing lean (Trump
II minus Trump I), and, where the map has enough passages on the passage's own subtopic on both
sides, a within-subtopic lean measured only against map passages of that subtopic. Passages are
company environmental passages (by subtopic, and those also coded energy), energy-only company
passages (not on the map's subject; added here), and the presidential passages not in the map
(positive control).

Usage: python scripts/get_case3_echo_subtopics.py [--name env_pres_only_pilot_centred]
Exports: ``SUBTOPICS``, ``MIN_SIDE``, ``get_rows``, ``main``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import get_case3_echo_test as et  # noqa: E402
import get_case3_echo_timing as tm  # noqa: E402
import run_case3_preliminary as pre  # noqa: E402
import run_case3_rebuild as rb  # noqa: E402
from case3_rebuild import screen as sc  # noqa: E402
from case3_rebuild import speech_map as sm  # noqa: E402

SUBTOPICS = ("climate", "air", "water", "waste_toxics_cleanup", "land_nature", "environmental_justice",
             "regulation_compliance", "sustainability_esg")  # env-concepts-v3.1
MIN_SIDE = 20  # map passages a subtopic needs in the Trump terms and in the other terms for a within-subtopic lean


def get_rows(g: pd.DataFrame, label: str, reps: int, rng: np.random.Generator) -> list[dict[str, object]]:
    """The echo contrast (Trump terms minus the others) and the two timing contrasts of one group
    of passages, for each measure present. Pure apart from ``rng``."""
    rows: list[dict[str, object]] = []
    for measure in ("lean", "lean_within"):
        gg = pd.DataFrame(g.dropna(subset=[measure]))
        if len(gg):
            row: dict[str, object] = {"label": label, "contrast": f"{measure}: trump - other", "passages": int(len(gg))}
            row.update(et.get_contrast(gg, measure, reps, rng))
            row["passages"] = int(len(gg))
            rows.append(row)
    for measure, later, earlier in (("dem_timing", "biden", "obama"), ("rep_timing", "trump_2", "trump_1")):
        r = tm.get_difference(g, measure, later, earlier, reps, rng)
        rows.append({"label": label, "contrast": f"{measure}: {later} - {earlier}", "trump_minus_other": r["difference"],
                     "lo95": r["lo95"], "hi95": r["hi95"], "passages": int(np.asarray(g["term"].isin([later, earlier])).sum())})
    return rows


def main() -> None:
    """Side effects: reads the map, the placement, the passage table, the committed codes and the
    local vector cache (encoding passages not yet cached); writes echo/<name>/subtopic_contrasts.csv
    and subtopic_record.json."""
    a = argparse.ArgumentParser(description="Echo and timing tests by subtopic and for energy.")
    a.add_argument("--name", default="env_pres_only_pilot_centred")
    a.add_argument("--reps", type=int, default=et.REPS)
    a.add_argument("--tag", default=None, help="Output folder under echo/ (default: the map name).")
    args = a.parse_args()
    ref = pre.get_map(args.name)
    sample = ref["sample"]
    base = rb.REPO / "results/corporate_presidential/env_coding" / rb.ENV_TRANCHE
    codes = pd.read_csv(base / "codes.csv", keep_default_na=False)
    codes["subs"] = codes["subtopics"].astype(str).str.split(";")
    drawn = pd.read_csv(base / "sample_ids.csv")
    weights = dict(zip(drawn["id"], 1 / drawn["incl_p"]))
    placed = pd.read_csv(rb.OUT / "placement" / args.name / "placed.csv.gz", keep_default_na=False)
    placed = pd.DataFrame(placed.loc[placed["kind"].isin(["out_of_sample", "validation"])])
    text = pd.read_parquet(rb._dd("placement", args.name) / "passages.parquet")[["id", "parent", "text"]]
    pool = placed[["id", "kind", "group", "owner", "term"]].merge(text, on="id")
    lab = rb.get_env_labels("env")
    energy_ids = set(lab.loc[lab["eligible"] & lab["subject"].eq("energy_only"), "id"])
    table = rb.get_table()
    energy = pd.DataFrame(table.loc[table["id"].isin(sorted(energy_ids)) & table["group"].isin(list(et.COMPANY)) & (table["n_words"] >= sm.MIN_WORDS),
                                    ["id", "group", "owner", "term", "parent", "text"]]).assign(kind="energy_only")
    energy = pd.DataFrame(energy.loc[pre.get_fits_encoder(list(energy["text"]))])
    energy = pd.DataFrame(energy.loc[~sc.get_screen_flags(list(energy["text"]))["screened"].to_numpy()])  # boilerplate screen, as in placement
    d = pd.concat([pool, energy], ignore_index=True).merge(codes[["id", "energy", "subs"]], on="id", how="left")
    if bool(d["subs"].isna().any()):
        raise SystemExit("a passage has no code")
    d["w"] = [weights[i] for i in d["id"]]
    x_raw, _ = rb.get_vectors(rb._dd("speech_map", "_vectors"), "e5_large_v2", list(d["id"]), list(d["text"]))
    groups = d["group"].to_numpy()
    oos = d["kind"].eq("out_of_sample").to_numpy()  # company averages from the out-of-sample passages, as in placement
    x = sm.get_centred(x_raw, groups, dict(ref["means"]) | sm.get_group_means(x_raw[oos], groups[oos]))
    parents, parents_ref = d["parent"].to_numpy(), sample["parent"].to_numpy()
    trump_ref = sample["term"].isin(et.TRUMP).to_numpy()
    d["lean"] = et.get_lean(x, parents, ref["x"], parents_ref, trump_ref, et.DRAWS, et.SEED)
    close = tm.get_term_closeness(x, parents, ref["x"], parents_ref, sample["term"].to_numpy(), et.DRAWS, et.SEED)
    d["dem_timing"], d["rep_timing"] = (close["biden"] - close["obama"]).to_numpy(), (close["trump_2"] - close["trump_1"]).to_numpy()
    map_codes = sample[["id"]].merge(codes[["id", "subs", "energy"]], on="id", how="left")
    d["lean_within"] = np.nan
    sizes: dict[str, dict[str, int]] = {}
    for s in [*SUBTOPICS, "energy"]:
        on_map = (map_codes["energy"].astype(str).str.lower().eq("true") if s == "energy" else map_codes["subs"].map(lambda v, s=s: s in v)).to_numpy()
        sizes[s] = {"trump": int((on_map & trump_ref).sum()), "other": int((on_map & ~trump_ref).sum())}
        if min(sizes[s].values()) < MIN_SIDE:
            continue
        mine = (d["kind"].eq("energy_only") if s == "energy" else d["subs"].map(lambda v, s=s: s in v)).to_numpy()
        d.loc[mine, "lean_within"] = et.get_lean(x[mine], parents[mine], ref["x"][on_map], parents_ref[on_map], trump_ref[on_map], et.DRAWS, et.SEED)
    d = et.get_split_frame(d)
    rng = np.random.default_rng(et.SEED)
    rows: list[dict[str, object]] = []
    company = d["kind"].isin(["out_of_sample", "energy_only"])
    for src in sorted(set(d.loc[company, "source"])):
        c = d.loc[company & d["source"].eq(src)]
        for s in SUBTOPICS:
            g = pd.DataFrame(c.loc[c["kind"].eq("out_of_sample") & c["subs"].map(lambda v, s=s: s in v)])
            rows += [r | {"set": "company", "source": src} for r in get_rows(g, s, args.reps, rng)]
        g = pd.DataFrame(c.loc[c["kind"].eq("out_of_sample") & c["energy"].astype(str).str.lower().eq("true")])
        rows += [r | {"set": "company", "source": src} for r in get_rows(g, "environmental and energy", args.reps, rng)]
        g = pd.DataFrame(c.loc[c["kind"].eq("energy_only")])
        rows += [r | {"set": "company", "source": src} for r in get_rows(g, "energy only", args.reps, rng)]
    for src in sorted(set(d.loc[d["kind"].eq("validation"), "source"])):
        v = d.loc[d["kind"].eq("validation") & d["source"].eq(src)]
        for s in SUBTOPICS:
            g = pd.DataFrame(v.loc[v["subs"].map(lambda vv, s=s: s in vv)])
            rows += [r | {"set": "presidential_validation", "source": src} for r in get_rows(g, s, args.reps, rng)]
    out = rb.OUT / "echo" / (args.tag or args.name)
    rb._write_frame(out / "subtopic_contrasts.csv", pd.DataFrame(rows))
    rb._write_json(out / "subtopic_record.json", {
        "schema_version": "1.0", "map": args.name, "added_after_first_results": True,
        "map_passages_by_subtopic_and_side": sizes, "min_map_passages_per_side_for_within_lean": MIN_SIDE,
        "energy_only": "company passages coded energy and not environmental, not only naming an item, at least 25 words; "
                       "not on the map's subject; centred with the company averages of the placement",
        "passages": {k: int(v) for k, v in d["kind"].value_counts().items()},
        "built_at_utc": rb.rc.get_now(), "code_commit": rb.rc.get_code_state(rb.REPO)[0]})
    print(pd.DataFrame(rows).to_string())


if __name__ == "__main__":
    main()
