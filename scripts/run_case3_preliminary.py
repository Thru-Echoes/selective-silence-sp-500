"""Preliminary projection of other text onto the centred speech map. EXPLORATORY, PRELIMINARY.

Plan: docs/2026-11-21-case3-projection-and-extension-plan.md, section 2. The map
(speech_map/speech_centred) is used as it stands and is not re-formed here. Everything written by
this script is a stand-in, to be replaced when the map is re-formed on the final data.
Subcommands, in order:
    samples   draw the passages to project: presidential written text, reports, other speech of
              each kind, and two controls (unrelated text; near misses)
    project   vectors, each source's average removed, the check on the map's own passages, the
              projection under both cluster versions, and the sensitivity runs for written text
    figures   one picture per cluster version (the map in grey, projected passages on top)
    separation  whether closeness to the map tells on-subject text from the controls, and what a
              stricter cutoff would do
    background  the same question when each passage is also compared with a background of
              off-subject text, counting passages of other documents only
    reading   draw the passages of the reading check, or summarise the codes once they are in

Text-bearing files go to $REAP_DATA/case3_rebuild/preliminary/; committed outputs (no text) to
results/corporate_presidential/case3_rebuild/preliminary/. Seeds by position in
seeds/analysis_seed_manifest_v2.json: 40 the samples, 42 the reading-check sample.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_case3_rebuild as rb  # noqa: E402
from case3_rebuild import projection as pj  # noqa: E402
from case3_rebuild import speech_map as sm  # noqa: E402
from source_combinations import records as rc  # noqa: E402

MAP = "speech_centred"
OUT = rb.OUT / "preliminary"
VERSIONS = ("two_level", "islands", "rule_now")  # rule_now: single k-means at REAP's silhouette K
WRITTEN = ("pres_written", "reports")
CONTROL_GROUPS = ("pres_speech", "pres_written", "calls_prepared", "calls_answers", "calls_questions", "reports")
SAMPLE_SIZE = 500
CONTROL_PER_GROUP = 50
READING_PER_SOURCE = 20
TYPICAL = 3  # typical map passages shown per cluster in the reading material
TYPICAL_WORDS = 70  # and the words shown of each
# the spoken source whose average stands in for a written source in the sensitivity run
NEAREST_SPOKEN = {"pres_written": "pres_speech", "reports": "calls_prepared"}
SAMPLES = {
    "pres_written": "Presidential written",
    "reports": "Reports",
    "pres_speech_other": "Presidential speech, not in the map",
    "calls_prepared_other": "Calls: prepared remarks, not in the map",
    "calls_answers_other": "Calls: answers, not in the map",
    "calls_questions_other": "Calls: analyst questions, not in the map",
    "unrelated": "Control: unrelated text",
    "near_miss": "Control: search word, off subject",
}
FITS = ("fits", "partly fits", "does not fit")


def _local() -> Path:
    return rb._dd("preliminary")


def get_map(name: str = MAP) -> dict[str, Any]:
    """A reference map: its passages, centred vectors, clusters under each version, flat layout,
    stored averages and cluster words. Reads local and committed files. Raises when they disagree."""
    local, out = rb._map_dirs(name)
    sample = pd.read_parquet(local / "sample.parquet")
    rules, layout = pd.read_csv(out / "clusters_by_rule.csv"), pd.read_csv(out / "layout.csv")
    if list(rules["id"]) != list(sample["id"]) or list(layout["id"]) != list(sample["id"]):
        raise SystemExit("the map's clusters or layout do not match its sample")
    z = np.load(local / "group_means.npz")
    profile = json.loads((out / "cluster_profile.json").read_text())["rules"]
    return {"sample": sample, "x": np.load(local / "x.npy"), "rules": rules, "coords": layout[["x", "y"]].to_numpy(),
            "means": {g: z[g] for g in z.files}, "profile": profile}


def get_fits_encoder(texts: list[str]) -> np.ndarray:
    """Whether each text is short enough for the encoder (its prefix included). Side effect: loads
    the encoder's tokenizer from the local model cache."""
    from call_pilot.embed import ENCODER_SPECS
    from transformers import AutoTokenizer

    spec = next(e for e in ENCODER_SPECS if e.key == "e5_large_v2")
    tokenizer = AutoTokenizer.from_pretrained(spec.model, revision=spec.revision, local_files_only=True)
    lengths = [len(ids) for ids in tokenizer([spec.prefix + t for t in texts])["input_ids"]]
    return np.array(lengths) <= spec.max_tokens


def run_samples(_: argparse.Namespace) -> None:
    """Draw the passages to project. Side effects: reads the table, the stored labels and the map's
    pool; writes samples.csv and samples_summary.json (no text) and, under $REAP_DATA, the samples
    and the two written pools with text."""
    seeds = rb.get_seeds()
    salt = f"c3-prelim-{seeds[40]}"
    too_long: dict[str, int] = {}
    built = json.loads((rb.OUT / "table/summary.json").read_text())["built_at_utc"]
    if (OUT / "samples_summary.json").exists() and json.loads((OUT / "samples_summary.json").read_text())["table_built_at_utc"] != built:
        raise SystemExit("the table was rebuilt after these samples were drawn; they are kept as drawn")

    def fitting(pool: pd.DataFrame, name: str) -> pd.DataFrame:
        """``pool`` without the passages the encoder cannot take whole; counts them under ``name``."""
        fits = get_fits_encoder(list(pool["text"])) if len(pool) else np.array([], dtype=bool)
        too_long[name] = int((~fits).sum())
        return pd.DataFrame(pool.loc[fits])

    def hashes(frame: pd.DataFrame, name: str) -> pd.Series:
        return pd.Series([rb.get_hash(f"{salt}-{name}", i) for i in frame["id"]], index=frame.index)

    table = rb.get_table()
    lab = rb.get_labels_frame(*rb.PRODUCTION)
    df = table.merge(lab[["id", "in_scope", "climate", "other_environment", "extent", "boilerplate"]], on="id", how="inner")
    df = pd.DataFrame(df.loc[df["n_words"] >= sm.MIN_WORDS])
    eligible = df["in_scope"] & df["extent"].isin(["central", "part"]) & ~df["boilerplate"].astype(bool)
    df["subject"] = np.where(eligible, np.where(df["climate"].astype(bool), "climate", "energy_only"), "")
    parts: list[pd.DataFrame] = []
    pools: dict[str, pd.DataFrame] = {}
    for group in WRITTEN:
        pool = fitting(pd.DataFrame(df.loc[eligible & (df["group"] == group)]), group)
        pools[group] = pool
        draw = pj.get_spread_draw(pool, SAMPLE_SIZE, hashes(pool, group)) if group == "reports" else pj.get_hash_draw(pool, SAMPLE_SIZE, hashes(pool, group))
        parts.append(draw.assign(sample=group))
    local_map = rb._map_dirs(MAP)[0]
    map_ids = set(pd.read_parquet(local_map / "sample.parquet")["id"])
    speech_pool = pd.read_parquet(local_map / "pool.parquet")
    speech_pool = pd.DataFrame(speech_pool.loc[~speech_pool["id"].isin(list(map_ids))])
    route = dict(zip(table["id"], table["route"]))
    speech_pool["route"] = [route[i] for i in speech_pool["id"]]
    for group in sm.MAP_GROUPS:
        pool = fitting(pd.DataFrame(speech_pool.loc[speech_pool["group"] == group]), f"{group}_other")
        pools[f"{group}_other"] = pool
        parts.append(pj.get_hash_draw(pool, SAMPLE_SIZE, hashes(pool, f"{group}_other")).assign(sample=f"{group}_other"))
    off = ~df["in_scope"]
    controls = {"unrelated": off & ~df["other_environment"].astype(bool) & (df["route"] == "no_route"), "near_miss": off & (df["route"] == "keyword")}
    for name, mask in controls.items():
        for group in CONTROL_GROUPS:
            pool = fitting(pd.DataFrame(df.loc[mask & (df["group"] == group)]), f"{name}|{group}")
            pools[f"{name}|{group}"] = pool
            parts.append(pj.get_hash_draw(pool, CONTROL_PER_GROUP, hashes(pool, f"{name}-{group}")).assign(sample=name))
    keep = ["sample", "id", "group", "subject", "parent", "owner", "term", "year", "n_words", "route"]
    samples = pd.concat([pd.DataFrame(p[keep + ["text"]]) for p in parts], ignore_index=True)
    if bool(samples["id"].duplicated().any()) or bool(samples["id"].isin(list(map_ids)).any()):
        raise SystemExit("a passage was drawn twice or forms the map")
    rb._write_frame(_local() / "samples.parquet", samples)
    rb._write_frame(_local() / "written_pools.parquet", pd.DataFrame(pd.concat([pools[g][["id", "group", "text"]] for g in WRITTEN], ignore_index=True)))
    rb._write_frame(OUT / "samples.csv", pd.DataFrame(samples[keep]))
    by_sample = {}
    for name, sub in samples.groupby("sample", sort=False):
        by_sample[str(name)] = {
            "passages": int(len(sub)), "by_group": {str(k): int(v) for k, v in sub["group"].value_counts().items()},
            "by_subject": {str(k) or "off subject": int(v) for k, v in sub["subject"].value_counts().items()},
            "documents": len(set(sub["parent"])), "owners": len(set(sub["owner"]))}
    rb._write_json(OUT / "samples_summary.json", {
        "schema_version": "1.0", "status": "PRELIMINARY", "map": MAP, "salt_position": 40, "min_words": sm.MIN_WORDS,
        "eligible": "in scope by the production label, the statement central or part of the passage, not boilerplate, at least 25 words",
        "rules": {
            "pres_written": "the passages with the smallest hash",
            "reports": "one passage per report first, the companies taking turns, then a second per report",
            "other speech": "from the map's pool of eligible speech passages, those that do not form the map, smallest hash",
            "unrelated": f"{CONTROL_PER_GROUP} per source: labelled not in scope and not other environment, reached by no search route",
            "near_miss": f"{CONTROL_PER_GROUP} per source: matched the keyword list but labelled not in scope"},
        "left_out_before_the_draw": "passages longer than the encoder accepts (512 tokens with its prefix); a cut passage would not be "
                                    "the passage that was labelled",
        "left_out_too_long": too_long, "pool_sizes": {k: int(len(v)) for k, v in pools.items()}, "samples": by_sample,
        "table_built_at_utc": json.loads((rb.OUT / "table/summary.json").read_text())["built_at_utc"],
        "built_at_utc": rc.get_now(), "code_commit": rc.get_code_state(rb.REPO)[0]})
    print(json.dumps({k: v["passages"] for k, v in by_sample.items()}), "\npools:", {k: int(len(v)) for k, v in pools.items()},
          "\ntoo long:", {k: v for k, v in too_long.items() if v})


def get_centred_samples(samples: pd.DataFrame, x: np.ndarray, means: dict[str, np.ndarray], variant: str) -> np.ndarray:
    """Sample vectors with a source average removed. Pure.

    ``variant`` 'own_source': each passage's own source group's average (the main run).
    'none': nothing removed. 'nearest_spoken': for written passages the average of the nearest
    spoken source (presidential speech for presidential written; prepared remarks for reports).
    """
    groups = samples["group"].to_numpy()
    if variant == "none":
        return x.astype(np.float32)
    if variant == "nearest_spoken":
        groups = np.array([NEAREST_SPOKEN.get(g, g) for g in groups])
    return sm.get_centred(x, groups, means)


def run_project(_: argparse.Namespace) -> None:
    """Project the samples under both cluster versions. Side effects: runs the encoder for passages
    not yet embedded (one writer of the vector cache at a time); writes centring.json,
    projected_passages.csv.gz, projection_<version>.csv and projection_summary.json, and the
    written sources' averages under $REAP_DATA."""
    from source_combinations import placement as pl

    ref = get_map()
    samples = pd.read_parquet(_local() / "samples.parquet")
    pools = pd.read_parquet(_local() / "written_pools.parquet")
    cache = rb._dd("speech_map", "_vectors")
    x_pool, facts_pool = rb.get_vectors(cache, "e5_large_v2", list(pools["id"]), list(pools["text"]))
    x_raw, facts = rb.get_vectors(cache, "e5_large_v2", list(samples["id"]), list(samples["text"]))
    means = dict(ref["means"]) | sm.get_group_means(x_pool, pools["group"].to_numpy())
    np.savez(_local() / "written_means.npz", **cast(dict[str, Any], {g: means[g] for g in WRITTEN}))

    def cos(a: np.ndarray, b: np.ndarray) -> float:
        return round(float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b))), 4)

    rb._write_json(OUT / "centring.json", {
        "schema_version": "1.0", "status": "PRELIMINARY", "map": MAP,
        "rule": "each passage has its own source group's average vector removed and is rescaled to unit length; the four kinds of "
                "speech use the averages stored with the map (over the map sample), the two written sources the average over "
                "that source's whole eligible pool",
        "written_pool_passages": {g: int((pools["group"] == g).sum()) for g in WRITTEN},
        "length_of_average": {g: round(float(np.linalg.norm(means[g])), 4) for g in sorted(means)},
        "cosine_written_to_spoken_average": {f"{w}|{s}": cos(means[w], means[s]) for w in WRITTEN for s in sm.MAP_GROUPS},
        "embedding": {"pools": facts_pool, "samples": facts},
        "built_at_utc": rc.get_now(), "code_commit": rc.get_code_state(rb.REPO)[0]})

    x_main = get_centred_samples(samples, x_raw, means, "own_source")
    groups_ref = ref["sample"]["group"].to_numpy()
    passages = pd.DataFrame(samples[["sample", "id", "group", "subject", "term", "year", "owner", "route"]])
    summary: dict[str, Any] = {"schema_version": "1.0", "status": "PRELIMINARY", "map": MAP, "map_passages": int(len(ref["sample"])),
                               "sample_names": SAMPLES, "min_vote_share": None, "versions": {}}
    for version in VERSIONS:
        labels_all = ref["rules"][version].to_numpy()
        keep = labels_all >= 0
        x_ref, labels, coords = ref["x"][keep], labels_all[keep], ref["coords"][keep]
        cal = pl.get_calibration(x_ref, ref["sample"]["parent"].to_numpy()[keep], labels)
        stored = ref["profile"][version]["placement"]
        if cal.k != stored["vote_size"] or round(cal.inside_cutoff, 4) != stored["similarity_cutoff"]:
            raise SystemExit(f"{version}: vote size or cutoff differ from the map's cluster profile")
        kinds = pj.get_cluster_kinds(labels, groups_ref[keep])
        words = {int(c): v["words"] for c, v in ref["profile"][version]["clusters"].items()}
        check = pj.get_self_check(x_ref, ref["sample"]["parent"].to_numpy()[keep], labels, coords, cal.k, cal.inside_cutoff)
        proj = pj.get_projection(x_main, x_ref, labels, coords, cal.k, cal.inside_cutoff)
        for col in ("cluster", "nearest_similarity", "vote_share", "x", "y"):
            passages[f"{version}_{col}"] = proj[col].to_numpy() if col == "cluster" else np.round(proj[col].to_numpy(), 4)

        def describe(mask: np.ndarray, frame: pd.DataFrame) -> dict[str, Any]:
            d = pj.get_destinations(frame["cluster"].to_numpy()[mask], frame["nearest_similarity"].to_numpy()[mask], cal.inside_cutoff, kinds)
            for row in d["largest_destinations"]:
                row["words"] = words[row["cluster"]][:7]
            return d

        by_sample = {name: describe((samples["sample"] == name).to_numpy(), proj) for name in SAMPLES}
        for name in ("unrelated", "near_miss"):
            by_sample[name]["by_source"] = {
                g: describe(((samples["sample"] == name) & (samples["group"] == g)).to_numpy(), proj) for g in CONTROL_GROUPS}
        sensitivity: dict[str, Any] = {}
        for source in WRITTEN:
            mask = (samples["sample"] == source).to_numpy()
            runs = {"own_source": by_sample[source]}
            main_cluster = proj["cluster"].to_numpy()[mask]
            for variant in ("none", "nearest_spoken"):
                alt = pj.get_projection(get_centred_samples(samples, x_raw, means, variant)[mask], x_ref, labels, coords, cal.k, cal.inside_cutoff)
                d = pj.get_destinations(alt["cluster"].to_numpy(), alt["nearest_similarity"].to_numpy(), cal.inside_cutoff, kinds)
                for row in d["largest_destinations"]:
                    row["words"] = words[row["cluster"]][:7]
                both = (alt["cluster"].to_numpy() >= 0) & (main_cluster >= 0)
                d["placed_in_both_runs"] = int(both.sum())
                d["same_cluster_as_main_run"] = int((alt["cluster"].to_numpy()[both] == main_cluster[both]).sum())
                runs[variant] = d
            sensitivity[source] = runs
        summary["versions"][version] = {
            "clusters": len(kinds), "clusters_by_kind": {k: sum(1 for v in kinds.values() if v == k) for k in pj.CLUSTER_KINDS},
            "map_passages_with_a_cluster": int(keep.sum()), "vote_size": cal.k, "similarity_cutoff": round(cal.inside_cutoff, 4),
            "check_on_map_passages": check.model_dump(), "samples": by_sample, "sensitivity_written": sensitivity}
        rows = []
        for c in sorted(kinds):
            row: dict[str, Any] = {"cluster": c, "kind": kinds[c], "words": ", ".join(words[c][:7])}
            row |= {f"map_{g}": int(((labels == c) & (groups_ref[keep] == g)).sum()) for g in sm.MAP_GROUPS}
            row |= {name: int(((samples["sample"] == name).to_numpy() & (proj["cluster"].to_numpy() == c)).sum()) for name in SAMPLES}
            rows.append(row)
        last: dict[str, Any] = {"cluster": "unplaced", "kind": "", "words": ""}
        last |= {f"map_{g}": int((~keep & (groups_ref == g)).sum()) for g in sm.MAP_GROUPS}
        last |= {name: int(((samples["sample"] == name).to_numpy() & (proj["cluster"].to_numpy() < 0)).sum()) for name in SAMPLES}
        rb._write_frame(OUT / f"projection_{version}.csv", pd.DataFrame(rows + [last]))
        print(version, "check:", check.model_dump())
        for name, d in by_sample.items():
            print(f"  {name:24s} placed {d['placed']:4d}/{d['passages']:4d}  {d['to_cluster_kind']}")
        for source, runs in sensitivity.items():
            print("  sensitivity", source, {k: (v["placed"], v["to_cluster_kind"], v.get("same_cluster_as_main_run")) for k, v in runs.items()})
    rb._write_frame(OUT / "projected_passages.csv.gz", passages)
    rb._write_json(OUT / "projection_summary.json", summary | {"built_at_utc": rc.get_now(), "code_commit": rc.get_code_state(rb.REPO)[0]})


def run_figures(_: argparse.Namespace) -> None:
    """Draw one picture per cluster version. Side effects: reads the committed layout, clusters and
    projected passages; writes map_<version>.png and map_<version>_written.png."""
    from case3_rebuild import figures as fg

    out = rb._map_dirs(MAP)[1]
    layout, rules = pd.read_csv(out / "layout.csv"), pd.read_csv(out / "clusters_by_rule.csv")
    groups = pd.read_csv(out / "sample.csv")["group"].to_numpy()
    passages = pd.read_csv(OUT / "projected_passages.csv.gz")
    summary = json.loads((OUT / "projection_summary.json").read_text())
    names = {"two_level": "two levels", "islands": "islands (HDBSCAN)"}
    for version in VERSIONS:
        panels = []
        for name, title in SAMPLES.items():
            sub = passages.loc[(passages["sample"] == name) & (passages[f"{version}_cluster"] >= 0)]
            d = summary["versions"][version]["samples"][name]
            panels.append({"key": name, "title": f"{title}\nplaced {d['placed']} of {d['passages']}",
                           "xy": sub[[f"{version}_x", f"{version}_y"]].to_numpy()})
        common = {"coords": layout[["x", "y"]].to_numpy(), "groups": groups, "labels": rules[version].to_numpy()}
        head = f"PRELIMINARY. Other text projected onto the centred speech map, clusters by {names[version]}"
        fg.set_projection_figure(**common, panels=panels, path=OUT / f"map_{version}.png", title=head)
        fg.set_projection_figure(**common, panels=[p for p in panels if p["key"] in ("pres_written", "reports", "unrelated")],
                                 path=OUT / f"map_{version}_written.png", title=head)
        print("wrote", OUT / f"map_{version}.png")


ON_SUBJECT = {"pres_speech": "pres_speech_other", "calls_prepared": "calls_prepared_other", "calls_answers": "calls_answers_other",
              "calls_questions": "calls_questions_other", "pres_written": "pres_written", "reports": "reports"}
CUTOFFS = (0.30, 0.35, 0.40, 0.45, 0.50)  # stricter cutoffs on the nearest map similarity, tried next to the calibrated one


def run_separation(_: argparse.Namespace) -> None:
    """Ask whether closeness to the map separates on-subject passages from the controls of the
    same source, and how many passages of each sample a stricter cutoff would place. Side effects:
    reads projected_passages.csv.gz and projection_summary.json; writes separation.json."""
    passages = pd.read_csv(OUT / "projected_passages.csv.gz")
    summary = json.loads((OUT / "projection_summary.json").read_text())
    out: dict[str, Any] = {
        "schema_version": "1.0", "status": "PRELIMINARY",
        "separation_is": "the chance that a random on-subject passage of a source scores above a random control passage of the same "
                         "source; 0.5 is chance, 1.0 is perfect",
        "versions": {}}
    for version in VERSIONS:
        sim, vote = f"{version}_nearest_similarity", f"{version}_vote_share"
        by_source: dict[str, Any] = {}
        for group, name in ON_SUBJECT.items():
            on = passages.loc[passages["sample"] == name]
            by_source[group] = {}
            for control in ("unrelated", "near_miss"):
                off = passages.loc[(passages["sample"] == control) & (passages["group"] == group)]
                by_source[group][control] = {
                    "on_subject": int(len(on)), "control": int(len(off)),
                    "by_nearest_similarity": round(pj.get_separation(on[sim].to_numpy(), off[sim].to_numpy()), 3),
                    "by_vote_share": round(pj.get_separation(on[vote].to_numpy(), off[vote].to_numpy()), 3)}
        calibrated = summary["versions"][version]["similarity_cutoff"]
        sweep = {}
        for cutoff in (calibrated, *CUTOFFS):
            sweep[str(cutoff)] = {name: int((sub[sim] >= cutoff).sum())
                                  for name, sub in passages.groupby("sample", sort=False)}
        out["versions"][version] = {"calibrated_cutoff": calibrated, "separation_by_source": by_source, "placed_by_cutoff": sweep,
                                    "sample_sizes": {str(k): int(len(v)) for k, v in passages.groupby("sample", sort=False)}}
    rb._write_json(OUT / "separation.json", out | {"built_at_utc": rc.get_now(), "code_commit": rc.get_code_state(rb.REPO)[0]})
    for version, v in out["versions"].items():
        print(version, {g: {c: x["by_nearest_similarity"] for c, x in d.items()} for g, d in v["separation_by_source"].items()})
        for cutoff, row in v["placed_by_cutoff"].items():
            print("  cutoff", cutoff, row)


BACKGROUND_PER_GROUP = 500
NEAREST = 5  # passages averaged on each side in the 'five nearest' score


def get_other_document_scores(x_probe: np.ndarray, parents_probe: np.ndarray, x_ref: np.ndarray, parents_ref: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(nearest similarity, mean similarity of the ``NEAREST`` nearest) of each probe to reference
    passages of other documents. Pure."""
    s = (x_probe @ x_ref.T).astype(np.float64)
    s[parents_probe[:, None] == parents_ref[None, :]] = -np.inf
    top = np.sort(s, axis=1)[:, -NEAREST:]
    return top[:, -1], top.mean(axis=1)


def run_background(_: argparse.Namespace) -> None:
    """Compare each projected passage's closeness to the map with its closeness to a background of
    off-subject text. Side effects: on first use reads the table and labels to draw the background
    (500 labelled off-subject passages per source, none of them in the samples) and keeps it under
    $REAP_DATA; runs the encoder for passages not yet embedded; writes background_check.json."""
    seeds = rb.get_seeds()
    samples = pd.read_parquet(_local() / "samples.parquet")
    path = _local() / "background.parquet"
    if not path.exists():
        table = rb.get_table()
        lab = rb.get_labels_frame(*rb.PRODUCTION)
        df = table.merge(lab[["id", "in_scope"]], on="id", how="inner")
        keep = ~df["in_scope"] & (df["n_words"] >= sm.MIN_WORDS) & df["group"].isin(list(CONTROL_GROUPS)) & ~df["id"].isin(list(samples["id"]))
        df = pd.DataFrame(df.loc[keep])
        parts = []
        for group in CONTROL_GROUPS:
            pool = pd.DataFrame(df.loc[df["group"] == group])
            pool = pd.DataFrame(pool.loc[get_fits_encoder(list(pool["text"]))])
            hashes = pd.Series([rb.get_hash(f"c3-prelim-{seeds[40]}-background-{group}", i) for i in pool["id"]])
            parts.append(pj.get_hash_draw(pool, BACKGROUND_PER_GROUP, hashes))
        rb._write_frame(path, pd.DataFrame(pd.concat(parts, ignore_index=True)[["id", "group", "parent", "route", "text"]]))
    background = pd.read_parquet(path)
    ref = get_map()
    cache = rb._dd("speech_map", "_vectors")
    x_bg, facts = rb.get_vectors(cache, "e5_large_v2", list(background["id"]), list(background["text"]))
    x_raw = rb.get_vectors(cache, "e5_large_v2", list(samples["id"]), list(samples["text"]))[0]
    z = np.load(_local() / "written_means.npz")
    means = dict(ref["means"]) | {g: z[g] for g in z.files}
    x_bg = sm.get_centred(x_bg, background["group"].to_numpy(), means)
    x = get_centred_samples(samples, x_raw, means, "own_source")
    parents = samples["parent"].to_numpy()
    map_near, map_five = get_other_document_scores(x, parents, ref["x"], ref["sample"]["parent"].to_numpy())
    bg_near, bg_five = get_other_document_scores(x, parents, x_bg, background["parent"].to_numpy())
    scores = {"map_nearest": map_near, "map_five_nearest": map_five, "map_minus_background_nearest": map_near - bg_near,
              "map_minus_background_five_nearest": map_five - bg_five}
    by_source: dict[str, Any] = {}
    for group, name in ON_SUBJECT.items():
        on = (samples["sample"] == name).to_numpy()
        by_source[group] = {}
        for control in ("unrelated", "near_miss"):
            off = ((samples["sample"] == control) & (samples["group"] == group)).to_numpy()
            by_source[group][control] = {k: round(pj.get_separation(v[on], v[off]), 3) for k, v in scores.items()}
    closer = {str(name): {"passages": int(len(sub)), "closer_to_the_map": int((map_five[sub.index] > bg_five[sub.index]).sum())}
              for name, sub in samples.groupby("sample", sort=False)}
    rb._write_json(OUT / "background_check.json", {
        "schema_version": "1.0", "status": "PRELIMINARY",
        "what": "each projected passage's closeness to the map and to a background of labelled off-subject passages, counting only "
                "passages of other documents on both sides; every passage has its own source's average removed",
        "separation_is": "the chance that a random on-subject passage of a source scores above a random control passage of the same "
                         "source; 0.5 is chance, 1.0 is perfect",
        "background": {"per_source": BACKGROUND_PER_GROUP, "passages": int(len(background)),
                       "by_source": {str(k): int(v) for k, v in background["group"].value_counts().items()},
                       "by_route": {str(k): int(v) for k, v in background["route"].value_counts().items()}, "salt_position": 40},
        "nearest_passages_averaged": NEAREST, "separation_by_source": by_source,
        "closer_to_the_map_than_to_the_background": closer, "embedding": facts,
        "built_at_utc": rc.get_now(), "code_commit": rc.get_code_state(rb.REPO)[0]})
    for group, v in by_source.items():
        print(group, v)
    print(closer)


def run_reading(args: argparse.Namespace) -> None:
    """The reading check. With ``--draw``: pick the written passages to read and write them with
    their clusters' words and typical map passages to a local file. Without: check the codes in
    reading_check_codes.csv against the draw and write reading_check.csv and
    reading_check_summary.json. Side effects: reads local text; writes those files."""
    passages = pd.read_csv(OUT / "projected_passages.csv.gz")
    seeds = rb.get_seeds()
    placed = pd.DataFrame(passages.loc[passages["sample"].isin(list(WRITTEN)) & (passages["two_level_cluster"] >= 0)])
    placed["h"] = [rb.get_hash(f"c3-reading-{seeds[42]}", i) for i in placed["id"]]
    draw = pd.concat([sub.sort_values("h").head(READING_PER_SOURCE) for _, sub in placed.groupby("sample", sort=False)], ignore_index=True)
    draw = pd.DataFrame(draw[["id", "sample", "two_level_cluster", "islands_cluster"]]).reset_index(drop=True)
    draw.insert(0, "n", np.arange(1, len(draw) + 1))
    if args.draw:
        ref = get_map()
        text = dict(zip(*[pd.read_parquet(_local() / "samples.parquet")[c] for c in ("id", "text")]))
        lines = ["# Reading check material (local only: holds report text)", ""]
        for version in VERSIONS:
            labels = ref["rules"][version].to_numpy()
            for c in sorted(set(draw[f"{version}_cluster"].tolist()) - {-1}):
                inside = np.flatnonzero(labels == c)
                centre = ref["x"][inside].mean(axis=0)
                best = inside[np.argsort(-(ref["x"][inside] @ centre))[:TYPICAL]]
                lines += [f"## {version} cluster {c}: {', '.join(ref['profile'][version]['clusters'][str(c)]['words'])}", ""]
                lines += [f"- typical ({ref['sample']['group'].iloc[i]}): {' '.join(str(ref['sample']['text'].iloc[i]).split()[:TYPICAL_WORDS])}"
                          for i in best] + [""]
        lines += ["# Passages", ""]
        for n, i, name, two, isl in zip(draw["n"], draw["id"], draw["sample"], draw["two_level_cluster"], draw["islands_cluster"]):
            lines += [f"### {n}. {name} | two_level {two} | islands {isl}", "", str(text[i]), ""]
        rb._write_json(_local() / "reading_check_material.md", "\n".join(lines))
        rb._write_frame(OUT / "reading_check_sample.csv", draw)
        print("wrote", _local() / "reading_check_material.md", len(draw), "passages")
        return
    codes = pd.read_csv(OUT / "reading_check_codes.csv", keep_default_na=False)
    if list(codes["n"]) != list(draw["n"]):
        raise SystemExit("reading_check_codes.csv does not cover the drawn passages in order")
    bad = [int(n) for n, two, isl in zip(codes["n"], codes["two_level"], codes["islands"]) if two not in FITS or (isl not in FITS and isl != "unplaced")]
    unplaced = [int(n) for n, c, v in zip(draw["n"], draw["islands_cluster"], codes["islands"]) if (c < 0) != (v == "unplaced")]
    if bad or unplaced:
        raise SystemExit(f"codes outside {FITS}: {bad}; islands code and placement disagree: {unplaced}")
    table = draw.merge(codes, on="n")
    rb._write_frame(OUT / "reading_check.csv", table)
    counts = {v: {str(s): {f: int(((table["sample"] == s) & (table[v] == f)).sum()) for f in (*FITS, "unplaced") if f != "unplaced" or v == "islands"}
                  for s in WRITTEN} for v in VERSIONS}
    rb._write_json(OUT / "reading_check_summary.json", {
        "schema_version": "1.0", "status": "PRELIMINARY", "salt_position": 42, "passages": int(len(table)),
        "who_read": "the AI assistant, seeing the cluster each passage was projected into; not blind and not checked by the researcher",
        "question": "does the passage fit the subject of its cluster, judged from the cluster's words and typical map passages",
        "counts": counts, "built_at_utc": rc.get_now(), "code_commit": rc.get_code_state(rb.REPO)[0]})
    print(json.dumps(counts, indent=1))


def main() -> None:
    """Command-line entry point."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("samples", "project", "figures", "separation", "background"):
        sub.add_parser(name)
    rd = sub.add_parser("reading")
    rd.add_argument("--draw", action="store_true", help="Pick the passages and write the local reading material.")
    args = p.parse_args()
    {"samples": run_samples, "project": run_project, "figures": run_figures, "separation": run_separation,
     "background": run_background, "reading": run_reading}[args.cmd](args)


if __name__ == "__main__":
    main()
