"""Placement of every eligible passage on a centred speech map, with the background comparison.
EXPLORATORY.

Design: docs/2026-11-21-case3-background-comparison.md; plan:
docs/2026-11-21-case3-extended-map-plan.md, sections 3.6 and 3.7. Subcommands, in order:
    pool    what is placed: every eligible speech passage that does not form the map, the eligible
            written passages, two controls (unrelated text; search word but off subject) and the
            background of off-subject passages
    place   text vectors, each passage's closeness to the map and to the background, a threshold
            per source set on one half of the unrelated control, and the cluster of every passage
            that passes, under both cluster versions
    tables  where presidents and companies sit, by presidential term and company sector

A passage is placed when it is closer to the map than to the background by more than its
source's threshold; it then takes the cluster with the largest share of the vote of its nearest
map passages (no minimum share).

Text-bearing files go to $REAP_DATA/case3_rebuild/placement/<tag>/; committed outputs (no text) to
results/corporate_presidential/case3_rebuild/placement/<tag>/. Seeds by position in
seeds/analysis_seed_manifest_v2.json: 43 the background, 44 the controls and their split.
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

import run_case3_preliminary as pre  # noqa: E402
import run_case3_rebuild as rb  # noqa: E402
from case3_rebuild import projection as pj  # noqa: E402
from case3_rebuild import screen as sc  # noqa: E402
from case3_rebuild import speech_map as sm  # noqa: E402
from source_combinations import records as rc  # noqa: E402

SOURCES = ("pres_speech", "pres_written", "calls_prepared", "calls_answers", "calls_questions", "reports")
CALLS = ("calls_prepared", "calls_answers", "calls_questions")
BACKGROUND_PER_SOURCE = 500
CONTROL_PER_SOURCE = 200  # of each control; half sets the thresholds, half reports
REJECT_SHARE = 0.95  # share of a source's unrelated control that its threshold rejects (the default rule)
# With --keep-reference, the largest of these reject shares under which every reference source keeps at
# least that share of its own map passages; the same reject share then applies to every source.
REJECT_CHOICES = (0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.55, 0.5)
NEAREST = 5  # passages averaged on each side of the comparison
VERSIONS = ("two_level", "islands", "rule_now", "islands_smaller")  # rule_now: single k-means at REAP's silhouette K; islands_smaller: HDBSCAN at 1%
TERMS = ("obama", "trump_1", "biden", "trump_2")
PRESIDENT = {"obama": "obama", "trump_1": "trump", "trump_2": "trump", "biden": "biden"}  # the two Trump terms share their themes
PRESIDENTS = ("obama", "trump", "biden")
KEEP = ["kind", "half", "id", "group", "subject", "parent", "owner", "term", "year", "n_words", "route"]


def _dirs(tag: str) -> tuple[Path, Path]:
    """(local folder with text, committed folder) of one placement."""
    out = rb.OUT / "placement" / tag
    out.mkdir(parents=True, exist_ok=True)
    return rb._dd("placement", tag), out


def get_labelled(args: argparse.Namespace, table: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series, dict[str, pd.Series], dict[str, Any]]:
    """The labelled passages of the placement's sources with ``subject``, which are eligible to be
    placed, which are off subject (controls and background come from these), the masks of the two
    controls, and facts for the record, under the label source ``args.labels``. Reads local label
    files. 'production' stops when passages the labelling design selects are still unlabelled,
    unless ``--first-build`` restricts the pool to the companies of the first build (a code check).
    'env' reads the environmental-language sample (``rb.get_env_labels``)."""
    if args.labels in rb.ENV_SCOPES:
        lab = rb.get_env_labels(args.labels)
        if args.labels in rb.UNIT_SCOPES:
            table = rb.set_unit_text(table, rb.get_units())
        df = table.merge(lab[["id", "in_scope", "eligible", "subject", "matched", "energy"]], on="id", how="inner")
        df = pd.DataFrame(df.loc[(df["n_words"] >= sm.MIN_WORDS) & df["group"].isin(list(SOURCES))])
        eligible = pd.Series(df["eligible"].astype(bool))
        off, matched = pd.Series(~df["in_scope"].astype(bool)), pd.Series(df["matched"].astype(bool))
        neither = pd.Series(off & ~df["energy"].astype(bool))  # equals ``off`` under 'env'
        scope = "environmental" if args.labels.endswith("only") or args.labels in rb.UNIT_SCOPES else "environmental or energy"
        facts = {"label_source": f"env-concepts-v3.1 codes of the environmental-language tranche '{rb.ENV_TRANCHE}', scope '{args.labels}'",
                 "eligible": f"{scope} by the env-concepts-v3.1 code, not only naming an item, at least 25 words",
                 "control_unrelated": "coded neither environmental nor energy, found by no vocabulary list or case-3 route",
                 "control_near_miss": f"found by a vocabulary list or case-3 route but not coded {scope}",
                 "background": f"not coded {scope}, any route, none of them a control",
                 "labels_stored": int(len(lab))}
        return df, eligible, off, {"unrelated": pd.Series(neither & ~matched), "near_miss": pd.Series(off & matched)}, facts
    stored = rb.get_stored_labels(*rb.PRODUCTION)
    if args.first_build:
        first = set(pd.read_csv(rb.CP / "call_pilot/p0_sample_company_100/sample.csv")["company_unit"]) | {"president"}
        table = pd.DataFrame(table.loc[table["owner"].isin(sorted(first))])
    else:
        missing = rb._n(~rb.get_design_selection(table)["id"].isin(list(stored)))
        if missing:
            raise SystemExit(f"{missing} passages selected for labelling are not labelled yet")
    lab = rb.get_labels_frame(*rb.PRODUCTION)
    df = table.merge(lab[["id", "in_scope", "climate", "other_environment", "extent", "boilerplate"]], on="id", how="inner")
    df = pd.DataFrame(df.loc[(df["n_words"] >= sm.MIN_WORDS) & df["group"].isin(list(SOURCES))])
    eligible = df["in_scope"] & df["extent"].isin(["central", "part"]) & ~df["boilerplate"].astype(bool)
    df["subject"] = np.where(eligible, np.where(df["climate"].astype(bool), "climate", "energy_only"), "")
    off = ~df["in_scope"]
    controls = {"unrelated": off & ~df["other_environment"].astype(bool) & (df["route"] == "no_route"), "near_miss": off & (df["route"] == "keyword")}
    facts = {"label_source": "production labels (c3-relevance rule)",
             "eligible": "in scope by the production label, the statement central or part of the passage, not boilerplate, at least 25 words",
             "control_unrelated": "labelled not in scope and not other environment, reached by no search route",
             "control_near_miss": "matched the keyword list but labelled not in scope",
             "background": "labelled not in scope, any route, none of them a control", "labels_stored": int(len(stored))}
    return df, pd.Series(eligible), pd.Series(off), {k: pd.Series(v) for k, v in controls.items()}, facts


def run_pool(args: argparse.Namespace) -> None:
    """Draw what is placed, the controls and the background. Side effects: reads the table, the
    stored labels (``get_labelled``) and the map sample; writes pool_summary.json (no text) and,
    under $REAP_DATA, the passages with text."""
    local, out = _dirs(args.tag)
    seeds = rb.get_seeds()
    df, eligible, off, controls, facts = get_labelled(args, rb.get_table())
    map_ids = set(pd.read_csv(rb._map_dirs(args.name)[1] / "sample.csv")["id"])
    reference = set(pd.read_csv(rb._map_dirs(args.name)[1] / "sample.csv")["group"])
    own = df["group"].isin(sorted(reference))
    parts = [pd.DataFrame(df.loc[eligible & own & ~df["id"].isin(list(map_ids))]).assign(kind="validation", half=""),
             pd.DataFrame(df.loc[eligible & ~own]).assign(kind="out_of_sample", half="")]
    flags = sc.get_screen_flags(list(parts[1]["text"]))  # company boilerplate is not projected (case3_rebuild/screen.py)
    screened = {"|".join([str(g), f]): int((flags[f].to_numpy() & (parts[1]["group"] == g).to_numpy()).sum())
                for g in sorted(set(parts[1]["group"])) for f in [*sc.FLAGS, "screened"]}
    parts[1] = pd.DataFrame(parts[1].loc[~flags["screened"].to_numpy()])
    if args.labels in rb.UNIT_SCOPES:  # every passage that would be projected must have its unit code
        lab = rb.get_env_labels(args.labels)
        v31 = df.merge(lab[["id", "reference_only", "unit_coded"]], on="id")
        v31 = v31.loc[v31["in_scope"].astype(bool) & ~v31["reference_only"].astype(bool) & ~v31["id"].isin(sorted(map_ids))]
        v31 = v31.loc[~sc.get_screen_flags(list(v31["text"]))["screened"].to_numpy()]
        v31 = v31.loc[pre.get_fits_encoder(list(v31["text"]))]  # passages too long for the encoder were never coded, as in every placement
        uncoded = int((~v31["unit_coded"].astype(bool)).sum())
        if uncoded:
            raise SystemExit(f"{uncoded} passages to place have no unit code yet")
    taken: set[str] = set()
    short: dict[str, int] = {}
    units_len: dict[str, np.ndarray] = {}
    if args.labels in rb.UNIT_SCOPES:  # controls and background are cut to the length of the units of their source
        u = rb.get_units()
        u = u.loc[u["kept"].astype(bool)]
        units_len = {str(g): np.sort(v["words_after"].to_numpy()) for g, v in u.groupby("group")}
    for name, mask in controls.items():
        for group in SOURCES:
            pool = pd.DataFrame(df.loc[mask & (df["group"] == group)])
            hashes = pd.Series([rb.get_hash(f"c3-place-{seeds[44]}-{name}-{group}", i) for i in pool["id"]])
            draw = pj.get_hash_draw(pool, 2 * CONTROL_PER_SOURCE, hashes)  # spare rows for those too long for the encoder
            draw = pd.DataFrame(draw.loc[pre.get_fits_encoder(list(draw["text"]))]).head(CONTROL_PER_SOURCE).reset_index(drop=True)
            draw = get_length_matched(draw, units_len, group, f"c3-place-len-{seeds[44]}-{name}") if units_len else draw
            short[f"{name}|{group}"] = CONTROL_PER_SOURCE - len(draw)
            parts.append(draw.assign(kind=f"control_{name}", half=np.where(np.arange(len(draw)) % 2 == 0, "threshold", "report")))
            taken |= set(draw["id"])
    for group in SOURCES:
        pool = pd.DataFrame(df.loc[off & (df["group"] == group) & ~df["id"].isin(list(taken))])
        hashes = pd.Series([rb.get_hash(f"c3-place-{seeds[43]}-background-{group}", i) for i in pool["id"]])
        draw = pj.get_hash_draw(pool, 2 * BACKGROUND_PER_SOURCE, hashes)
        draw = pd.DataFrame(draw.loc[pre.get_fits_encoder(list(draw["text"]))]).head(BACKGROUND_PER_SOURCE)
        draw = get_length_matched(draw, units_len, group, f"c3-place-len-{seeds[43]}-background") if units_len else draw
        short[f"background|{group}"] = BACKGROUND_PER_SOURCE - len(draw)
        parts.append(draw.assign(kind="background", half=""))
    passages = pd.concat([pd.DataFrame(p[KEEP + ["text"]]) for p in parts], ignore_index=True)
    placed = passages["kind"].isin(list(sm.PROJECTED_KINDS)).to_numpy()
    fits = np.ones(len(passages), dtype=bool)
    fits[placed] = pre.get_fits_encoder(list(passages.loc[placed, "text"]))
    too_long = {"|".join(map(str, cast(tuple[Any, Any], key))): int(len(v)) for key, v in passages.loc[~fits].groupby(["kind", "group"])}
    passages = pd.DataFrame(passages.loc[fits]).reset_index(drop=True)
    if len(set(passages["id"])) != len(passages) or any(v > 0 for v in short.values()):
        raise SystemExit(f"a passage was drawn twice, or a control or background draw came up short: {short}")
    rb._write_frame(local / "passages.parquet", passages)
    rb._write_json(out / "pool_summary.json", {
        "schema_version": "1.0", "map": args.name, "restricted_to_first_build": bool(args.first_build), "min_words": sm.MIN_WORDS,
        "label_source": facts["label_source"], "eligible": facts["eligible"],
        "kinds": {"validation": "eligible passages of the reference map's own sources that are not in it",
                  "out_of_sample": "eligible passages of every other source",
                  "control_unrelated": facts["control_unrelated"], "control_near_miss": facts["control_near_miss"],
                  "background": facts["background"]},
        "passages": {"|".join(map(str, cast(tuple[Any, Any], key))): int(len(v)) for key, v in passages.groupby(["kind", "group"])},
        "reference_sources": sorted(reference),
        "companies_projected": len(set(passages.loc[passages["kind"].isin(list(sm.PROJECTED_KINDS)), "owner"]) - {"president"}),
        "left_out_longer_than_the_encoder_accepts": too_long, "screened_out_as_boilerplate": screened,
        "controls_and_background_cut_to_unit_length": bool(units_len), "seed_positions": {"background": 43, "controls": 44},
        "labels_stored": facts["labels_stored"], "table_built_at_utc": json.loads((rb.OUT / "table/summary.json").read_text())["built_at_utc"],
        "built_at_utc": rc.get_now(), "code_commit": rc.get_code_state(rb.REPO)[0]})
    print(json.dumps(json.loads((out / "pool_summary.json").read_text())["passages"], indent=1))


def get_length_matched(draw: pd.DataFrame, lengths: dict[str, np.ndarray], group: str, salt: str) -> pd.DataFrame:
    """Off-subject passages cut to the length of the environmental units of their source. Pure.

    Each passage gets a target length, the quantile of its source's unit lengths at the passage's
    hash position. It is then cut to the run of whole sentences (rule unit-split-v1), from a
    hash-chosen first sentence, that first reaches the target; a passage shorter than its target
    is kept whole. Raises when the source has no unit lengths."""
    import run_env_unit_pilot as up

    if group not in lengths or not len(lengths[group]):
        raise SystemExit(f"no unit lengths for {group}")
    out = draw.copy()
    texts, words = [], []
    for pid, text in zip(draw["id"], draw["text"]):
        u = rb.get_hash(salt, str(pid))
        target = int(np.quantile(lengths[group], u))
        sents = up.get_sentences(str(text))
        start = int(rb.get_hash(salt + "-start", str(pid)) * len(sents)) if sents else 0
        pick: list[str] = []
        for s in sents[start:] + sents[:start]:
            pick.append(s)
            if sum(len(p.split()) for p in pick) >= target:
                break
        cut = " ".join(pick) if pick else str(text)
        texts.append(cut)
        words.append(len(cut.split()))
    out["text"], out["n_words"] = texts, words
    return out


def get_reject_share(control_margin: np.ndarray, control_groups: np.ndarray, map_margin: np.ndarray, map_groups: np.ndarray,
                     keep: float | None) -> tuple[float, dict[str, dict[str, float]]]:
    """The reject share of the background comparison. Pure. Without ``keep``, ``REJECT_SHARE``. With
    ``keep``, the largest of ``REJECT_CHOICES`` under which every reference source keeps at least
    ``keep`` of its own map passages; raises when none does. Output: the share and, per share tried,
    the part of each reference source's map passages that passes."""
    if keep is None:
        return REJECT_SHARE, {}
    tried: dict[str, dict[str, float]] = {}
    for share in REJECT_CHOICES:
        limits = pj.get_thresholds(control_margin, control_groups, share)
        kept = {str(g): round(float((map_margin[map_groups == g] > limits[str(g)]).mean()), 4) for g in sorted(set(map_groups.tolist()))}
        tried[str(share)] = kept
        if min(kept.values()) >= keep:
            return share, tried
    raise SystemExit(f"no reject share keeps {keep} of every reference source: {tried}")


def run_place(args: argparse.Namespace) -> None:
    """Place the pool. Side effects: runs the encoder for passages not yet embedded (one writer of
    the vector cache at a time); writes placed.csv.gz and placement_summary.json."""
    from source_combinations import placement as pl

    local, out = _dirs(args.tag)
    ref = pre.get_map(args.name)
    passages = pd.read_parquet(local / "passages.parquet")
    x_raw, facts = rb.get_vectors(rb._dd("speech_map", "_vectors"), "e5_large_v2", list(passages["id"]), list(passages["text"]))
    groups, kinds, parents = passages["group"].to_numpy(), passages["kind"].to_numpy(), passages["parent"].to_numpy()
    other = np.isin(kinds, list(sm.OTHER_SOURCE_KINDS))
    means = dict(ref["means"]) | sm.get_group_means(x_raw[other], groups[other])
    x = sm.get_centred(x_raw, groups, means)
    map_parents, map_groups = ref["sample"]["parent"].to_numpy(), ref["sample"]["group"].to_numpy()
    background = kinds == "background"
    margin = pj.get_closeness(x, parents, ref["x"], map_parents, NEAREST) - pj.get_closeness(x, parents, x[background], parents[background], NEAREST)
    setting = (kinds == "control_unrelated") & (passages["half"] == "threshold").to_numpy()
    map_margin = pj.get_closeness(ref["x"], map_parents, ref["x"], map_parents, NEAREST) - pj.get_closeness(
        ref["x"], map_parents, x[background], parents[background], NEAREST)
    reject, tried = get_reject_share(margin[setting], groups[setting], map_margin, map_groups, args.keep_reference)
    thresholds = pj.get_thresholds(margin[setting], groups[setting], reject)
    passes = pj.get_passes(margin, groups, thresholds) & ~background
    frame = pd.DataFrame(passages[[c for c in KEEP if c != "parent"]])
    frame["margin"], frame["passes"] = np.round(margin, 4), passes
    summary: dict[str, Any] = {
        "schema_version": "1.0", "map": args.name, "map_passages": int(len(ref["sample"])),
        "rule": "placed when closer to the map than to the background by more than the source's threshold, in the cluster with "
                f"the largest share of the vote (no minimum share); closeness is the mean similarity to the {NEAREST} nearest passages of other documents",
        "reject_share": reject, "keep_reference": args.keep_reference, "reject_shares_tried": tried, "thresholds": {k: round(v, 4) for k, v in thresholds.items()},
        "threshold_set_on": {str(g): int((setting & (groups == g)).sum()) for g in SOURCES},
        "map_passages_passing": {str(g): {"passages": int((map_groups == g).sum()),
                                          "pass": int((map_margin[map_groups == g] > thresholds[str(g)]).sum())} for g in sorted(set(map_groups))},
        "versions": {}}
    report = (passages["half"] == "report").to_numpy()
    summary["controls_on_the_reporting_half"] = {
        name: {str(g): {"passages": int((m := (kinds == f"control_{name}") & report & (groups == g)).sum()), "pass": int(passes[m].sum())} for g in SOURCES}
        for name in ("unrelated", "near_miss")}
    # A source can have no passage left to place when the map took every eligible one (call
    # questions on a map formed from a sample); its separation is then left empty and named.
    to_place = np.isin(kinds, list(sm.PROJECTED_KINDS))
    summary["sources_with_nothing_to_place"] = [str(g) for g in SOURCES if not (to_place & (groups == g)).any()]
    summary["separation_on_the_reporting_half"] = {
        str(g): {name: round(pj.get_separation(margin[to_place & (groups == g)],
                                               margin[(kinds == f"control_{name}") & report & (groups == g)]), 3) for name in ("unrelated", "near_miss")}
        if str(g) not in summary["sources_with_nothing_to_place"] else None
        for g in SOURCES}
    for version in VERSIONS:
        labels_all = ref["rules"][version].to_numpy()
        keep = labels_all >= 0
        cal = pl.get_calibration(ref["x"][keep], map_parents[keep], labels_all[keep])
        proj = pj.get_projection(x, ref["x"][keep], labels_all[keep], ref["coords"][keep], cal.k, -np.inf)
        cluster = np.where(passes, proj["cluster"].to_numpy(), -1)
        frame[f"{version}_cluster"], frame[f"{version}_vote_share"] = cluster, np.round(proj["vote_share"].to_numpy(), 4)
        if version == VERSIONS[0]:
            frame["x"], frame["y"] = np.round(proj["x"].to_numpy(), 4), np.round(proj["y"].to_numpy(), 4)
        cluster_kinds = pj.get_cluster_kinds(labels_all[keep], map_groups[keep])
        by: dict[str, Any] = {}
        for key, sub in frame.groupby(["kind", "group"]):
            kind, group = cast(tuple[Any, Any], key)
            if kind == "background":
                continue
            c = sub[f"{version}_cluster"].to_numpy()
            dest = {k: int(sum(cluster_kinds[int(v)] == k for v in c[c >= 0])) for k in pj.CLUSTER_KINDS}
            by[f"{kind}|{group}"] = {"passages": int(len(sub)), "pass_the_background_comparison": rb._n(sub["passes"]),
                                     "placed": int((c >= 0).sum()), "to_cluster_kind": dest,
                                     "placed_but_below_the_old_similarity_cutoff": int(((c >= 0) & (
                                         proj["nearest_similarity"].to_numpy()[sub.index] < cal.inside_cutoff)).sum())}
        summary["versions"][version] = {"clusters": len(cluster_kinds), "vote_size": cal.k, "old_similarity_cutoff": round(cal.inside_cutoff, 4),
                                        "by_kind_and_source": by}
    rb._write_frame(out / "placed.csv.gz", pd.DataFrame(frame.loc[frame["kind"] != "background"]))
    rb._write_json(out / "placement_summary.json", summary | {"embedding": facts, "built_at_utc": rc.get_now(),
                                                              "code_commit": rc.get_code_state(rb.REPO)[0]})
    print(json.dumps({k: summary[k] for k in ("thresholds", "map_passages_passing", "controls_on_the_reporting_half",
                                              "separation_on_the_reporting_half")}, indent=1))
    for key, v in summary["versions"][VERSIONS[0]]["by_kind_and_source"].items():
        print(f"{key:36s} {v['passages']:6d} pass {v['pass_the_background_comparison']:6d} placed {v['placed']:6d} {v['to_cluster_kind']}")


def run_tables(args: argparse.Namespace) -> None:
    """The comparisons by presidential term and company sector. Side effects: reads placed.csv.gz,
    the map's committed files and the company set; writes clusters_<version>.csv,
    cluster_term_sector_<version>.csv.gz and tables.json."""
    _, out = _dirs(args.tag)
    map_out = rb._map_dirs(args.name)[1]
    placed = pd.read_csv(out / "placed.csv.gz", keep_default_na=False)
    placed = pd.DataFrame(placed.loc[placed["kind"].isin(list(sm.PROJECTED_KINDS))])
    sample = pd.read_csv(map_out / "sample.csv").merge(pd.read_csv(map_out / "clusters_by_rule.csv"), on="id")
    profile = json.loads((map_out / "cluster_profile.json").read_text())["rules"]
    cs = pd.read_csv(rb.OUT / "extension/company_set.csv")
    sector = dict(zip(cs["company_unit"], cs["sector"])) | {"president": "president"}
    calls_by_term = {t: json.loads((rb.OUT / "table/summary.json").read_text())["by_group_term"].get(f"calls_prepared|{t}", {}).get("parents", 0)
                     for t in TERMS}
    tables: dict[str, Any] = {"schema_version": "1.0", "map": args.name, "calls_with_prepared_remarks_by_term": calls_by_term, "versions": {}}
    for version in VERSIONS:
        in_map = pd.DataFrame(sample.loc[sample[version] >= 0]).assign(cluster=lambda f: f[version], where="forms the map")
        later = pd.DataFrame(placed.loc[placed[f"{version}_cluster"] >= 0]).assign(cluster=lambda f: f[f"{version}_cluster"], where="placed")
        both = pd.DataFrame(pd.concat([in_map[["id", "group", "owner", "term", "subject", "cluster", "where"]],
                                       later[["id", "group", "owner", "term", "subject", "cluster", "where"]]], ignore_index=True))
        both["sector"] = [sector.get(o, "unknown") for o in both["owner"]]
        kinds = pj.get_cluster_kinds(in_map["cluster"].to_numpy(), in_map["group"].to_numpy())
        pres = both.loc[both["group"].isin(["pres_speech", "pres_written"])]
        president_of = {int(str(c)): str(sub["term"].map(PRESIDENT).value_counts().idxmax()) for c, sub in pres.groupby("cluster")
                        if kinds[int(str(c))] != "companies"}
        subjects = sorted(set(both["subject"]) - {""})  # the map's subjects, one share column each
        rows = []
        for c in sorted(kinds):
            sub = both.loc[both["cluster"] == c]
            company = sub.loc[sub["group"].isin(list(CALLS) + ["reports"])]
            row: dict[str, Any] = {"cluster": c, "kind": kinds[c], "president_of_the_cluster": president_of.get(c, ""),
                                   "words": ", ".join(profile.get(version, {}).get("clusters", {}).get(str(c), {}).get("words", [])[:7]), "passages": int(len(sub))}
            row |= {f"share_{s}": round(float((sub["subject"] == s).mean()), 3) for s in subjects}
            row |= {f"{g}": int((sub["group"] == g).sum()) for g in SOURCES}
            row |= {f"presidential_{t}": int((pres.loc[pres["cluster"] == c, "term"] == t).sum()) for t in TERMS}
            row |= {f"company_{t}": int((company["term"] == t).sum()) for t in TERMS}
            row["companies"] = int(company["owner"].nunique())
            row["largest_sectors"] = "; ".join(f"{k} {v}" for k, v in company["sector"].value_counts().head(3).items())
            rows.append(row)
        rb._write_frame(out / f"clusters_{version}.csv", pd.DataFrame(rows))
        long = pd.DataFrame(both.groupby(["cluster", "group", "term", "sector"], as_index=False).size()).rename(columns={"size": "passages"})
        long["kind"] = [kinds[int(c)] for c in long["cluster"]]
        rb._write_frame(out / f"cluster_term_sector_{version}.csv.gz", pd.DataFrame(long))
        speech = both.loc[both["group"].isin(["calls_prepared", "calls_answers"])]
        echo: dict[str, dict[str, int]] = {}
        for term in TERMS:
            sub = speech.loc[speech["term"] == term]
            dest = pd.Series([president_of.get(int(c), "company cluster") if kinds[int(c)] != "companies" else "company cluster" for c in sub["cluster"]])
            echo[term] = {k: int((dest == k).sum()) for k in (*PRESIDENTS, "company cluster")}
        shared = [int(c) for c, k in kinds.items() if k == "shared"]
        meeting = {str(c): {"words": profile[version]["clusters"][str(c)]["words"][:7],
                            "presidential_by_term": {t: int(((pres["cluster"] == c) & (pres["term"] == t)).sum()) for t in TERMS},
                            "company_by_term": {t: int(((both["cluster"] == c) & both["group"].isin(list(CALLS)) & (both["term"] == t)).sum()) for t in TERMS},
                            "company_by_sector": {str(k): int(v) for k, v in both.loc[(both["cluster"] == c) & both["group"].isin(list(CALLS)),
                                                                                       "sector"].value_counts().head(6).items()}} for c in shared}
        tables["versions"][version] = {
            "clusters_by_kind": {k: sum(1 for v in kinds.values() if v == k) for k in pj.CLUSTER_KINDS},
            "president_of_the_cluster": {str(k): v for k, v in president_of.items()},
            "company_passages_by_call_term_and_president_of_the_cluster": echo,
            "echo_note": "management passages (prepared remarks and answers) with a cluster, by the term of the call (rows) and by the "
                         "president whose speech holds most of the presidential passages of the cluster they sit in (columns; the two "
                         "Trump terms count as one president)",
            "meeting_points": meeting}
    rb._write_json(out / "tables.json", tables | {"built_at_utc": rc.get_now(), "code_commit": rc.get_code_state(rb.REPO)[0]})
    for version, v in tables["versions"].items():
        print(version, json.dumps(v["company_passages_by_call_term_and_president_of_the_cluster"]))


def main() -> None:
    """Command-line entry point."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("pool", "place", "tables"):
        x = sub.add_parser(name)
        x.add_argument("--name", required=True, help="The map (a folder of speech_map/).")
        x.add_argument("--tag", required=True, help="Folder name of this placement under placement/.")
        if name == "pool":
            x.add_argument("--first-build", action="store_true", help="Only the companies of the first build (a code check).")
            x.add_argument("--labels", choices=["production", *rb.ENV_SCOPES], default="production",
                           help="Label source: the case-3 production labels, or the environmental-language codes.")
        if name == "place":
            x.add_argument("--keep-reference", type=float, default=None,
                           help="Loosen the background comparison until every reference source keeps at least this share of its map passages.")
    args = p.parse_args()
    {"pool": run_pool, "place": run_place, "tables": run_tables}[args.cmd](args)


if __name__ == "__main__":
    main()
