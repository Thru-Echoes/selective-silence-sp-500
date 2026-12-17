"""Driver for the source-combination exploration. EXPLORATORY: nothing here is citable.

Asks how the written sources (sustainability reports; executive orders,
proclamations, statements) could combine with the spoken ones (earnings calls;
presidential remarks and interviews), merged or as sibling datasets.

Subcommands, in order:
    corners        build the four explore-side corner pools (text kept under $REAP_DATA)
    hinges         count explicit cross-references per corner and term
    map            embedding-map probe on a stratified sample per corner
    centring-null  is the owner mixing in corner-centred clusters topical?
    samples        draw the two disjoint GPT samples (text kept under $REAP_DATA)
    gpt            run a phase of GPT passes: lenses, critics or consensus
    presidential   presidential reference corpus from GovInfo DCPD (spoken and written)
    probes         corporate probe sets: all call passages; reports capped per company-year
    embed          e5 embeddings of the presidential set or a probe set (cached)
    standin        stand-in presidential map (single UMAP + frozen-K k-means) with probes placed
    projection-report  occupancy, enrichment, change and gap measures and figures for a run

Paths: text-bearing files go to --data-dir (default $REAP_DATA/source_combinations;
the driver stops when neither is given). Committed outputs and record files go to
results/corporate_presidential/source_combinations/. Seeds come from
seeds/analysis_seed_manifest.json (set rr-analysis-v1): position 0 orders the map
sample, positions 1 to 5 seed k-means, 6 seeds the permutations of the centring
null and the salt of GPT sample A, 7 the salt of sample B, 8 to 11 the per-corner
random rotations of the rotation null, 12 the order of the report probe sample,
14 to 18 the final-step seeds of the stand-in map, 19 its display layout, 20 the
year-shuffle permutations of the closeness timing test.

Example:
    python scripts/run_source_combinations.py corners --white-house-root <green-narrative>/notebooks/admin_text
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from source_combinations import closeness as cl  # noqa: E402
from source_combinations import corners as cn  # noqa: E402
from source_combinations import gpt_passes as gp  # noqa: E402
from source_combinations import figures as fg  # noqa: E402
from source_combinations import presidential as pres  # noqa: E402
from source_combinations import projection as pj  # noqa: E402
from source_combinations import probes as pr  # noqa: E402
from source_combinations import records as rc  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
CP = REPO / "results/corporate_presidential"
OUT = CP / "source_combinations"
SEED_MANIFEST = REPO / "seeds/analysis_seed_manifest.json"
DRIVER = "scripts/run_source_combinations.py"


def get_seeds() -> list[int]:
    """Seeds of manifest rr-analysis-v1. Reads a file; raises when the set id differs."""
    m = json.loads(SEED_MANIFEST.read_text())
    if m["set_id"] != "rr-analysis-v1":
        raise ValueError(f"unexpected seed set {m['set_id']!r}")
    return list(m["seeds"])


def get_data_root() -> Path:
    """$REAP_DATA. Raises when unset (fail closed)."""
    v = os.environ.get("REAP_DATA")
    if not v:
        raise SystemExit("REAP_DATA is not set; it locates the source data and keeps text out of the repository")
    return Path(v).expanduser()


def get_data_dir(args: argparse.Namespace) -> Path:
    """Folder for text-bearing outputs. Side effect: creates it."""
    d = Path(args.data_dir).expanduser() if args.data_dir else get_data_root() / "source_combinations"
    d.mkdir(parents=True, exist_ok=True)
    return d


def get_corners(data_dir: Path) -> pd.DataFrame:
    """The corner pools. Reads a file; raises when it is missing."""
    path = data_dir / "corners.jsonl"
    if not path.exists():
        raise SystemExit(f"{path.name} missing in the data folder; run the corners subcommand first")
    return pd.read_json(path, lines=True, convert_dates=False, dtype={"date": str})


def _ref(role: str, path: Path, n_rows: int | None = None) -> rc.FileRef:
    return rc.get_file_ref(role, path, REPO, get_data_root(), n_rows)


def _record(step: str, inputs: list[rc.FileRef], outputs: list[rc.FileRef], seeds: dict[str, Any],
            parameters: dict[str, Any], notes: list[str], out_dir: Path, name: str = "record.json") -> None:
    commit, dirty = rc.get_code_state(REPO)
    rc.set_record(
        out_dir,
        rc.StepRecord(
            step=step, script=DRIVER, code_commit=commit, code_dirty=dirty, inputs=inputs, outputs=outputs,
            seeds=seeds, parameters=parameters, environment=rc.get_versions(), created_at_utc=rc.get_now(),
            notes=notes,
        ),
        name,
    )


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str) + "\n")
    tmp.replace(path)


def _get_counts(df: pd.DataFrame, col: str) -> dict[str, int]:
    """Rows per corner and ``col`` value, keyed 'corner|value'. Pure."""
    counts: dict[str, int] = {}
    for corner, value in zip(df["corner"], df[col]):
        key = f"{corner}|{value}"
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))


def run_corners(args: argparse.Namespace) -> None:
    """Build the corners. Side effects: reads sources, writes corners.jsonl, summary and record."""
    data, dd = get_data_root(), get_data_dir(args)
    wh = Path(args.white_house_root).expanduser()
    pool = data / "call_pilot/input_pool_v3/pool.jsonl"
    rel = CP / "call_pilot/relevance/full_v3/labels.csv.gz"
    split = CP / "label_exploration/e0_reserve/split.json"
    dcpd = data / "source/govinfo_dcpd/documents.jsonl"
    reports = CP / "call_pilot/p0_registry/reports.csv"
    spoken = cn.get_spoken_rows(pool, rel, wh)
    units = {r.owner for r in spoken if r.corner == "CS"}
    rows = spoken + cn.get_app_written_rows(wh, split) + cn.get_dcpd_written_rows(dcpd)
    rows += cn.get_report_rows(reports, data / "corporate_reports/text", units)
    path = dd / "corners.jsonl"
    tmp = path.with_suffix(".jsonl.tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        for r in rows:
            d = r.model_dump() | {"n_words": len(r.text.split())}
            handle.write(json.dumps(d, ensure_ascii=False) + "\n")
    tmp.replace(path)
    df = pd.DataFrame([r.model_dump() for r in rows])
    summary = {
        "by_corner": df["corner"].value_counts().sort_index().to_dict(),
        "by_corner_genre": _get_counts(df, "genre"),
        "by_corner_term": _get_counts(df, "term"),
        "companies_calls": int(pd.DataFrame(df.loc[df["corner"] == "CS"])["owner"].nunique()),
        "companies_reports": int(pd.DataFrame(df.loc[df["corner"] == "CW"])["owner"].nunique()),
    }
    out = OUT / "corners"
    _write_json(out / "summary.json", summary)
    _record(
        "corners",
        [_ref("call_pool_v3", pool), _ref("relevance_v3", rel), _ref("reserve_split", split),
         _ref("dcpd_documents", dcpd), _ref("reports", reports), rc.FileRef(
             role="white_house_tree", path="<green-narrative>/notebooks/admin_text", sha256="not hashed (folder)")],
        [_ref("corners_text", path, len(rows)), _ref("summary", out / "summary.json")],
        {"note": "no seeded steps"},
        {"chunking": cn.RULE.model_dump(), "relevant": sorted(cn.RELEVANT), "dcpd_after": cn.DCPD_AFTER,
         "app_years": [2013, 2025], "written_types_app": sorted(cn.APP_WRITTEN_TYPES), "dcpd_types": cn.DCPD_WRITTEN},
        ["Explore side only: calls and reports by the company option, White House and DCPD documents by "
         "cp-reserve-v1.", "Report passages are rough paragraphs from PDF page text; some are tables or indices.",
         "Presidential spoken passages before 2013-01-20 (Obama's first term) are kept and labelled 'obama' by "
         "the pool."],
        out,
    )
    print(json.dumps(summary["by_corner"]))


def run_hinges(args: argparse.Namespace) -> None:
    """Cross-reference counts. Side effects: writes summary and record."""
    dd = get_data_dir(args)
    df = get_corners(dd)
    summary = pr.get_hinge_summary(pd.DataFrame(df[["corner", "term", "text"]]).to_dict(orient="records"))
    out = OUT / "hinges"
    _write_json(out / "summary.json", summary)
    _record("hinges", [_ref("corners_text", dd / "corners.jsonl", len(df))], [_ref("summary", out / "summary.json")],
            {"note": "no seeded steps"},
            {"policy_patterns": pr.POLICY_PATTERNS, "market_patterns": pr.MARKET_PATTERNS},
            ["Crude regular expressions: 'duties' and 'industry' over-match; counts are leads, not measures."], out)
    print(json.dumps(summary["totals"]))


def run_map(args: argparse.Namespace) -> None:
    """Embedding-map probe. Side effects: loads a local encoder, writes cache, outputs and record."""
    seeds = get_seeds()
    dd = get_data_dir(args)
    df = get_corners(dd)
    salt = f"sc-map-{seeds[0]}"
    s = pr.get_map_sample(df, args.n, salt)
    cache = dd / f"map_{args.n}"
    cache.mkdir(exist_ok=True)
    ids_path, emb_path = cache / "sample_ids.txt", cache / "emb.npy"
    ids = "\n".join(s["id"])
    if emb_path.exists() and ids_path.exists() and ids_path.read_text() == ids:
        x = np.load(emb_path)
    else:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(args.encoder, device=args.device)
        x = np.asarray(model.encode(["query: " + t for t in s["text"]], batch_size=16, normalize_embeddings=True))
        np.save(emb_path, x)
        ids_path.write_text(ids)
    res = pr.get_map_probe(s, x, seeds[1:6])
    out = OUT / f"map_{args.n}"
    _write_json(out / "probe.json", res.model_dump(exclude={"clusters"}))
    pd.DataFrame([c.model_dump() for c in res.clusters]).to_csv(out / "clusters.csv", index=False)
    s.drop(columns=["text", "h"]).to_csv(out / "sample.csv", index=False)
    _record(
        f"map_{args.n}",
        [_ref("corners_text", dd / "corners.jsonl", len(df))],
        [_ref("probe", out / "probe.json"), _ref("clusters", out / "clusters.csv", len(res.clusters)),
         _ref("sample_without_text", out / "sample.csv", len(s)), _ref("embeddings_cache", emb_path, len(x))],
        {"manifest": "rr-analysis-v1", "sample_salt_position": 0, "sample_salt": salt,
         "kmeans_positions": [1, 2, 3, 4, 5], "kmeans_seeds": seeds[1:6]},
        {"n_per_corner": args.n, "encoder": args.encoder, "prefix": "query: ", "normalized": True,
         "probe": "logistic regression, GroupKFold 5 by document", "knn": 10, "k": [8, 16],
         "kmeans_starts": 10, "mixed_owner_floor": 0.15},
        ["Clusters in clusters.csv are those at the first k-means seed; counts for all five seeds are in probe.json.",
         "Subtracting corner means can force mixing; see the centring-null step."],
        out,
    )
    print(json.dumps(res.model_dump(exclude={"clusters"})["mixed_owner_clusters_by_seed"]))


def run_centring_null(args: argparse.Namespace) -> None:
    """Centring null. Side effects: writes output and record."""
    seeds = get_seeds()
    dd = get_data_dir(args)
    out = OUT / f"map_{args.n}"
    s = pd.read_csv(out / "sample.csv")
    x = np.load(dd / f"map_{args.n}/emb.npy")
    if (dd / f"map_{args.n}/sample_ids.txt").read_text() != "\n".join(s["id"]):
        raise SystemExit("embedding cache does not match the committed sample; rerun the map subcommand")
    res = pr.get_centring_null(s, x, seeds[1:6], seeds[6])
    res["rotation_null"] = pr.get_rotation_null(s, x, seeds[1:6], seeds[8:12])
    _write_json(out / "centring_null.json", res)
    _record(
        f"centring_null_{args.n}",
        [_ref("sample_without_text", out / "sample.csv", len(s)), _ref("embeddings_cache", dd / f"map_{args.n}/emb.npy")],
        [_ref("centring_null", out / "centring_null.json")],
        {"manifest": "rr-analysis-v1", "kmeans_positions": [1, 2, 3, 4, 5], "kmeans_seeds": seeds[1:6],
         "permutation_position": 6, "permutation_seed": seeds[6],
         "rotation_positions": [8, 9, 10, 11], "rotation_seeds": seeds[8:12]},
        {"n_permutations": 200, "k": [8, 16], "overlap": "Jaccard of cp-keywords-v1 id sets"},
        ["Keyword families are coarse; the check says mixed pairs share topic words above chance, not that "
         "clusters are coherent topics."],
        out,
        "record_centring_null.json",
    )
    print(json.dumps({k: v for k, v in res.items() if k.startswith("centred")}))


def run_samples(args: argparse.Namespace) -> None:
    """GPT samples. Side effects: writes sample text (data folder), id maps and record."""
    seeds = get_seeds()
    dd = get_data_dir(args)
    df = get_corners(dd)
    salts = {"A": f"sc-gpt-A-{seeds[6]}", "B": f"sc-gpt-B-{seeds[7]}"}
    a = gp.get_sample(df, salts["A"], set())
    b = gp.get_sample(df, salts["B"], set(a["group"]))
    if set(a["group"]) & set(b["group"]):
        raise RuntimeError("samples share a document")
    out = OUT / "gpt"
    refs = []
    for label, s in (("A", a), ("B", b)):
        md, ids = gp.get_sample_markdown(s, label)
        (dd / f"sample_{label}.md").write_text(md)
        pd.DataFrame(ids).to_csv(out / f"sample_{label}_ids.csv", index=False)
        refs += [_ref(f"sample_{label}_text", dd / f"sample_{label}.md"),
                 _ref(f"sample_{label}_ids", out / f"sample_{label}_ids.csv", len(ids))]
    _record("gpt_samples", [_ref("corners_text", dd / "corners.jsonl", len(df))], refs,
            {"manifest": "rr-analysis-v1", "salt_A_position": 6, "salt_B_position": 7, "salts": salts},
            {"per_corner": gp.PER_CORNER, "pairs": gp.PAIRS, "max_words": gp.MAX_WORDS, "min_words": 50},
            ["Sample text stays under $REAP_DATA (call text is never committed); the id maps and hashes are here."],
            out / "samples")
    print({k: len(v) for k, v in (("A", a), ("B", b))})


def run_gpt(args: argparse.Namespace) -> None:
    """One phase of GPT passes. Side effects: OpenAI API calls, writes outputs and logs."""
    dd = get_data_dir(args)
    out = OUT / "gpt"
    passes = out / "passes"
    passes.mkdir(parents=True, exist_ok=True)
    brief = (out / "brief.md").read_text()
    samples = {s: (dd / f"sample_{s}.md").read_text() for s in ("A", "B")}
    reports, critiques = {}, {}
    if args.phase in ("critics", "consensus"):
        reports = {f"{lens}-{s}": (passes / f"lens_{lens}_{s}.md").read_text() for lens in gp.LENSES for s in ("A", "B")}
    if args.phase == "consensus":
        critiques = {n: (passes / f"critic_{n}.md").read_text() for n in gp.CRITICS}
    claude = (out / "claude_ideas.md").read_text()
    seal = (out / "claude_ideas.sha256").read_text().split()[0]
    if rc.get_sha256(out / "claude_ideas.md") != seal:
        raise SystemExit("claude_ideas.md no longer matches its seal")
    jobs = gp.get_pass_jobs(args.phase, brief, samples, reports, claude, seal, critiques)
    client = gp.get_client(Path(args.env_file).expanduser())
    with ThreadPoolExecutor(max_workers=6) as ex:
        logs = list(ex.map(lambda j: gp.run_pass(client, j[0], j[1], passes, j[2]), jobs))
    for lg in logs:
        for x in lg:
            print(x.model_dump_json())


REPORT_CAP = 15  # report passages per company-year in the report probe


def run_presidential(args: argparse.Namespace) -> None:
    """Presidential reference corpus from DCPD. Side effects: writes passages (data folder), summary, record."""
    data, dd = get_data_root(), get_data_dir(args)
    docs = data / "source/govinfo_dcpd/documents.jsonl"
    reasons: dict[str, int] = {}
    rows: list[cn.CornerPassage] = []
    for passages, reason, _ in pres.get_presidential_passages(docs):
        reasons[reason or "kept"] = reasons.get(reason or "kept", 0) + 1
        rows += passages
    path = dd / "presidential.jsonl"
    tmp = path.with_suffix(".jsonl.tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        for r in rows:
            handle.write(json.dumps(r.model_dump() | {"n_words": len(r.text.split())}, ensure_ascii=False) + "\n")
    tmp.replace(path)
    df = pd.DataFrame([r.model_dump() for r in rows])
    summary = {
        "documents_by_reason": dict(sorted(reasons.items())),
        "passages_by_mode": df["corner"].value_counts().sort_index().to_dict(),
        "by_mode_genre": _get_counts(df, "genre"),
        "by_mode_term": _get_counts(df, "term"),
        "by_mode_year": _get_counts(df.assign(year=df["year"].astype(str)), "year"),
    }
    out = OUT / "presidential"
    _write_json(out / "summary.json", summary)
    _record("presidential", [_ref("dcpd_documents", docs)], [_ref("presidential_text", path, len(rows)),
            _ref("summary", out / "summary.json")], {"note": "no seeded steps"},
            {"window_start": pres.WINDOW_START, "spoken_categories": pres.SPOKEN_CATEGORIES,
             "excluded_categories": sorted(pres.EXCLUDED_CATEGORIES),
             "bill_signing_rule": "titles starting 'Remarks' are spoken (speaker-filtered); others written",
             "written_categories": pres.WRITTEN_CATEGORIES, "chunking": cn.RULE.model_dump(),
             "keywords": "cp-keywords-v1", "speaker_rule": "cp-clean-v3 get_president_turns_v3",
             "reserve": "cp-reserve-v1, explore only", "ceremonial": "cp-ceremonial-v1"},
            ["Relevance is keyword-only here; the call probe also carries the cp-clean-v3 relevance labels.",
             "Coverage depends on which DCPD years have been fetched; see documents_by_reason and by_mode_year."],
            out)
    print(json.dumps({k: summary[k] for k in ("documents_by_reason", "passages_by_mode")}))


def run_probes(args: argparse.Namespace) -> None:
    """Corporate probe sets from the corners. Side effects: writes probe passages, summary, record."""
    seeds = get_seeds()
    dd = get_data_dir(args)
    df = get_corners(dd)
    calls = pd.DataFrame(df.loc[df["corner"] == "CS"]).drop_duplicates("id")
    # The report registry lists some PDFs twice for merged company units (same unit, same year,
    # same file), so their passages appear twice in the corners table; keep one copy.
    rep = pd.DataFrame(df.loc[df["corner"] == "CW"]).drop_duplicates("id")
    salt = f"sc-probe-reports-{seeds[12]}"
    rep = rep.assign(h=rep["id"].map(lambda s: pr.get_hash(salt, s)), group=rep["id"].map(pr.get_group))
    rep = rep.sort_values(by="h").groupby("group", sort=False).head(REPORT_CAP).drop(columns=["h", "group"])
    (dd / "probes").mkdir(exist_ok=True)
    refs = []
    for name, sub in (("calls", calls), ("reports", rep)):
        path = dd / "probes" / f"{name}.jsonl"
        sub.to_json(path, orient="records", lines=True, force_ascii=False)
        refs.append(_ref(f"probe_{name}_text", path, len(sub)))
    summary = {
        "calls": {"passages": len(calls), "companies": int(calls["owner"].nunique()),
                  "by_stratum": calls["stratum"].value_counts().to_dict(), "by_term": calls["term"].value_counts().to_dict()},
        "reports": {"passages": len(rep), "companies": int(rep["owner"].nunique()),
                    "by_year": rep["year"].astype(str).value_counts().sort_index().to_dict()},
    }
    out = OUT / "probes"
    _write_json(out / "summary.json", summary)
    _record("probes", [_ref("corners_text", dd / "corners.jsonl", len(df))], refs + [_ref("summary", out / "summary.json")],
            {"manifest": "rr-analysis-v1", "report_sample_salt_position": 12, "salt": salt},
            {"report_cap_per_company_year": REPORT_CAP, "calls": "all CS corner passages"},
            ["Reports are capped per company-year so large reports do not dominate the probe."], out)
    print(json.dumps(summary))


def run_embed(args: argparse.Namespace) -> None:
    """e5 embeddings of one passage set, cached by id list. Side effects: model load, writes cache."""
    dd = get_data_dir(args)
    src = {"presidential": dd / "presidential.jsonl", "calls": dd / "probes/calls.jsonl",
           "reports": dd / "probes/reports.jsonl"}[args.set]
    df = pd.read_json(src, lines=True, convert_dates=False, dtype={"date": str})
    cache = dd / "embeddings" / args.set
    cache.mkdir(parents=True, exist_ok=True)
    if df["id"].duplicated().any():
        raise SystemExit(f"{args.set}: duplicate passage ids; fix the passage table first")
    ids = "\n".join(df["id"])
    if (cache / "ids.txt").exists() and (cache / "ids.txt").read_text() == ids and (cache / "emb.npy").exists():
        print(f"{args.set}: cache matches ({len(df)} rows)")
        return
    old: dict[str, np.ndarray] = {}
    if (cache / "ids.txt").exists() and (cache / "emb.npy").exists():
        meta_old = json.loads((cache / "meta.json").read_text())
        if meta_old.get("encoder") == args.encoder:
            old = dict(zip((cache / "ids.txt").read_text().split("\n"), np.load(cache / "emb.npy")))
    missing = [i for i, pid in enumerate(df["id"]) if pid not in old]
    new_vecs = np.empty((0, 0))
    if missing:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(args.encoder, device=args.device)
        new_vecs = np.asarray(model.encode(["query: " + df["text"].iloc[i] for i in missing], batch_size=16,
                                           normalize_embeddings=True, show_progress_bar=False))
    fresh = dict(zip(missing, new_vecs))
    x = np.vstack([fresh[i] if i in fresh else old[pid] for i, pid in enumerate(df["id"])])
    np.save(cache / "emb.npy", x)
    (cache / "ids.txt").write_text(ids)
    (cache / "meta.json").write_text(json.dumps({"encoder": args.encoder, "prefix": "query: ", "normalized": True,
                                                  "rows": len(df), "source_sha256": rc.get_sha256(src)}, indent=1))
    print(f"{args.set}: {len(df)} rows ({len(missing)} newly embedded, {len(df) - len(missing)} reused by id)")


SOURCE_NAMES = {"PS": "presidential spoken", "PW": "presidential written", "CS": "calls", "CW": "reports"}
PROBE_START_YEAR = 2013  # the presidential reference starts with Obama's second term
REF_DIRS = {"drop1": "corners_ps_pw", "drop2": "dcpd_reference_v2"}
FINAL_SEED_POSITIONS = list(range(14, 19))  # manifest positions of the five final-step seeds


def _get_set(dd: Path, name: str) -> tuple[pd.DataFrame, np.ndarray]:
    """Passage table and its embeddings, checked to be row-aligned. Reads files; raises on mismatch."""
    src = {"presidential": dd / "presidential.jsonl", "calls": dd / "probes/calls.jsonl",
           "reports": dd / "probes/reports.jsonl"}[name]
    df = pd.read_json(src, lines=True, convert_dates=False, dtype={"date": str})
    cache = dd / "embeddings" / name
    if (cache / "ids.txt").read_text() != "\n".join(df["id"]):
        raise SystemExit(f"embeddings for {name} do not match its passage table; rerun embed")
    return df, np.load(cache / "emb.npy")


def _get_meta(df: pd.DataFrame) -> pd.DataFrame:
    """id, source name and period (calendar year, or report year for reports). Pure."""
    return pd.DataFrame({"id": df["id"], "source": df["corner"].map(lambda c: SOURCE_NAMES[c]), "period": df["year"].astype(int),
                         "stratum": df["stratum"]})


def run_standin(args: argparse.Namespace) -> None:
    """Stand-in map (single UMAP + frozen-K k-means) and probe placement. Side effects: model fits, files."""
    seeds = get_seeds()
    final_seeds = [seeds[i] for i in FINAL_SEED_POSITIONS]
    dd = get_data_dir(args)
    if args.smoke_map_sample:
        s = pd.read_csv(OUT / "map_300/sample.csv")
        x = np.load(dd / "map_300/emb.npy")
        ref_m = s["corner"].isin(["PS", "PW"]).to_numpy()
        ref, x_ref = s.loc[ref_m], x[ref_m]
        probe_tables = {"calls": (s.loc[s["corner"] == "CS"], x[(s["corner"] == "CS").to_numpy()]),
                        "reports": (s.loc[s["corner"] == "CW"], x[(s["corner"] == "CW").to_numpy()])}
        out = Path(args.out_dir)
    else:
        pref, xp = _get_set(dd, "presidential")
        keep = {"all": ["PS", "PW"], "spoken": ["PS"], "written": ["PW"]}[args.variant]
        m = pref["corner"].isin(keep).to_numpy()
        ref, x_ref = pref.loc[m], xp[m]
        calls, xc = _get_set(dd, "calls")
        reps, xr = _get_set(dd, "reports")
        cm = (calls["year"] >= PROBE_START_YEAR).to_numpy()
        calls, xc = calls.loc[cm], xc[cm]
        probe_tables = {"calls": (calls, xc), "reports": (reps, xr)}
        for stratum, short in (("management_prepared", "calls prepared"), ("management_answer", "calls answers"),
                               ("analyst_question", "calls questions")):
            sm = (calls["stratum"] == stratum).to_numpy()
            probe_tables[short] = (calls.loc[sm], xc[sm])
        out = OUT / "projection" / f"standin_{args.variant}"
    out.mkdir(parents=True, exist_ok=True)
    probes = {k: (v[1], v[0]["id"].tolist()) for k, v in probe_tables.items()}
    ref_lab, probe_asg, info, z_ref, z_probe = pj.get_standin_tables(
        x_ref, ref["id"].tolist(), probes, args.variant, final_seeds)
    ref_lab.to_csv(out / "reference_labels.csv.gz", index=False)
    probe_asg.to_csv(out / "probe_assignments.csv.gz", index=False)
    import umap

    disp = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1, random_state=seeds[19]).fit(z_ref)
    lay = [pd.DataFrame({"id": ref["id"], "role": "reference", "probe_set": "", "x": disp.embedding_[:, 0],
                         "y": disp.embedding_[:, 1]})]
    for name in ("calls", "reports"):
        xy = np.asarray(disp.transform(z_probe[name]))
        lay.append(pd.DataFrame({"id": probes[name][1], "role": "probe", "probe_set": name, "x": xy[:, 0], "y": xy[:, 1]}))
    pd.concat(lay).to_csv(out / "layout_2d.csv.gz", index=False)
    info["probe_sizes"] = {k: len(v[1]) for k, v in probes.items()}
    info["reference_size"] = len(ref)
    info["note"] = "Stand-in map: one UMAP plus frozen-K k-means per final seed. REAP's single-UMAP baseline, not REAP."
    _write_json(out / "info.json", info)
    if not args.smoke_map_sample:
        _record(f"standin_{args.variant}", [_ref("presidential_text", dd / "presidential.jsonl"),
                _ref("presidential_embeddings", dd / "embeddings/presidential/emb.npy"),
                _ref("calls_embeddings", dd / "embeddings/calls/emb.npy"),
                _ref("reports_embeddings", dd / "embeddings/reports/emb.npy")],
                [_ref("reference_labels", out / "reference_labels.csv.gz", len(ref_lab)),
                 _ref("probe_assignments", out / "probe_assignments.csv.gz", len(probe_asg)),
                 _ref("layout_2d", out / "layout_2d.csv.gz"), _ref("info", out / "info.json")],
                {"manifest": "rr-analysis-v1", "final_seed_positions": FINAL_SEED_POSITIONS, "final_seeds": final_seeds,
                 "display_layout_position": 19, "display_layout_seed": seeds[19]},
                {"umap": pj.UMAP_SETTINGS, "k_range": [5, 30], "k_rule": "silhouette on the first final seed, frozen",
                 "knn_vote": pj.KNN_VOTE, "probe_start_year": PROBE_START_YEAR,
                 "mean_shift": "probe mean moved to the reference mean, re-normalized"},
                ["Stand-in, not REAP: REAP's consensus and projection head replace this step when its driver delivers.",
                 "Cluster labels move with the final seed; see the label-stability measure."], out)
    print(json.dumps({"frozen_k": info["frozen_k"], "reference": len(ref), "probes": info["probe_sizes"]}))


def _read_table(run: Path, name: str) -> pd.DataFrame:
    """A run table as .csv.gz or .csv (REAP's driver writes plain CSV). Reads a file; raises if absent."""
    for suffix in (".csv.gz", ".csv"):
        if (run / f"{name}{suffix}").exists():
            return pd.read_csv(run / f"{name}{suffix}")
    raise SystemExit(f"{name} table missing in {run}")


def run_projection_report(args: argparse.Namespace) -> None:
    """Measures and figures from assignment tables. Side effects: writes CSV, JSON and PNG files."""
    run = Path(args.run_dir) if args.run_dir else OUT / "projection" / f"standin_{args.variant}"
    dd = get_data_dir(args)
    ref_lab = _read_table(run, "reference_labels")
    asg = _read_table(run, "probe_assignments")
    if args.main_seed is not None:
        first = ref_lab.loc[ref_lab["final_seed"] == args.main_seed]
        rest = ref_lab.loc[ref_lab["final_seed"] != args.main_seed]
        if first.empty:
            raise SystemExit(f"final seed {args.main_seed} not in {run}")
        ref_lab = pd.concat([first, rest])
    if args.smoke_map_sample:
        s = pd.read_csv(OUT / "map_300/sample.csv")
        texts_df = pd.read_json(dd / "corners.jsonl", lines=True, convert_dates=False, dtype={"date": str})
        texts_df = texts_df.loc[texts_df["id"].isin(sorted(s["id"]))]
        meta = _get_meta(s)
    elif args.reference_source == "corners":
        texts_df = pd.read_json(dd / "corners.jsonl", lines=True, convert_dates=False, dtype={"date": str})
        texts_df = texts_df.loc[texts_df["corner"].isin(["PS", "PW"])]
        calls = pd.read_json(dd / "probes/calls.jsonl", lines=True, convert_dates=False, dtype={"date": str})
        reps_path = dd / "probes/reports.jsonl"
        reps = pd.read_json(reps_path, lines=True, convert_dates=False, dtype={"date": str})
        meta = pd.concat([_get_meta(texts_df), _get_meta(calls), _get_meta(reps)])
        texts_df = pd.concat([texts_df, calls])
    else:
        pref = pd.read_json(dd / "presidential.jsonl", lines=True, convert_dates=False, dtype={"date": str})
        calls = pd.read_json(dd / "probes/calls.jsonl", lines=True, convert_dates=False, dtype={"date": str})
        reps = pd.read_json(dd / "probes/reports.jsonl", lines=True, convert_dates=False, dtype={"date": str})
        texts_df = pref
        meta = pd.concat([_get_meta(pref), _get_meta(calls), _get_meta(reps)])
    seed0 = int(ref_lab["final_seed"].iloc[0])
    k = int(ref_lab["cluster"].max()) + 1
    r0 = ref_lab.loc[ref_lab["final_seed"] == seed0]
    text_by_id = dict(zip(texts_df["id"], texts_df["text"]))
    words = pj.get_cluster_words(r0["cluster"].to_numpy(), [text_by_id[i] for i in r0["id"]], k)
    figs = run / "figures"
    figs.mkdir(exist_ok=True)
    pd.DataFrame({"cluster": range(k), "top_words": words,
                  "n_reference": np.bincount(r0["cluster"], minlength=k)}).to_csv(run / "cluster_words.csv", index=False)
    main = asg.loc[(asg["final_seed"] == seed0) & (asg["rule"] == "nearest_centroid") & (~asg["shifted"])]
    main = main.loc[main["probe_set"].isin(["calls", "reports"])]
    combined = pd.concat([r0[["id", "cluster"]], main[["id", "cluster"]]])
    occ = pj.get_occupancy(combined, meta, k)
    fg.set_occupancy_figure(occ, k, words, figs / "occupancy_by_year.png")
    change = pj.get_change_series(occ)
    fg.set_line_figure(change, "period", "js_vs_previous", "Year-over-year change in where each source falls",
                       "Jensen-Shannon divergence vs previous year", figs / "change_vs_previous_year.png")
    pres_occ = occ.loc[occ["source"].str.startswith("presidential")].groupby(["period", "cluster"], as_index=False)["n"].sum()
    pres_occ["source"] = "presidential"
    occ2 = pd.concat([occ.loc[~occ["source"].str.startswith("presidential")], pres_occ])
    gap = pj.get_gap_series(occ2, "presidential")
    fg.set_line_figure(gap, "period", "js_vs_reference", "Distance between corporate and presidential occupancy",
                       "Jensen-Shannon divergence vs presidential, same year", figs / "gap_vs_presidential.png")
    ref_counts = np.bincount(r0["cluster"], minlength=k)
    rows, ranges = [], []
    for key, g in asg.groupby(["probe_set", "rule", "shifted"]):
        ps, rule, shifted = tuple(key)  # type: ignore[misc]
        per_seed = []
        for seed, gs in g.groupby("final_seed"):
            rs = np.bincount(ref_lab.loc[ref_lab["final_seed"] == seed, "cluster"], minlength=k)
            per_seed.append(pj.get_enrichment(np.bincount(gs["cluster"], minlength=k), rs))
        arr = np.vstack(per_seed)
        for c in range(k):
            ranges.append({"probe_set": ps, "rule": rule, "shifted": bool(shifted), "cluster": c,
                           "log2_enrichment_seed0": float(arr[0, c]), "min_over_seeds": float(arr[:, c].min()),
                           "max_over_seeds": float(arr[:, c].max())})
        if rule == "nearest_centroid" and not shifted:
            g0 = g.loc[g["final_seed"] == seed0]
            enr = pj.get_enrichment(np.bincount(g0["cluster"], minlength=k), ref_counts)
            rows += [{"probe_set": ps, "cluster": c, "log2_enrichment": float(v)} for c, v in enumerate(enr)]
    fg.set_enrichment_figure(pd.DataFrame(rows), words, figs / "enrichment.png")
    pd.DataFrame(ranges).to_csv(run / "enrichment_all_rules_and_seeds.csv", index=False)
    lay = _read_table(run, "layout_2d")
    lr = lay.loc[lay["role"] == "reference"].merge(r0[["id", "cluster"]], on="id")
    fg.set_map_figure(lr[["x", "y"]].to_numpy(), lr["cluster"].to_numpy(),
                      {n: lay.loc[lay["probe_set"] == n, ["x", "y"]].to_numpy() for n in ("calls", "reports")},
                      figs / "map_with_probes.png")
    agree = {}
    for ps, g in asg.loc[asg["final_seed"] == seed0].groupby("probe_set"):
        w = g.pivot_table(index="id", columns=["rule", "shifted"], values="cluster", aggfunc="first")
        agree[str(ps)] = {"nearest_vs_knn_raw": float((w[("nearest_centroid", False)] == w[("knn_vote", False)]).mean()),
                          "raw_vs_shifted_nearest": float((w[("nearest_centroid", False)] == w[("nearest_centroid", True)]).mean())}
    summary = {"k": k, "label_stability_across_final_seeds": pj.get_label_stability(ref_lab),
               "assignment_agreement_seed0": agree, "figures": sorted(p.name for p in figs.glob("*.png"))}
    _write_json(run / "summary.json", summary)
    occ.to_csv(run / "occupancy.csv", index=False)
    change.to_csv(run / "change.csv", index=False)
    gap.to_csv(run / "gap.csv", index=False)
    print(json.dumps(summary))


def _get_drop1_reference(data: Path, dd: Path) -> tuple[pd.DataFrame, np.ndarray]:
    """Drop-1 presidential reference: all PS corner passages (already relevance-filtered by the
    cp-clean-v3 pool) plus PW passages labelled climate, energy or both. Reads files.

    PW relevance labels and all e5 vectors come from the presidential-reference
    step ($REAP_DATA/presidential_reference/corners_ps_pw/). Raises when a PW
    passage has no label or a label was made on different text.
    """
    import hashlib

    base = data / "presidential_reference/corners_ps_pw"
    lab = pd.read_json(base / "labels.jsonl", lines=True)
    z = np.load(base / "embeddings_e5_large_v2.npz", allow_pickle=False)
    vec = dict(zip(z["ids"].tolist(), z["vectors"]))
    corners = get_corners(dd)
    ps = pd.DataFrame(corners.loc[corners["corner"] == "PS"])
    pw = pd.DataFrame(corners.loc[corners["corner"] == "PW"]).merge(
        lab[["id", "relevance", "text_sha256"]], on="id", how="left", suffixes=("_pool", ""))
    if bool(pw["relevance"].isna().any()):
        raise SystemExit("a presidential written passage has no relevance label")
    sha = pw["text"].map(lambda t: hashlib.sha256(t.encode("utf-8")).hexdigest())
    if bool((sha != pw["text_sha256"]).any()):
        raise SystemExit("relevance labels were made on different text")
    pw = pd.DataFrame(pw.loc[pw["relevance"].isin(["climate", "energy", "both"])])
    ref = pd.DataFrame(pd.concat([ps, pw[ps.columns]], ignore_index=True))
    x = np.vstack([vec[i] for i in ref["id"]])
    return ref, x


def _get_drop2_reference(data: Path, dd: Path) -> tuple[pd.DataFrame, np.ndarray]:
    """Drop-2 presidential reference: GovInfo passages (presidential.jsonl) labelled climate, energy
    or both, with e5 vectors from the presidential-reference step
    ($REAP_DATA/presidential_reference/dcpd_reference_v2/). Reads files; raises when a passage has
    no label, a label was made on different text, or a vector is missing.
    """
    import hashlib

    base = data / "presidential_reference/dcpd_reference_v2"
    lab = pd.read_json(base / "labels.jsonl", lines=True)
    z = np.load(base / "embeddings_e5_large_v2.npz", allow_pickle=False)
    vec = dict(zip(z["ids"].tolist(), z["vectors"]))
    pres_df = pd.read_json(dd / "presidential.jsonl", lines=True, convert_dates=False, dtype={"date": str})
    pres_df["text_sha256"] = pres_df["text"].map(lambda t: hashlib.sha256(t.encode("utf-8")).hexdigest())
    # The label file keeps labels of earlier versions too, so match on id and text hash together.
    lab = lab.drop_duplicates(["id", "text_sha256"])
    m = pres_df.merge(lab[["id", "relevance", "text_sha256"]], on=["id", "text_sha256"], how="left",
                      suffixes=("_pool", ""))
    if len(m) != len(pres_df):
        raise SystemExit("a passage matched more than one relevance label")
    if bool(m["relevance"].isna().any()):
        raise SystemExit("a presidential passage has no relevance label for its current text")
    ref = pd.DataFrame(m.loc[m["relevance"].isin(["climate", "energy", "both"])])
    missing = [i for i in ref["id"] if i not in vec]
    if missing:
        raise SystemExit(f"{len(missing)} reference passages have no vector")
    return ref, np.vstack([vec[i] for i in ref["id"]])


def run_closeness(args: argparse.Namespace) -> None:
    """Closeness of corporate passages to presidential language. Side effects: writes tables, figures, record."""
    seeds = get_seeds()
    data, dd = get_data_root(), get_data_dir(args)
    ref, x_ref = (_get_drop1_reference if args.reference == "drop1" else _get_drop2_reference)(data, dd)
    year_re = r"\b(?:19|20)\d\d\b"
    if args.exclude_year_mentions:
        m = ~ref["text"].str.contains(year_re, regex=True).to_numpy()
        ref, x_ref = ref.loc[m], x_ref[m]
    ref_groups = ref["id"].map(pr.get_group).to_numpy()
    out = OUT / "closeness" / (args.reference + ("_no_year_mentions" if args.exclude_year_mentions else ""))
    figs = out / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    rows = []
    s1, sk = cl.get_reference_scale(x_ref, ref_groups)
    rows.append(pd.DataFrame({"id": ref["id"], "source": ref["corner"].map(lambda c: SOURCE_NAMES[c]),
                              "stratum": ref["genre"], "year": ref["year"], "top1_all": s1, "top10_all": sk}))
    mode = ref["corner"].to_numpy()
    probes = {}
    for name in ("calls", "reports"):
        df, x = _get_set(dd, name)
        keep = (df["year"] >= PROBE_START_YEAR).to_numpy()
        if args.exclude_year_mentions:
            keep &= ~df["text"].str.contains(year_re, regex=True).to_numpy()
        df, x = df.loc[keep], x[keep]
        probes[name] = (df, x)
        t1, tk = cl.get_topk(x, x_ref)
        _, tks = cl.get_topk(x, x_ref[mode == "PS"])
        _, tkw = cl.get_topk(x, x_ref[mode == "PW"])
        rows.append(pd.DataFrame({"id": df["id"], "source": name, "stratum": df["stratum"], "year": df["year"],
                                  "top1_all": t1, "top10_all": tk, "top10_spoken": tks, "top10_written": tkw}))
    per = pd.DataFrame(pd.concat(rows))
    per = pd.DataFrame(per.loc[per["year"] >= PROBE_START_YEAR])  # the study window starts in 2013 for every source
    per.to_csv(out / "per_passage.csv.gz", index=False)
    by_year = per.groupby(["source", "year"], as_index=False).agg(
        median_top10=("top10_all", "median"), q25=("top10_all", lambda v: v.quantile(0.25)),
        q75=("top10_all", lambda v: v.quantile(0.75)), n=("top10_all", "size"))
    by_year.to_csv(out / "by_year.csv", index=False)
    fig_year = pd.DataFrame(by_year).copy()
    fig_year.columns = ["source", "period", "median_top10", "q25", "q75", "n"]
    fg.set_line_figure(fig_year, "period", "median_top10",
                       "How close each source comes to presidential climate and energy language",
                       "median similarity to 10 nearest presidential passages", figs / "closeness_by_year.png")
    calls = per.loc[per["source"] == "calls"]
    strata = pd.DataFrame(calls.groupby(["stratum", "year"], as_index=False)["top10_all"].median())
    strata.columns = ["source", "period", "median_top10"]
    part_names = {"management_prepared": "calls: prepared remarks", "management_answer": "calls: answers",
                  "analyst_question": "calls: analyst questions"}
    strata["source"] = strata["source"].map(lambda v: part_names[v])
    fg.set_line_figure(strata, "period", "median_top10", "Calls by part of the call",
                       "median similarity to 10 nearest presidential passages", figs / "closeness_calls_by_part.png")
    corp = per.loc[per["source"].isin(["calls", "reports"])]
    mode_tab = corp.groupby("source", as_index=False)[["top10_spoken", "top10_written"]].median()
    mode_tab.to_csv(out / "spoken_vs_written.csv", index=False)
    rng = np.random.default_rng(seeds[20])
    ref_years = ref["year"].to_numpy()
    docs = np.unique(ref_groups)
    doc_year = dict(zip(ref_groups, ref_years))
    timing = {}
    for name, (df, x) in probes.items():
        mat = cl.get_year_matrix(x, df["year"].to_numpy(), x_ref, ref_years)
        mat.to_csv(out / f"year_matrix_{name}.csv", index=False)
        obs = cl.get_diagonal_excess(mat)
        null = []
        for _ in range(args.n_perm):
            perm = dict(zip(docs, rng.permutation([doc_year[d] for d in docs])))
            py = np.array([perm[g] for g in ref_groups])
            null.append(cl.get_diagonal_excess(cl.get_year_matrix(x, df["year"].to_numpy(), x_ref, py)))
        nul = np.array(null)
        timing[name] = {"diagonal_excess": obs, "null_mean": float(nul.mean()), "null_sd": float(nul.std()),
                        "p_one_sided": float((1 + (nul >= obs).sum()) / (1 + len(nul))), "n_perm": len(nul)}
    _write_json(out / "summary.json", {"reference_rows": len(ref), "spoken_vs_written_median": mode_tab.to_dict("records"),
                                       "same_year_timing": timing})
    _record(f"closeness_{args.reference}", [_ref("corners_text", dd / "corners.jsonl"),
            _ref("reference_labels", data / "presidential_reference/corners_ps_pw/labels.jsonl"),
            _ref("reference_e5", data / "presidential_reference/corners_ps_pw/embeddings_e5_large_v2.npz"),
            _ref("calls_e5", dd / "embeddings/calls/emb.npy"), _ref("reports_e5", dd / "embeddings/reports/emb.npy")],
            [_ref("per_passage", out / "per_passage.csv.gz", len(per)), _ref("by_year", out / "by_year.csv"),
             _ref("summary", out / "summary.json")],
            {"manifest": "rr-analysis-v1", "permutation_position": 20, "permutation_seed": seeds[20]},
            {"k": 10, "reference": {"drop1": "drop 1: PS corner plus PW passages labelled climate, energy or both",
                                    "drop2": "drop 2: GovInfo presidential.jsonl passages labelled climate, energy or both"}[args.reference],
             "probe_start_year": PROBE_START_YEAR, "null": "presidential document years shuffled", "n_perm": args.n_perm,
             "exclude_year_mentions": bool(args.exclude_year_mentions)},
            ["Cosine similarity in e5-large-v2 space; no map, head or seed involved.",
             "Same-year resemblance is shared timing at most; it implies no direction or cause."], out)
    print(json.dumps({"reference_rows": len(ref), "timing": timing, "spoken_vs_written": mode_tab.to_dict("records")}))


def run_placement_report(args: argparse.Namespace) -> None:
    """Distance of probes from a REAP presidential map, by year and seed set. Side effects: files.

    Reads probe_placement.csv and reference.npz from REAP's reference-plus-probes
    runs (results/corporate_presidential/reference_probes/<variant>/set_<X>/),
    computes each set's 'inside' cutoff as the 99th percentile of the
    reference's own leave-one-out nearest-neighbour distance, and reports the
    median distance and the share inside by probe set and year.
    """
    dd = get_data_dir(args)
    root = Path(args.reference_probes_dir).expanduser() if args.reference_probes_dir else CP / "reference_probes"
    meta = pd.concat([_get_meta(pd.read_json(dd / f"probes/{n}.jsonl", lines=True, convert_dates=False,
                                             dtype={"date": str})) for n in ("calls", "reports")])
    rows, by_year = [], []
    for variant_dir in sorted(p for p in root.iterdir() if p.is_dir() and p.name.startswith("presidential_")):
        for set_dir in sorted(variant_dir.glob("set_*")):
            if not ((set_dir / "reference.npz").exists() and (set_dir / "probe_placement.csv").exists()
                    and (set_dir / "bundle.json").exists()):
                continue  # a run still in progress, or incomplete: never read half-written outputs
            ref = np.load(set_dir / "reference.npz")
            from sklearn.neighbors import NearestNeighbors

            z = ref["consensus"]
            loo = NearestNeighbors(n_neighbors=2).fit(z).kneighbors(z)[0][:, 1]
            cut = float(np.quantile(loo, 0.99))
            pl = pd.read_csv(set_dir / "probe_placement.csv").merge(meta[["id", "period", "stratum"]], on="id")
            pl = pl.loc[pl["period"] >= PROBE_START_YEAR]
            pl["inside"] = pl["nearest_reference_distance"] <= cut
            for ps, g in pl.groupby("probe_set"):
                rows.append({"variant": variant_dir.name, "seed_set": set_dir.name[-1], "probe_set": ps, "cutoff_99": cut,
                             "reference_median_nn": float(np.median(loo)), "probe_median_distance":
                             float(g["nearest_reference_distance"].median()), "share_inside": float(g["inside"].mean()),
                             "n": len(g)})
            yr = pl.groupby(["probe_set", "period"], as_index=False)["nearest_reference_distance"].median()
            calls_pl = pd.DataFrame(pl.loc[pl["probe_set"] == "calls"])
            parts = calls_pl.groupby(["stratum", "period"], as_index=False)["nearest_reference_distance"].median()
            parts.columns = ["probe_set", "period", "nearest_reference_distance"]
            part_names = {"management_prepared": "calls: prepared remarks", "management_answer": "calls: answers",
                          "analyst_question": "calls: analyst questions"}
            parts["probe_set"] = parts["probe_set"].map(lambda v: part_names[v])
            yr = pd.concat([yr, parts], ignore_index=True)
            yr["variant"], yr["seed_set"] = variant_dir.name, set_dir.name[-1]
            by_year.append(yr)
            for stratum, g in calls_pl.groupby("stratum"):
                rows.append({"variant": variant_dir.name, "seed_set": set_dir.name[-1],
                             "probe_set": part_names[str(stratum)], "cutoff_99": cut,
                             "reference_median_nn": float(np.median(loo)),
                             "probe_median_distance": float(g["nearest_reference_distance"].median()),
                             "share_inside": float(g["inside"].mean()), "n": len(g)})
    out = OUT / "placement"
    (out / "figures").mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "summary.csv", index=False)
    yrs = pd.concat(by_year)
    yrs.to_csv(out / "distance_by_year.csv", index=False)
    for variant, g in yrs.loc[yrs["seed_set"] == "A"].groupby("variant"):
        whole = g.loc[g["probe_set"].isin(["calls", "reports"])]
        fig_df = pd.DataFrame({"source": whole["probe_set"], "period": whole["period"],
                               "median_distance": whole["nearest_reference_distance"]})
        part = g.loc[g["probe_set"].str.startswith("calls: ")]
        fg.set_line_figure(pd.DataFrame({"source": part["probe_set"], "period": part["period"],
                                         "median_distance": part["nearest_reference_distance"]}),
                           "period", "median_distance", "Calls by part: distance from the presidential map",
                           "median distance to nearest presidential passage (map units)",
                           out / "figures" / f"distance_calls_by_part_{variant}.png")
        label = "speech-only" if "spoken" in str(variant) else "speech plus written acts"
        fg.set_line_figure(fig_df, "period", "median_distance",
                           f"Distance of corporate passages from the presidential map ({label})",
                           "median distance to nearest presidential passage (map units)",
                           out / "figures" / f"distance_by_year_{variant}.png")
    _record("placement_report", [_ref("reference_probes", root)],
            [_ref("summary", out / "summary.csv", len(summary)), _ref("distance_by_year", out / "distance_by_year.csv", len(yrs))],
            {"note": "no seeded steps here; REAP's runs carry their own seeds"},
            {"inside_rule": "nearest-reference distance at or below the 99th percentile of the reference's own "
                            "leave-one-out nearest-neighbour distance", "probe_start_year": PROBE_START_YEAR},
            ["Reads REAP's reference-plus-probes runs (exploratory, protocol v1.6 plus the unratified v1.7 draft)."], out)
    print(summary.to_string(index=False))


def main() -> None:
    """Parse arguments and run a subcommand."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("corners", "hinges", "map", "centring-null", "samples", "gpt", "presidential", "probes", "embed",
                 "standin", "projection-report", "closeness", "placement-report"):
        sp = sub.add_parser(name)
        sp.add_argument("--data-dir", default=None, help="Folder for text-bearing outputs.")
        if name == "corners":
            sp.add_argument("--white-house-root", required=True, help="Folder holding <year>/whitehouse/.")
        if name in ("map", "centring-null"):
            sp.add_argument("--n", type=int, default=300, help="Passages per corner.")
        if name == "map":
            sp.add_argument("--encoder", default="intfloat/e5-large-v2")
            sp.add_argument("--device", default="mps")
        if name == "embed":
            sp.add_argument("--set", required=True, choices=["presidential", "calls", "reports"])
            sp.add_argument("--encoder", default="intfloat/e5-large-v2")
            sp.add_argument("--device", default="mps")
        if name in ("standin", "projection-report"):
            sp.add_argument("--variant", default="all", choices=["all", "spoken", "written"])
            sp.add_argument("--smoke-map-sample", action="store_true", help="Code check on the map_300 sample.")
            sp.add_argument("--out-dir", default=None, help="Output folder for the smoke check.")
            sp.add_argument("--run-dir", default=None, help="Assignment tables to report on (default: the stand-in run).")
            sp.add_argument("--main-seed", type=int, default=None, help="Final seed of the main labelling (default: first).")
            sp.add_argument("--reference-source", default="presidential", choices=["presidential", "corners"],
                            help="Passage table holding the reference ids (corners: the PS/PW corners).")
        if name == "closeness":
            sp.add_argument("--reference", default="drop1", choices=["drop1", "drop2"])
            sp.add_argument("--n-perm", type=int, default=200)
            sp.add_argument("--exclude-year-mentions", action="store_true",
                            help="Drop passages naming a four-digit year (checks that same-year resemblance is not year words).")
        if name == "placement-report":
            sp.add_argument("--reference-probes-dir", default=None,
                            help="Folder of REAP reference-plus-probes runs (default: this checkout's).")
        if name == "gpt":
            sp.add_argument("--phase", required=True, choices=["lenses", "critics", "consensus"])
            sp.add_argument("--env-file", default=str(REPO / ".env"), help="File holding OPENAI_API_KEY.")
    args = p.parse_args()
    {"corners": run_corners, "hinges": run_hinges, "map": run_map, "centring-null": run_centring_null,
     "samples": run_samples, "gpt": run_gpt, "presidential": run_presidential, "probes": run_probes,
     "embed": run_embed, "standin": run_standin, "projection-report": run_projection_report,
     "closeness": run_closeness, "placement-report": run_placement_report}[args.cmd](args)


if __name__ == "__main__":
    main()
