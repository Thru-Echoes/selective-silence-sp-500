"""Lightweight REAP parameter search for the case-3 written reference map. EXPLORATORY.

Plan: docs/2026-11-20-lightweight-param-search-plan.md. Subcommands, in order:
    reference        build the written reference: all relevant presidential written passages
                     (GovInfo) plus as many relevance-labelled report passages, matched by term
    codebook-labels  codebook_v0 topic labels for every reference passage (arm B)
    search           evaluate a list of settings (round 1, round 2, or a re-score draw)
    select           rank settings for arm A, arm B and the single-UMAP baseline, build the
                     round-2 grid, and write REAP search records for the winners

Text-bearing files go to $REAP_DATA/param_search/case3_written/; committed outputs to
results/corporate_presidential/param_search/case3_written/. Seeds are taken by position
from seeds/analysis_seed_manifest_v2.json (set rr-analysis-v2): 0-9 search draw 1, 10-19
search draw 2 (re-score check), 20 the report candidate order, 21 arm B k-means, 22 the
order of passages in codebook batches, 23-24 pooled-seed final steps for the arm C K check,
25 the cluster-reading samples, 26 the open-reading sampling salt, 27 the open-reading passage
order and neutral ids, 28 the deep-reading planning samples, 29 the
preprocessing-pass samples, 30 the deep-reading draws of assigned passages, 31 the sample of
passages kept and dropped by the selection steps, 32 the draws of the selection-review packets.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from source_combinations import param_search as ps  # noqa: E402
from source_combinations import probes as pr  # noqa: E402
from source_combinations import records as rc  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
CP = REPO / "results/corporate_presidential"
OUT = CP / "param_search/case3_written"
CODEBOOK = CP / "call_pilot/pl_labels/codebook_v0.json"
DRIVER = "scripts/run_param_search.py"
RELEVANT = ("climate", "energy", "both")
TERM_BY_REPORT_YEAR = {2015: "obama", 2016: "obama", 2017: "trump_1", 2018: "trump_1", 2019: "trump_1",
                       2020: "trump_1", 2021: "biden", 2022: "biden", 2023: "biden", 2024: "biden", 2025: "trump_2"}
GRID1 = {"n_components": [5, 10, 18], "n_neighbors": [10, 15, 30, 50], "min_dist": [0.0, 0.01, 0.1]}
K_RANGE = list(range(3, 41))
ARM_B_K = {"topics": 18, "families": 7}
RELEVANCE_MODEL, RELEVANCE_EFFORT, CODEBOOK_MODEL, CODEBOOK_EFFORT = "gpt-6.1-terra", "low", "gpt-6.1-terra", "high"


def get_seeds() -> list[int]:
    """Seeds of manifest rr-analysis-v2. Reads a file."""
    m = json.loads((REPO / "seeds/analysis_seed_manifest_v2.json").read_text())
    if m["set_id"] != "rr-analysis-v2":
        raise ValueError("unexpected seed set")
    return list(m["seeds"])


def get_data() -> Path:
    """$REAP_DATA. Raises when unset."""
    v = os.environ.get("REAP_DATA")
    if not v:
        raise SystemExit("REAP_DATA is not set")
    return Path(v).expanduser()


def _dd() -> Path:
    d = get_data() / "param_search/case3_written"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str) + "\n")
    tmp.replace(path)


def _client() -> Any:
    from source_combinations.gpt_passes import get_client

    # The key file is the repository's .env; a worktree can point at another checkout's with REAP_ENV_FILE.
    return get_client(Path(os.environ.get("REAP_ENV_FILE", str(REPO / ".env"))).expanduser())


def run_reference(args: argparse.Namespace) -> None:
    """Build and freeze the written reference. Side effects: OpenAI calls, files."""
    from call_pilot.labels import get_codebook
    from call_pilot.relevance import run_relevance_batch

    data, dd, seeds = get_data(), _dd(), get_seeds()
    sc = data / "source_combinations"
    pres = pd.read_json(sc / "presidential.jsonl", lines=True, convert_dates=False, dtype={"date": str})
    pres["text_sha256"] = pres["text"].map(_sha)
    lab = pd.read_json(data / "presidential_reference/dcpd_reference_v2/labels.jsonl", lines=True)
    lab = lab.drop_duplicates(["id", "text_sha256"])
    pres = pres.merge(lab[["id", "text_sha256", "relevance"]], on=["id", "text_sha256"], how="left",
                      suffixes=("_pool", ""))
    if bool(pres["relevance"].isna().any()):
        raise SystemExit("a presidential passage has no relevance label for its current text")
    pw = pd.DataFrame(pres.loc[(pres["corner"] == "PW") & pres["relevance"].isin(RELEVANT)]).sort_values(by="id")
    target = pw["term"].value_counts().to_dict()
    reps = pd.read_json(sc / "probes/reports.jsonl", lines=True, convert_dates=False, dtype={"date": str})
    reps["term"] = reps["year"].map(lambda y: TERM_BY_REPORT_YEAR[int(y)])
    salt = f"ps-report-candidates-{seeds[20]}"
    reps["h"] = reps["id"].map(lambda s: pr.get_hash(salt, s))
    reps["company_year"] = reps["owner"] + "|" + reps["year"].astype(str)
    reps = reps.sort_values(by="h")
    reps["rk"] = reps.groupby("company_year").cumcount()
    reps = reps.sort_values(by=["rk", "h"])
    cand = pd.concat([reps.loc[reps["term"] == t].head(math.ceil(n * args.oversample)) for t, n in target.items()])
    book = get_codebook(CODEBOOK)
    client = _client()
    rows = [{"id": r["id"], "text": r["text"]} for r in cand.to_dict(orient="records")]
    batches = [rows[i : i + 50] for i in range(0, len(rows), 50)]
    with ThreadPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(lambda b: run_relevance_batch(client, RELEVANCE_MODEL, RELEVANCE_EFFORT, book, b), batches))
    rel: dict[str, str] = {}
    logs = []
    for got, lg in results:
        logs += lg
        if got is None:
            raise SystemExit("a relevance batch failed validation three times")
        rel.update(got)
    cand["relevance"] = cand["id"].map(lambda i: rel.get(i))
    picked = []
    for term, n in target.items():
        ok = cand.loc[(cand["term"] == term) & cand["relevance"].isin(RELEVANT)]
        if len(ok) < n:
            raise SystemExit(f"only {len(ok)} relevant report passages for {term}, need {n}; raise --oversample")
        picked.append(ok.head(n))
    rp = pd.concat(picked).sort_values(by="id")
    z = np.load(data / "presidential_reference/dcpd_reference_v2/embeddings_e5_large_v2.npz")
    pvec = dict(zip(z["ids"].tolist(), z["vectors"]))
    rvec = dict(zip((sc / "embeddings/reports/ids.txt").read_text().split("\n"), np.load(sc / "embeddings/reports/emb.npy")))
    table = pd.concat([
        pd.DataFrame({"id": pw["id"], "owner": "president", "source": "presidential written", "term": pw["term"],
                      "year": pw["year"], "genre": pw["genre"], "relevance": pw["relevance"], "text": pw["text"]}),
        pd.DataFrame({"id": rp["id"], "owner": rp["owner"], "source": "reports", "term": rp["term"],
                      "year": rp["year"], "genre": rp["genre"], "relevance": rp["relevance"], "text": rp["text"]}),
    ], ignore_index=True)
    x = np.vstack([pvec[i] for i in pw["id"]] + [rvec[i] for i in rp["id"]]).astype(np.float32)
    norms = np.linalg.norm(x, axis=1)
    if not np.allclose(norms, 1.0, atol=1e-3):
        raise SystemExit("reference vectors are not unit length; encoders do not match")
    table.to_json(dd / "reference.jsonl", orient="records", lines=True, force_ascii=False)
    np.savez(dd / "reference.npz", ids=np.array(table["id"], dtype=str), vectors=x)
    sha = hashlib.sha256(np.ascontiguousarray(x, dtype=np.float32).tobytes()).hexdigest()
    by_source_term: dict[str, int] = {}
    for src, term in zip(table["source"], table["term"]):
        by_source_term[f"{src}|{term}"] = by_source_term.get(f"{src}|{term}", 0) + 1
    summary = {"rows": len(table), "by_source_term": by_source_term, "report_candidates": len(cand),
               "report_relevance": cand["relevance"].value_counts().to_dict(), "input_sha256": sha,
               "companies_in_reports": len(set(rp["owner"]))}
    _write_json(OUT / "reference_summary.json", summary)
    (dd / "relevance_logs.json").write_text(json.dumps(logs, default=str))
    print(json.dumps(summary))


def run_codebook_labels(args: argparse.Namespace) -> None:
    """codebook_v0 topic labels for the reference. Side effects: OpenAI calls, files."""
    from call_pilot.labels import get_codebook
    from call_pilot.pl_runs import run_codebook_batch

    dd = _dd()
    table = pd.read_json(dd / "reference.jsonl", lines=True, convert_dates=False)
    book = get_codebook(CODEBOOK)
    client = _client()
    rows = [{"id": r["id"], "text": r["text"]} for r in table.sample(frac=1, random_state=get_seeds()[22] % (2**32 - 1)).to_dict(orient="records")]
    batches = [rows[i : i + 50] for i in range(0, len(rows), 50)]
    with ThreadPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(lambda b: run_codebook_batch(client, CODEBOOK_MODEL, CODEBOOK_EFFORT, 32000, book, b), batches))
    labels: dict[str, dict[str, str]] = {}
    for got, _ in results:
        if got is None:
            raise SystemExit("a codebook batch failed validation three times")
        labels.update(got)
    out = pd.DataFrame([{"id": i, **v} for i, v in labels.items()])
    out.to_csv(OUT / "codebook_labels.csv", index=False)
    print(out["topic_main"].value_counts().to_dict())


def _eval(job: tuple[int, int, float, list[int]]) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    nc, nn, md, seeds = job
    x = np.load(_dd() / "reference.npz")["vectors"]
    res, cons, maps = ps.get_setting_result(x, seeds, nc, nn, md, K_RANGE)
    return res.model_dump(), {"consensus": cons, "seed_maps": np.stack(maps)}


def run_search(args: argparse.Namespace) -> None:
    """Evaluate settings. Side effects: model fits, writes results and maps."""
    seeds = get_seeds()
    draw = seeds[0:10] if args.draw == 1 else seeds[10:20]
    if args.settings:
        settings = [tuple(s) for s in json.loads(args.settings)]
    else:
        settings = [(a, b, c) for a in GRID1["n_components"] for b in GRID1["n_neighbors"] for c in GRID1["min_dist"]]
    if args.limit:
        settings = settings[: args.limit]
    maps_dir = _dd() / f"maps_draw{args.draw}"
    maps_dir.mkdir(exist_ok=True)
    out_path = OUT / f"search_{args.name}.jsonl"
    done = set()
    if out_path.exists():
        done = {(r["n_components"], r["n_neighbors"], r["min_dist"]) for r in map(json.loads, out_path.read_text().splitlines())}
    jobs = [(int(a), int(b), float(c), draw) for a, b, c in settings if (int(a), int(b), float(c)) not in done]
    with ProcessPoolExecutor(max_workers=args.workers) as ex, open(out_path, "a") as fh:
        for (res, maps), job in zip(ex.map(_eval, jobs), jobs):
            np.savez(maps_dir / f"nc{job[0]}_nn{job[1]}_md{job[2]}.npz", consensus=maps["consensus"],
                     seed_maps=maps["seed_maps"])
            fh.write(json.dumps(res | {"draw": args.draw}) + "\n")
            fh.flush()
            print(json.dumps({k: res[k] for k in ("n_components", "n_neighbors", "min_dist", "best_k", "score_a",
                                                  "baseline_score", "seconds")}), flush=True)


def get_arm_b(rows: list[dict[str, Any]], draw: int) -> list[dict[str, Any]]:
    """Arm B scores for scored settings. Reads maps and labels."""
    dd, seeds = _dd(), get_seeds()
    table = pd.read_json(dd / "reference.jsonl", lines=True, convert_dates=False)
    lab = pd.read_csv(OUT / "codebook_labels.csv")
    topic_by_id = dict(zip(lab["id"], lab["topic_main"]))
    topics = np.array([str(topic_by_id.get(i, "missing")) for i in table["id"]])
    book = json.loads(CODEBOOK.read_text())
    fam = {v["value_id"]: v["family"] for s in book["sets"] if s["name"] == "Topic" for v in s["values"]}
    families = np.array([fam.get(t, "none") for t in topics])
    substantive = ~np.isin(topics, ["T99", "cannot_tell", "not_applicable", "missing"])
    out = []
    for r in rows:
        m = np.load(dd / f"maps_draw{draw}" / f"nc{r['n_components']}_nn{r['n_neighbors']}_md{r['min_dist']}.npz")
        seed_maps = list(m["seed_maps"])
        b18 = ps.get_arm_b_scores(m["consensus"], seed_maps, topics, substantive, ARM_B_K["topics"], r["trustworthiness"], seeds[21])
        b7 = ps.get_arm_b_scores(m["consensus"], seed_maps, families, substantive, ARM_B_K["families"], r["trustworthiness"], seeds[21])
        out.append(r | {"b_ari_topics": b18["ari_labels"], "b_seed_ari_18": b18["seed_ari_at_k"], "score_b": b18["score_b"],
                        "b_ari_families": b7["ari_labels"], "score_b_families": b7["score_b"]})
    return out


def run_select(args: argparse.Namespace) -> None:
    """Rank settings and, at the final stage, write REAP search records. Side effects: files."""
    rows = [json.loads(line) for name in args.names for line in (OUT / f"search_{name}.jsonl").read_text().splitlines()]
    rows = [r for r in rows if r["draw"] == 1]
    rows = get_arm_b(rows, 1)
    pd.DataFrame(rows).to_csv(OUT / f"scores_{'_'.join(args.names)}.csv", index=False)
    a = ps.get_ranked(rows, "score_a", "k_at_edge")
    b = ps.get_ranked(rows, "score_b")
    base = ps.get_ranked(rows, "baseline_score", "k_at_edge")
    show = ["n_components", "n_neighbors", "min_dist", "best_k", "trustworthiness", "best_silhouette", "mean_ari_seeds", "score_a"]
    summary = {
        "settings_scored": len(rows),
        "arm_a_top3": [{k: r[k] for k in show} for r in a[:3]],
        "arm_b_top3": [{k: r[k] for k in ("n_components", "n_neighbors", "min_dist", "b_ari_topics", "b_seed_ari_18",
                                          "trustworthiness", "score_b", "b_ari_families")} for r in b[:3]],
        "baseline_top3": [{k: r[k] for k in ("n_components", "n_neighbors", "min_dist", "best_k", "baseline_trustworthiness",
                                             "baseline_silhouette", "mean_ari_seeds", "baseline_score")} for r in base[:3]],
        "k_at_edge_excluded": sum(1 for r in rows if r["k_at_edge"]),
    }
    if args.round2_grid:
        tried_md = sorted({float(r["min_dist"]) for r in rows})
        g = sorted({s for w in (a[0], b[0]) for s in ps.get_round2_grid(w, tried_md)}
                   - {(r["n_components"], r["n_neighbors"], r["min_dist"]) for r in rows})
        summary["round2_grid"] = g
    _write_json(OUT / f"select_{'_'.join(args.names)}.json", summary)
    print(json.dumps(summary, indent=1))


def get_reap_record_model(reap_root: Path, branch: str) -> Any:
    """REAP's SearchRecord model, loaded from ``scripts/search_record.py`` on ``branch``. Runs git."""
    import importlib.util
    import subprocess
    import tempfile

    src = subprocess.run(["git", "-C", str(reap_root), "show", f"{branch}:scripts/search_record.py"],
                         capture_output=True, text=True, check=True).stdout
    path = Path(tempfile.mkdtemp()) / "search_record.py"
    path.write_text(src)
    spec = importlib.util.spec_from_file_location("reap_search_record", path)
    if spec is None or spec.loader is None:
        raise SystemExit("cannot load REAP's search_record module")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["reap_search_record"] = mod  # needed so the module's postponed type hints resolve
    spec.loader.exec_module(mod)
    mod.SearchRecord.model_rebuild()
    return mod


def run_records(args: argparse.Namespace) -> None:
    """Write REAP search records for the chosen settings. Side effects: files; runs git."""
    from datetime import datetime, timezone

    mod = get_reap_record_model(Path(args.reap_root).expanduser(), args.reap_branch)
    dd, seeds = _dd(), get_seeds()
    x = np.load(dd / "reference.npz")["vectors"]
    sha = mod.get_input_sha256(x)
    rows = [json.loads(line) for name in args.names for line in (OUT / f"search_{name}.jsonl").read_text().splitlines()]
    rows = get_arm_b([r for r in rows if r["draw"] == 1], 1)
    # Selection: each arm's top settings were re-scored on a second seed draw; the chosen setting
    # has the best mean score over both draws, excluding any whose best K hit an end of the K range
    # in either draw (two_draw_check.csv).
    two = pd.read_csv(OUT / "two_draw_check.csv")
    a = two.loc[~two["edge_either"]].sort_values(by="score_a_mean", ascending=False).iloc[0].to_dict()
    b = two.sort_values(by="score_b_mean", ascending=False).iloc[0].to_dict()
    base = two.loc[~two["edge_either"]].sort_values(by="baseline_score_mean", ascending=False).iloc[0].to_dict()
    grid = {"n_components": sorted({r["n_components"] for r in rows}), "n_neighbors": sorted({r["n_neighbors"] for r in rows}),
            "min_dist": sorted({r["min_dist"] for r in rows}),
            "settings": sorted([[r["n_components"], r["n_neighbors"], r["min_dist"]] for r in rows]),
            "k_range_searched": [min(K_RANGE), max(K_RANGE)]}
    commit, _ = rc.get_code_state(REPO)
    now = datetime.now(timezone.utc)
    common = {"dataset": "case3_written_reference", "variant": "written_presidential_and_reports_balanced",
              "encoder": "e5-large-v2", "input_sha256": sha, "n_rows": int(x.shape[0])}
    prov = {"script": DRIVER, "commit": commit, "grid": grid, "seeds": seeds[0:20], "finished_at": now.isoformat()}
    two_draw = ("; each arm's top three settings were re-scored on a second draw of 10 seeds and the chosen "
                "setting has the best mean score over both draws")
    recs = {
        "reap_arm_a": {**common, "method": "reap", "n_components": int(a["n_components"]), "n_neighbors": int(a["n_neighbors"]),
                       "min_dist": float(a["min_dist"]), "k_rule": "K with the highest silhouette on the consensus map over the "
                       "K range, chosen once on seed set A and frozen", "k_range": K_RANGE, "k": None,
                       "search": {**prov, "run_id": f"{args.run_id}-arm-a", "selection_rule": "reap.search."
                                  "select_best_config equal_weight (trustworthiness + silhouette + mean seed-to-seed ARI, "
                                  "each 1/3); settings whose best K is at an end of the K range in either draw are ineligible" + two_draw}},
        "reap_arm_b": {**common, "method": "reap", "n_components": int(b["n_components"]), "n_neighbors": int(b["n_neighbors"]),
                       "min_dist": float(b["min_dist"]), "k_rule": "K fixed at the number of codebook_v0 topics (18)",
                       "k_range": [ARM_B_K["topics"]], "k": ARM_B_K["topics"],
                       "search": {**prov, "run_id": f"{args.run_id}-arm-b", "selection_rule": "equal weight of ARI "
                                  "between consensus clusters at K=18 and codebook_v0 topic labels (gpt-6.1-terra), "
                                  "trustworthiness, and mean seed-to-seed ARI at K=18" + two_draw}},
        "single_umap": {**common, "method": "single_umap", "n_components": int(base["n_components"]),
                        "n_neighbors": int(base["n_neighbors"]), "min_dist": float(base["min_dist"]), "k_rule": "K with the highest "
                        "silhouette on the map over the K range", "k_range": K_RANGE, "k": None,
                        "search": {**prov, "run_id": f"{args.run_id}-single-umap", "selection_rule": "equal weight of "
                                   "mean per-seed trustworthiness, mean per-seed best silhouette and mean seed-to-seed "
                                   "ARI; settings whose best K is at an end of the K range in either draw are ineligible" + two_draw}},
    }
    if args.arm_c_ks:
        armc = ps.get_arm_c_choice([dict(r) for r in json.loads((OUT / "arm_c_draw1.json").read_text())])[0]
        for kc in args.arm_c_ks:
            recs[f"reap_arm_c_k{kc}"] = {
                **common, "method": "reap", "n_components": int(armc["n_components"]),
                "n_neighbors": int(armc["n_neighbors"]), "min_dist": float(armc["min_dist"]),
                "k_rule": f"K fixed at {kc}, one of the values arm C's K rule gave for this setting "
                          "(13 and 5 on two 10-seed draws, 11 with the 20 seeds pooled)",
                "k_range": [int(kc)], "k": int(kc),
                "search": {**prov, "run_id": f"{args.run_id}-arm-c-k{kc}", "selection_rule": "arm C, the K and "
                           "setting rules of the AI-art study: trustworthiness at a fixed 15 neighbours; for each "
                           "setting, K over 5 to 30 by 0.5 x min-max silhouette + 0.5 x min-max seed-to-consensus "
                           "ARI with every seed at the same K, clusters of at least 10 passages; setting chosen "
                           "among those at or above median trustworthiness by 0.5 x min-max silhouette + 0.5 x "
                           "min-max ARI. Arm C's K moved with the seeds, so three full runs fix K at 13, 5 and 11"}}
    out = OUT / "search_records"
    out.mkdir(parents=True, exist_ok=True)
    for name, rec in recs.items():
        validated = mod.SearchRecord.model_validate(rec)
        (out / f"{name}.json").write_text(validated.model_dump_json(indent=1) + "\n")
    print(json.dumps({k: {f: v[f] for f in ("n_components", "n_neighbors", "min_dist", "k")} for k, v in recs.items()}))
    print(json.dumps({k: rc.get_sha256(out / f"{k}.json") for k in recs}))


PROBE_NAMES = {"pres_spoken": "presidential speech", "calls_management": "calls: management",
               "calls_questions": "calls: analyst questions"}
SHARED_FLOOR = 0.10  # a cluster is shared when it holds at least this share of each side's inside passages


def run_report(args: argparse.Namespace) -> None:
    """Measures and figures from REAP's runs on the written reference. Side effects: files.

    Reads reference_labels.csv, probe_assignments.csv and probe_placement.csv per seed set
    from ``--runs-dir``; uses only probes inside the reference (nearest-reference distance
    within the reference's own leave-one-out 99th percentile, computed from reference.npz).
    """
    from sklearn.metrics import adjusted_rand_score
    from sklearn.neighbors import NearestNeighbors

    from source_combinations import figures as fg
    from source_combinations import projection as pj

    dd = _dd()
    runs = Path(args.runs_dir).expanduser()
    out = OUT / f"report_{runs.name}"
    (out / "figures").mkdir(parents=True, exist_ok=True)
    table = pd.read_json(dd / "reference.jsonl", lines=True, convert_dates=False)
    lab = pd.read_csv(OUT / "codebook_labels.csv")
    topic_by_id = dict(zip(lab["id"], lab["topic_main"]))
    book = json.loads(CODEBOOK.read_text())
    topic_name = {v["value_id"]: v["name"] for st in book["sets"] if st["name"] == "Topic" for v in st["values"]}
    meta = pd.concat([pd.read_json(dd / "probes" / f"{n}.jsonl", lines=True, convert_dates=False).assign(probe_set=n)
                      for n in PROBE_NAMES])
    set_rows, by_term_rows, cluster_rows, shared_rows = [], [], [], []
    labels_by_set: dict[str, pd.Series] = {}
    for set_dir in sorted(runs.glob("set_*")):
        if not (set_dir / "bundle.json").exists():
            continue
        sset = set_dir.name[-1]
        ref = np.load(set_dir / "reference.npz", allow_pickle=False)
        z = ref["consensus"]
        loo = NearestNeighbors(n_neighbors=2).fit(z).kneighbors(z)[0][:, 1]
        cut = float(np.quantile(loo, 0.99))
        rl = pd.read_csv(set_dir / "reference_labels.csv")
        main_seed = int(args.main_seed) if args.main_seed is not None else int(
            json.loads(Path(args.final_seeds).expanduser().read_text())["final_step_seeds"][0])
        r0 = rl.loc[rl["final_seed"] == main_seed][["id", "cluster"]]
        labels_by_set[sset] = r0.set_index("id")["cluster"]
        k = int(r0["cluster"].max()) + 1
        pl = pd.read_csv(set_dir / "probe_placement.csv")
        pl = pl.merge(meta[["id", "probe_set", "term", "year"]], on=["id", "probe_set"], how="left")
        pl["inside"] = pl["nearest_reference_distance"] <= cut
        if "inside_reference" in pl.columns:  # REAP's own flag, same rule; must agree with ours
            disagree = int((pl["inside"] != pl["inside_reference"].astype(bool)).sum())
            if disagree:
                raise SystemExit(f"{set_dir.name}: {disagree} probes where REAP's inside flag differs from ours")
        for ps_name, g in pl.groupby("probe_set"):
            inside_arr = g["inside"].to_numpy(dtype=bool)
            dist_arr = g["nearest_reference_distance"].to_numpy(dtype=float)
            set_rows.append({"seed_set": sset, "probe_set": PROBE_NAMES[str(ps_name)], "n": len(g),
                             "share_inside": float(inside_arr.mean()), "cutoff_99": cut,
                             "median_distance": float(np.median(dist_arr)),
                             "reference_median_nn": float(np.median(loo))})
            for term, gt in g.groupby("term"):
                by_term_rows.append({"seed_set": sset, "probe_set": PROBE_NAMES[str(ps_name)], "term": term,
                                     "n": len(gt), "share_inside": float(gt["inside"].to_numpy(dtype=bool).mean())})
        asg = pd.read_csv(set_dir / "probe_assignments.csv")
        asg = asg.loc[(asg["final_seed"] == main_seed) & (asg["rule"] == args.rule) & (~asg["shifted"].astype(bool))]
        asg = asg.merge(pl[["id", "probe_set", "inside", "term"]], on=["id", "probe_set"])
        ins = asg.loc[asg["inside"]]
        ref_tab = table.merge(r0, on="id")
        for c in range(k):
            rc_ = ref_tab.loc[ref_tab["cluster"] == c]
            tops = pd.Series([topic_by_id.get(i, "missing") for i in rc_["id"]]).value_counts()
            row = {"seed_set": sset, "cluster": c, "n_reference": len(rc_),
                   "share_presidential_written": float((rc_["source"] == "presidential written").mean()) if len(rc_) else float("nan"),
                   "top_topics": "; ".join(f"{topic_name.get(t, t)} ({n})" for t, n in tops.head(3).items())}
            for ps_name in PROBE_NAMES:
                gi = ins.loc[ins["probe_set"] == ps_name]
                row[f"share_{ps_name}"] = float((gi["cluster"] == c).mean()) if len(gi) else float("nan")
            cluster_rows.append(row)
        for term, gt in ins.groupby("term"):
            a_ = gt.loc[gt["probe_set"] == "pres_spoken", "cluster"]
            b_ = gt.loc[gt["probe_set"] == "calls_management", "cluster"]
            if len(a_) >= 20 and len(b_) >= 20:
                pa, pb = np.bincount(a_, minlength=k).astype(float), np.bincount(b_, minlength=k).astype(float)
                shared = int(((pa / pa.sum() >= SHARED_FLOOR) & (pb / pb.sum() >= SHARED_FLOOR)).sum())
                shared_rows.append({"seed_set": sset, "term": term, "n_presidential": len(a_), "n_calls": len(b_),
                                    "js_presidential_vs_calls": pj.get_js(pa + 1e-9, pb + 1e-9), "shared_clusters": shared})
    sets = sorted(labels_by_set)
    stab = [{"pair": f"{a}-{b}", "ari": float(adjusted_rand_score(labels_by_set[a], labels_by_set[b].reindex(labels_by_set[a].index)))}
            for i, a in enumerate(sets) for b in sets[i + 1 :]]
    pd.DataFrame(set_rows).to_csv(out / "inside_by_set.csv", index=False)
    pd.DataFrame(by_term_rows).to_csv(out / "inside_by_term.csv", index=False)
    pd.DataFrame(cluster_rows).to_csv(out / "clusters.csv", index=False)
    pd.DataFrame(shared_rows).to_csv(out / "presidential_vs_calls_by_term.csv", index=False)
    _write_json(out / "summary.json", {"between_set_ari_main_seed": stab, "rule": args.rule, "main_seed": args.main_seed,
                                       "shared_floor": SHARED_FLOOR, "inside_by_set": set_rows})
    bt = pd.DataFrame(by_term_rows)
    if len(bt):
        order = {"obama": 2014, "trump_1": 2018, "biden": 2022, "trump_2": 2025}
        a_set = bt.loc[bt["seed_set"] == "A"].assign(period=lambda d: d["term"].map(lambda t: order.get(t, 0)))
        fg.set_line_figure(pd.DataFrame({"source": a_set["probe_set"], "period": a_set["period"],
                                         "share_inside": a_set["share_inside"]}), "period", "share_inside",
                           "Share of speech that lands inside the written map, by term (seed set A)",
                           "share of passages inside", out / "figures" / "inside_by_term.png")
    print(json.dumps({"inside": set_rows, "stability": stab}, indent=1, default=float))


def _arm_c_job(job: tuple[int, int, float, int, int]) -> dict[str, Any]:
    nc, nn, md, draw, kseed = job
    x = np.load(_dd() / "reference.npz")["vectors"]
    m = np.load(_dd() / f"maps_draw{draw}" / f"nc{nc}_nn{nn}_md{md}.npz")
    res = ps.get_arm_c_scores(x, m["consensus"], list(m["seed_maps"]), kseed)
    return {"n_components": nc, "n_neighbors": nn, "min_dist": md, "draw": draw} | res


def run_arm_c(args: argparse.Namespace) -> None:
    """Arm C scores for every saved map of a draw. Side effects: reads maps, writes results."""
    seeds = get_seeds()
    rows = [json.loads(line) for name in args.names for line in (OUT / f"search_{name}.jsonl").read_text().splitlines()]
    jobs = sorted({(int(r["n_components"]), int(r["n_neighbors"]), float(r["min_dist"]), int(r["draw"]), seeds[21])
                   for r in rows if r["draw"] == args.draw})
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        res = list(ex.map(_arm_c_job, jobs))
    out = OUT / f"arm_c_draw{args.draw}.json"
    _write_json(out, res)
    ranked = ps.get_arm_c_choice([dict(r) for r in res])
    print(json.dumps([{k: r[k] for k in ("n_components", "n_neighbors", "min_dist", "k_c", "tw15", "silhouette_c",
                                          "ari_c", "score_c")} for r in ranked[:5]], indent=1))


def _get_ref_cluster_labels(set_dir: Path, main_seed: int) -> pd.Series:
    rl = pd.read_csv(set_dir / "reference_labels.csv")
    return rl.loc[rl["final_seed"] == main_seed].set_index("id")["cluster"]


def run_place_speech(args: argparse.Namespace) -> None:
    """Head-free speech placement on every seed set of a REAP run. Side effects: writes files."""
    from source_combinations import ledger as lg
    from source_combinations import placement as pc
    from source_combinations import projection as pj

    dd = _dd()
    runs = Path(args.runs_dir).expanduser()
    main_seed = int(json.loads(Path(args.final_seeds).expanduser().read_text())["final_step_seeds"][0])
    ref = np.load(dd / "reference.npz")
    ref_ids = [str(i) for i in ref["ids"]]
    x_ref = ref["vectors"]
    groups = np.array([pr.get_group(i) for i in ref_ids])
    table = pd.read_json(dd / "reference.jsonl", lines=True, convert_dates=False).set_index("id")
    probes = {n: (np.load(dd / "probes" / f"{n}.npz"), pd.read_json(dd / "probes" / f"{n}.jsonl", lines=True,
                                                                     convert_dates=False)) for n in PROBE_NAMES}
    out = OUT / f"placement_{runs.name}"
    out.mkdir(parents=True, exist_ok=True)
    for set_dir in sorted(runs.glob("set_*")):
        if not (set_dir / "bundle.json").exists():
            continue
        lab_map = {str(i): int(c) for i, c in _get_ref_cluster_labels(set_dir, main_seed).items()}
        labels = np.array([lab_map[i] for i in ref_ids])
        k_clusters = int(labels.max()) + 1
        cal = pc.get_calibration(x_ref, groups, labels)
        rows, probe_res = [], []
        for name, (z, meta) in probes.items():
            ids = [str(i) for i in z["ids"]]
            if ids != meta["id"].astype(str).tolist():
                raise SystemExit(f"{name}: vector ids and metadata rows differ")
            cl, top1, inside = pc.get_probe_placement(z["vectors"], x_ref, labels, cal.k, cal.inside_cutoff)
            df = pd.DataFrame({"id": ids, "probe_set": name, "term": meta["term"].astype(str), "cluster": cl,
                               "top1_similarity": top1, "inside": inside})
            rows.append(df)
            ins = df.loc[df["inside"]]
            shares = {int(c): float(v) for c, v in (ins["cluster"].value_counts(normalize=True).sort_index()).items()}
            by_term = {str(t): {int(c): float(v) for c, v in g["cluster"].value_counts(normalize=True).sort_index().items()}
                       for t, g in ins.groupby("term")}
            probe_res.append(lg.ProbeSetPlacement(
                probe_set=PROBE_NAMES[name], n=len(df), share_inside=float(np.mean(inside)),
                share_inside_by_term={str(t): float(np.mean(g["inside"].to_numpy(dtype=bool))) for t, g in df.groupby("term")},
                cluster_shares_inside=shares, cluster_shares_inside_by_term=by_term))
        allp = pd.concat(rows, ignore_index=True)
        per_path = out / f"per_passage_{set_dir.name}.csv.gz"
        allp.to_csv(per_path, index=False)
        shared, js = {}, {}
        for term in sorted(set(allp["term"])):
            a_ = allp.loc[(allp["probe_set"] == "pres_spoken") & (allp["term"] == term) & allp["inside"], "cluster"]
            b_ = allp.loc[(allp["probe_set"] == "calls_management") & (allp["term"] == term) & allp["inside"], "cluster"]
            if len(a_) >= 20 and len(b_) >= 20:
                pa = np.bincount(a_, minlength=k_clusters).astype(float)
                pb = np.bincount(b_, minlength=k_clusters).astype(float)
                shared[term] = int(((pa / pa.sum() >= SHARED_FLOOR) & (pb / pb.sum() >= SHARED_FLOOR)).sum())
                js[term] = pj.get_js(pa + 1e-9, pb + 1e-9)
        src = np.array([str(table.loc[i, "source"]) for i in ref_ids])
        pres_share = {int(c): float(np.mean(src[labels == c] == "presidential written")) for c in range(k_clusters)}
        res = lg.PlacementSetResult(
            seed_set=set_dir.name[-1], main_final_seed=main_seed,
            calibration=cal,
            probes=probe_res, reference_presidential_share_by_cluster=pres_share,
            shared_clusters_by_term=shared, js_presidential_vs_calls_by_term=js,
            per_passage=lg.FileHash(path=str(per_path.relative_to(REPO)), sha256=rc.get_sha256(per_path)))
        (out / f"placement_{set_dir.name}.json").write_text(res.model_dump_json(indent=1) + "\n")
        print(json.dumps({"set": set_dir.name, "k": cal.k, "loo_ari": cal.loo_ari_by_k, "inside":
                          {p.probe_set: round(p.share_inside, 3) for p in probe_res}, "shared_by_term": shared}))


ARM_INFO = {
    "b": ("B", "REAP with K fixed at the 18 codebook_v0 topics; setting by equal weight of codebook ARI, "
               "trustworthiness and seed stability at K=18, chosen by mean over two seed draws"),
    "a": ("A", "REAP's own equal-weight score (trustworthiness at the UMAP neighbour count, silhouette, "
               "seed-to-seed ARI at per-seed K); K by silhouette on set A; chosen by mean over two seed draws"),
    "c_k13": ("C-k13", "The AI-art study's rules (arm C) for the setting; K fixed at 13"),
    "c_k5": ("C-k5", "The AI-art study's rules (arm C) for the setting; K fixed at 5"),
    "c_k11": ("C-k11", "The AI-art study's rules (arm C) for the setting; K fixed at 11"),
}

CASE_STUDY_ROWS = [
    {"case_study": "AI-art (When Algorithms Meet Artists)", "encoder": "e5-large-v2, 'query: ' prefix",
     "n_reference": 1742, "setting": "study's final: 8 / 45 / 0.03; REAP benchmark config: 5 / 53 / 0.01 (differs)",
     "k": "20, by 0.5 x scaled silhouette + 0.5 x scaled seed-to-consensus ARI with a minimum cluster size, then review",
     "selection": "trustworthiness (fixed 15 neighbours) at or above median, then 0.5 x scaled silhouette + 0.5 x scaled ARI; final by highest ARI and topic validity",
     "head": "study: scikit-learn MLP (1024, 256), L2 1e-4, MSE; REAP benchmark: PyTorch head (128, 64)",
     "key_numbers": {"REAP head held-out trustworthiness": "0.798 to 0.802 (artifact)",
                     "REAP head held-out distance correlation": "0.919 to 0.921 (artifact; recipe check pending)",
                     "REAP head held-out ARI": "0.430 to 0.471 (artifact; below the 0.5 floor named in usable_numbers)"},
     "source": "When-Algorithms-Meet-Artists scripts/final_pipeline.py and src/hyperparameter_selection.py; docs/usable_numbers_ai_art.md"},
    {"case_study": "Korean forest policy (green-narrative)", "encoder": "paraphrase-multilingual-MiniLM-L12-v2 (384-d)",
     "n_reference": 905, "setting": "18 / 19 / 0.005 (study's round-4 pick; REAP benchmark config matches)",
     "k": "study: 8 (equal-weight pick; the expert's count is 9); REAP harness silhouette K: 23 / 30 / 30",
     "selection": "metrics min-max scaled, 8 weightings compared over 4 search rounds, final pick by review",
     "head": "PyTorch head (128, 64), 0.7 x MSE + 0.3 x distance correlation (REAP's head comes from here)",
     "key_numbers": {"REAP consensus trustworthiness": "0.888 to 0.892 (independently verified)",
                     "REAP consensus-vs-expert ARI": "0.120 to 0.123 at K 23 / 30 / 30 (set A verified)",
                     "REAP seed-to-consensus ARI": "0.642 to 0.660 (set A verified)",
                     "REAP between-set ARI": "0.766 to 0.842 (legacy artifact, no record file: not citable yet)",
                     "REAP head held-out trustworthiness": "0.769 to 0.773 (artifact)"},
     "source": "green-narrative hye_in/param_search_v6*.py and round4_config.json; docs/usable_numbers_korean_forest.md"},
]

CORRECTIONS = [
    "Withdrawn: 'corporate text lands outside the presidential map' and 'REAP's out-of-support check works'. "
    "The inside test was never calibrated on held-out reference projections, which also land outside.",
    "Withdrawn: every REAP result built with carried-over default settings (5 / 15 / 0.1), under the "
    "no-default-parameters rule.",
    "Withdrawn: same-year resemblance between corporate and presidential language; it was mostly passages naming a year.",
    "Withdrawn: reports leaning toward presidential written acts; it came with joint statements in the earlier written set.",
    "Not usable: speech placement by the trained projection head on the 530-passage reference "
    "(held-out reference passages are placed as far off as the speech).",
]


def run_ledger(args: argparse.Namespace) -> None:
    """Build the case-3 results ledger from every run on disk. Side effects: writes one validated file."""
    from datetime import datetime, timezone

    from sklearn.metrics import adjusted_rand_score

    from source_combinations import ledger as lg

    dd = _dd()
    root = Path(args.runs_root).expanduser()
    research = Path(args.research_checkout).expanduser()
    main_seed = int(json.loads((research / "seeds/reap_final_step_seeds.json").read_text())["final_step_seeds"][0])
    table = pd.read_json(dd / "reference.jsonl", lines=True, convert_dates=False)
    source = dict(zip(table["id"], table["source"]))
    labs = pd.read_csv(OUT / "codebook_labels.csv")
    topic = dict(zip(labs["id"], labs["topic_main"]))

    def fh(path: Path, base: Path) -> lg.FileHash:
        return lg.FileHash(path=str(path.relative_to(base)), sha256=rc.get_sha256(path))

    arms = []
    for arm in args.arms:
        run_dir = root / f"case3_written_arm_{arm}"
        sets = sorted(d for d in run_dir.glob("set_*") if (d / "bundle.json").exists())
        if not sets:
            continue
        rec_path = OUT / "search_records" / f"reap_arm_{arm}.json"
        rec = json.loads(rec_path.read_text())
        name, desc = ARM_INFO[arm]
        setting = lg.ArmSetting(arm=name, description=desc, n_components=rec["n_components"], n_neighbors=rec["n_neighbors"],
                                min_dist=rec["min_dist"], k=rec["k"], k_rule=rec["k_rule"], search_record=fh(rec_path, REPO))
        runs, labels_by_set, heads = [], {}, []
        for sd in sets:
            rl = pd.read_csv(sd / "reference_labels.csv")
            lab = rl.loc[rl["final_seed"] == main_seed].set_index("id")["cluster"]
            labels_by_set[sd.name[-1]] = lab
            ids = [str(i) for i in lab.index]
            cl = np.array([int(lab[i]) for i in ids])
            pres = np.array([source[i] == "presidential written" for i in ids])
            single, mixed, in_mixed = 0, 0, 0
            for c in np.unique(cl):
                share = float(pres[cl == c].mean())
                if 0.15 < share < 0.85:
                    mixed += 1
                    in_mixed += int((cl == c).sum())
                else:
                    single += 1
            tops = np.array([str(topic.get(i, "missing")) for i in ids])
            keep = ~np.isin(tops, ["T99", "cannot_tell", "not_applicable", "missing"])
            rr = json.loads((sd / "run_record.json").read_text())
            runs.append(lg.RunSetSummary(seed_set=sd.name[-1], k=int(rr["k"]), clusters_single_source=single,
                                         clusters_mixed=mixed, passages_in_mixed=in_mixed,
                                         codebook_ari=float(adjusted_rand_score(tops[keep], cl[keep])),
                                         run_record=fh(sd / "run_record.json", research)))
            hc = json.loads((sd / "head_cv.json").read_text())
            cv = pd.DataFrame(hc["cv_metrics"])
            heads.append(lg.HeadQuality(variant=f"PyTorch head (REAP default), set {sd.name[-1]}, 5-fold CV mean",
                                        metrics={str(k): float(v) for k, v in cv.mean().items()},
                                        source=fh(sd / "head_cv.json", research)))
        keys = sorted(labels_by_set)
        between = {f"{a}-{b}": float(adjusted_rand_score(labels_by_set[a], labels_by_set[b].reindex(labels_by_set[a].index)))
                   for i, a in enumerate(keys) for b in keys[i + 1 :]}
        placements = [lg.PlacementSetResult.model_validate_json(f.read_text())
                      for f in sorted((OUT / f"placement_{run_dir.name}").glob("placement_set_*.json"))]
        notes = []
        held = run_dir / "heldout_inside_check_set_A.json"
        if held.exists():
            h = json.loads(held.read_text())
            notes.append(f"Held-out check (set A): {h['n_heldout']} reference passages held out of head training land "
                         f"inside {h['inside_share']:.3f} by the uncalibrated test; median miss from true position {h['miss_median']:.2f}.")
        arms.append(lg.ArmResult(setting=setting, runs=runs, between_set_ari=between, head_quality=heads,
                                 placement=placements, notes=notes))
    x = np.load(dd / "reference.npz")["vectors"]
    commit, _ = rc.get_code_state(REPO)
    case_rows = [lg.CaseStudyRow.model_validate(r) for r in CASE_STUDY_ROWS]
    led = lg.Case3Ledger(reference=lg.FileHash(path="$REAP_DATA/param_search/case3_written/reference.npz",
                                               sha256=rc.get_sha256(dd / "reference.npz")),
                         reference_input_sha256=hashlib.sha256(np.ascontiguousarray(x, dtype=np.float32).tobytes()).hexdigest(),
                         arms=arms, case_studies=case_rows, corrections=CORRECTIONS,
                         built_at_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"), code_commit=commit)
    path = OUT / "case3_ledger.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(led.model_dump_json(indent=1) + "\n")
    lg.Case3Ledger.model_validate_json(tmp.read_text())
    tmp.replace(path)
    print(json.dumps({a.setting.arm: {"runs": len(a.runs), "between_set_ari": a.between_set_ari,
                                      "single_source": [r.clusters_single_source for r in a.runs],
                                      "codebook_ari": [round(r.codebook_ari or 0, 3) for r in a.runs],
                                      "placements": len(a.placement)} for a in arms}, indent=1))


READ_CLUSTERS = [("b", 1), ("b", 9), ("c_k11", 1), ("c_k11", 9)]
READ_MAPS = ["b", "c_k11"]


def _get_members(set_dir: Path, main_seed: int, meta: dict[str, dict[str, str]]) -> pd.DataFrame:
    """Every passage of a run's set-A map with its cluster: reference passages by REAP's labels,
    speech and call management by the head's k-NN vote (unshifted). Reads files."""
    rl = pd.read_csv(set_dir / "reference_labels.csv")
    rl = rl.loc[rl["final_seed"] == main_seed][["id", "cluster"]]
    pa = pd.read_csv(set_dir / "probe_assignments.csv")
    pa = pa.loc[(pa["final_seed"] == main_seed) & (pa["rule"] == "knn_vote") & (~pa["shifted"].astype(bool))
                & pa["probe_set"].isin(["pres_spoken", "calls_management"])][["id", "probe_set", "cluster"]]
    pa["group"] = pa["probe_set"].map(lambda v: "pres_speech" if v == "pres_spoken" else "calls")
    rl["group"] = rl["id"].map(lambda i: meta[i]["group"])
    out = pd.concat([rl[["id", "cluster", "group"]], pa[["id", "cluster", "group"]]], ignore_index=True)
    out["term"] = out["id"].map(lambda i: meta[i]["term"])
    out["owner"] = out["id"].map(lambda i: meta[i]["owner"])
    return out


def run_read_clusters(args: argparse.Namespace) -> None:
    """Independent gpt-6.2-sol readings of mixed clusters and whole maps. Side effects: OpenAI calls, files."""
    from source_combinations import cluster_reading as cr
    from source_combinations import gpt_passes as gp

    dd, seeds = _dd(), get_seeds()
    root = Path(args.runs_root).expanduser()
    main_seed = int(json.loads(Path(args.final_seeds).expanduser().read_text())["final_step_seeds"][0])
    sc = get_data() / "source_combinations"
    ref = pd.read_json(dd / "reference.jsonl", lines=True, convert_dates=False)
    pres = pd.read_json(sc / "presidential.jsonl", lines=True, convert_dates=False, dtype={"date": str})
    calls = pd.read_json(sc / "probes/calls.jsonl", lines=True, convert_dates=False, dtype={"date": str})
    texts = {**dict(zip(ref["id"], ref["text"])), **dict(zip(pres["id"], pres["text"])), **dict(zip(calls["id"], calls["text"]))}
    meta: dict[str, dict[str, str]] = {}
    for r in ref.to_dict(orient="records"):
        meta[str(r["id"])] = {"group": "pres_written" if r["source"] == "presidential written" else "reports",
                              "term": str(r["term"]), "owner": str(r["owner"])}
    for r in pres.to_dict(orient="records"):
        meta.setdefault(str(r["id"]), {"group": "pres_speech", "term": str(r["term"]), "owner": "president"})
    for r in calls.to_dict(orient="records"):
        meta.setdefault(str(r["id"]), {"group": "calls", "term": str(r["term"]), "owner": str(r["owner"])})
    out = OUT / "cluster_reading"
    (out / "passes").mkdir(parents=True, exist_ok=True)
    txt_dir = dd / "cluster_reading"
    txt_dir.mkdir(exist_ok=True)
    members = {arm: _get_members(root / f"case3_written_arm_{arm}" / "set_A", main_seed, meta) for arm in {a for a, _ in READ_CLUSTERS} | set(READ_MAPS)}
    salt = f"cluster-reading-{seeds[25]}"
    blocks, samples = {}, []
    for arm, c in READ_CLUSTERS:
        key = f"{ARM_INFO[arm][0].replace('-', '')}-{c}"
        smp = cr.get_cluster_sample(pd.DataFrame(members[arm].loc[members[arm]["cluster"] == c]), key, arm, c, salt)
        samples.append(smp)
        blocks[key] = cr.get_sample_markdown(smp, texts)
    maps = {}
    for arm in READ_MAPS:
        m = members[arm]
        by_cluster = {int(c): pd.DataFrame(m.loc[m["cluster"] == c]) for c in sorted(set(m["cluster"].astype(int)))}
        md, picked = cr.get_map_sample_markdown(ARM_INFO[arm][0].replace("-", ""), by_cluster, texts, salt)
        maps[arm] = md
        (txt_dir / f"map_{arm}.md").write_text(md)
        pd.DataFrame([p.model_dump() for p in picked]).to_csv(out / f"map_{arm}_sample_ids.csv", index=False)
    for k, v in blocks.items():
        (txt_dir / f"cluster_{k}.md").write_text(v)
    (out / "cluster_samples.json").write_text("[\n" + ",\n".join(s.model_dump_json(indent=1) for s in samples) + "\n]\n")
    jobs = []
    for k, v in blocks.items():
        for i in range(1, 4):
            jobs.append((f"cluster_{k}_pass{i}", f"{v}\n\n---\n\n{cr.CLUSTER_TASK}", 32000))
    allc = "\n\n".join(blocks.values())
    jobs.append(("cross_pass1", f"{allc}\n\n---\n\n{cr.CROSS_TASK}", 40000))
    jobs.append(("cross_pass2", "\n\n".join(reversed(list(blocks.values()))) + f"\n\n---\n\n{cr.CROSS_TASK}", 40000))
    for arm in READ_MAPS:
        for i in (1, 2):
            jobs.append((f"map_{arm}_pass{i}", f"{maps[arm]}\n\n---\n\n{cr.MAP_TASK}", 48000))
    client = gp.get_client(Path(os.environ.get("REAP_ENV_FILE", str(REPO / ".env"))).expanduser())
    with ThreadPoolExecutor(max_workers=10) as ex:
        logs = list(ex.map(lambda j: gp.run_pass(client, j[0], j[1], out / "passes", j[2]), jobs))
    readings = "\n\n".join(f"=== Reading {j[0]} ===\n\n{(out / 'passes' / f'{j[0]}.md').read_text()}" for j in jobs
                            if (out / "passes" / f"{j[0]}.md").exists())
    critic = f"{allc}\n\n{readings}\n\n---\n\n{cr.CRITIC_TASK}"
    logs.append(gp.run_pass(client, "critic", critic, out / "passes", 48000))
    for lg_ in logs:
        for x in lg_:
            print(json.dumps({"name": x.name, "finish": x.finish_reason, "attempt": x.attempt, "in": x.prompt_tokens,
                              "out": x.completion_tokens, "s": x.seconds}))


# Transcribed from the pass outputs (section 1 of each whole-map pass; section 4 of the critic).
READ_REGISTER = {("b", "map_b_pass1"): [0, 2, 3, 4, 6, 7, 16], ("b", "map_b_pass2"): [0, 2, 3, 4, 6, 7, 16],
                 ("c_k11", "map_c_k11_pass1"): [0, 6, 9, 10], ("c_k11", "map_c_k11_pass2"): [0, 6, 7, 9, 10]}
READ_MIXED = {
    "B-1": ("Power System Reliability and Infrastructure Investment", "meaning"),
    "B-9": ("Energy Supply Chains and Industrial Capacity", "meaning, with strong legal register"),
    "Ck11-1": ("Energy Infrastructure, Security, and Climate Resilience", "meaning"),
    "Ck11-9": ("Energy Transition, Jobs, and Affordability", "meaning, shaped by advocacy"),
}
READ_CAVEATS = [
    "Spoken passages were placed into maps built from written texts; where they land says how speech sits in a map of "
    "writing, not how speech would organise on its own.",
    "Some passages are sampled in more than one arm's clusters; repeated placements are not independent evidence.",
    "Shared clusters do not mean agreement and separate clusters do not mean separate subjects.",
    "Register-led verdicts are judgments on samples of at most three passages per group per cluster.",
]


def run_reading_summary(args: argparse.Namespace) -> None:
    """Typed summary of the cluster readings with shares computed from the runs. Side effects: reads runs, writes JSON."""
    from source_combinations import cluster_reading as cr

    dd = _dd()
    root = Path(args.runs_root).expanduser()
    main_seed = int(json.loads(Path(args.final_seeds).expanduser().read_text())["final_step_seeds"][0])
    sc = get_data() / "source_combinations"
    ref = pd.read_json(dd / "reference.jsonl", lines=True, convert_dates=False)
    meta: dict[str, dict[str, str]] = {}
    for r in ref.to_dict(orient="records"):
        meta[str(r["id"])] = {"group": "pres_written" if r["source"] == "presidential written" else "reports",
                              "term": str(r["term"]), "owner": str(r["owner"])}
    for name, grp in (("presidential.jsonl", "pres_speech"), ("probes/calls.jsonl", "calls")):
        t = pd.read_json(sc / name, lines=True, convert_dates=False, dtype={"date": str})
        for r in pd.DataFrame(t[["id", "term"]]).to_dict(orient="records"):
            meta.setdefault(str(r["id"]), {"group": grp, "term": str(r["term"]), "owner": ""})
    out = OUT / "cluster_reading"
    counts: dict[str, dict[int, dict[str, int]]] = {}
    for arm in READ_MAPS:
        m = _get_members(root / f"case3_written_arm_{arm}" / "set_A", main_seed, meta)
        counts[arm] = {int(c): {g: int(((m["cluster"] == c) & (m["group"] == g)).sum()) for g in cr.GROUP_NAMES}
                       for c in sorted(set(m["cluster"].astype(int)))}
    maps = []
    for (arm, name), reg in READ_REGISTER.items():
        a, w, by = cr.get_register_shares(counts[arm], set(reg))
        maps.append(cr.MapReading(pass_name=name, pass_sha256=rc.get_sha256(out / "passes" / f"{name}.md"), arm=arm,
                                  n_clusters=len(counts[arm]), register_clusters=reg, register_share_all=a,
                                  register_share_written=w, register_share_by_group=by))
    summary = cr.ReadingSummary(
        schema_version="1.0", model="gpt-6.2-sol", cluster_counts=counts, maps=maps,
        mixed_cluster_verdicts={k: v[1] for k, v in READ_MIXED.items()},
        mixed_cluster_labels={k: v[0] for k, v in READ_MIXED.items()}, caveats=READ_CAVEATS,
        built_at_utc=rc.get_now(), code_commit=rc.get_code_state(REPO)[0])
    tmp = out / "reading_summary.json.tmp"
    tmp.write_text(summary.model_dump_json(indent=1))
    tmp.replace(out / "reading_summary.json")
    for mp in maps:
        print(mp.pass_name, len(mp.register_clusters), "of", mp.n_clusters, round(mp.register_share_all, 3),
              round(mp.register_share_written, 3), {k: round(v, 3) for k, v in mp.register_share_by_group.items()})


OPEN_PROBE_GROUPS = {"pres_spoken": "pres_speech", "calls_management": "calls_management",
                     "calls_questions": "calls_questions"}
CALL_PILOT_SETS = CP / "call_pilot/pl_sets/sets.csv"


def get_open_members(set_dir: Path, main_seed: int, ref_group: dict[str, str]) -> pd.DataFrame:
    """id, cluster, group for every passage of a run's set-A map at ``main_seed``. Reads files.

    Reference passages carry REAP's labels; speech, management turns and
    analyst questions carry the head's k-NN vote, unshifted (the assignment the
    earlier readings used). Raises when a reference id has no group.
    """
    rl = pd.read_csv(set_dir / "reference_labels.csv")
    rl = pd.DataFrame(rl.loc[rl["final_seed"] == main_seed][["id", "cluster"]])
    missing = sorted(set(rl["id"]) - set(ref_group))
    if missing:
        raise ValueError(f"{len(missing)} reference ids without a group, e.g. {missing[:3]}")
    rl["group"] = rl["id"].map(lambda i: ref_group[i])
    pa = pd.read_csv(set_dir / "probe_assignments.csv")
    pa = pd.DataFrame(pa.loc[(pa["final_seed"] == main_seed) & (pa["rule"] == "knn_vote") & (~pa["shifted"].astype(bool))
                             & pa["probe_set"].isin(list(OPEN_PROBE_GROUPS))])
    if rl.empty or pa.empty:
        raise ValueError(f"no labels or assignments at final seed {main_seed} in {set_dir}")
    pa["group"] = pa["probe_set"].map(lambda v: OPEN_PROBE_GROUPS[v])
    return pd.DataFrame(pd.concat([rl[["id", "cluster", "group"]], pa[["id", "cluster", "group"]]], ignore_index=True))


def _get_pass_seed(base: int, key: str) -> int:
    """Per-pass seed from a drawn manifest seed and a pass key. Pure."""
    return int(hashlib.sha256(f"{base}:{key}".encode()).hexdigest()[:12], 16)


def run_open_read(args: argparse.Namespace) -> None:
    """Open gpt-6.2-sol readings of clusters without and with assigned out-of-sample passages, plus
    whole-map separation passes. Side effects: reads runs and text, writes prompts (text, under
    $REAP_DATA) and id records (committed tree), and with --run calls the OpenAI API."""
    from source_combinations import gpt_passes as gp
    from source_combinations import open_reading as orr

    dd, seeds = _dd(), get_seeds()
    root = Path(args.runs_root).expanduser()
    main_seed = int(json.loads(Path(args.final_seeds).expanduser().read_text())["final_step_seeds"][0])
    sc = get_data() / "source_combinations"
    ref = pd.read_json(dd / "reference.jsonl", lines=True, convert_dates=False)
    pres = pd.read_json(sc / "presidential.jsonl", lines=True, convert_dates=False, dtype={"date": str})
    calls = pd.read_json(sc / "probes/calls.jsonl", lines=True, convert_dates=False, dtype={"date": str})
    texts = {**dict(zip(pres["id"], pres["text"])), **dict(zip(calls["id"], calls["text"])), **dict(zip(ref["id"], ref["text"]))}
    ref_group = {str(i): ("pres_written" if s == "presidential written" else "reports") for i, s in zip(ref["id"], ref["source"])}
    sets_csv = Path(args.call_pilot_sets).expanduser()
    if not sets_csv.exists():
        raise FileNotFoundError(f"call-pilot label sets not found: {sets_csv} (needed for the exclusion guard)")
    excluded = orr.get_excluded(pd.read_csv(sets_csv, dtype=str), texts)
    earlier_labels = tuple(v[0] for v in READ_MIXED.values())
    out = OUT / "open_reading"
    txt = dd / "open_reading" / "prompts"
    (out / "passes").mkdir(parents=True, exist_ok=True)
    txt.mkdir(parents=True, exist_ok=True)
    draws: list[Any] = []
    records: list[Any] = []
    jobs: list[tuple[str, str, int]] = []

    def add_job(name: str, prompt: str, pkey: dict[str, str], gkey: dict[str, int], **kw: Any) -> None:
        hits = orr.get_forbidden_hits(prompt, [texts[p] for p in pkey.values()], list(pkey.values()), earlier_labels)
        if hits:
            raise ValueError(f"{name}: forbidden strings in prompt: {sorted(set(hits))[:5]}")
        digest = hashlib.sha256((orr.SYSTEM + "\n" + prompt).encode()).hexdigest()
        records.append(orr.PromptRecord(name=name, prompt_sha256=digest, passage_key=pkey, group_key=gkey, **kw))
        (txt / f"{name}.md").write_text(prompt)
        jobs.append((name, prompt, args.budget))

    summary_rows = []
    for arm in args.arms:
        members = get_open_members(root / f"case3_written_arm_{arm}" / "set_A", main_seed, ref_group)
        clusters = sorted(set(members["cluster"].astype(int)))
        counts = {c: {g: int(((members["cluster"] == c) & (members["group"] == g)).sum())
                      for g in orr.IN_GROUPS + orr.OUT_GROUPS} for c in clusters}
        read = [c for c in clusters if max(counts[c][g] for g in orr.OUT_GROUPS) >= orr.MIN_ASSIGNED]
        if args.clusters:
            read = [c for c in read if c in args.clusters]
        for c in clusters:
            summary_rows.append({"arm": arm, "cluster": c, "read": c in read, **counts[c]})
        for rep in range(1, args.replicates + 1):
            salt = f"open-reading-{seeds[26]}-{arm}-r{rep}"
            for c in read:
                d = orr.get_cluster_draw(members, arm, c, rep, salt, excluded)
                draws.append(d)
                seed = _get_pass_seed(seeds[27], f"{arm}-{c}-r{rep}")
                for cond in ("without", "with"):
                    prompt, pkey = orr.get_cluster_prompt(d, texts, cond, seed)
                    add_job(f"cluster_{arm}_{c}_r{rep}_{cond}", prompt, pkey, {}, arm=arm, kind="cluster",
                            condition=cond, replicate=rep, cluster=c)
            if not args.no_maps:
                mdraws = {c: orr.get_cluster_draw(members, arm, c, rep, salt + "-map", excluded, orr.MAP_IN_N, orr.MAP_OUT_N)
                          for c in clusters}
                draws.extend(mdraws.values())
                seed = _get_pass_seed(seeds[27], f"{arm}-map-r{rep}")
                for cond in ("without", "with"):
                    prompt, pkey, gkey = orr.get_map_prompt(mdraws, texts, cond, seed)
                    add_job(f"map_{arm}_r{rep}_{cond}", prompt, pkey, gkey, arm=arm, kind="map", condition=cond,
                            replicate=rep, cluster=None)
    if args.only:
        jobs = [j for j in jobs if j[0] in set(args.only)]
        missing = sorted(set(args.only) - {j[0] for j in jobs})
        if missing:
            raise ValueError(f"--only names not built: {missing}")
    tmp = out / "prompt_records.json.tmp"
    tmp.write_text("[\n" + ",\n".join(r.model_dump_json(indent=1) for r in records) + "\n]\n")
    tmp.replace(out / "prompt_records.json")
    tmp = out / "draws.json.tmp"
    tmp.write_text("[\n" + ",\n".join(d.model_dump_json(indent=1) for d in draws) + "\n]\n")
    tmp.replace(out / "draws.json")
    pd.DataFrame(summary_rows).to_csv(out / "cluster_counts.csv", index=False)
    n_ex = sum(1 for d in draws for p in d.in_map + d.assigned if p.passage_id in excluded)
    if n_ex:
        raise RuntimeError(f"{n_ex} excluded call-pilot passages entered a sample")
    print(json.dumps({"prompts_built": len(records), "to_run": len(jobs), "excluded_ids": len(excluded),
                      "prompt_chars_max": max(len(j[1]) for j in jobs) if jobs else 0}))
    if not args.run:
        return
    client = gp.get_client(Path(os.environ.get("REAP_ENV_FILE", str(REPO / ".env"))).expanduser())
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        logs = list(ex.map(lambda j: gp.run_pass(client, j[0], j[1], out / "passes", j[2], orr.SYSTEM), jobs))
    for lg_ in logs:
        for x in lg_:
            print(json.dumps({"name": x.name, "finish": x.finish_reason, "attempt": x.attempt, "in": x.prompt_tokens,
                              "out": x.completion_tokens, "reasoning": x.reasoning_tokens, "s": x.seconds}))
    long_q = {j[0]: cr_q for j in jobs if (out / "passes" / f"{j[0]}.md").exists()
              and (cr_q := gp.get_long_quotes((out / "passes" / f"{j[0]}.md").read_text()))}
    dashes = [j[0] for j in jobs if (out / "passes" / f"{j[0]}.md").exists() and "—" in (out / "passes" / f"{j[0]}.md").read_text()]
    print(json.dumps({"long_quotes": {k: len(v) for k, v in long_q.items()}, "em_dashes": dashes}))


def run_open_report(args: argparse.Namespace) -> None:
    """Un-blinded markdown report of the open readings (ids and tags, no passage text). Side effects:
    reads records, pass outputs, runs and labels; writes open_reading/report.md. Raises when a pass
    output is missing unless --allow-missing."""
    from source_combinations import open_reading as orr

    dd = _dd()
    root = Path(args.runs_root).expanduser()
    main_seed = int(json.loads(Path(args.final_seeds).expanduser().read_text())["final_step_seeds"][0])
    out = OUT / "open_reading"
    records = [orr.PromptRecord.model_validate(r) for r in json.loads((out / "prompt_records.json").read_text())]
    outputs = {r.name: (out / "passes" / f"{r.name}.md").read_text() for r in records
               if (out / "passes" / f"{r.name}.md").exists()}
    missing = sorted({r.name for r in records} - set(outputs))
    if missing and not args.allow_missing:
        raise FileNotFoundError(f"{len(missing)} pass outputs missing, e.g. {missing[:3]}")
    ref = pd.read_json(dd / "reference.jsonl", lines=True, convert_dates=False)
    ref_group = {str(i): ("pres_written" if s_ == "presidential written" else "reports") for i, s_ in zip(ref["id"], ref["source"])}
    labs = pd.read_csv(OUT / "codebook_labels.csv")
    topic_of = dict(zip(labs["id"].astype(str), labs["topic_main"].astype(str)))
    cb = json.loads(CODEBOOK.read_text())
    names = {v["value_id"]: v["name"] for st in cb["sets"] if st["set_id"] == "topic" for v in st["values"]}
    arms = sorted({r.arm for r in records}, key=lambda a: a != "b")
    group_of: dict[str, str] = {}
    counts: dict[str, dict[int, dict[str, int]]] = {}
    topic_lines: dict[str, dict[int, str]] = {}
    for arm in arms:
        m = get_open_members(root / f"case3_written_arm_{arm}" / "set_A", main_seed, ref_group)
        group_of.update(dict(zip(m["id"].astype(str), m["group"].astype(str))))
        counts[arm] = {int(c): {g: int(((m["cluster"] == c) & (m["group"] == g)).sum()) for g in orr.GROUP_TAGS}
                       for c in sorted(set(m["cluster"].astype(int)))}
        topic_lines[arm] = {c: orr.get_topic_mix(list(m.loc[(m["cluster"] == c) & m["group"].isin(list(orr.IN_GROUPS)), "id"]),
                                                 topic_of, names) for c in counts[arm]}
    key_arm = {"B": "b", "Ck11": "c_k11"}
    earlier: dict[str, dict[int, str]] = {}
    for k, (label, verdict) in READ_MIXED.items():
        a, c = k.rsplit("-", 1)
        earlier.setdefault(key_arm[a], {})[int(c)] = f"{label} ({verdict})"
    titles = {"b": "Map B (K 18, primary)", "c_k11": "Map C at K 11"}
    md = orr.get_report_markdown({a: titles.get(a, a) for a in arms}, records, outputs, group_of, counts, topic_lines,
                                 earlier, "$REAP_DATA/param_search/case3_written/open_reading/prompts/")
    tmp = out / "report.md.tmp"
    tmp.write_text(md)
    tmp.replace(out / "report.md")
    print(json.dumps({"passes": len(records), "outputs": len(outputs), "missing": missing, "words": len(md.split())}))


def run_open_review(args: argparse.Namespace) -> None:
    """Local review files for reading each cluster by hand: every passage of a map with its cluster,
    source and text (CSV), and one HTML page per map. Text-bearing, so written under $REAP_DATA only,
    never to the committed tree. Side effects: reads runs and text, writes files."""
    import html as h

    from source_combinations import open_reading as orr

    dd = _dd()
    root = Path(args.runs_root).expanduser()
    main_seed = int(json.loads(Path(args.final_seeds).expanduser().read_text())["final_step_seeds"][0])
    sc = get_data() / "source_combinations"
    frames = [pd.read_json(dd / "reference.jsonl", lines=True, convert_dates=False, dtype={"year": str}),
              pd.read_json(sc / "presidential.jsonl", lines=True, convert_dates=False, dtype={"date": str, "year": str}),
              pd.read_json(sc / "probes/calls.jsonl", lines=True, convert_dates=False, dtype={"date": str, "year": str})]
    info: dict[str, dict[str, str]] = {}
    for f in frames:
        for r in f.to_dict(orient="records"):
            info.setdefault(str(r["id"]), {k: str(r.get(k, "") or "") for k in ("owner", "date", "year", "term", "genre", "title", "text")})
    ref_group = {str(i): ("pres_written" if s_ == "presidential written" else "reports") for i, s_ in zip(frames[0]["id"], frames[0]["source"])}
    out = OUT / "open_reading"
    shown = {(r["arm"], p_) for r in json.loads((out / "prompt_records.json").read_text()) for p_ in r["passage_key"].values()}
    rev = dd / "open_reading" / "review"
    rev.mkdir(parents=True, exist_ok=True)
    for arm in args.arms:
        m = get_open_members(root / f"case3_written_arm_{arm}" / "set_A", main_seed, ref_group)
        m = m.assign(tag=m["group"].map(lambda g: orr.GROUP_TAGS[g]),
                     role=m["group"].map(lambda g: "formed" if g in orr.IN_GROUPS else "assigned"),
                     shown_to_readers=[(arm, i) in shown for i in m["id"]])
        for k in ("owner", "date", "year", "term", "genre", "title", "text"):
            m[k] = m["id"].map(lambda i: info[i][k])
        m = pd.DataFrame(m.sort_values(by=["cluster", "role", "tag", "shown_to_readers", "id"], ascending=[True, False, True, False, True]))
        m.drop(columns=["group"]).to_csv(rev / f"map_{arm}_passages.csv", index=False)
        parts = [f"<!doctype html><meta charset=utf-8><title>Review map {arm}</title><style>body{{font:14px/1.5 system-ui;max-width:980px;margin:auto;padding:16px}}"
                 "details{margin:6px 0}.p{border-left:3px solid #ccc;padding:2px 8px;margin:6px 0}.s{border-color:#2a62c9}"
                 "small{color:#666}</style>", f"<h1>Map {arm}: every cluster (local review, not for sharing)</h1>",
                 "<p>Blue bar: shown to the GPT readers. Formed passages are listed in full; assigned passages per kind "
                 f"are capped at {args.max_assigned} on this page (all of them are in the CSV).</p>"]
        for c, g in m.groupby("cluster"):
            cnt = g["tag"].value_counts().to_dict()
            parts.append(f"<h2>Cluster {c}</h2><p>" + ", ".join(f"{t} {cnt.get(t, 0)}" for t in orr.GROUP_TAGS.values()) + "</p>")
            for tag, gg in g.groupby("tag", sort=False):
                rows = gg if gg["role"].iloc[0] == "formed" else gg.head(args.max_assigned)
                parts.append(f"<details><summary>{tag}: {len(gg)} passages{'' if len(rows) == len(gg) else f' (first {len(rows)} shown)'}</summary>")
                for r in rows.to_dict(orient="records"):
                    meta = " · ".join(x for x in (r["owner"], r["date"] or r["year"], r["genre"], r["title"][:90], r["id"]) if x)
                    parts.append(f"<div class='p{' s' if r['shown_to_readers'] else ''}'><small>{h.escape(meta)}</small><br>{h.escape(r['text'])}</div>")
                parts.append("</details>")
        (rev / f"map_{arm}_review.html").write_text("\n".join(parts))
        print(json.dumps({"arm": arm, "passages": len(m), "csv": str(rev / f"map_{arm}_passages.csv"), "html": str(rev / f"map_{arm}_review.html")}))


PLAN_TASK = """You have the brief above and, after it, a sample of map B: every cluster with its passage counts by source and administration, and a few passages per source with their source tags (no cluster labels). Use the sample to ground your design in what these clusters actually look like.

Design the next reading round. Write as much as the design needs. Cover:

1. **What the per-cluster readers should be asked.** The full set of questions or directions, grouped and in priority order. For each, say why it matters for this research and what evidence a reader should cite. Go beyond the examples in the brief: include every angle you think this research program would want, and say which ones you added.
2. **What the whole-map and cross-cluster readers should be asked,** including how the five source groups (PW, PS, CR, CM, CQ) compare within clusters, across clusters and at large, and what is compressed when assigned text is funneled into a few clusters.
3. **How to read the axes of the semantic space:** what inputs to give a reader, what to ask, and how to keep the reading honest when a direction has no clear meaning.
4. **What each pass is shown:** metadata per passage, sample sizes and how to draw them, passage length, counts or other context, what stays hidden, and how to handle clusters formed by one source only.
5. **How to make the readings trustworthy:** replication, synthesis or adjudication passes, checks against over-interpretation, and how the researcher should review the readings beside the raw passages.
6. **Prompt text:** the actual prompt for each pass type you propose.
7. **Risks and open choices** for the researcher, with your recommendation on each.

Cite cluster numbers and passage ids from the sample where they illustrate a point. Quote call and report text at most eight words at a time. Never use em dashes."""


PREPROCESS_TASK = """You have the brief, a description of how the data is prepared now, and a sample of map B with source tags (no cluster labels).

The question: are there other ways the data could or should be prepared that would make the maps better for this research? Think about anything between the raw documents and the map: selection, cleaning, segmentation into passages, filtering, balancing, what text is embedded and how, and how passages are placed. Weigh the four changes already proposed as well as your own.

For each idea, explain your reasoning: what it would change, why it would help the research questions, what it could break or hide, and the simplest way to try it. Then say which few you would try first and why. Write as much as you need. Cite cluster numbers and passage ids from the sample where they help. Quote call and report text at most eight words at a time. Never use em dashes."""


def get_plan_sample(members: pd.DataFrame, info: dict[str, dict[str, str]], salt: str) -> str:
    """Markdown sample of every cluster of a map, with source tags, counts by source and administration,
    3 formed passages and 1 passage per assigned group (80 words each). Pure."""
    from source_combinations import open_reading as orr

    lines = ["# Sample of map B: every cluster, with source tags", ""]
    for c in sorted(set(members["cluster"].astype(int))):
        m = pd.DataFrame(members.loc[members["cluster"] == c])
        m = m.assign(tag=m["group"].map(lambda g: orr.GROUP_TAGS[g]), term=m["id"].map(lambda i: info[i]["term"]))
        counts = m.groupby(["tag", "term"]).size().unstack(fill_value=0)
        lines += [f"## Cluster {c}", "", "Counts by source and administration:", "",
                  "| source | " + " | ".join(counts.columns) + " |", "|---" * (len(counts.columns) + 1) + "|"]
        lines += [f"| {t} | " + " | ".join(str(int(v)) for v in counts.loc[t]) + " |" for t in counts.index]
        lines.append("")
        for g, n in [("pres_written", 3), ("reports", 3), ("pres_speech", 1), ("calls_management", 1), ("calls_questions", 1)]:
            sub = pd.DataFrame(m.loc[m["group"] == g])
            if sub.empty:
                continue
            for r in orr.get_spread(sub, salt, n).to_dict(orient="records"):
                i = info[str(r["id"])]
                who = "president" if g.startswith("pres") else f"company {i['owner']}"
                meta = "; ".join(x for x in (orr.GROUP_TAGS[g], who, i["term"], i["date"] or i["year"], i["genre"],
                                             i["title"][:80]) if x)
                words = i["text"].split()
                lines += [f"**{c}-{orr.GROUP_TAGS[g]}-{str(r['id'])[-6:]}** ({meta})",
                          " ".join(words[:80]) + (" [...]" if len(words) > 80 else ""), ""]
    return "\n".join(lines)


def run_plan_deep_reading(args: argparse.Namespace) -> None:
    """Independent gpt-6.2-sol passes that design the deeper reading round from the committed brief and
    a map-B sample. Side effects: reads runs and text, writes the sample under $REAP_DATA, calls the
    OpenAI API, writes pass outputs and logs to deep_reading_plan/passes/."""
    from source_combinations import gpt_passes as gp

    dd, seeds = _dd(), get_seeds()
    root = Path(args.runs_root).expanduser()
    main_seed = int(json.loads(Path(args.final_seeds).expanduser().read_text())["final_step_seeds"][0])
    sc = get_data() / "source_combinations"
    frames = [pd.read_json(dd / "reference.jsonl", lines=True, convert_dates=False, dtype={"year": str}),
              pd.read_json(sc / "presidential.jsonl", lines=True, convert_dates=False, dtype={"date": str, "year": str}),
              pd.read_json(sc / "probes/calls.jsonl", lines=True, convert_dates=False, dtype={"date": str, "year": str})]
    info: dict[str, dict[str, str]] = {}
    for f in frames:
        for r in f.to_dict(orient="records"):
            info.setdefault(str(r["id"]), {k: str(r.get(k, "") or "") for k in ("owner", "date", "year", "term", "genre", "title", "text")})
    ref_group = {str(i): ("pres_written" if s_ == "presidential written" else "reports") for i, s_ in zip(frames[0]["id"], frames[0]["source"])}
    members = get_open_members(root / "case3_written_arm_b" / "set_A", main_seed, ref_group)
    out = OUT / "deep_reading_plan"
    (out / "passes").mkdir(parents=True, exist_ok=True)
    txt = dd / "deep_reading_plan"
    txt.mkdir(parents=True, exist_ok=True)
    brief = (out / "brief.md").read_text()
    if args.kind == "preprocess":
        brief += "\n\n---\n\n" + (out / "preprocessing_brief.md").read_text()
    task, seed, prefix = ((PLAN_TASK, seeds[28], "plan") if args.kind == "plan" else (PREPROCESS_TASK, seeds[29], "preprocess"))
    jobs = []
    for i in range(1, args.passes + 1):
        sample = get_plan_sample(members, info, f"deep-{prefix}-{seed}-p{i}")
        (txt / f"sample_{prefix}_p{i}.md").write_text(sample)
        jobs.append((f"{prefix}_p{i}", f"{brief}\n\n---\n\n{sample}\n\n---\n\n{task}", args.budget))
    print(json.dumps({"passes": len(jobs), "prompt_words": [len(j[1].split()) for j in jobs]}))
    if not args.run:
        return
    client = gp.get_client(Path(os.environ.get("REAP_ENV_FILE", str(REPO / ".env"))).expanduser())
    system = ("You are an independent senior methodologist in computational text analysis and environmental policy "
              "discourse. You think for yourself, are concrete and specific, and say what you actually recommend. "
              "Write plain markdown. Never use em dashes or emoji.")
    with ThreadPoolExecutor(max_workers=len(jobs)) as ex:
        logs = list(ex.map(lambda j: gp.run_pass(client, j[0], j[1], out / "passes", j[2], system), jobs))
    for lg_ in logs:
        for x in lg_:
            print(json.dumps({"name": x.name, "finish": x.finish_reason, "attempt": x.attempt, "in": x.prompt_tokens,
                              "out": x.completion_tokens, "reasoning": x.reasoning_tokens, "s": x.seconds}))


def get_passage_info() -> tuple[dict[str, dict[str, str]], dict[str, str]]:
    """Per passage: owner, date, year, term, genre, title, role, relevance and text; and the source group
    of each reference passage. Reads the reference, presidential and call tables under $REAP_DATA.

    A passage listed in more than one table keeps the first non-empty value of each field. Relevance of
    presidential passages comes from the frozen relevance labels, matched on id and text hash.
    """
    data, dd = get_data(), _dd()
    sc = data / "source_combinations"
    ref = pd.read_json(dd / "reference.jsonl", lines=True, convert_dates=False, dtype={"year": str})
    pres = pd.read_json(sc / "presidential.jsonl", lines=True, convert_dates=False, dtype={"date": str, "year": str})
    lab = pd.read_json(data / "presidential_reference/dcpd_reference_v2/labels.jsonl", lines=True)
    lab = lab.drop_duplicates(["id", "text_sha256"])
    pres["text_sha256"] = pres["text"].map(_sha)
    pres = pres.drop(columns=["relevance"]).merge(lab[["id", "text_sha256", "relevance"]], on=["id", "text_sha256"], how="left")
    calls = pd.read_json(sc / "probes/calls.jsonl", lines=True, convert_dates=False, dtype={"date": str, "year": str})
    calls["role"] = calls["stratum"]
    keys = ("owner", "date", "year", "term", "genre", "title", "role", "relevance", "text")
    info: dict[str, dict[str, str]] = {}
    for f in (ref, pres, calls):
        for r in f.to_dict(orient="records"):
            cur = info.setdefault(str(r["id"]), {k: "" for k in keys})
            for k in keys:
                v = r.get(k, "")
                if not cur[k] and v is not None and not (isinstance(v, float) and math.isnan(v)):
                    cur[k] = str(v)
    ref_group = {str(i): ("pres_written" if s_ == "presidential written" else "reports") for i, s_ in zip(ref["id"], ref["source"])}
    return info, ref_group


def run_deep_read(args: argparse.Namespace) -> None:
    """Cluster packets with sources shown, and with --run independent gpt-6.2-sol interpretive readings.
    Side effects: reads runs and text, writes packets (text, under $REAP_DATA) and id records (committed
    tree), and with --run calls the OpenAI API."""
    from source_combinations import deep_reading as dr
    from source_combinations import gpt_passes as gp
    from source_combinations import open_reading as orr

    dd, seeds = _dd(), get_seeds()
    root = Path(args.runs_root).expanduser()
    main_seed = int(json.loads(Path(args.final_seeds).expanduser().read_text())["final_step_seeds"][0])
    info, ref_group = get_passage_info()
    sets_csv = Path(args.call_pilot_sets).expanduser()
    if not sets_csv.exists():
        raise FileNotFoundError(f"call-pilot label sets not found: {sets_csv} (needed for the exclusion guard)")
    excluded = orr.get_excluded(pd.read_csv(sets_csv, dtype=str), {i: v["text"] for i, v in info.items()})
    out = OUT / "deep_reading"
    (out / "passes").mkdir(parents=True, exist_ok=True)
    txt = dd / "deep_reading" / "packets"
    txt.mkdir(parents=True, exist_ok=True)
    records, jobs = [], []
    for arm in args.arms:
        members = get_open_members(root / f"case3_written_arm_{arm}" / "set_A", main_seed, ref_group)
        clusters = sorted(set(members["cluster"].astype(int)))
        if args.clusters:
            clusters = [c for c in clusters if c in args.clusters]
        for c in clusters:
            for rep in range(1, args.replicates + 1):
                packet, rec = dr.get_cluster_packet(members, info, arm, c, rep, f"deep-reading-{seeds[30]}-{arm}-r{rep}", excluded)
                records.append(rec)
                (txt / f"{rec.name}.md").write_text(packet)
                jobs.append((rec.name, f"{dr.CLUSTER_TASK}\n\n---\n\n{packet}", args.budget))
    tmp = out / "packets.json.tmp"
    old = {r["name"]: r for r in json.loads((out / "packets.json").read_text())} if (out / "packets.json").exists() else {}
    old.update({r.name: json.loads(r.model_dump_json()) for r in records})
    tmp.write_text(json.dumps([old[k] for k in sorted(old)], indent=1) + "\n")
    tmp.replace(out / "packets.json")
    print(json.dumps({"packets": len(records), "words": {j[0]: len(j[1].split()) for j in jobs}}))
    if not args.run:
        return
    client = gp.get_client(Path(os.environ.get("REAP_ENV_FILE", str(REPO / ".env"))).expanduser())
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        logs = list(ex.map(lambda j: gp.run_pass(client, j[0], j[1], out / "passes", j[2], dr.SYSTEM), jobs))
    for lg_ in logs:
        for x in lg_:
            print(json.dumps({"name": x.name, "finish": x.finish_reason, "attempt": x.attempt, "in": x.prompt_tokens,
                              "out": x.completion_tokens, "reasoning": x.reasoning_tokens, "s": x.seconds}))


def run_prep_facts(args: argparse.Namespace) -> None:
    """Counts on how the prepared case-3 data is composed (relevance, topics, length, documents per
    cluster, near-duplicates). Side effects: reads runs, tables and e5 vectors; writes
    deep_reading_plan/preprocessing_facts.json."""
    from source_combinations import deep_reading as dr

    data = get_data()
    sc = data / "source_combinations"
    root = Path(args.runs_root).expanduser()
    main_seed = int(json.loads(Path(args.final_seeds).expanduser().read_text())["final_step_seeds"][0])
    info, ref_group = get_passage_info()
    m = get_open_members(root / f"case3_written_arm_{args.arm}" / "set_A", main_seed, ref_group)
    m = m.assign(relevance=m["id"].map(lambda i: info[i]["relevance"]), words=m["id"].map(lambda i: len(info[i]["text"].split())),
                 doc=m["id"].map(pr.get_group), owner=m["id"].map(lambda i: info[i]["owner"]))
    ref = pd.DataFrame(m.loc[m["group"].isin(["pres_written", "reports"])])
    probes = pd.DataFrame(m.loc[~m["group"].isin(["pres_written", "reports"])])
    calls = pd.DataFrame(probes.loc[probes["group"] != "pres_speech"])
    labs = pd.read_csv(OUT / "codebook_labels.csv")
    topic = dict(zip(labs["id"].astype(str), labs["topic_main"].astype(str)))
    ref = ref.assign(topic=ref["id"].map(lambda i: topic[i]))

    def table(df: pd.DataFrame, a: str, b: str) -> dict[Any, dict[str, int]]:
        t = pd.crosstab(df[a], df[b])
        return {k: {str(c): int(v) for c, v in row.items() if v} for k, row in t.to_dict(orient="index").items()}

    z = np.load(data / "presidential_reference/dcpd_reference_v2/embeddings_e5_large_v2.npz")
    vec = dict(zip(z["ids"].tolist(), z["vectors"]))
    vec.update(zip((sc / "embeddings/reports/ids.txt").read_text().split("\n"), np.load(sc / "embeddings/reports/emb.npy")))
    x = np.vstack([vec[i] for i in ref["id"]]).astype(np.float32)
    sim = x @ x.T
    np.fill_diagonal(sim, -1.0)
    src = ref["group"].to_numpy()
    dup, other = {}, {}
    for g in ("pres_written", "reports"):
        own = sim[np.ix_(src == g, src == g)].max(axis=1)
        cross = sim[np.ix_(src == g, src != g)].max(axis=1)
        dup[g] = {"passages": int((src == g).sum()), "cosine_ge_0.95": int((own >= 0.95).sum()), "cosine_ge_0.98": int((own >= 0.98).sum())}
        other[g] = int((cross > own).sum())
    pw = ref.loc[ref["group"] == "pres_written", "id"]
    facts = dr.PrepFacts(
        schema_version="1.0", arm=args.arm,
        reference_relevance=table(ref, "group", "relevance"), probe_relevance=table(probes, "group", "relevance"),
        call_relevance_by_cluster={int(k): v for k, v in table(calls, "cluster", "relevance").items()},
        reference_topics=table(ref, "topic", "group"),
        reference_words_mean={g: round(float(np.mean(ref.loc[ref["group"] == g, "words"].to_numpy())), 1) for g in sorted(set(ref["group"]))},
        probe_words_mean={g: round(float(np.mean(probes.loc[probes["group"] == g, "words"].to_numpy())), 1) for g in sorted(set(probes["group"]))},
        cluster_documents={c: {"passages": int((ref["cluster"] == c).sum()), "documents": len(set(ref.loc[ref["cluster"] == c, "doc"])),
                               "owners": len(set(ref.loc[ref["cluster"] == c, "owner"]))}
                           for c in sorted(set(ref["cluster"].astype(int)))},
        near_duplicates=dup, nearest_is_other_source=other,
        presidential_written_genres={str(k): int(v) for k, v in pd.Series([info[i]["genre"] for i in pw]).value_counts().items()},
        built_at_utc=rc.get_now(), code_commit=rc.get_code_state(REPO)[0])
    out = OUT / "deep_reading_plan"
    tmp = out / "preprocessing_facts.json.tmp"
    tmp.write_text(facts.model_dump_json(indent=1))
    tmp.replace(out / "preprocessing_facts.json")
    print(facts.model_dump_json(indent=1)[:3000])


def run_map_directions(args: argparse.Namespace) -> None:
    """Main directions of a map's consensus coordinates with cluster and source means. Side effects:
    reads the run's reference coordinates and labels; writes deep_reading/map_<arm>_directions.json."""
    from source_combinations import deep_reading as dr

    root = Path(args.runs_root).expanduser() / f"case3_written_arm_{args.arm}" / "set_A"
    main_seed = int(json.loads(Path(args.final_seeds).expanduser().read_text())["final_step_seeds"][0])
    _, ref_group = get_passage_info()
    z = np.load(root / "reference.npz", allow_pickle=True)
    ids = [str(i) for i in z["ids"].tolist()]
    rl = pd.read_csv(root / "reference_labels.csv")
    lab = dict(zip(rl.loc[rl["final_seed"] == main_seed, "id"].astype(str), rl.loc[rl["final_seed"] == main_seed, "cluster"].astype(int)))
    out = dr.get_map_directions(z["consensus"], [lab[i] for i in ids], [ref_group[i] for i in ids], args.arm)
    dest = OUT / "deep_reading" / f"map_{args.arm}_directions.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".json.tmp")
    tmp.write_text(out.model_dump_json(indent=1))
    tmp.replace(dest)
    print(out.model_dump_json())


def run_filter_funnel(args: argparse.Namespace) -> None:
    """Count what the keyword list and the relevance label keep of every eligible passage, per source
    group. Side effects: reads the DCPD documents, the chosen call turns, the report registry and page
    text and the relevance labels; writes filter_funnel/funnel.json (counts only) and, under $REAP_DATA,
    a table of every passage without text and a hash-ordered sample with text."""
    import gzip

    from call_pilot.clean import get_clean_text_v3
    from label_discovery.passages import CHUNKING_RULE_ID, KEYWORD_LIST_ID
    from source_combinations import funnel as fn

    data, dd, seeds = get_data(), _dd() / "filter_funnel", get_seeds()
    dd.mkdir(parents=True, exist_ok=True)
    salt = f"ps-filter-funnel-{seeds[31]}"
    dcpd = data / "source/govinfo_dcpd/documents.jsonl"
    turns = data / "call_pilot/p1_parse/chosen_turns.jsonl"
    registry = CP / "call_pilot/p0_registry/reports.csv"
    meta: list[tuple[str, str, str, str, str, str, int, int, str, bool]] = []
    heaps: dict[str, list[tuple[float, str, dict[str, Any]]]] = {}
    hashes: dict[str, str] = {}

    def add(rows: list[fn.FunnelPassage], in_scope: bool) -> None:
        for r in rows:
            meta.append((r.id, r.group, r.parent, r.owner, r.stratum, r.term, r.year, r.n_words, r.keywords, in_scope))
            if r.group.startswith("pres"):
                hashes[r.id] = _sha(r.text)
            if in_scope:
                fn.set_sample(heaps, f"{r.group}|{'matched' if r.keywords else 'unmatched'}", pr.get_hash(salt, r.id), r,
                              args.sample)

    reasons: dict[str, int] = {}
    with open(dcpd, encoding="utf-8") as handle:
        for line in handle:
            rows, reason = fn.get_president_funnel(json.loads(line))
            reasons[reason or "kept"] = reasons.get(reason or "kept", 0) + 1
            add(rows, True)
    with open(turns, encoding="utf-8") as handle:
        for line in handle:
            call = json.loads(line)
            add(fn.get_call_funnel(call, get_clean_text_v3), int(str(call["call_date"])[:4]) >= args.start_year)
    calls = pd.read_json(data / "source_combinations/probes/calls.jsonl", lines=True, convert_dates=False)
    rep = pd.read_csv(registry)
    rep = pd.DataFrame(rep.loc[rep["read_allowed_company_option"] & rep["company_unit"].isin(sorted(set(calls["owner"])))])
    rep = rep.drop_duplicates(["company_unit", "reporting_year", "sha256"])
    seen: set[str] = set()
    for r in rep.to_dict(orient="records"):
        sha, year = str(r["sha256"]), int(r["reporting_year"])
        if sha[:10] in seen:  # one file listed for two company units: its passages share ids, count them once
            continue
        seen.add(sha[:10])
        with gzip.open(data / "corporate_reports/text" / sha[:2] / f"{sha}.json.gz") as handle:
            pages = json.load(handle)["pages"]
        add(fn.get_report_funnel(sha, str(r["company_unit"]), year, str(r["document_type"]), TERM_BY_REPORT_YEAR[year], pages), True)
    cols = ["id", "group", "parent", "owner", "stratum", "term", "year", "n_words", "keywords", "in_scope"]
    df = pd.DataFrame(meta, columns=cols)
    if bool(df["id"].duplicated().any()):
        raise SystemExit("passage ids are not unique")
    df["matched"] = df["keywords"] != ""
    lab = pd.read_json(data / "presidential_reference/dcpd_reference_v2/labels.jsonl", lines=True).drop_duplicates(["id", "text_sha256"])
    rel = {i: r for i, h, r in zip(lab["id"], lab["text_sha256"], lab["relevance"]) if hashes.get(i) == h}
    cl = pd.read_csv(CP / "call_pilot/relevance/full_v3/labels.csv.gz")
    rel.update(zip(cl["passage_id"].astype(str), cl["gpt-6.1-terra"].astype(str)))
    ref = pd.read_json(_dd() / "reference.jsonl", lines=True, convert_dates=False)
    rel.update(zip(ref.loc[ref["source"] == "reports", "id"].astype(str), ref.loc[ref["source"] == "reports", "relevance"].astype(str)))
    df["relevance"] = [rel.get(i, "not_labelled") if m else "" for i, m in zip(df["id"], df["matched"])]
    scope = pd.DataFrame(df.loc[df["in_scope"]])
    outside = pd.DataFrame(df.loc[~df["in_scope"]])

    def counts(d: pd.DataFrame, key: list[str]) -> dict[str, dict[str, int]]:
        return fn.get_counts(zip(key, d["parent"], d["matched"], d["n_words"]))

    hits: dict[str, dict[str, int]] = {}
    for g, kw in zip(scope.loc[scope["matched"], "group"], scope.loc[scope["matched"], "keywords"]):
        ids = kw.split(";")
        c = hits.setdefault(g, {})
        for k in ids:
            c[k] = c.get(k, 0) + 1
        if len(ids) == 1:
            c["single_keyword"] = c.get("single_keyword", 0) + 1
    m = pd.DataFrame(scope.loc[scope["matched"]])
    relevance = {str(g): {str(k): int(v) for k, v in sub["relevance"].value_counts().items()} for g, sub in m.groupby("group")}
    out = fn.FunnelCounts(
        schema_version="1.0", keyword_list=KEYWORD_LIST_ID, chunking_rule=CHUNKING_RULE_ID,
        scope=f"presidential documents from {args.start_year}-01-20; calls from {args.start_year}; reports of the call companies",
        presidential_documents_by_reason=dict(sorted(reasons.items())),
        by_group=counts(scope, list(scope["group"])),
        by_group_term=counts(scope, [f"{g}|{t}" for g, t in zip(scope["group"], scope["term"])]),
        by_group_stratum=counts(scope, [f"{g}|{t}" for g, t in zip(scope["group"], scope["stratum"])]),
        out_of_scope=counts(outside, list(outside["group"])),
        keyword_hits={g: dict(sorted(c.items(), key=lambda kv: -kv[1])) for g, c in sorted(hits.items())},
        relevance=relevance,
        report_candidates_relevance=json.loads((OUT / "reference_summary.json").read_text())["report_relevance"],
        inputs={"dcpd_documents": rc.get_sha256(dcpd), "chosen_turns": rc.get_sha256(turns), "report_registry": rc.get_sha256(registry)},
        sample_salt_position=31, sample_per_bucket=args.sample, built_at_utc=rc.get_now(), code_commit=rc.get_code_state(REPO)[0])
    df.to_csv(dd / "passages.csv.gz", index=False)
    tmp = dd / "sample.jsonl.tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        for row in fn.get_sample_rows(heaps):
            handle.write(json.dumps(row | {"relevance": rel.get(row["id"], "not_labelled") if row["keywords"] else ""}, ensure_ascii=False) + "\n")
    tmp.replace(dd / "sample.jsonl")
    dest = OUT / "filter_funnel" / "funnel.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".json.tmp")
    tmp.write_text(out.model_dump_json(indent=1) + "\n")
    tmp.replace(dest)
    print(json.dumps({"by_group": out.by_group, "relevance": out.relevance}, indent=1))


def run_filter_review(args: argparse.Namespace) -> None:
    """Independent gpt-6.2-sol passes on how the case-3 text is selected: three general passes and one
    deep pass each on presidential text, calls and reports, on disjoint draws of kept and dropped
    passages. Side effects: reads the filter-funnel sample and the written reference, writes packets
    under $REAP_DATA, packet records and counts of adjacent subjects to filter_review/, and with --run
    calls the OpenAI API and writes pass outputs and logs to filter_review/passes/."""
    from label_discovery.passages import get_keyword_matches
    from source_combinations import filter_review as fr
    from source_combinations import gpt_passes as gp
    from source_combinations import open_reading as orr

    dd, seeds = _dd(), get_seeds()
    rows = [json.loads(line) for line in open(dd / "filter_funnel/sample.jsonl", encoding="utf-8")]
    have = {r["id"] for r in rows}
    ref = pd.read_json(dd / "reference.jsonl", lines=True, convert_dates=False)
    for r in ref.loc[ref["source"] == "reports"].to_dict(orient="records"):  # the report passages the map uses
        if r["id"] not in have:
            rows.append({"id": r["id"], "group": "reports", "owner": r["owner"], "stratum": r["genre"], "term": r["term"],
                         "year": int(r["year"]), "keywords": ";".join(get_keyword_matches(r["text"])),
                         "relevance": r["relevance"], "text": r["text"]})
    excluded = orr.get_excluded(pd.read_csv(Path(args.call_pilot_sets).expanduser()), {r["id"]: r["text"] for r in rows})
    rows = [r for r in rows if r["id"] not in excluded]
    out = OUT / "filter_review"
    (out / "passes").mkdir(parents=True, exist_ok=True)
    dropped: dict[str, list[str]] = {}
    for r in rows:
        if not r["keywords"]:
            dropped.setdefault(r["group"], []).append(r["text"])
    _write_json(out / "adjacent_terms.json", {
        "note": "Crude word patterns counted in a random draw of passages the keyword list dropped.",
        "patterns": fr.ADJACENT_TERMS, "by_group": {g: fr.get_adjacent_counts(t) for g, t in sorted(dropped.items())}})
    table = pd.read_csv(dd / "filter_funnel/passages.csv.gz", keep_default_na=False, dtype=str)
    table = pd.DataFrame(table.loc[(table["in_scope"] == "True") & (table["keywords"] != "")])
    _write_json(out / "climate_word_labels.json", {
        "note": "Keyword-matched passages in scope that contain a word naming climate change or emissions, by the "
                "relevance label they got.",
        "climate_words": sorted(fr.CLIMATE_WORDS),
        "by_group": fr.get_climate_word_labels(zip(table["group"], table["keywords"], table["relevance"]))})
    salt = f"ps-filter-review-{seeds[32]}"
    cells = fr.get_cells(rows, {r["id"]: pr.get_hash(salt, r["id"]) for r in rows})
    used: dict[tuple[str, str], int] = {}
    plans = [(f"filter_p{i}", "general", fr.GENERAL_PLAN) for i in (1, 2, 3)]
    plans += [(f"filter_p{4 + i}", kind, plan) for i, (kind, plan) in enumerate(fr.DEEP_PLANS.items())]
    brief = (out / "brief.md").read_text()
    txt = dd / "filter_review"
    txt.mkdir(parents=True, exist_ok=True)
    jobs, records, shown = [], [], {}
    for name, kind, plan in plans:
        draw = fr.get_draw(cells, plan, used)
        packet, record = fr.get_packet(name, kind, draw)
        (txt / f"{name}.md").write_text(packet)
        records.append(record.model_dump())
        shown[name] = [r["text"] for rs in draw.values() for r in rs if r["owner"] != "president"]
        jobs.append((name, f"{brief}\n\n---\n\n{packet}\n\n---\n\n{fr.TASK}"))
    _write_json(out / "packets.json", {"salt_position": 32, "excluded_by_label_sets": len(excluded), "passes": records})
    print(json.dumps({"passes": [(j[0], len(j[1].split())) for j in jobs], "excluded": len(excluded)}))
    if not args.run:
        return
    client = gp.get_client(Path(os.environ.get("REAP_ENV_FILE", str(REPO / ".env"))).expanduser())
    with ThreadPoolExecutor(max_workers=len(jobs)) as ex:
        logs = list(ex.map(lambda j: gp.run_pass(client, j[0], j[1], out / "passes", args.budget, fr.SYSTEM), jobs))
    for lg_ in logs:
        for x in lg_:
            print(json.dumps({"name": x.name, "finish": x.finish_reason, "attempt": x.attempt, "in": x.prompt_tokens,
                              "out": x.completion_tokens, "reasoning": x.reasoning_tokens, "s": x.seconds}))
    for name, texts in shown.items():
        md = out / "passes" / f"{name}.md"
        if md.exists():
            print(json.dumps({"name": name, "long_company_quotes": fr.get_long_quotes(md.read_text(), texts)}))


def main() -> None:
    """Parse arguments and run a subcommand."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("reference")
    r.add_argument("--oversample", type=float, default=2.6, help="Report candidates per needed passage.")
    sub.add_parser("codebook-labels")
    s = sub.add_parser("search")
    s.add_argument("--name", required=True, help="Output name, e.g. round1, round2, rescore.")
    s.add_argument("--draw", type=int, default=1, choices=[1, 2])
    s.add_argument("--settings", default=None, help="JSON list of [nc, nn, md]; default round-1 grid.")
    s.add_argument("--limit", type=int, default=0)
    s.add_argument("--workers", type=int, default=4)
    se = sub.add_parser("select")
    se.add_argument("--names", nargs="+", required=True)
    se.add_argument("--round2-grid", action="store_true")
    rr = sub.add_parser("records")
    rr.add_argument("--names", nargs="+", required=True)
    rr.add_argument("--run-id", required=True)
    rr.add_argument("--reap-root", required=True, help="REAP checkout holding the SearchRecord schema.")
    rr.add_argument("--reap-branch", default="origin/feature/benchmark-requires-search")
    rr.add_argument("--arm-c-ks", type=int, nargs="*", default=[], help="K values for arm C records.")
    ac = sub.add_parser("arm-c")
    ac.add_argument("--names", nargs="+", required=True)
    ac.add_argument("--draw", type=int, default=1, choices=[1, 2])
    ac.add_argument("--workers", type=int, default=6)
    sp_ = sub.add_parser("place-speech")
    sp_.add_argument("--runs-dir", required=True)
    sp_.add_argument("--final-seeds", default=str(REPO / "seeds/reap_final_step_seeds.json"))
    lg_ = sub.add_parser("ledger")
    lg_.add_argument("--runs-root", required=True, help="Folder holding case3_written_arm_* runs.")
    lg_.add_argument("--research-checkout", required=True, help="REAP-research checkout the runs live in.")
    lg_.add_argument("--arms", nargs="+", default=["b", "a", "c_k13", "c_k5", "c_k11"])
    rd = sub.add_parser("read-clusters")
    rd.add_argument("--runs-root", required=True)
    rd.add_argument("--final-seeds", default=str(REPO / "seeds/reap_final_step_seeds.json"))
    rs = sub.add_parser("reading-summary")
    rs.add_argument("--runs-root", required=True)
    rs.add_argument("--final-seeds", default=str(REPO / "seeds/reap_final_step_seeds.json"))
    orp = sub.add_parser("open-read")
    orp.add_argument("--runs-root", required=True, help="Folder holding case3_written_arm_* runs.")
    orp.add_argument("--final-seeds", default=str(REPO / "seeds/reap_final_step_seeds.json"))
    orp.add_argument("--call-pilot-sets", default=str(CALL_PILOT_SETS), help="Call-pilot label sets (exclusion guard).")
    orp.add_argument("--arms", nargs="+", default=["b"], help="Arms to read, e.g. b c_k11.")
    orp.add_argument("--replicates", type=int, required=True, help="Independent replicates per prompt.")
    orp.add_argument("--clusters", type=int, nargs="*", default=None, help="Limit cluster passes to these clusters.")
    orp.add_argument("--no-maps", action="store_true", help="Skip the whole-map passes.")
    orp.add_argument("--only", nargs="*", default=None, help="Run only these pass names (pilot).")
    orp.add_argument("--budget", type=int, default=24000, help="Completion token budget per pass.")
    orp.add_argument("--workers", type=int, default=8)
    orp.add_argument("--run", action="store_true", help="Call the API; without it, only build prompts.")
    orep = sub.add_parser("open-report")
    orep.add_argument("--runs-root", required=True, help="Folder holding case3_written_arm_* runs.")
    orep.add_argument("--final-seeds", default=str(REPO / "seeds/reap_final_step_seeds.json"))
    orep.add_argument("--allow-missing", action="store_true", help="Report missing outputs instead of failing.")
    orv = sub.add_parser("open-review")
    orv.add_argument("--runs-root", required=True, help="Folder holding case3_written_arm_* runs.")
    orv.add_argument("--final-seeds", default=str(REPO / "seeds/reap_final_step_seeds.json"))
    orv.add_argument("--arms", nargs="+", default=["b", "c_k11"])
    orv.add_argument("--max-assigned", type=int, default=60, help="Assigned passages per kind per cluster on the HTML page.")
    pdr = sub.add_parser("plan-deep-reading")
    pdr.add_argument("--runs-root", required=True, help="Folder holding case3_written_arm_* runs.")
    pdr.add_argument("--final-seeds", default=str(REPO / "seeds/reap_final_step_seeds.json"))
    pdr.add_argument("--passes", type=int, required=True, help="Independent planning passes.")
    pdr.add_argument("--kind", choices=["plan", "preprocess"], default="plan",
                     help="plan: design the reading round; preprocess: ideas for preparing the data.")
    pdr.add_argument("--budget", type=int, default=48000)
    pdr.add_argument("--run", action="store_true", help="Call the API; without it, only build the samples.")
    drp = sub.add_parser("deep-read")
    drp.add_argument("--runs-root", required=True, help="Folder holding case3_written_arm_* runs.")
    drp.add_argument("--final-seeds", default=str(REPO / "seeds/reap_final_step_seeds.json"))
    drp.add_argument("--call-pilot-sets", default=str(CALL_PILOT_SETS), help="Call-pilot label sets (exclusion guard).")
    drp.add_argument("--arms", nargs="+", default=["b"])
    drp.add_argument("--clusters", type=int, nargs="*", default=None, help="Limit to these clusters.")
    drp.add_argument("--replicates", type=int, default=1, help="Packets per cluster, each with its own assigned draw.")
    drp.add_argument("--budget", type=int, default=48000, help="Completion token budget per pass.")
    drp.add_argument("--workers", type=int, default=8)
    drp.add_argument("--run", action="store_true", help="Call the API; without it, only build packets.")
    pf = sub.add_parser("prep-facts")
    pf.add_argument("--runs-root", required=True, help="Folder holding case3_written_arm_* runs.")
    pf.add_argument("--final-seeds", default=str(REPO / "seeds/reap_final_step_seeds.json"))
    pf.add_argument("--arm", default="b")
    md_ = sub.add_parser("map-directions")
    md_.add_argument("--runs-root", required=True, help="Folder holding case3_written_arm_* runs.")
    md_.add_argument("--final-seeds", default=str(REPO / "seeds/reap_final_step_seeds.json"))
    md_.add_argument("--arm", default="b")
    ff = sub.add_parser("filter-funnel")
    ff.add_argument("--start-year", type=int, default=2013, help="First call year in scope.")
    ff.add_argument("--sample", type=int, default=1500, help="Passages kept per group and keyword outcome.")
    fv = sub.add_parser("filter-review")
    fv.add_argument("--call-pilot-sets", required=True, help="call_pilot/pl_sets/sets.csv; its passages are never shown.")
    fv.add_argument("--budget", type=int, default=48000, help="Completion token budget per pass.")
    fv.add_argument("--run", action="store_true", help="Call the API; without it, only build packets.")
    rp = sub.add_parser("report")
    rp.add_argument("--runs-dir", required=True, help="REAP reference-plus-probes run folder (with set_A, ...).")
    rp.add_argument("--main-seed", type=int, default=None, help="Final seed of the main labelling (default: "
                    "final_step_seeds[0] of --final-seeds).")
    rp.add_argument("--final-seeds", default=str(REPO / "seeds/reap_final_step_seeds.json"),
                    help="REAP's drawn final-step seed file.")
    rp.add_argument("--rule", default="knn_vote", choices=["knn_vote", "nearest_centroid"])
    args = p.parse_args()
    {"reference": run_reference, "codebook-labels": run_codebook_labels, "search": run_search,
     "select": run_select, "records": run_records, "report": run_report, "arm-c": run_arm_c,
     "place-speech": run_place_speech, "ledger": run_ledger, "read-clusters": run_read_clusters,
     "reading-summary": run_reading_summary, "open-read": run_open_read,
     "open-report": run_open_report,
     "open-review": run_open_review,
     "plan-deep-reading": run_plan_deep_reading,
     "deep-read": run_deep_read, "prep-facts": run_prep_facts,
     "map-directions": run_map_directions, "filter-funnel": run_filter_funnel,
     "filter-review": run_filter_review}[args.cmd](args)


if __name__ == "__main__":
    main()
