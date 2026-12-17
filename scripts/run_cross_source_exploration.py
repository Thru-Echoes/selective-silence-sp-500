"""Driver for the cross-source exploration (steps E7 to E11) of the presidential and
corporate case. Plan: ``docs/2026-11-18-cross-source-exploration-plan.md``.

Each subcommand writes its artifacts and a ``bundle.json`` record file under
``results/corporate_presidential/label_exploration/``. Explore-side passages
only; nothing reads the sealed reserve.

- ``ceremonial``     E7   the ceremonial-language rule and what it removes
- ``bridge``         E8   embedding-space transformations and topic structure
- ``temporal``       E9   change over time within each source, compared
- ``rewrite``        E10  GPT rewrites of the discovery passages (one mode per run)
- ``rewrite-score``  E10  embed the rewrites and score them like E8
- ``analyst``        E11  independent GPT analyst passes on labelled samples
- ``advise``         E11  GPT recommendation round (advisors, adversaries, consensus)
"""

from __future__ import annotations

import argparse
import gzip
import json
import logging
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_label_exploration as base  # noqa: E402
from label_discovery.files import get_jsonl, set_json, set_jsonl, set_text  # noqa: E402
from label_discovery.records import ModelUse  # noqa: E402
from label_exploration.schemas import CacheFile  # noqa: E402

logger = logging.getLogger("run_cross_source_exploration")
SCRIPT = "scripts/run_cross_source_exploration.py"
ENCODERS = ["mpnet", "e5_large", "openai_te3l"]
SEED_STRUCTURE = 20261150
SEED_TEMPORAL = 20261151
ANALYST_SEEDS = [20261152, 20261153]
PROBE_PERMUTATIONS = 50
YEARS = [str(y) for y in range(2009, 2026)]


def _record(root: Path, step: str, out_dir: Path, **kwargs: Any) -> None:
    from label_exploration.records import set_exploration_record

    set_exploration_record(
        repo_root=base.REPO_ROOT,
        step=step,
        run_id=out_dir.relative_to(root).as_posix(),
        script=SCRIPT,
        out_dir=out_dir,
        **kwargs,
    )


def get_raw_rows(root: Path) -> dict[str, dict[str, Any]]:
    """Raw pool rows (kept and near-miss) by passage id, for dates, titles and companies.

    Side effects: reads the D0 pool files.
    """
    pool_dir = root / base.DISCOVERY / "d0_passage_pool"
    out = {}
    for name in ("pool.jsonl.gz", "excluded_neighbours.jsonl.gz"):
        with gzip.open(pool_dir / name, "rt", encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                out[row["passage_id"]] = row
    return out


def get_year(row: dict[str, Any]) -> str:
    """Calendar year of a presidential document, or report year of a corporate report. Pure."""
    if row["side"] == "presidential":
        return str(row["doc_date"])[:4]
    return str(row["year"])


def get_ceremonial_docs(raw: dict[str, dict[str, Any]], keep_environmental: bool) -> dict[str, str]:
    """Document id to ceremonial reason, for presidential documents. Pure."""
    from label_exploration.ceremonial import get_ceremonial_reason

    out = {}
    for row in raw.values():
        if row["side"] != "presidential" or row["doc_id"] in out:
            continue
        reason = get_ceremonial_reason(row.get("doc_type"), row.get("title"), keep_environmental)
        if reason:
            out[row["doc_id"]] = reason
    return out


# --- E7 ----------------------------------------------------------------------


def run_ceremonial(args: argparse.Namespace) -> int:
    """E7: apply the ceremonial rule (both variants) and measure what it removes."""
    from label_exploration.ceremonial import RULE_ID, RULE_ID_ENV

    started = base.get_now()
    root = base.get_research_root(args.research_root)
    raw = get_raw_rows(root)
    split, split_path = base.get_split(root)
    explore = set(split.explore_doc_ids)
    refs, extra, ref_paths = base.get_discovery_references(root)
    relevance = {r.partition_id: r for r in refs}["ref/relevance"].labels
    rows = []
    flagged_docs: dict[str, dict[str, str]] = {}
    for rule_id, keep_env in ((RULE_ID, False), (RULE_ID_ENV, True)):
        docs = get_ceremonial_docs(raw, keep_env)
        flagged_docs[rule_id] = docs
        for admin in ("obama", "trump_1", "biden", "trump_2"):
            kept = [
                r
                for r in raw.values()
                if r["side"] == "presidential" and r["admin"] == admin and r["keywords"]
            ]
            exp = [r for r in kept if r["doc_id"] in explore]
            rows.append(
                {
                    "rule": rule_id,
                    "stratum": admin,
                    "kept_passages": len(kept),
                    "kept_removed": sum(r["doc_id"] in docs for r in kept),
                    "explore_kept": len(exp),
                    "explore_removed": sum(r["doc_id"] in docs for r in exp),
                }
            )
        disc = [
            p for p in extra["discovery"].passages if p.side == "presidential" and p.keyword_kept
        ]
        removed = [p for p in disc if p.doc_id in docs]
        stay = [p for p in disc if p.doc_id not in docs]
        rows.append(
            {
                "rule": rule_id,
                "stratum": "discovery_relevance",
                "kept_passages": len(disc),
                "kept_removed": len(removed),
                "explore_kept": sum(relevance[p.passage_id] == "relevant" for p in stay),
                "explore_removed": sum(relevance[p.passage_id] == "relevant" for p in removed),
            }
        )
    out_dir = base._out(root, "e7_ceremonial")
    table = out_dir / "summary.csv"
    base._write_csv(table, rows)
    docs_path = out_dir / "ceremonial_documents.json"
    set_json(docs_path, flagged_docs)
    pool_dir = root / base.DISCOVERY / "d0_passage_pool"
    _record(
        root,
        "E7",
        out_dir,
        inputs=[
            base._digest("pool", pool_dir / "pool.jsonl.gz", root),
            base._digest("near_miss", pool_dir / "excluded_neighbours.jsonl.gz", root),
            base._digest("split", split_path, root),
        ]
        + [base._digest("reference", p, root) for p in ref_paths],
        outputs=[
            base._digest("summary", table, root, len(rows)),
            base._digest("documents", docs_path, root),
        ],
        config={
            "rules": [RULE_ID, RULE_ID_ENV],
            "discovery_relevance_row": "kept_removed = discovery passages removed; "
            "explore_kept and explore_removed hold the D2-relevant counts among kept "
            "and removed passages",
        },
        seeds=[],
        models=[],
        started_at=started,
    )
    for r in rows:
        logger.info("%s", r)
    return 0


# --- E8 ----------------------------------------------------------------------


def run_bridge(args: argparse.Namespace) -> int:
    """E8: score embedding-space transformations and compare topic structure. No model call."""
    from label_exploration.align import Alignment, get_concept_partition
    from label_exploration.bridge import (
        fit_apply_mean_shift,
        get_bridge_score,
        get_covariance_alignment,
        get_fit_apply_alignment,
        get_fit_apply_null,
        get_mean_shift,
        get_orthogonal_map,
        get_source_nulled,
        get_structure_correlation,
    )
    from label_exploration.compare import get_collapsed

    started = base.get_now()
    root = base.get_research_root(args.research_root)
    refs, extra, ref_paths = base.get_discovery_references(root)
    ref_by = {r.partition_id: r for r in refs}
    relevance = ref_by["ref/relevance"].labels
    plurality = ref_by["ref/d4_plurality"].labels
    half_of = {r["passage"]["passage_id"]: r["half"] for r in extra["rows"]}
    side_of = {p.passage_id: p.side for p in extra["discovery"].passages}
    align_path = root / base.EXPLORATION / "e5_alignment" / "alignment.json"
    alignment = Alignment.model_validate_json(align_path.read_text(encoding="utf-8"))
    systems = {s.system_id: (s, p) for s, p in base.get_all_systems(root)}
    labelings: dict[str, dict[str, str]] = {
        "d4": {i: g for i, g in plurality.items() if g != "Other"}
    }
    for half in ("A", "B"):
        s, _ = systems[f"sol_topic_direction/{half}"]
        concept = get_collapsed(get_concept_partition(s, alignment), alignment)
        labelings[f"topic_{half}"] = {i: c for i, c in concept.labels.items() if c != "OUT"}
    relevant = sorted(i for i, v in relevance.items() if v == "relevant")
    score_rows, struct_rows, cache_inputs, emb_inputs = [], [], [], []
    for enc in args.encoders or ENCODERS:
        ids_all, matrix_all, ref, ref_path = base.get_embedding(root, "discovery", enc)
        cache_inputs.append(
            CacheFile(role=f"embedding:{enc}", path=ref.cache_path, sha256=ref.sha256)
        )
        emb_inputs.append(base._digest(f"embedding_ref:{enc}", ref_path, root))
        row_of = {pid: n for n, pid in enumerate(ids_all)}
        for scope in ("all", "A", "B"):
            ids = [i for i in relevant if scope == "all" or half_of[i] == scope]
            m = matrix_all[[row_of[i] for i in ids]]
            sides = [side_of[i] for i in ids]
            methods: dict[str, np.ndarray] = {
                "none": m,
                "mean_shift": get_mean_shift(m, sides),
                "covariance_alignment": get_covariance_alignment(m, sides, seed=SEED_STRUCTURE),
            }
            probes: dict[str, Any] = {
                "mean_shift": fit_apply_mean_shift,
                "covariance_alignment": get_fit_apply_alignment(seed=SEED_STRUCTURE),
            }
            for k in (1, 2, 5, 10):
                methods[f"remove_source_k{k}"] = get_source_nulled(m, sides, k, seed=SEED_STRUCTURE)
                probes[f"remove_source_k{k}"] = get_fit_apply_null(k, seed=SEED_STRUCTURE)
            if scope in ("A", "B"):
                other = "B" if scope == "A" else "A"
                fit_ids = [i for i in relevant if half_of[i] == other and i in labelings["d4"]]
                try:
                    methods["orthogonal_map"] = get_orthogonal_map(
                        matrix_all[[row_of[i] for i in fit_ids]],
                        [side_of[i] for i in fit_ids],
                        [labelings["d4"][i] for i in fit_ids],
                        m,
                        sides,
                        seed=SEED_STRUCTURE,
                    )
                except ValueError as exc:
                    logger.warning("orthogonal map %s %s skipped: %s", enc, scope, exc)
            label_sets = ["d4"] + ([f"topic_{scope}"] if scope in ("A", "B") else [])
            for method, mm in methods.items():
                for lab in label_sets:
                    labels = {i: v for i, v in labelings[lab].items() if i in set(ids)}
                    probe = probes.get(method)
                    sc = get_bridge_score(
                        enc,
                        method,
                        lab,
                        mm,
                        ids,
                        sides,
                        labels,
                        probe_transform=probe,
                        probe_matrix=m if probe else None,
                        n_perm=PROBE_PERMUTATIONS if (lab == "d4" and scope == "all") else 0,
                        seed=SEED_STRUCTURE,
                    )
                    score_rows.append({"scope": scope, **sc.model_dump()})
            for lab in label_sets:
                labeled = [i for i in ids if i in labelings[lab]]
                lm = matrix_all[[row_of[i] for i in labeled]]
                ls = [side_of[i] for i in labeled]
                ll = [labelings[lab][i] for i in labeled]
                for space, mat in (("original", lm), ("mean_shift", get_mean_shift(lm, ls))):
                    rho, p, n = get_structure_correlation(
                        mat, ls, ll, n_perm=1000, seed=SEED_STRUCTURE
                    )
                    struct_rows.append(
                        {
                            "encoder": enc,
                            "scope": scope,
                            "labels": lab,
                            "space": space,
                            "n_shared_concepts": n,
                            "spearman": rho,
                            "p_value": p,
                        }
                    )
    out_dir = base._out(root, "e8_bridge")
    scores, struct = out_dir / "scores.csv", out_dir / "structure.csv"
    base._write_csv(scores, score_rows)
    base._write_csv(struct, struct_rows)
    _record(
        root,
        "E8",
        out_dir,
        inputs=[base._digest("reference", p, root) for p in ref_paths]
        + [base._digest("alignment", align_path, root)]
        + [
            base._digest("system", p, root)
            for k, (_, p) in systems.items()
            if k.startswith("sol_topic_direction")
        ]
        + emb_inputs,
        cache_inputs=cache_inputs,
        outputs=[
            base._digest("scores", scores, root, len(score_rows)),
            base._digest("structure", struct, root, len(struct_rows)),
        ],
        config={
            "passages": "discovery passages judged relevant in D2",
            "k_neighbours": 5,
            "remove_source_k": [1, 2, 5, 10],
            "covariance_alignment_components": 50,
            "probe": "5-fold, transformation and 50-component projection fitted per fold; "
            "permutation null with shuffled source labels (all-passage D4 rows only)",
            "probe_permutations": PROBE_PERMUTATIONS,
            "orthogonal_map": "fit on the other half's D4 shared-group centroids, 30 components",
            "structure_permutations": 1000,
        },
        seeds=[SEED_STRUCTURE],
        models=[],
        started_at=started,
    )
    logger.info("bridge: %d score rows, %d structure rows", len(score_rows), len(struct_rows))
    return 0


# --- E9 ----------------------------------------------------------------------


def run_temporal(args: argparse.Namespace) -> int:
    """E9: change over time within each source, compared across sources. No model call."""
    from label_exploration.temporal import (
        get_axis,
        get_centroids,
        get_changes,
        get_comovement,
        get_mean_by,
        get_period,
    )

    started = base.get_now()
    root = base.get_research_root(args.research_root)
    raw = get_raw_rows(root)
    _split, split_path = base.get_split(root)
    ceremonial = get_ceremonial_docs(raw, keep_environmental=False)
    cer_path = root / base.EXPLORATION / "e7_ceremonial" / "ceremonial_documents.json"
    co_rows, period_rows, axis_rows, firm_rows, cache_inputs, emb_inputs = [], [], [], [], [], []
    for enc in args.encoders or ENCODERS:
        ids_all, matrix_all, ref, ref_path = base.get_embedding(root, "wide", enc)
        cache_inputs.append(
            CacheFile(role=f"embedding:wide:{enc}", path=ref.cache_path, sha256=ref.sha256)
        )
        emb_inputs.append(base._digest(f"embedding_ref:wide:{enc}", ref_path, root))
        for filter_id in ("kept", "kept_two_ids"):
            rows = []
            for n, pid in enumerate(ids_all):
                r = raw[pid]
                if not r["keywords"] or r["doc_id"] in ceremonial:
                    continue
                if (
                    filter_id == "kept_two_ids"
                    and r["side"] == "presidential"
                    and len(r["keywords"]) < 2
                ):
                    continue
                year = get_year(r)
                if r["side"] == "corporate" and int(year) <= 2016:
                    year = "2016"  # 2015 and 2016 reports pooled (few reports)
                if int(year) < 2009:
                    continue
                rows.append((n, pid, r["side"], year, r.get("company_slug") or ""))
            m = matrix_all[[n for n, *_ in rows]]
            sides = [s for _, _, s, _, _ in rows]
            years = [y for *_, y, _ in rows]
            changes = {}
            for side in ("presidential", "corporate"):
                sel = [i for i, s in enumerate(sides) if s == side]
                cents = get_centroids(m[sel], [years[i] for i in sel], min_n=10)
                changes[side] = get_changes(cents, YEARS)
                pc = get_centroids(m[sel], [get_period(int(years[i])) for i in sel], min_n=10)
                order = ["obama", "trump_1", "biden", "trump_2"]
                for a, b in zip(order, order[1:]):
                    if a in pc and b in pc:
                        period_rows.append(
                            {
                                "encoder": enc,
                                "filter": filter_id,
                                "side": side,
                                "change": f"{a}->{b}",
                                "vector_norm": round(float(np.linalg.norm(pc[b][0] - pc[a][0])), 4),
                                "n_from": pc[a][1],
                                "n_to": pc[b][1],
                            }
                        )
            pres_p = {}
            for side in ("presidential", "corporate"):
                sel = [i for i, s in enumerate(sides) if s == side]
                pres_p[side] = get_centroids(
                    m[sel], [get_period(int(years[i])) for i in sel], min_n=10
                )
            order = ["obama", "trump_1", "biden", "trump_2"]
            for a, b in zip(order, order[1:]):
                if all(a in pres_p[s] and b in pres_p[s] for s in pres_p):
                    dp = pres_p["presidential"][b][0] - pres_p["presidential"][a][0]
                    dc = pres_p["corporate"][b][0] - pres_p["corporate"][a][0]
                    cos = float(dp @ dc / (np.linalg.norm(dp) * np.linalg.norm(dc)))
                    period_rows.append(
                        {
                            "encoder": enc,
                            "filter": filter_id,
                            "side": "cosine",
                            "change": f"{a}->{b}",
                            "vector_norm": round(cos, 4),
                            "n_from": 0,
                            "n_to": 0,
                        }
                    )
            for lag in (-1, 0, 1):
                mean_cos, p, n_pairs = get_comovement(
                    changes["corporate"], changes["presidential"], YEARS, lag, 1000, SEED_TEMPORAL
                )
                co_rows.append(
                    {
                        "encoder": enc,
                        "filter": filter_id,
                        "lag": lag,
                        "mean_cosine": mean_cos,
                        "p_value": p,
                        "n_pairs": n_pairs,
                    }
                )
            pres_sel = [i for i, s in enumerate(sides) if s == "presidential"]
            admins = [raw[rows[i][1]]["admin"] for i in pres_sel]
            axis = get_axis(m[pres_sel], admins, {"trump_1", "trump_2"}, {"obama", "biden"})
            proj = m @ axis
            for side in ("presidential", "corporate"):
                sel = [i for i, s in enumerate(sides) if s == side]
                for year, (mean, se, n) in sorted(
                    get_mean_by(proj[sel], [years[i] for i in sel]).items()
                ):
                    axis_rows.append(
                        {
                            "encoder": enc,
                            "filter": filter_id,
                            "side": side,
                            "year": year,
                            "mean": mean,
                            "se": se,
                            "n": n,
                        }
                    )
            corp = [i for i, s in enumerate(sides) if s == "corporate"]
            by_firm: dict[str, dict[str, list[float]]] = {}
            for i in corp:
                by_firm.setdefault(rows[i][4], {}).setdefault(years[i], []).append(float(proj[i]))
            for firm, ys in by_firm.items():
                order_y = sorted(ys)
                for a, b in zip(order_y, order_y[1:]):
                    firm_rows.append(
                        {
                            "encoder": enc,
                            "filter": filter_id,
                            "company": firm,
                            "from_year": a,
                            "to_year": b,
                            "into_period": get_period(int(b)),
                            "change": round(float(np.mean(ys[b]) - np.mean(ys[a])), 4),
                        }
                    )
    out_dir = base._out(root, "e9_temporal")
    files = {}
    for name, rows_ in (
        ("comovement", co_rows),
        ("period_changes", period_rows),
        ("axis_by_year", axis_rows),
        ("within_company", firm_rows),
    ):
        path = out_dir / f"{name}.csv"
        files[name] = (path, base._write_csv(path, rows_))
    _record(
        root,
        "E9",
        out_dir,
        inputs=[base._digest("split", split_path, root), base._digest("ceremonial", cer_path, root)]
        + emb_inputs,
        cache_inputs=cache_inputs,
        outputs=[base._digest(k, p, root, n) for k, (p, n) in files.items()],
        config={
            "passages": "explore-side keyword-kept passages, ceremonial documents removed; filter "
            "'kept_two_ids' also requires two or more keyword ids on presidential passages",
            "years": YEARS,
            "corporate_2015_2016": "pooled as 2016",
            "min_per_year": 10,
            "lags": "lag -1 pairs a corporate change with the presidential change one year earlier",
            "axis": "presidential mean of Trump terms minus mean of Obama and Biden terms",
            "permutations": 1000,
        },
        seeds=[SEED_TEMPORAL],
        models=[],
        started_at=started,
    )
    logger.info("temporal: %d comovement rows", len(co_rows))
    return 0


# --- E10 ---------------------------------------------------------------------


def run_rewrite(args: argparse.Namespace) -> int:
    """E10: rewrite every discovery passage in one mode with gpt-6.1-terra."""
    from label_exploration.rewrite import MODES, run_rewrites
    from run_label_discovery import get_model_use

    started = base.get_now()
    root = base.get_research_root(args.research_root)
    rows, sample_path = base.get_sample_rows(root)
    passages = [(r["passage"]["passage_id"], r["passage"]["text"]) for r in rows]
    rewrites, logs = run_rewrites(
        base.get_openai_client(root), args.model, args.mode, passages, args.max_workers
    )
    out_dir = base._out(root, "e10_rewrite", args.mode)
    rw_path, calls_path = out_dir / "rewrites.jsonl", out_dir / "calls.jsonl.gz"
    set_jsonl(rw_path, (r.model_dump() for r in rewrites))
    set_jsonl(calls_path, logs)
    settings = {
        "max_completion_tokens": 4000,
        "response_format": "json_schema strict",
        "prompt": MODES[args.mode],
    }
    _record(
        root,
        "E10",
        out_dir,
        inputs=[base._digest("sample", sample_path, root, len(rows))],
        outputs=[
            base._digest("rewrites", rw_path, root, len(rewrites)),
            base._digest("calls", calls_path, root, len(logs)),
        ],
        config={"mode": args.mode, "model": args.model, **settings},
        seeds=[],
        models=[get_model_use("openai", args.model, settings, logs)],
        started_at=started,
    )
    logger.info("rewrite %s: %d of %d valid", args.mode, len(rewrites), len(passages))
    return 0 if len(rewrites) == len(passages) else 1


def run_rewrite_score(args: argparse.Namespace) -> int:
    """E10: embed the rewrites and score source separation and cross-source topic agreement."""
    from label_exploration.bridge import get_bridge_score
    from label_exploration.embed import ENCODERS as SPECS
    from label_exploration.embed import (
        get_cache_root,
        get_cached_matrix,
        get_embeddings,
        set_cached_matrix,
    )

    started = base.get_now()
    root = base.get_research_root(args.research_root)
    refs, extra, ref_paths = base.get_discovery_references(root)
    ref_by = {r.partition_id: r for r in refs}
    relevance = ref_by["ref/relevance"].labels
    d4 = {i: g for i, g in ref_by["ref/d4_plurality"].labels.items() if g != "Other"}
    side_of = {p.passage_id: p.side for p in extra["discovery"].passages}
    relevant = sorted(i for i, v in relevance.items() if v == "relevant")
    texts: dict[str, dict[str, str]] = {}
    rw_paths = []
    for mode in ("neutral", "presidential", "corporate"):
        path = root / base.EXPLORATION / "e10_rewrite" / mode / "rewrites.jsonl"
        rw_paths.append(path)
        texts[mode] = {r["passage_id"]: r["text"] for r in get_jsonl(path)}
    out_dir = base._out(root, "e10_rewrite", "scores")
    rows, cache_out, cache_in, emb_inputs, usage_calls, usage_tokens = [], [], [], [], 0, 0
    for enc in args.encoders or ENCODERS:
        ids_o, mat_o, ref, ref_path = base.get_embedding(root, "discovery", enc)
        cache_in.append(CacheFile(role=f"embedding:{enc}", path=ref.cache_path, sha256=ref.sha256))
        emb_inputs.append(base._digest(f"embedding_ref:{enc}", ref_path, root))
        orig = {pid: mat_o[n] for n, pid in enumerate(ids_o)}
        emb: dict[str, dict[str, np.ndarray]] = {"original": orig}
        for mode in texts:
            ids = sorted(texts[mode])
            rel = f"rewrite_{mode}/{enc}.npz"
            path = get_cache_root() / rel
            spec = SPECS[enc]
            client = base.get_openai_client(root) if spec.kind == "openai" else None
            matrix, _, _, usage = get_embeddings(
                spec, [texts[mode][i] for i in ids], base.WIDE_SEED, client
            )
            usage_calls += usage.get("n_calls", 0)
            usage_tokens += usage.get("prompt_tokens", 0)
            sha = set_cached_matrix(path, ids, matrix)
            get_cached_matrix(path, sha)
            cache_out.append(
                CacheFile(role=f"rewrite_embedding:{mode}:{enc}", path=rel, sha256=sha)
            )
            emb[mode] = {pid: matrix[n] for n, pid in enumerate(ids)}
        conditions = {
            "original": ("original", "original"),
            "both_neutral": ("neutral", "neutral"),
            "both_presidential_register": ("presidential", "presidential"),
            "both_corporate_register": ("corporate", "corporate"),
            "corporate_into_presidential": ("original", "presidential"),
            "presidential_into_corporate": ("corporate", "original"),
        }
        for cond, (pres_mode, corp_mode) in conditions.items():
            ids = [
                i
                for i in relevant
                if i in emb[pres_mode if side_of[i] == "presidential" else corp_mode]
            ]
            m = np.vstack(
                [emb[pres_mode if side_of[i] == "presidential" else corp_mode][i] for i in ids]
            )
            sides = [side_of[i] for i in ids]
            sc = get_bridge_score(
                enc,
                cond,
                "d4",
                m,
                ids,
                sides,
                {i: d4[i] for i in ids if i in d4},
                n_perm=PROBE_PERMUTATIONS,
                seed=SEED_STRUCTURE,
            )
            rows.append(sc.model_dump())
    path = out_dir / "scores.csv"
    base._write_csv(path, rows)
    models = []
    if usage_calls:
        models.append(
            ModelUse(
                provider="openai",
                requested_model="text-embedding-3-large",
                reported_models=["text-embedding-3-large"],
                settings={"batch_size": 128},
                n_calls=usage_calls,
                prompt_tokens=usage_tokens,
                completion_tokens=0,
                reasoning_tokens=0,
            )
        )
    _record(
        root,
        "E10",
        out_dir,
        inputs=[base._digest("rewrites", p, root) for p in rw_paths]
        + [base._digest("reference", p, root) for p in ref_paths]
        + emb_inputs,
        cache_inputs=cache_in,
        cache_outputs=cache_out,
        outputs=[base._digest("scores", path, root, len(rows))],
        config={
            "encoders": args.encoders or ENCODERS,
            "passages": "discovery passages judged relevant in D2",
            "labels": "D4 plurality groups, Other excluded",
            "k_neighbours": 5,
        },
        seeds=[base.WIDE_SEED],
        models=models,
        started_at=started,
    )
    logger.info("rewrite scores: %d rows", len(rows))
    return 0


# --- E11 ---------------------------------------------------------------------


def get_analyst_sample(root: Path, seed: int, exclude: set[str]) -> list[dict[str, str]]:
    """A source-by-year sample of explore-side passages for an analyst pass.

    Presidential: four passages per year 2009 to 2025 with two or more keyword
    ids; corporate: up to six per report year 2015 to 2025; ceremonial
    documents removed; one passage per document; ids are neutral. Side effects:
    reads the pool and the split.
    """
    raw = get_raw_rows(root)
    split, _ = base.get_split(root)
    explore = set(split.explore_doc_ids)
    ceremonial = get_ceremonial_docs(raw, keep_environmental=False)
    rng = random.Random(seed)
    picked: list[dict[str, Any]] = []
    for side, years, per, min_ids in (
        ("presidential", range(2009, 2026), 4, 2),
        ("corporate", range(2015, 2026), 6, 1),
    ):
        for year in years:
            pool = sorted(
                (
                    r
                    for r in raw.values()
                    if r["side"] == side
                    and r["doc_id"] in explore
                    and r["doc_id"] not in ceremonial
                    and len(r["keywords"]) >= min_ids
                    and get_year(r) == str(year)
                    and r["passage_id"] not in exclude
                ),
                key=lambda r: r["passage_id"],
            )
            rng.shuffle(pool)
            docs: set[str] = set()
            for r in pool:
                if r["doc_id"] in docs:
                    continue
                picked.append(r)
                docs.add(r["doc_id"])
                if sum(1 for p in picked if p["side"] == side and get_year(p) == str(year)) == per:
                    break
    rng.shuffle(picked)
    return [
        {
            "id": f"s{n:03d}",
            "passage_id": r["passage_id"],
            "source": r["side"],
            "year": get_year(r),
            "text": r["text"],
        }
        for n, r in enumerate(picked, start=1)
    ]


def run_analyst(args: argparse.Namespace) -> int:
    """E11: independent analyst passes (two lenses x two samples), run concurrently."""
    from label_exploration.advisor import ANALYST_LENSES, get_sample_prompt, run_structured
    from run_label_discovery import get_model_use

    started = base.get_now()
    root = base.get_research_root(args.research_root)
    samples = []
    used: set[str] = set()
    for seed in ANALYST_SEEDS:
        s = get_analyst_sample(root, seed, used)
        used |= {r["passage_id"] for r in s}
        samples.append((seed, s))
    client = base.get_openai_client(root)
    jobs = [
        (lens, i, seed, s)
        for lens in ANALYST_LENSES
        for i, (seed, s) in enumerate(samples, start=1)
    ]

    def one(
        job: tuple[str, int, int, list[dict[str, str]]],
    ) -> tuple[str, int, dict[str, Any] | None, list[dict[str, Any]]]:
        lens, i, _, s = job
        prompt = get_sample_prompt(
            ANALYST_LENSES[lens], [{k: r[k] for k in ("id", "source", "year", "text")} for r in s]
        )
        data, logs = run_structured(client, args.model, "analyst", prompt)
        return lens, i, data, logs

    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        results = list(pool.map(one, jobs))
    ok = True
    for (lens, i, data, logs), (_, _, seed, s) in zip(results, jobs, strict=True):
        out_dir = base._out(root, "e11_analysts", lens, f"sample{i}")
        sample_path, calls_path = out_dir / "sample.json", out_dir / "calls.jsonl.gz"
        set_json(
            sample_path,
            {
                "seed": seed,
                "rows": [{k: r[k] for k in ("id", "passage_id", "source", "year")} for r in s],
            },
        )
        set_jsonl(calls_path, logs)
        outputs = [
            base._digest("sample", sample_path, root, len(s)),
            base._digest("calls", calls_path, root, len(logs)),
        ]
        if data is not None:
            path = out_dir / "analysis.json"
            set_json(path, data)
            outputs.append(base._digest("analysis", path, root))
        else:
            ok = False
        settings = {
            "reasoning_effort": "high",
            "max_completion_tokens": 32000,
            "response_format": "json_schema strict",
        }
        _record(
            root,
            "E11",
            out_dir,
            inputs=[
                base._digest("split", root / base.EXPLORATION / "e0_reserve" / "split.json", root)
            ],
            outputs=outputs,
            config={"lens": lens, "sample": i, "model": args.model, **settings},
            seeds=[seed],
            models=[get_model_use("openai", args.model, settings, logs)],
            started_at=started,
        )
        logger.info("analyst %s sample %d: %s", lens, i, "valid" if data else "INVALID")
    return 0 if ok else 1


def run_advise(args: argparse.Namespace) -> int:
    """E11: one phase of the recommendation round (advisors, adversaries or consensus)."""
    from label_exploration.advisor import ADVERSARY_LENSES, ADVISOR_LENSES, run_structured
    from run_label_discovery import get_model_use

    started = base.get_now()
    root = base.get_research_root(args.research_root)
    out_root = base._out(root, "e11_advice")
    brief_path = out_root / "brief.md"
    if args.brief:
        set_text(brief_path, Path(args.brief).read_text(encoding="utf-8"))
    brief = brief_path.read_text(encoding="utf-8")
    client = base.get_openai_client(root)
    inputs = [base._digest("brief", brief_path, root)]
    if args.phase == "advisors":
        jobs = [
            (
                name,
                "advisor",
                f"{lens}\n\nFactual results:\n\n{brief}\n\nGive your recommendations.",
            )
            for name, lens in ADVISOR_LENSES.items()
        ]
    else:
        advisors = {
            p.parent.name: json.loads(p.read_text(encoding="utf-8"))
            for p in sorted((out_root / "advisors").glob("*/output.json"))
        }
        inputs += [
            base._digest("advisor", p, root)
            for p in sorted((out_root / "advisors").glob("*/output.json"))
        ]
        recs_path = out_root / "claude_recommendations.md"
        if args.claude_recs:
            set_text(recs_path, Path(args.claude_recs).read_text(encoding="utf-8"))
        recs = recs_path.read_text(encoding="utf-8")
        inputs.append(base._digest("claude_recommendations", recs_path, root))
        context = (
            f"Factual results:\n\n{brief}\n\n"
            "GPT advisors' recommendations (independent of Claude):\n\n"
            f"{json.dumps(advisors, indent=1)}\n\nClaude's recommendations:\n\n{recs}"
        )
        if args.phase == "adversaries":
            jobs = [
                (
                    name,
                    "adversary",
                    f"{lens}\n\nAssume the recommendations below are wrong and prove it; "
                    f"steelman the opposite; say what survives.\n\n{context}",
                )
                for name, lens in ADVERSARY_LENSES.items()
            ]
        else:
            adversaries = {
                p.parent.name: json.loads(p.read_text(encoding="utf-8"))
                for p in sorted((out_root / "adversaries").glob("*/output.json"))
            }
            inputs += [
                base._digest("adversary", p, root)
                for p in sorted((out_root / "adversaries").glob("*/output.json"))
            ]
            jobs = [
                (
                    "consensus",
                    "consensus",
                    f"Weigh every objection and state what survives, marking which "
                    "recommendations come from Claude, from GPT, or both.\n\n"
                    f"{context}\n\nAdversarial passes:\n\n"
                    f"{json.dumps(adversaries, indent=1)}",
                )
            ]

    def one(job: tuple[str, str, str]) -> tuple[str, dict[str, Any] | None, list[dict[str, Any]]]:
        name, kind, prompt = job
        data, logs = run_structured(client, args.model, kind, prompt)
        return name, data, logs

    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        results = list(pool.map(one, jobs))
    ok = True
    for name, data, logs in results:
        out_dir = base._out(root, "e11_advice", args.phase, name)
        calls_path = out_dir / "calls.jsonl.gz"
        set_jsonl(calls_path, logs)
        outputs = [base._digest("calls", calls_path, root, len(logs))]
        if data is not None:
            path = out_dir / "output.json"
            set_json(path, data)
            outputs.append(base._digest("output", path, root))
        else:
            ok = False
        settings = {
            "reasoning_effort": "high",
            "max_completion_tokens": 32000,
            "response_format": "json_schema strict",
        }
        _record(
            root,
            "E11",
            out_dir,
            inputs=inputs,
            outputs=outputs,
            config={"phase": args.phase, "pass": name, "model": args.model, **settings},
            seeds=[],
            models=[get_model_use("openai", args.model, settings, logs)],
            started_at=started,
        )
        logger.info("advise %s %s: %s", args.phase, name, "valid" if data else "INVALID")
    return 0 if ok else 1


def get_arg_parser() -> argparse.ArgumentParser:
    """Build the CLI parser. Pure."""
    parser = argparse.ArgumentParser(description="Cross-source exploration (E7 to E11).")
    parser.add_argument("--research-root", default=None, help="REAP-research checkout.")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("ceremonial", help="E7: ceremonial rule.").set_defaults(func=run_ceremonial)
    for name, func, help_ in (
        ("bridge", run_bridge, "E8: transformations."),
        ("temporal", run_temporal, "E9: change over time."),
        ("rewrite-score", run_rewrite_score, "E10: score rewrites."),
    ):
        p = sub.add_parser(name, help=help_)
        p.add_argument(
            "--encoders", nargs="*", choices=ENCODERS, help="Default: MPNet, E5-large, OpenAI."
        )
        p.set_defaults(func=func)
    rw = sub.add_parser("rewrite", help="E10: GPT rewrites.")
    rw.add_argument(
        "--mode",
        required=True,
        choices=["neutral", "presidential", "corporate"],
        help="Rewrite mode.",
    )
    rw.add_argument("--model", default="gpt-6.1-terra", help="Rewriting model.")
    rw.add_argument("--max-workers", type=int, default=12, help="Concurrent calls.")
    rw.set_defaults(func=run_rewrite)
    an = sub.add_parser("analyst", help="E11: analyst passes.")
    an.add_argument("--model", default="gpt-6.1-sol", help="Analyst model.")
    an.set_defaults(func=run_analyst)
    ad = sub.add_parser("advise", help="E11: recommendation round.")
    ad.add_argument(
        "--phase", required=True, choices=["advisors", "adversaries", "consensus"], help="Phase."
    )
    ad.add_argument(
        "--brief", default=None, help="Factual brief (Markdown); copied into the results."
    )
    ad.add_argument("--claude-recs", default=None, help="Claude's recommendations (Markdown).")
    ad.add_argument("--model", default="gpt-6.1-sol", help="Model.")
    ad.set_defaults(func=run_advise)
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point. Side effects: per subcommand."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    )
    args = get_arg_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
