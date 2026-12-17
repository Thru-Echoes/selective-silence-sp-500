"""Driver for label exploration in the presidential and corporate case study (E0 to E5).

Each subcommand runs one step and writes its artifacts plus a ``bundle.json``
record file under ``<research root>/results/corporate_presidential/label_exploration/``.
Plan: ``docs/2026-11-18-label-exploration-plan.md``.

- ``reserve``        E0  seal half of the pool's documents as a reserve
- ``sets``           E1  build the discovery, wide and first Claude passage sets
- ``embed``          E2  embed a passage set with one or more encoders (cached
                         outside the repository)
- ``structure``      E2  clusterings, agreement, neighbourhoods, separability,
                         relevance transfer (no model call)
- ``edge-set``       E1  pick the edge-case set for the second Claude pass
- ``reason``         E3  blind reasoner passes (OpenAI)
- ``claude-export``  E4  write a blind view of a set for an inline Claude pass
- ``claude-ingest``  E4  validate and record an inline Claude category system
- ``align``          E5  one alignment call over every category system
- ``compare``        E5  agreement between all partitions; direction separability
- ``findings``       E6  validate the findings file and render FINDINGS.md

The research root resolves fail-closed, as in ``run_label_discovery.py``.
OpenAI steps read ``OPENAI_API_KEY`` from the environment or the research
root's ``.env``; the key is never printed or recorded.
"""

from __future__ import annotations

import argparse
import csv
import io
import itertools
import json
import logging
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from label_discovery.files import get_jsonl, set_json, set_jsonl, set_text  # noqa: E402
from label_discovery.records import FileDigest, ModelUse, get_file_digest  # noqa: E402
from label_exploration.schemas import (  # noqa: E402
    CacheFile,
    CategorySystem,
    EmbeddingRef,
    ExplorationPassage,
    Partition,
    PassageSet,
    ReserveSplit,
)

logger = logging.getLogger("run_label_exploration")

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = "scripts/run_label_exploration.py"
DISCOVERY = Path("results") / "corporate_presidential" / "label_discovery"
EXPLORATION = Path("results") / "corporate_presidential" / "label_exploration"

WIDE_SEED = 20261120
C1_SEED = 20261121
C2_SEED = 20261122
KMEANS_SEEDS = list(range(20261120, 20261130))
REASON_SEED_BASE = 20261130
CLAUDE_BLIND_SEEDS = {"claude_c1": 20261141, "claude_c2": 20261142}
K_GRID = [5, 10, 15, 20, 27]
N_PRESIDENTIAL_NEAR_MISS = 2000
C1_PER_STRATUM = {"obama": 15, "trump_1": 15, "biden": 15, "trump_2": 15, "corporate": 60}
EDGE_PER_KIND = 24
NEIGHBOURS = 10
RELEVANCE_K = 15
REASON_LENSES = ["taxonomy", "topic_direction", "edge_cases", "minimal"]
HALVES = ["A", "B"]
# D4 plurality-group pairs a merged category would join, plus two cross-source pairs.
SEPARABILITY_PAIRS = [
    ("G13", "G14"),
    ("G13", "G15"),
    ("G14", "G15"),
    ("G16", "G17"),
    ("G01", "G02"),
    ("G01", "G08"),
    ("G08", "G09"),
    ("G04", "G13"),
    ("G07", "G10"),
]


# --- shared helpers ---------------------------------------------------------


def get_research_root(explicit: str | None) -> Path:
    """Resolve the research root fail-closed (same rule as the discovery driver)."""
    from run_label_discovery import get_research_root as resolve

    return resolve(explicit)


def get_now() -> datetime:
    """Current UTC time. Side effects: reads the clock."""
    return datetime.now(timezone.utc)


def _digest(role: str, path: Path, root: Path, n_rows: int | None = None) -> FileDigest:
    return get_file_digest(role, path, path.relative_to(root).as_posix(), n_rows)


def _out(root: Path, *parts: str) -> Path:
    path = root / EXPLORATION.joinpath(*parts)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _record(root: Path, step: str, out_dir: Path, **kwargs: Any) -> None:
    from label_exploration.records import set_exploration_record

    set_exploration_record(
        repo_root=REPO_ROOT,
        step=step,
        run_id=out_dir.relative_to(root).as_posix(),
        script=SCRIPT,
        out_dir=out_dir,
        **kwargs,
    )


def get_pool(root: Path) -> tuple[list[ExplorationPassage], list[ExplorationPassage], list[Path]]:
    """Keyword-kept and near-miss pool passages. Side effects: reads the D0 pool files."""
    from label_exploration.passages import get_passage_from_row

    pool_dir = root / DISCOVERY / "d0_passage_pool"
    kept_path, near_path = pool_dir / "pool.jsonl.gz", pool_dir / "excluded_neighbours.jsonl.gz"
    kept = [get_passage_from_row(r, True) for r in get_jsonl(kept_path)]
    near = [get_passage_from_row(r, False) for r in get_jsonl(near_path)]
    return kept, near, [kept_path, near_path]


def get_sample_rows(root: Path) -> tuple[list[dict[str, Any]], Path]:
    """The D1 discovery sample rows. Side effects: reads the file."""
    path = root / DISCOVERY / "d1_discovery_sample" / "sample_passages.jsonl"
    return get_jsonl(path), path


def get_split(root: Path) -> tuple[ReserveSplit, Path]:
    """The E0 reserve split. Side effects: reads it. Raises ``FileNotFoundError`` before E0."""
    path = root / EXPLORATION / "e0_reserve" / "split.json"
    return ReserveSplit.model_validate_json(path.read_text(encoding="utf-8")), path


def get_all_passages(root: Path) -> dict[str, ExplorationPassage]:
    """Every pool passage (kept and near-miss) by id. Side effects: reads the pool."""
    kept, near, _ = get_pool(root)
    return {p.passage_id: p for p in kept + near}


def set_passage_set(path: Path, pset: PassageSet) -> None:
    """Write a set as ids plus text hashes (texts stay in the pool). Side effects: writes."""
    set_json(
        path,
        {
            "set_id": pset.set_id,
            "description": pset.description,
            "seed": pset.seed,
            "passages": [
                {"passage_id": p.passage_id, "text_sha256": p.text_sha256} for p in pset.passages
            ],
        },
    )


def get_passage_set(
    root: Path, set_id: str, by_id: dict[str, ExplorationPassage]
) -> tuple[PassageSet, Path]:
    """Rebuild a set from its id file and the pool, checking every text hash.

    Side effects: reads the set file. Raises ``ValueError`` on a hash mismatch.
    """
    path = root / EXPLORATION / "e1_sets" / f"{set_id}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    passages = []
    for item in data["passages"]:
        p = by_id[item["passage_id"]]
        if p.text_sha256 != item["text_sha256"]:
            raise ValueError(f"{p.passage_id}: text changed since the set was drawn")
        passages.append(p)
    return (
        PassageSet(
            set_id=data["set_id"],
            description=data["description"],
            passages=passages,
            seed=data["seed"],
        ),
        path,
    )


def get_openai_client(root: Path) -> Any:
    """An OpenAI client using the research root's key. Side effects: reads the key."""
    import openai
    from run_label_discovery import get_openai_key

    return openai.OpenAI(api_key=get_openai_key(root), max_retries=4, timeout=1800)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> int:
    buffer = io.StringIO()
    if rows:
        writer = csv.DictWriter(buffer, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    set_text(path, buffer.getvalue())
    return len(rows)


# --- E0 / E1 ----------------------------------------------------------------


def run_reserve(args: argparse.Namespace) -> int:
    """E0: split the pool's documents into explore and reserve. Side effects: writes files."""
    from label_exploration.passages import get_reserve_split

    started = get_now()
    root = get_research_root(args.research_root)
    kept, near, pool_paths = get_pool(root)
    rows, sample_path = get_sample_rows(root)
    discovery_docs = {r["passage"]["doc_id"] for r in rows}
    split = get_reserve_split(kept + near, discovery_docs, reserve_fraction=0.5)
    out_dir = _out(root, "e0_reserve")
    path = out_dir / "split.json"
    set_json(path, split.model_dump(mode="json"))
    _record(
        root,
        "E0",
        out_dir,
        inputs=[_digest("pool", p, root) for p in pool_paths]
        + [_digest("sample", sample_path, root)],
        outputs=[_digest("split", path, root, len(split.reserve_doc_ids))],
        config={
            "rule_id": split.rule_id,
            "salt": split.salt,
            "reserve_fraction": 0.5,
            "unit": "document",
        },
        seeds=[],
        models=[],
        started_at=started,
    )
    logger.info(
        "reserve: %d explore, %d reserve documents (%d forced to explore)",
        len(split.explore_doc_ids),
        len(split.reserve_doc_ids),
        len(split.forced_explore_doc_ids),
    )
    return 0


def run_sets(args: argparse.Namespace) -> int:
    """E1: the discovery, wide and first Claude sets. Side effects: writes files."""
    from label_exploration.passages import (
        check_explore_only,
        get_discovery_set,
        get_stratified_set,
        get_wide_set,
    )

    started = get_now()
    root = get_research_root(args.research_root)
    split, split_path = get_split(root)
    kept, near, pool_paths = get_pool(root)
    rows, sample_path = get_sample_rows(root)
    discovery = get_discovery_set(rows)
    check_explore_only(discovery.passages, split)
    wide = get_wide_set(kept, near, split, N_PRESIDENTIAL_NEAR_MISS, WIDE_SEED)
    c1 = get_stratified_set(
        "claude_c1",
        kept,
        C1_PER_STRATUM,
        C1_SEED,
        {p.passage_id for p in discovery.passages},
        split,
        "Fresh keyword-kept explore passages for the holistic inline Claude pass: 15 per "
        "administration and 60 corporate, one per document, not in the discovery sample "
        f"(seed {C1_SEED}).",
    )
    out_dir = _out(root, "e1_sets")
    outputs = []
    for pset in (discovery, wide, c1):
        path = out_dir / f"{pset.set_id}.json"
        set_passage_set(path, pset)
        outputs.append(_digest(pset.set_id, path, root, len(pset.passages)))
    _record(
        root,
        "E1",
        out_dir,
        inputs=[_digest("split", split_path, root), _digest("sample", sample_path, root)]
        + [_digest("pool", p, root) for p in pool_paths],
        outputs=outputs,
        config={
            "n_presidential_near_miss": N_PRESIDENTIAL_NEAR_MISS,
            "claude_c1_per_stratum": C1_PER_STRATUM,
        },
        seeds=[WIDE_SEED, C1_SEED],
        models=[],
        started_at=started,
    )
    logger.info(
        "sets: discovery %d, wide %d, claude_c1 %d",
        len(discovery.passages),
        len(wide.passages),
        len(c1.passages),
    )
    return 0


# --- E2 embeddings ----------------------------------------------------------


def get_embedding(
    root: Path, set_id: str, encoder_id: str
) -> tuple[list[str], np.ndarray, EmbeddingRef, Path]:
    """Load a cached embedding through its committed reference. Side effects: reads files."""
    from label_exploration.embed import get_cache_root, get_cached_matrix

    ref_path = root / EXPLORATION / "e2_embeddings" / set_id / encoder_id / "ref.json"
    ref = EmbeddingRef.model_validate_json(ref_path.read_text(encoding="utf-8"))
    ids, matrix = get_cached_matrix(get_cache_root() / ref.cache_path, ref.sha256)
    return ids, matrix, ref, ref_path


def run_embed(args: argparse.Namespace) -> int:
    """E2: embed one passage set with the chosen encoders. Side effects: models, API, files."""
    from label_exploration.embed import ENCODERS, get_cache_root, get_embeddings, set_cached_matrix

    root = get_research_root(args.research_root)
    by_id = get_all_passages(root)
    pset, set_path = get_passage_set(root, args.set, by_id)
    split, _ = get_split(root)
    from label_exploration.passages import check_explore_only

    check_explore_only(pset.passages, split)
    ids = [p.passage_id for p in pset.passages]
    texts = [p.text for p in pset.passages]
    for encoder_id in args.encoders or list(ENCODERS):
        started = get_now()
        spec = ENCODERS[encoder_id]
        client = get_openai_client(root) if spec.kind == "openai" else None
        matrix, n_trunc, device, usage = get_embeddings(spec, texts, WIDE_SEED, client)
        rel = f"{pset.set_id}/{encoder_id}.npz"
        sha = set_cached_matrix(get_cache_root() / rel, ids, matrix)
        ref = EmbeddingRef(
            set_id=pset.set_id,
            encoder_id=encoder_id,
            cache_path=rel,
            sha256=sha,
            n_passages=len(ids),
            dim=int(matrix.shape[1]),
            n_truncated=n_trunc,
            device=device,
        )
        out_dir = _out(root, "e2_embeddings", pset.set_id, encoder_id)
        ref_path = out_dir / "ref.json"
        set_json(ref_path, ref.model_dump(mode="json"))
        models = []
        if spec.kind == "openai":
            models.append(
                ModelUse(
                    provider="openai",
                    requested_model=spec.model_name,
                    reported_models=[spec.model_name],
                    settings=json.loads(json.dumps(spec.settings)),
                    n_calls=usage["n_calls"],
                    prompt_tokens=usage["prompt_tokens"],
                    completion_tokens=0,
                    reasoning_tokens=0,
                )
            )
        _record(
            root,
            "E2",
            out_dir,
            inputs=[_digest("passage_set", set_path, root, len(ids))],
            outputs=[_digest("embedding_ref", ref_path, root)],
            cache_outputs=[CacheFile(role="embedding", path=rel, sha256=sha)],
            config={"encoder": spec.model_dump(mode="json"), "normalised": True},
            seeds=[WIDE_SEED] if spec.kind == "tfidf" else [],
            models=models,
            started_at=started,
        )
        logger.info("embed %s/%s: %s, %d truncated", pset.set_id, encoder_id, matrix.shape, n_trunc)
    return 0


# --- E2 structure -----------------------------------------------------------


def get_discovery_references(root: Path) -> tuple[list[Partition], dict[str, Any], list[Path]]:
    """Reference partitions plus the inputs they came from. Side effects: reads artifacts."""
    from label_discovery.crosswalk import ConceptGroup
    from label_discovery.review import get_category_groups
    from label_exploration.passages import get_discovery_set
    from label_exploration.references import (
        RELEVANCE_PASSES,
        get_plurality_groups,
        get_reference_partitions,
        get_relevance,
    )
    from run_label_discovery import get_all_codebooks

    rows, sample_path = get_sample_rows(root)
    discovery = get_discovery_set(rows)
    codes, code_paths = {}, []
    for pass_id in RELEVANCE_PASSES:
        path = root / DISCOVERY / "d2_open_coding" / pass_id / "codes.jsonl"
        codes[pass_id] = {r["passage_id"]: r for r in get_jsonl(path)}
        code_paths.append(path)
    align_path = root / DISCOVERY / "d4_crosswalk" / "alignment.json"
    alignment = json.loads(align_path.read_text(encoding="utf-8"))
    groups = [ConceptGroup.model_validate(g) for g in alignment["groups"]]
    books = get_all_codebooks(root)
    if [b.codebook_id for b in books] != alignment["codebooks"]:
        raise RuntimeError("codebooks on disk differ from the aligned ones")
    cats = get_category_groups(groups)
    plurality = get_plurality_groups(books, cats)
    refs = get_reference_partitions(discovery, get_relevance(codes), plurality)
    votes: dict[str, Counter[str]] = {}
    from label_discovery.codebooks import OTHER

    for book in books:
        for pid, cat in book.assignments.items():
            votes.setdefault(pid, Counter())[
                OTHER if cat == OTHER else cats[(book.codebook_id, cat)]
            ] += 1
    contest = {pid: 1 - c.most_common(1)[0][1] / sum(c.values()) for pid, c in votes.items()}
    extra = {"discovery": discovery, "rows": rows, "contest": contest}
    return refs, extra, [sample_path, *code_paths, align_path]


def run_structure(args: argparse.Namespace) -> int:
    """E2: structure of every embedded encoder on the discovery set, and relevance transfer
    to the wide set. No model call. Side effects: reads caches; writes files.
    """
    from label_exploration.embed import ENCODERS
    from label_exploration.structure import (
        get_agreement,
        get_cross_source_profiles,
        get_kmeans_partitions,
        get_loo_relevance_predictions,
        get_neighbour_index,
        get_neighbour_profiles,
        get_relevance_scores,
        get_separability,
        get_ward_partitions,
    )

    started = get_now()
    root = get_research_root(args.research_root)
    refs, extra, ref_paths = get_discovery_references(root)
    ref_by_id = {r.partition_id: r for r in refs}
    discovery: PassageSet = extra["discovery"]
    sides = {p.passage_id: p.side for p in discovery.passages}
    relevance = ref_by_id["ref/relevance"].labels
    plurality = ref_by_id["ref/d4_plurality"].labels
    admin = ref_by_id["ref/administration"].labels
    kept_ids = {p.passage_id for p in discovery.passages if p.keyword_kept}
    encoders = args.encoders or list(ENCODERS)

    partitions: list[Partition] = []
    agreements, seed_rows, neighbour_rows, sep_rows, rel_rows = [], [], [], [], []
    xsource_rows: list[dict[str, Any]] = []
    cache_inputs, ref_inputs = [], []
    by_encoder: dict[str, list[Partition]] = {}
    wide_scores: dict[str, dict[str, float]] = {}
    wide_profiles: dict[str, dict[str, tuple[float, float]]] = {}
    all_p: dict[str, ExplorationPassage] = {}
    for enc in encoders:
        ids, matrix, ref, ref_path = get_embedding(root, "discovery", enc)
        cache_inputs.append(
            CacheFile(role=f"embedding:{enc}", path=ref.cache_path, sha256=ref.sha256)
        )
        ref_inputs.append(_digest(f"embedding_ref:{enc}", ref_path, root))
        parts = get_kmeans_partitions(enc, "discovery", ids, matrix, K_GRID, KMEANS_SEEDS)
        parts += get_ward_partitions(enc, "discovery", ids, matrix, K_GRID)
        partitions += parts
        by_encoder[enc] = parts
        for part in parts:
            for r in refs:
                agreements.append(
                    {
                        **get_agreement(part, r).model_dump(),
                        "encoder": enc,
                        "method": part.params["method"],
                        "k": part.params["k"],
                    }
                )
        for k in K_GRID:
            km = [p for p in parts if p.params["method"] == "kmeans" and p.params["k"] == k]
            aris = [get_agreement(a, b).ari for a, b in itertools.combinations(km, 2)]
            seed_rows.append(
                {
                    "encoder": enc,
                    "k": k,
                    "mean_ari_between_seeds": round(mean(aris), 4),
                    "min": min(aris),
                    "max": max(aris),
                }
            )
        nbrs = get_neighbour_index(matrix, NEIGHBOURS)
        kept_plural = {i: g for i, g in plurality.items() if i in kept_ids}
        for prof in get_neighbour_profiles(enc, ids, nbrs, kept_plural, sides, "d4_plurality"):
            neighbour_rows.append(prof.model_dump())
        for prof in get_neighbour_profiles(enc, ids, nbrs, admin, sides, "administration"):
            neighbour_rows.append(prof.model_dump())
        row_of = {pid: n for n, pid in enumerate(ids)}
        relevant_ids = [i for i in ids if relevance[i] == "relevant"]
        pairs: list[tuple[str, dict[str, str], str, str]] = [
            ("d4_groups", plurality, a, b) for a, b in SEPARABILITY_PAIRS
        ]
        pairs.append(
            (
                "source_among_relevant",
                {i: sides[i] for i in relevant_ids},
                "presidential",
                "corporate",
            )
        )
        pairs.append(("relevance", relevance, "relevant", "off_topic"))
        for comparison, labels, a, b in pairs:
            chosen = [
                i
                for i in ids
                if labels.get(i) in (a, b) and (i in kept_ids or comparison == "relevance")
            ]
            try:
                sep = get_separability(
                    enc,
                    matrix[[row_of[i] for i in chosen]],
                    [labels[i] for i in chosen],
                    a,
                    b,
                    k=5,
                    n_perm=1000,
                    seed=WIDE_SEED,
                )
            except ValueError as exc:
                logger.warning("%s %s vs %s skipped: %s", enc, a, b, exc)
                continue
            sep_rows.append({"comparison": comparison, **sep.model_dump()})
        kept_groups = {i: g for i, g in plurality.items() if i in kept_ids}
        for prof in get_cross_source_profiles(
            enc, "ref/d4_plurality", ids, matrix, kept_groups, sides, 5
        ):
            xsource_rows.append(prof.model_dump())
        # Relevance is learned within each source: relevance base rates differ by
        # source and embeddings separate sources almost perfectly, so a pooled vote
        # would partly predict the source instead of the content.
        rel_vec = np.asarray([relevance[i] == "relevant" for i in ids], dtype=float)
        side_rows = {
            side: np.asarray([n for n, i in enumerate(ids) if sides[i] == side])
            for side in ("presidential", "corporate")
        }
        for side, rows_s in side_rows.items():
            pred = get_loo_relevance_predictions(matrix[rows_s], rel_vec[rows_s], RELEVANCE_K)
            rel_rows.append(
                {
                    "encoder": enc,
                    "set": "discovery",
                    "stratum": side,
                    "keyword_kept": "all",
                    "n": len(rows_s),
                    "labeled_relevant": int(rel_vec[rows_s].sum()),
                    "predicted_relevant": int(pred.sum()),
                    "loo_accuracy": round(float(np.mean(pred == rel_vec[rows_s].astype(bool))), 4),
                }
            )
        if ENCODERS[enc].kind == "tfidf":
            continue  # TF-IDF is fit per set, so its discovery and wide spaces differ
        try:
            w_ids, w_matrix, w_ref, w_ref_path = get_embedding(root, "wide", enc)
        except FileNotFoundError:
            continue
        cache_inputs.append(
            CacheFile(role=f"embedding:wide:{enc}", path=w_ref.cache_path, sha256=w_ref.sha256)
        )
        ref_inputs.append(_digest(f"embedding_ref:wide:{enc}", w_ref_path, root))
        all_p = all_p or get_all_passages(root)
        w_side = [all_p[i].side for i in w_ids]
        wide_scores[enc] = {}
        for side, rows_s in side_rows.items():
            w_rows = [n for n, s_ in enumerate(w_side) if s_ == side]
            scores = get_relevance_scores(
                matrix[rows_s], rel_vec[rows_s], w_matrix[w_rows], RELEVANCE_K
            )
            for n, sc in zip(w_rows, scores, strict=True):
                wide_scores[enc][w_ids[n]] = round(float(sc), 4)
        w_nbrs = get_neighbour_index(w_matrix, NEIGHBOURS)
        sims = w_matrix @ w_matrix.T
        prof = {}
        for r, pid in enumerate(w_ids):
            other = sum(w_side[j] != w_side[r] for j in w_nbrs[r]) / NEIGHBOURS
            iso = 1 - float(np.mean(sims[r, w_nbrs[r]]))
            prof[pid] = (other, iso)
        wide_profiles[enc] = prof
        for key, group in itertools.groupby(
            sorted(w_ids, key=lambda i: (_stratum(all_p[i]), all_p[i].keyword_kept)),
            key=lambda i: (_stratum(all_p[i]), all_p[i].keyword_kept),
        ):
            members = list(group)
            rel_rows.append(
                {
                    "encoder": enc,
                    "set": "wide",
                    "stratum": key[0],
                    "keyword_kept": key[1],
                    "n": len(members),
                    "labeled_relevant": "",
                    "predicted_relevant": sum(wide_scores[enc][i] > 0.5 for i in members),
                    "loo_accuracy": "",
                }
            )

    cross_rows = []
    for e1, e2 in itertools.combinations(encoders, 2):
        for k in K_GRID:
            a = [p for p in by_encoder[e1] if p.params["method"] == "kmeans" and p.params["k"] == k]
            b = [p for p in by_encoder[e2] if p.params["method"] == "kmeans" and p.params["k"] == k]
            aris = [get_agreement(x, y).ari for x in a for y in b]
            cross_rows.append(
                {"encoder_a": e1, "encoder_b": e2, "k": k, "mean_ari": round(mean(aris), 4)}
            )

    summary_rows = []
    keyf = lambda r: (r["encoder"], r["method"], r["k"], r["b"])  # noqa: E731
    for key, group in itertools.groupby(sorted(agreements, key=keyf), key=keyf):
        g = list(group)
        summary_rows.append(
            {
                "encoder": key[0],
                "method": key[1],
                "k": key[2],
                "reference": key[3],
                "n_partitions": len(g),
                "mean_ari": round(mean(r["ari"] for r in g), 4),
                "min_ari": min(r["ari"] for r in g),
                "max_ari": max(r["ari"] for r in g),
                "mean_ami": round(mean(r["ami"] for r in g), 4),
            }
        )

    out_dir = _out(root, "e2_structure")
    files = {
        "partitions": (
            out_dir / "partitions.jsonl.gz",
            set_jsonl(out_dir / "partitions.jsonl.gz", (p.model_dump() for p in partitions)),
        ),
        "agreement_summary": (
            out_dir / "agreement_summary.csv",
            _write_csv(out_dir / "agreement_summary.csv", summary_rows),
        ),
        "seed_stability": (
            out_dir / "seed_stability.csv",
            _write_csv(out_dir / "seed_stability.csv", seed_rows),
        ),
        "cross_encoder": (
            out_dir / "cross_encoder.csv",
            _write_csv(out_dir / "cross_encoder.csv", cross_rows),
        ),
        "neighbours": (
            out_dir / "neighbours.csv",
            _write_csv(out_dir / "neighbours.csv", neighbour_rows),
        ),
        "separability": (
            out_dir / "separability.csv",
            _write_csv(out_dir / "separability.csv", sep_rows),
        ),
        "relevance": (out_dir / "relevance.csv", _write_csv(out_dir / "relevance.csv", rel_rows)),
        "cross_source": (
            out_dir / "cross_source.csv",
            _write_csv(out_dir / "cross_source.csv", xsource_rows),
        ),
    }
    if wide_scores:
        rows = []
        for pid in sorted(next(iter(wide_scores.values()))):
            rows.append(
                {
                    "passage_id": pid,
                    "relevance": {e: s[pid] for e, s in wide_scores.items()},
                    "other_source_share": {e: wide_profiles[e][pid][0] for e in wide_profiles},
                    "isolation": {e: round(wide_profiles[e][pid][1], 4) for e in wide_profiles},
                }
            )
        path = out_dir / "wide_scores.jsonl.gz"
        files["wide_scores"] = (path, set_jsonl(path, rows))
    _record(
        root,
        "E2",
        out_dir,
        inputs=[_digest("reference", p, root) for p in ref_paths] + ref_inputs,
        cache_inputs=cache_inputs,
        outputs=[_digest(role, path, root, n) for role, (path, n) in files.items()],
        config={
            "encoders": encoders,
            "k_grid": K_GRID,
            "neighbours": NEIGHBOURS,
            "relevance_k": RELEVANCE_K,
            "separability_pairs": [list(p) for p in SEPARABILITY_PAIRS],
            "separability": {"k": 5, "n_perm": 1000},
        },
        seeds=KMEANS_SEEDS,
        models=[],
        started_at=started,
    )
    logger.info("structure: %d partitions over %d encoders", len(partitions), len(encoders))
    return 0


def _stratum(p: ExplorationPassage) -> str:
    return p.stratum if p.side == "presidential" else "corporate"


def run_edge_set(args: argparse.Namespace) -> int:
    """E1: the edge-case set for the second Claude pass, from E2 scores. Side effects: writes."""
    from label_exploration.edges import EDGE_KINDS, get_edge_selection

    started = get_now()
    root = get_research_root(args.research_root)
    split, split_path = get_split(root)
    by_id = get_all_passages(root)
    wide, wide_path = get_passage_set(root, "wide", by_id)
    c1, c1_path = get_passage_set(root, "claude_c1", by_id)
    _, extra, ref_paths = get_discovery_references(root)
    scores_path = root / EXPLORATION / "e2_structure" / "wide_scores.jsonl.gz"
    rows = get_jsonl(scores_path)
    relevance = {r["passage_id"]: mean(r["relevance"].values()) for r in rows}
    other = {r["passage_id"]: mean(r["other_source_share"].values()) for r in rows}
    iso = {r["passage_id"]: mean(r["isolation"].values()) for r in rows}
    discovery_ids = {p.passage_id for p in extra["discovery"].passages}
    inline_ids = {r["passage"]["passage_id"] for r in extra["rows"] if r["in_inline_subset"]}
    used = {p.passage_id for p in c1.passages} | discovery_ids
    w = [p for p in wide.passages if p.passage_id not in used]
    contested = sorted(i for i in discovery_ids if i not in inline_ids and by_id[i].keyword_kept)
    doc_of = {i: p.doc_id for i, p in by_id.items()}
    selection = get_edge_selection(
        per_kind=EDGE_PER_KIND,
        seed=C2_SEED,
        doc_of=doc_of,
        side_of={i: p.side for i, p in by_id.items()},
        near_miss_ids=[p.passage_id for p in w if not p.keyword_kept],
        kept_presidential_ids=[
            p.passage_id for p in w if p.keyword_kept and p.side == "presidential"
        ],
        kept_ids=[p.passage_id for p in w if p.keyword_kept],
        relevance_score=relevance,
        contested_ids=contested,
        contest_score=extra["contest"],
        other_source_share=other,
        isolation=iso,
    )
    ordered = [pid for kind in EDGE_KINDS for pid in selection[kind]]
    from label_exploration.passages import check_explore_only, get_set_from_ids

    pset = get_set_from_ids(
        "claude_c2",
        ordered,
        by_id,
        f"Edge cases for the second inline Claude pass: {EDGE_PER_KIND} each of "
        f"{', '.join(EDGE_KINDS)} (rules in label_exploration.edges; ties by seed {C2_SEED}).",
        C2_SEED,
    )
    check_explore_only(pset.passages, split)
    out_dir = _out(root, "e1_sets")
    set_path = out_dir / "claude_c2.json"
    set_passage_set(set_path, pset)
    kinds_path = out_dir / "claude_c2_kinds.json"
    set_json(kinds_path, selection)
    _record(
        root,
        "E1",
        _out(root, "e1_sets", "claude_c2"),
        inputs=[
            _digest("split", split_path, root),
            _digest("wide", wide_path, root),
            _digest("claude_c1", c1_path, root),
            _digest("wide_scores", scores_path, root),
        ]
        + [_digest("reference", p, root) for p in ref_paths],
        outputs=[
            _digest("claude_c2", set_path, root, len(ordered)),
            _digest("kinds", kinds_path, root),
        ],
        config={"per_kind": EDGE_PER_KIND, "kinds": list(EDGE_KINDS)},
        seeds=[C2_SEED],
        models=[],
        started_at=started,
    )
    logger.info("edge set: %d passages", len(ordered))
    return 0


# --- E3 / E4 category systems -----------------------------------------------


def _run_one_reason(root: Path, lens: str, half: str, index: int, model: str, effort: str) -> bool:
    from label_exploration.passages import get_blind_view
    from label_exploration.reasoner import SYSTEM_PROMPT, get_reasoner_prompt, run_reasoner_pass
    from run_label_discovery import get_model_use

    started = get_now()
    rows, sample_path = get_sample_rows(root)
    from label_exploration.passages import get_discovery_set

    discovery = get_discovery_set(rows)
    half_of = {r["passage"]["passage_id"]: r["half"] for r in rows}
    passages = [p for p in discovery.passages if half_of[p.passage_id] == half]
    seed = REASON_SEED_BASE + index
    blind_rows, blind_map = get_blind_view(passages, seed)
    system_id = f"sol_{lens}/{half}"
    settings = {
        "max_completion_tokens": 64000,
        "reasoning_effort": effort,
        "response_format": "json_schema strict",
    }
    system, logs = run_reasoner_pass(
        get_openai_client(root),
        model,
        effort,
        64000,
        lens,
        blind_rows,
        blind_map,
        system_id,
        f"discovery_{half}",
    )
    out_dir = _out(root, "e3_reasoners", lens, half)
    calls_path = out_dir / "calls.jsonl.gz"
    set_jsonl(calls_path, logs)
    prompt_path = out_dir / "prompt.json"
    import hashlib

    set_json(
        prompt_path,
        {
            "lens": lens,
            "half": half,
            "seed": seed,
            "blind_map": blind_map,
            "system_prompt": SYSTEM_PROMPT,
            "user_prompt_sha256": hashlib.sha256(
                get_reasoner_prompt(lens, blind_rows).encode()
            ).hexdigest(),
        },
    )
    outputs = [_digest("calls", calls_path, root, len(logs)), _digest("prompt", prompt_path, root)]
    if system is not None:
        sys_path = out_dir / "system.json"
        set_json(sys_path, system.model_dump(mode="json"))
        outputs.append(_digest("system", sys_path, root, len(system.labels)))
    _record(
        root,
        "E3",
        out_dir,
        inputs=[_digest("sample", sample_path, root)],
        outputs=outputs,
        config={"lens": lens, "half": half, "model": model, **settings},
        seeds=[seed],
        models=[get_model_use("openai", model, settings, logs)],
        started_at=started,
    )
    logger.info(
        "reason %s/%s: %s after %d attempt(s)",
        lens,
        half,
        "valid" if system else "INVALID",
        len(logs),
    )
    return system is not None


def run_reason(args: argparse.Namespace) -> int:
    """E3: blind reasoner passes, run concurrently. Side effects: OpenAI calls; writes files."""
    root = get_research_root(args.research_root)
    jobs = [(lens, half) for lens in REASON_LENSES for half in HALVES]
    chosen = [
        (i, lh)
        for i, lh in enumerate(jobs)
        if (not args.lens or lh[0] in args.lens) and (not args.half or lh[1] in args.half)
    ]
    with ThreadPoolExecutor(max_workers=len(chosen) or 1) as pool:
        results = list(
            pool.map(
                lambda job: _run_one_reason(
                    root, job[1][0], job[1][1], job[0], args.model, args.reasoning_effort
                ),
                chosen,
            )
        )
    return 0 if all(results) else 1


def run_claude_export(args: argparse.Namespace) -> int:
    """E4: write a blind view of a set for an inline Claude pass. Side effects: writes files."""
    from label_exploration.passages import get_blind_view

    root = get_research_root(args.research_root)
    pset, _ = get_passage_set(root, args.set, get_all_passages(root))
    rows, blind_map = get_blind_view(pset.passages, CLAUDE_BLIND_SEEDS[args.set], prefix="q")
    out_dir = _out(root, "e4_claude", args.set)
    set_json(
        out_dir / "blind_map.json", {"seed": CLAUDE_BLIND_SEEDS[args.set], "blind_map": blind_map}
    )
    Path(args.out).write_text(
        "\n\n".join(f"[{r['id']}] {r['text']}" for r in rows) + "\n", encoding="utf-8"
    )
    logger.info("exported %d blind passages to %s", len(rows), args.out)
    return 0


def run_claude_ingest(args: argparse.Namespace) -> int:
    """E4: validate and record an inline Claude category system. Side effects: writes files."""
    from label_exploration.reasoner import get_system_from_content

    started = get_now()
    root = get_research_root(args.research_root)
    out_dir = _out(root, "e4_claude", args.set)
    map_path = out_dir / "blind_map.json"
    blind_map = json.loads(map_path.read_text(encoding="utf-8"))["blind_map"]
    raw_path = Path(args.labels)
    content = raw_path.read_text(encoding="utf-8")
    system, errors = get_system_from_content(
        content, blind_map, f"claude_{args.lens}/{args.set}", "claude-inline", args.lens, args.set
    )
    if system is None:
        logger.error("invalid inline system: %s", errors[:10])
        return 1
    raw_out = out_dir / "raw_labels.json"
    set_text(raw_out, content if content.endswith("\n") else content + "\n")
    sys_path = out_dir / "system.json"
    set_json(sys_path, system.model_dump(mode="json"))
    set_path = root / EXPLORATION / "e1_sets" / f"{args.set}.json"
    _record(
        root,
        "E4",
        out_dir,
        inputs=[_digest("passage_set", set_path, root), _digest("blind_map", map_path, root)],
        outputs=[
            _digest("raw_labels", raw_out, root),
            _digest("system", sys_path, root, len(system.labels)),
        ],
        config={"lens": args.lens, "set": args.set, "blind_seed": CLAUDE_BLIND_SEEDS[args.set]},
        seeds=[CLAUDE_BLIND_SEEDS[args.set]],
        models=[
            ModelUse(
                provider="anthropic-inline",
                requested_model=args.model,
                reported_models=[args.model],
                settings={"lens": args.lens},
                n_calls=0,
                prompt_tokens=0,
                completion_tokens=0,
                reasoning_tokens=0,
            )
        ],
        started_at=started,
    )
    logger.info(
        "ingested %s: %d passages, %d dimensions",
        system.system_id,
        len(system.labels),
        len(system.dimensions),
    )
    return 0


def get_all_systems(root: Path) -> list[tuple[CategorySystem, Path]]:
    """Every valid category system from E3 and E4, sorted by id. Side effects: reads files."""
    paths = sorted((root / EXPLORATION).glob("e3_reasoners/*/*/system.json"))
    paths += sorted((root / EXPLORATION).glob("e4_claude/*/system.json"))
    out = [(CategorySystem.model_validate_json(p.read_text(encoding="utf-8")), p) for p in paths]
    return sorted(out, key=lambda sp: sp[0].system_id)


def get_d4_groups(root: Path) -> tuple[list[Any], Path]:
    """The D4 concept groups. Side effects: reads the alignment file."""
    from label_discovery.crosswalk import ConceptGroup

    path = root / DISCOVERY / "d4_crosswalk" / "alignment.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    return [ConceptGroup.model_validate(g) for g in data["groups"]], path


def run_align(args: argparse.Namespace) -> int:
    """E5: one alignment call over every category system and the D4 groups.

    Side effects: one OpenAI call (retried while invalid); writes files.
    """
    from label_discovery.codebooks import get_usage
    from label_exploration.align import (
        ALIGN_SYSTEM_PROMPT,
        get_align_format,
        get_align_prompt,
        get_alignment_from_content,
    )
    from run_label_discovery import get_model_use

    started = get_now()
    root = get_research_root(args.research_root)
    found = get_all_systems(root)
    systems = [s for s, _ in found]
    groups, groups_path = get_d4_groups(root)
    request = {
        "model": args.model,
        "messages": [
            {"role": "system", "content": ALIGN_SYSTEM_PROMPT},
            {"role": "user", "content": get_align_prompt(systems, groups)},
        ],
        "max_completion_tokens": 64000,
        "reasoning_effort": args.reasoning_effort,
        "response_format": get_align_format(),
    }
    client = get_openai_client(root)
    logs: list[dict[str, Any]] = []
    alignment = None
    for attempt in range(1, 4):
        response = client.chat.completions.create(**request)
        content = response.choices[0].message.content or ""
        alignment, errors = get_alignment_from_content(content, systems, groups)
        logs.append(
            {
                "attempt": attempt,
                "response_id": response.id,
                "reported_model": response.model,
                "system_fingerprint": getattr(response, "system_fingerprint", None),
                "finish_reason": response.choices[0].finish_reason,
                "content": content,
                "validation_errors": errors[:50],
                **get_usage(response),
            }
        )
        if alignment is not None:
            break
        logger.warning("alignment attempt %d invalid: %s", attempt, errors[:5])
    out_dir = _out(root, "e5_alignment")
    calls_path = out_dir / "calls.jsonl.gz"
    set_jsonl(calls_path, logs)
    outputs = [_digest("calls", calls_path, root, len(logs))]
    if alignment is not None:
        path = out_dir / "alignment.json"
        set_json(path, alignment.model_dump(mode="json"))
        outputs.append(_digest("alignment", path, root, len(alignment.concepts)))
    settings = {
        "max_completion_tokens": 64000,
        "reasoning_effort": args.reasoning_effort,
        "response_format": "json_schema strict",
    }
    _record(
        root,
        "E5",
        out_dir,
        inputs=[_digest("system", p, root, len(s.labels)) for s, p in found]
        + [_digest("d4_groups", groups_path, root)],
        outputs=outputs,
        config={"model": args.model, "systems": [s.system_id for s in systems], **settings},
        seeds=[],
        models=[get_model_use("openai", args.model, settings, logs)],
        started_at=started,
    )
    logger.info("align: %s", "valid" if alignment else "INVALID")
    return 0 if alignment is not None else 1


def run_compare(args: argparse.Namespace) -> int:
    """E5: agreement between all partitions, what embeddings follow, and signed facets.

    No model call. Side effects: reads artifacts and caches; writes files.
    """
    from label_exploration.align import Alignment, get_concept_partition
    from label_exploration.compare import (
        get_collapsed,
        get_d4_concept_partition,
        get_knn_purity,
        get_label_counts,
        get_sign_labels,
    )
    from label_exploration.embed import ENCODERS
    from label_exploration.structure import (
        get_agreement,
        get_cross_source_profiles,
        get_separability,
    )

    started = get_now()
    root = get_research_root(args.research_root)
    found = get_all_systems(root)
    systems = [s for s, _ in found]
    align_path = root / EXPLORATION / "e5_alignment" / "alignment.json"
    alignment = Alignment.model_validate_json(align_path.read_text(encoding="utf-8"))
    refs, _, ref_paths = get_discovery_references(root)
    ref_by_id = {r.partition_id: r for r in refs}
    by_id = get_all_passages(root)
    key_of = {pid: _stratum(p) for pid, p in by_id.items()}
    side_of = {pid: p.side for pid, p in by_id.items()}

    vecs: dict[str, dict[str, np.ndarray]] = {}
    cache_inputs, emb_inputs = [], []
    for set_id in ("discovery", "wide"):
        for enc in ENCODERS:
            try:
                ids, matrix, ref, ref_path = get_embedding(root, set_id, enc)
            except FileNotFoundError:
                continue
            if ENCODERS[enc].kind == "tfidf" and set_id != "discovery":
                continue
            cache_inputs.append(
                CacheFile(role=f"embedding:{set_id}:{enc}", path=ref.cache_path, sha256=ref.sha256)
            )
            emb_inputs.append(_digest(f"embedding_ref:{set_id}:{enc}", ref_path, root))
            store = vecs.setdefault(enc, {})
            for i, pid in enumerate(ids):
                store.setdefault(pid, matrix[i])

    overview = []
    for s in systems:
        concept = get_collapsed(get_concept_partition(s, alignment), alignment)
        signed = [d.name for d in s.dimensions if d.kind == "signed"]
        overview.append(
            {
                "system": s.system_id,
                "lens": s.lens,
                "coder": s.coder,
                "set": s.set_id,
                "n_passages": len(s.labels),
                "n_dimensions": len(s.dimensions),
                "dimensions": ";".join(d.name for d in s.dimensions),
                "n_primary_values": len(
                    next(d for d in s.dimensions if d.name == s.primary_dimension).values
                ),
                "signed_dimensions": ";".join(signed),
                "n_edge_cases": sum(lab.edge_case for lab in s.labels.values()),
                "out_of_scope_share": round(
                    sum(v == "OUT" for v in concept.labels.values()) / len(s.labels), 4
                ),
            }
        )

    e2 = [
        Partition.model_validate(r)
        for r in get_jsonl(root / EXPLORATION / "e2_structure" / "partitions.jsonl.gz")
    ]
    emb_parts = [
        p
        for p in e2
        if p.params["k"] in (10, 15)
        and (p.params["method"] == "ward" or p.params.get("seed") == KMEANS_SEEDS[0])
    ]
    d4c = get_d4_concept_partition(ref_by_id["ref/d4_plurality"], alignment)
    agreement_rows = []
    disc = [s for s in systems if s.set_id.startswith("discovery_")]
    concept_of = {
        s.system_id: get_collapsed(get_concept_partition(s, alignment), alignment) for s in systems
    }
    for s in disc:
        mine = concept_of[s.system_id]
        raw = s.get_partition()
        targets: list[tuple[str, Partition, Partition]] = []
        targets += [
            ("system_concepts", mine, concept_of[o.system_id])
            for o in disc
            if o.set_id == s.set_id and o.system_id > s.system_id
        ]
        targets.append(("d4_concepts", mine, d4c))
        targets += [
            ("reference", raw, ref_by_id[f"ref/{r}"])
            for r in ("source", "administration", "relevance", "keyword_kept")
        ]
        targets += [("embedding", raw, p) for p in emb_parts]
        for kind, a, b in targets:
            agreement_rows.append({"kind": kind, **get_agreement(a, b).model_dump()})

    # Excess purity = (purity - chance) / (1 - chance): 0 at chance, 1 when every
    # neighbour shares the label, so dimensions with different numbers of values
    # compare fairly. Computed over all passages and within each source, which
    # separates "embeddings follow register" from "embeddings follow source".
    purity_rows = []
    for s in systems:
        for enc, store in vecs.items():
            if not all(i in store for i in s.labels):
                continue
            for scope in ("all", "presidential", "corporate"):
                ids = sorted(i for i in s.labels if scope == "all" or side_of[i] == scope)
                if len(ids) <= 10:
                    continue
                matrix = np.vstack([store[i] for i in ids])
                dims = [(d.name, [s.labels[i].values[d.name] for i in ids]) for d in s.dimensions]
                dims.append(("ref:source", [side_of[i] for i in ids]))
                dims.append(("ref:stratum", [key_of[i] for i in ids]))
                for name, labels in dims:
                    if len(set(labels)) < 2:
                        continue
                    purity, chance = get_knn_purity(matrix, labels, 5)
                    purity_rows.append(
                        {
                            "system": s.system_id,
                            "encoder": enc,
                            "scope": scope,
                            "dimension": name,
                            "n": len(ids),
                            "n_values": len(set(labels)),
                            "purity": purity,
                            "chance": chance,
                            "excess": round((purity - chance) / (1 - chance), 4)
                            if chance < 1
                            else "",
                        }
                    )

    xsource_rows = []
    for s in systems:
        concept = concept_of[s.system_id]
        ids = sorted(concept.labels)
        for enc, store in vecs.items():
            if not all(i in store for i in ids):
                continue
            matrix = np.vstack([store[i] for i in ids])
            for prof in get_cross_source_profiles(
                enc, concept.partition_id, ids, matrix, concept.labels, side_of, 5
            ):
                xsource_rows.append(prof.model_dump())

    edge_rows = []
    kinds_path = root / EXPLORATION / "e1_sets" / "claude_c2_kinds.json"
    if kinds_path.is_file():
        kinds = json.loads(kinds_path.read_text(encoding="utf-8"))
        for s in systems:
            concept = concept_of[s.system_id]
            for kind, kind_ids in kinds.items():
                covered = [i for i in kind_ids if i in concept.labels]
                if not covered:
                    continue
                n_out = sum(concept.labels[i] == "OUT" for i in covered)
                edge_rows.append(
                    {
                        "system": s.system_id,
                        "kind": kind,
                        "n": len(covered),
                        "n_out_of_scope": n_out,
                        "share_out_of_scope": round(n_out / len(covered), 4),
                    }
                )

    sign_rows, sep_rows = [], []
    for s in systems:
        for d in (d for d in s.dimensions if d.kind == "signed"):
            signs = get_sign_labels(s, d.name)
            for stratum, counts in get_label_counts(signs, key_of).items():
                sign_rows.append(
                    {
                        "system": s.system_id,
                        "dimension": d.name,
                        "stratum": stratum,
                        **{k: counts.get(k, 0) for k in ("+", "0", "-")},
                    }
                )
            for scope in ("all", "presidential"):
                chosen = [
                    i
                    for i, v in signs.items()
                    if v in "+-" and (scope == "all" or side_of[i] == "presidential")
                ]
                for enc, store in vecs.items():
                    if not all(i in store for i in chosen):
                        continue
                    labels = [signs[i] for i in chosen]
                    try:
                        sep = get_separability(
                            enc,
                            np.vstack([store[i] for i in chosen]),
                            labels,
                            "+",
                            "-",
                            k=5,
                            n_perm=1000,
                            seed=WIDE_SEED,
                        )
                    except ValueError:
                        continue
                    sep_rows.append(
                        {
                            "system": s.system_id,
                            "dimension": d.name,
                            "scope": scope,
                            **sep.model_dump(),
                        }
                    )

    out_dir = _out(root, "e5_compare")
    files = {}
    for name, rows in (
        ("systems", overview),
        ("agreement", agreement_rows),
        ("purity", purity_rows),
        ("signed_counts", sign_rows),
        ("cross_source", xsource_rows),
        ("edge_kinds", edge_rows),
        ("direction_separability", sep_rows),
    ):
        path = out_dir / f"{name}.csv"
        files[name] = (path, _write_csv(path, rows))
    _record(
        root,
        "E5",
        out_dir,
        inputs=[_digest("system", p, root, len(s.labels)) for s, p in found]
        + [
            _digest("alignment", align_path, root),
            _digest(
                "partitions", root / EXPLORATION / "e2_structure" / "partitions.jsonl.gz", root
            ),
        ]
        + [_digest("reference", p, root) for p in ref_paths]
        + emb_inputs,
        cache_inputs=cache_inputs,
        outputs=[_digest(n, p, root, k) for n, (p, k) in files.items()],
        config={
            "purity_k": 5,
            "separability": {"k": 5, "n_perm": 1000},
            "embedding_partitions": "k in (10, 15): ward and first-seed k-means",
        },
        seeds=[WIDE_SEED],
        models=[],
        started_at=started,
    )
    logger.info(
        "compare: %d systems, %d agreement rows, %d purity rows",
        len(systems),
        len(agreement_rows),
        len(purity_rows),
    )
    return 0


def run_findings(args: argparse.Namespace) -> int:
    """E6: validate the findings file and render the Markdown summary.

    Fails closed when any evidence path does not exist in the research root.
    Side effects: reads the source file; writes findings.json, FINDINGS.md and a record.
    """
    from label_exploration.findings import FindingSet, get_findings_markdown

    started = get_now()
    root = get_research_root(args.research_root)
    findings = FindingSet.model_validate_json(Path(args.source).read_text(encoding="utf-8"))
    missing = sorted({e for f in findings.findings for e in f.evidence if not (root / e).exists()})
    if missing:
        raise FileNotFoundError(f"evidence paths not found: {missing[:5]}")
    out_dir = _out(root, "e6_findings")
    data_path = out_dir / "findings.json"
    set_json(data_path, findings.model_dump(mode="json"))
    md_path = root / EXPLORATION / "FINDINGS.md"
    set_text(md_path, get_findings_markdown(findings))
    evidence = sorted({e for f in findings.findings for e in f.evidence})
    _record(
        root,
        "E6",
        out_dir,
        inputs=[_digest("evidence", root / e, root) for e in evidence if (root / e).is_file()],
        outputs=[
            _digest("findings", data_path, root, len(findings.findings)),
            _digest("summary", md_path, root),
        ],
        config={"round_id": findings.round_id},
        seeds=[],
        models=[],
        started_at=started,
    )
    logger.info("findings: %d items", len(findings.findings))
    return 0


def get_arg_parser() -> argparse.ArgumentParser:
    """Build the CLI parser. Pure."""
    from label_exploration.embed import ENCODERS

    parser = argparse.ArgumentParser(
        description="Label exploration for the presidential/corporate case."
    )
    parser.add_argument("--research-root", default=None, help="REAP-research checkout.")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("reserve", help="E0: seal the reserve.").set_defaults(func=run_reserve)
    sub.add_parser("sets", help="E1: build passage sets.").set_defaults(func=run_sets)
    embed = sub.add_parser("embed", help="E2: embed a passage set.")
    embed.add_argument("--set", required=True, help="Passage set id.")
    embed.add_argument("--encoders", nargs="*", choices=list(ENCODERS), help="Default: all.")
    embed.set_defaults(func=run_embed)
    structure = sub.add_parser("structure", help="E2: structure analyses.")
    structure.add_argument("--encoders", nargs="*", choices=list(ENCODERS), help="Default: all.")
    structure.set_defaults(func=run_structure)
    sub.add_parser("edge-set", help="E1: edge-case set from E2 scores.").set_defaults(
        func=run_edge_set
    )
    reason = sub.add_parser("reason", help="E3: blind reasoner passes.")
    reason.add_argument("--lens", nargs="*", choices=REASON_LENSES, help="Default: all.")
    reason.add_argument("--half", nargs="*", choices=HALVES, help="Default: both.")
    reason.add_argument("--model", default="gpt-6.1-sol", help="Reasoner model.")
    reason.add_argument("--reasoning-effort", default="high", help="Reasoning effort.")
    reason.set_defaults(func=run_reason)
    export = sub.add_parser("claude-export", help="E4: blind view for an inline pass.")
    export.add_argument("--set", required=True, choices=list(CLAUDE_BLIND_SEEDS), help="Set id.")
    export.add_argument("--out", required=True, help="Where to write the blind text (not tracked).")
    export.set_defaults(func=run_claude_export)
    ingest = sub.add_parser("claude-ingest", help="E4: record an inline category system.")
    ingest.add_argument("--set", required=True, choices=list(CLAUDE_BLIND_SEEDS), help="Set id.")
    ingest.add_argument("--lens", required=True, help="Lens the pass used.")
    ingest.add_argument("--labels", required=True, help="JSON in the reasoner output format.")
    ingest.add_argument("--model", default="claude-opus-5-5", help="Inline model id.")
    ingest.set_defaults(func=run_claude_ingest)
    align = sub.add_parser("align", help="E5: align every category system.")
    align.add_argument("--model", default="gpt-6.1-sol", help="Aligning model.")
    align.add_argument("--reasoning-effort", default="high", help="Reasoning effort.")
    align.set_defaults(func=run_align)
    sub.add_parser("compare", help="E5: compare partitions (no model call).").set_defaults(
        func=run_compare
    )
    findings = sub.add_parser("findings", help="E6: render the findings summary.")
    findings.add_argument("--source", required=True, help="Findings JSON (FindingSet).")
    findings.set_defaults(func=run_findings)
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
