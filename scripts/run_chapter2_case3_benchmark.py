"""The chapter benchmark on the third case's reference map, through REAP's own driver. EXPLORATORY.

Plan: ``docs/2026-11-25-chapter2-additions-plan.md`` (Tasks 3 to 5, 7 and 8). Nothing here changes
how REAP computes a number: the reference is registered at run time as one more dataset of REAP's
``scripts/run_paper_benchmark.py``, and REAP's own functions do every computation. Results go to
``results/corporate_presidential/case3_rebuild/benchmark/``.

Subcommands:
- ``check``: print every fact the loaders verify; writes nothing.
- ``harness-check``: re-run REAP on Korean seed set A, and REAP's default-head check on its
  committed map, into a scratch folder, and compare with the committed files.
- ``draws``: agreement between the two ten-seed draws of the reference map.
- ``run --stage S --set X``: one seed set of one stage.
- ``reliability --stage S``: REAP's between-set reliability and paired tests, and the stage record.
- ``default-head --set X``: REAP's default-head check on held-out reference units.

Every subcommand that writes committed results first checks that this repository and the REAP
checkout have no uncommitted changes. Side effects: reads the local data folder ($REAP_DATA) and
the REAP checkout ($REAP_ROOT or ../REAP); writes result files, logs and record files.

Exports: ``BENCH``, ``STAGES``, ``get_reap_root``, ``get_reap_modules``, ``set_clean_checked``,
``set_registered``, ``set_stage_run``, ``set_reliability``, ``get_harness_check``,
``get_two_draws``, ``set_default_head``, ``main``.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import resource
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from chapter2_additions import agreement as ag  # noqa: E402
from chapter2_additions import reference as rf  # noqa: E402
from source_combinations import records as rc  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
BENCH = REPO / "results/corporate_presidential/case3_rebuild/benchmark"
SCRIPT = "scripts/run_chapter2_case3_benchmark.py"
FULL_METHODS = ["single_seed", "best_of_n", "naive_average", "procrustes", "reap", "bertopic"]
STAGES: dict[str, tuple[str, list[str]]] = {
    "seed_agreement": ("seed_agreement", ["reap"]),
    "full": ("full", FULL_METHODS),
    "parametric": ("full", ["parametric_umap"]),
}
EXTRA_LIBS = (
    "umap-learn",
    "numba",
    "pynndescent",
    "scipy",
    "hdbscan",
    "bertopic",
    "tensorflow",
    "gensim",
)
HEAD_REAP_REL = Path("results/projection_head/korean_forest/set_A/oos_metrics.json")


def get_data() -> Path:
    """The local data folder from REAP_DATA; stops when unset. Reads the environment."""
    v = os.environ.get("REAP_DATA")
    if not v:
        raise SystemExit("set REAP_DATA to the local data folder")
    return Path(v).expanduser()


def get_reap_root() -> Path:
    """The REAP checkout: REAP_ROOT, else the sibling folder; fails closed. Reads the disk."""
    root = Path(os.environ.get("REAP_ROOT", REPO.parent / "REAP")).expanduser()
    if not (root / "scripts" / "run_paper_benchmark.py").is_file():
        raise SystemExit(f"REAP checkout not found at {root}; set REAP_ROOT")
    return root


def get_reap_modules(reap: Path) -> tuple[ModuleType, ModuleType, ModuleType]:
    """REAP's run_paper_benchmark, run_bertopic_only and run_projection_head_oos. Imports them."""
    if str(reap / "scripts") not in sys.path:
        sys.path.insert(0, str(reap / "scripts"))
    rpb = importlib.import_module("run_paper_benchmark")
    rbo = importlib.import_module("run_bertopic_only")
    rpo = importlib.import_module("run_projection_head_oos")
    return rpb, rbo, rpo


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True, check=True
    ).stdout.strip()


def set_clean_checked(reap: Path, repo: Path) -> dict[str, str]:
    """Both commits and the REAP branch; stops when either tree has uncommitted changes to tracked
    files. Runs git."""
    for name, root in (("REAP", reap), ("REAP-research", repo)):
        if _git(root, "status", "--porcelain", "--untracked-files=no"):
            raise SystemExit(f"{name} has uncommitted changes; commit before a run")
    return {
        "reap_commit": _git(reap, "rev-parse", "HEAD"),
        "reap_branch": _git(reap, "rev-parse", "--abbrev-ref", "HEAD"),
        "research_commit": _git(repo, "rev-parse", "HEAD"),
    }


def set_registered(
    rpb: ModuleType,
    ref: rf.Case3Reference,
    *,
    settings: dict[str, float] | None = None,
    k_range: list[int] | None = None,
) -> None:
    """Register the reference as dataset ``presidential_env_core`` in REAP's driver, and its loader
    in ``reap.datasets``. Side effect: adds one entry to two module namespaces."""
    import reap.datasets as ds

    s = settings or ref.settings

    def loader() -> Any:
        return rf.get_snapshot(ref)

    rpb.DATASET_CONFIGS[rf.DATASET] = rpb.DatasetConfig(
        display_name="Presidential environmental reference (third case)",
        n_components=int(s["n_components"]),
        n_neighbors=int(s["n_neighbors"]),
        min_dist=float(s["min_dist"]),
        k_range=list(k_range or rf.K_RANGE),
        loader=loader,
    )
    setattr(ds, "load_presidential_env_core", loader)


SEARCH_RECORDS = REPO / "results/corporate_presidential/case3_rebuild/benchmark/search_records"


def get_resolved(rpb: ModuleType, method: str, *, code_check: bool) -> tuple[Any, int | None, dict[str, Any]]:
    """REAP's resolved settings for the registered reference: from the committed search record
    for ``method`` (REAP v0.2.0 refuses settings without one), or, for a run on other settings, a
    code check whose outputs are stamped as not results. Reads the record and hashes the input."""
    if code_check:
        return rpb.get_resolved_config(rf.DATASET, None, True, method)
    record = SEARCH_RECORDS / f"{method}.json"
    if not record.is_file():
        raise SystemExit(f"no search record for {method}: run scripts/get_case3_search_records.py")
    return rpb.get_resolved_config(rf.DATASET, record, False, method)


def set_stage_run(
    reap: Path,
    ref: rf.Case3Reference,
    seeds: list[int],
    seed_set: str,
    root: Path,
    methods: list[str],
    *,
    settings: dict[str, float] | None = None,
    k_range: list[int] | None = None,
) -> dict[str, float]:
    """Run one seed set of the methods into ``root``; refuse when a method's folder for the set
    exists. Returns wall seconds and peak memory. Side effects: runs REAP; writes the method folders
    and ``timing_set_<X>[_<method>].json``."""
    rpb, rbo, _ = get_reap_modules(reap)
    for m in methods:
        if (root / rf.DATASET / m / f"set_{seed_set}").exists():
            raise SystemExit(f"{root / rf.DATASET / m / f'set_{seed_set}'} already exists")
    set_registered(rpb, ref, settings=settings, k_range=k_range)
    method = "parametric_umap" if methods == ["parametric_umap"] else "reap"
    cfg, k_fixed, source = get_resolved(rpb, method, code_check=settings is not None)
    t0 = time.time()
    if method == "parametric_umap":
        rbo.run_one_dataset_seed_set_method_only(
            rf.DATASET, seed_set, seeds, root, "parametric_umap", cfg, k_fixed, source
        )
        tag = f"timing_set_{seed_set}_parametric_umap.json"
    else:
        rpb.run_one_dataset_seed_set(
            rf.DATASET, seed_set, seeds, root, methods, cfg, k_fixed, source
        )
        tag = f"timing_set_{seed_set}.json"
    facts = {
        "seconds": round(time.time() - t0, 1),
        "peak_memory_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 1),
        "methods": methods,
        "seeds": len(seeds),
    }
    (root / rf.DATASET / tag).write_text(json.dumps(facts, indent=1) + "\n")
    return facts


def set_reliability(reap: Path, root: Path, methods: list[str]) -> None:
    """REAP's between-set reliability and paired tests over sets A, B, C. Raises ValueError naming
    the missing cell. Side effect: writes two CSV files."""
    rpb, _, _ = get_reap_modules(reap)
    for m in methods:
        for s in "ABC":
            if not (root / rf.DATASET / m / f"set_{s}" / "per_seed.csv").exists():
                raise ValueError(f"missing cell {m}/set_{s}")
    rpb.compute_between_set_reliability(root / rf.DATASET, methods, ["A", "B", "C"])
    rpb.compute_pairwise_tests(root / rf.DATASET, methods, ["A", "B", "C"], reference="reap")


def _versions() -> dict[str, str]:
    from importlib import metadata

    from reap.repro_bundle import get_environment_snapshot

    out = rc.get_versions()
    for lib in EXTRA_LIBS:
        try:
            out[lib] = metadata.version(lib)
        except metadata.PackageNotFoundError:
            out[lib] = "not installed"
    out["blas"] = get_environment_snapshot().blas
    return out


def _reap_ref(reap: Path, commit: str, rel: str, role: str) -> rc.FileRef:
    return rc.FileRef(role=role, path=f"reap:{commit}:{rel}", sha256=rc.get_sha256(reap / rel))


def set_stage_record(
    reap: Path,
    root: Path,
    stage: str,
    methods: list[str],
    state: dict[str, str],
    seeds: dict[str, list[int]],
    ref: rf.Case3Reference,
    notes: list[str],
) -> Path:
    """Write ``<root>/record.json`` for a stage. Side effect: reads every output file to hash it."""
    data = get_data()
    local = data / "case3_rebuild/speech_map" / rf.NAME
    inputs = [
        rc.get_file_ref("vectors", local / "x.npy", REPO, data),
        rc.get_file_ref("sample", local / "sample.parquet", REPO, data),
        rc.get_file_ref("selection", REPO / rf.MAP_REL / "selection.json", REPO, data),
        _reap_ref(
            reap, state["reap_commit"], "manuscript/seeds/seed_manifest.json", "seed_manifest"
        ),
    ]
    inputs += [
        _reap_ref(reap, state["reap_commit"], f"scripts/{n}.py", "reap_script")
        for n in ("run_paper_benchmark", "run_bertopic_only", "run_projection_head_oos")
    ]
    outputs = [
        rc.get_file_ref("output", p, REPO, data)
        for p in sorted(root.rglob("*"))
        if p.is_file() and p.name != "record.json"
    ]
    record = rc.StepRecord(
        step=f"chapter2_case3_benchmark_{stage}",
        script=SCRIPT,
        code_commit=state["research_commit"],
        code_dirty=False,
        inputs=inputs,
        outputs=outputs,
        seeds={"manifest": "REAP manuscript/seeds/seed_manifest.json", "sets": seeds},
        parameters={
            **ref.settings,
            "k_range": rf.K_RANGE,
            "methods": methods,
            "input_metric": "cosine",
            "silhouette_metric": "euclidean",
            "status": rf.STATUS,
            "dataset": rf.DATASET,
            "reap_commit": state["reap_commit"],
            "reap_branch": state["reap_branch"],
        },
        environment=_versions(),
        created_at_utc=rc.get_now(),
        notes=[
            "consensus_distance_matrix.npy files are ignored by git (size); they are hashed here.",
            *notes,
        ],
    )
    return rc.set_record(root, record)


def get_harness_check(reap: Path, scratch: Path) -> dict[str, Any]:
    """Re-run REAP on Korean seed set A, and the default-head check on its committed map, into
    ``scratch``; compare with the committed files. Side effects: runs REAP; writes to scratch."""
    rpb, _, rpo = get_reap_modules(reap)
    seeds = rf.get_benchmark_seed_sets(reap, rf.get_research_seeds(REPO))["A"]
    committed = REPO / "results/korean_forest/reap/set_A"
    out = scratch / "harness_check"
    if out.exists():
        shutil.rmtree(out)
    t0 = time.time()
    cfg, k_fixed, source = rpb.get_resolved_config("korean_forest", None, True, "reap")
    rpb.run_one_dataset_seed_set("korean_forest", "A", seeds, out, ["reap"], cfg, k_fixed, source)
    new = out / "korean_forest/reap/set_A"
    la, lb = np.load(new / "consensus_labels.npy"), np.load(committed / "consensus_labels.npy")
    ea, eb = (
        np.load(new / "consensus_embedding.npy"),
        np.load(committed / "consensus_embedding.npy"),
    )
    bench = {
        "labels_identical": bool(np.array_equal(la, lb)),
        "ari_with_committed": ag.get_ari(la, lb),
        "k": int(len(set(la.tolist()))),
        "max_abs_coordinate_difference": float(np.abs(ea - eb).max())
        if ea.shape == eb.shape
        else None,
        "seconds": round(time.time() - t0, 1),
    }
    head_root = scratch / "harness_check_head"
    dst = head_root / "korean_forest/reap/set_A"
    dst.mkdir(parents=True, exist_ok=True)
    for f in ("consensus_embedding.npy", "consensus_labels.npy"):
        shutil.copy2(committed / f, dst / f)
    stored = json.loads((reap / HEAD_REAP_REL).read_text())
    setattr(rpo, "RESULTS_ROOT", head_root)
    t0 = time.time()
    p = rpo.run_for_corpus("korean_forest", "A", seed=42)
    inputs_match = (
        p["input_X_sha256"] == stored["input_X_sha256"]
        and p["input_Y_sha256_from_disk"] == stored["input_Y_sha256_from_disk"]
    )
    keys = ["mse", "trustworthiness", "silhouette", "ari", "distance_correlation"]
    diff = {
        k: float(max(abs(a[k] - b[k]) for a, b in zip(p["per_fold"], stored["per_fold"])))
        for k in keys
    }
    head = {
        "inputs_match": inputs_match,
        "max_abs_difference": diff,
        "seconds": round(time.time() - t0, 1),
        "fold_means_now": {k: p["cv_summary"][k]["mean"] for k in keys},
        "fold_means_stored": {k: stored["cv_summary"][k]["mean"] for k in keys},
        "stored_record": f"reap:{HEAD_REAP_REL}",
        "stored_commit": stored.get("git_commit"),
    }
    ok = bench["labels_identical"] and inputs_match and max(diff.values()) <= 1e-6
    return {
        "benchmark": bench,
        "default_head": head,
        "verdict": "reproduces" if ok else "differs",
        "files_compared": {
            str(committed.relative_to(REPO) / f): rc.get_sha256(committed / f)
            for f in ("consensus_labels.npy", "consensus_embedding.npy")
        },
    }


def get_two_draws(ref: rf.Case3Reference) -> dict[str, Any]:
    """Agreement between the two ten-seed draws of the reference map, at rule K and at K 12.
    Reads the saved consensus maps; fits k-means."""
    local = get_data() / "case3_rebuild/speech_map" / rf.NAME
    seeds = rf.get_research_seeds(REPO)
    f = "nc18_nn30_md0.0.npz"
    maps = {d: np.load(local / f"maps_draw{d}" / f)["consensus"] for d in (1, 2)}
    own = ag.get_fixed_k_labels(maps[1], 12, kmeans_seed=seeds[39])
    labels: dict[str, dict[int, np.ndarray]] = {"rule_k": {}, "fixed_12": {}}
    rule_k: dict[str, Any] = {}
    for d, m in maps.items():
        k42, _ = ag.get_rule_k(m, 42)
        k39, _ = ag.get_rule_k(m, seeds[39])
        rule_k[f"draw{d}"] = {"kmeans_seed_42": k42, "kmeans_seed_position_39": k39}
        labels["rule_k"][d] = ag.get_fixed_k_labels(m, k42)
        labels["fixed_12"][d] = ag.get_fixed_k_labels(m, 12)
    from sklearn.metrics import adjusted_mutual_info_score

    between = {
        r: {
            "ari": ag.get_ari(v[1], v[2]),
            "ami": float(adjusted_mutual_info_score(v[1], v[2])),
            "k": [len(set(v[1].tolist())), len(set(v[2].tolist()))],
        }
        for r, v in labels.items()
    }
    meta = {
        r: {
            f"draw{d}": ag.get_metadata_ami(lab, ref.group, ref.term, ref.subject)
            for d, lab in v.items()
        }
        for r, v in labels.items()
    }
    with_chapter = {
        r: {f"draw{d}": ag.get_ari(lab, ref.chapter_clusters) for d, lab in v.items()}
        for r, v in labels.items()
    }
    data = get_data()
    return {
        "schema_version": "1.0",
        "status": rf.STATUS,
        "seeds_per_draw": 10,
        "chapter_cut_reproduced": bool(np.array_equal(own, ref.chapter_clusters)),
        "rule_k": rule_k,
        "between_draws": between,
        "metadata_ami": meta,
        "ari_with_chapter_clusters": with_chapter,
        "inputs": [
            rc.get_file_ref("map", local / f"maps_draw{d}" / f, REPO, data).model_dump()
            for d in (1, 2)
        ],
        "note": "ten seeds per draw; not comparable in seed count with the sets of 30. "
        "K by the rule "
        "with k-means seed 42, as REAP's benchmark driver; the chapter's 12 clusters used the "
        "k-means seed at position 39 of the research seed manifest.",
    }


def set_default_head(
    reap: Path, ref: rf.Case3Reference, seed_set: str, root: Path
) -> dict[str, Any]:
    """REAP's default-head check on ``root``'s REAP map of one seed set, by REAP's own script.
    Side effects: trains networks; writes
    ``<root>/projection_head/<dataset>/set_<X>/oos_metrics.json``."""
    rpb, _, rpo = get_reap_modules(reap)
    set_registered(rpb, ref)
    setattr(rpo, "RESULTS_ROOT", root)
    rpo.CORPUS_LOADERS[rf.DATASET] = "load_presidential_env_core"
    return rpo.run_for_corpus(rf.DATASET, seed_set, seed=42)


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=float) + "\n")
    tmp.replace(path)


def main(argv: list[str] | None = None) -> None:
    """Command line. See the module docstring for the subcommands and their side effects."""
    import logging

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check")
    sub.add_parser("harness-check")
    sub.add_parser("draws")
    r = sub.add_parser("run")
    r.add_argument("--stage", required=True, choices=["smoke", *STAGES])
    r.add_argument("--set", required=True, choices=list("ABC"))
    r.add_argument("--quick", action="store_true")
    r.add_argument("--methods", default="reap")
    rl = sub.add_parser("reliability")
    rl.add_argument("--stage", required=True, choices=["seed_agreement", "full"])
    dh = sub.add_parser("default-head")
    dh.add_argument("--set", required=True, choices=list("ABC"))
    dh.add_argument("--root", default="full", help="stage folder whose REAP maps are used")
    a = ap.parse_args(argv)

    reap = get_reap_root()
    data = get_data()
    seeds = rf.get_benchmark_seed_sets(reap, rf.get_research_seeds(REPO))
    if a.cmd == "check":
        ref = rf.get_case3_reference(REPO, data)
        print(
            "reference: 2174 units aligned with the committed rows ok; ids",
            ref.ids_sha256[:16],
            "ok",
        )
        print("settings", ref.settings, "ok; cluster sizes ok")
        print("seed sets A, B, C: 30 each, disjoint, apart from the map's seeds ok")
        print(
            "REAP",
            _git(reap, "rev-parse", "HEAD"),
            _git(reap, "rev-parse", "--abbrev-ref", "HEAD"),
            "clean" if not _git(reap, "status", "--porcelain", "--untracked-files=no") else "DIRTY",
        )
        return
    if a.cmd == "harness-check":
        state = set_clean_checked(reap, REPO)
        res = get_harness_check(reap, data / "chapter2_additions")
        res |= {
            "schema_version": "1.0",
            "corpus": "korean_forest",
            "seed_set": "A",
            **state,
            "environment": _versions(),
            "created_at_utc": rc.get_now(),
            "script": SCRIPT,
        }
        _write_json(BENCH / "harness_check.json", res)
        print(json.dumps({k: res[k] for k in ("verdict", "benchmark")}, indent=1, default=float))
        print(json.dumps(res["default_head"]["max_abs_difference"], indent=1))
        return
    ref = rf.get_case3_reference(REPO, data)
    if a.cmd == "draws":
        set_clean_checked(reap, REPO)
        res = get_two_draws(ref)
        _write_json(BENCH / "tables/two_draws.json", res)
        print(
            json.dumps(
                {k: res[k] for k in ("chapter_cut_reproduced", "rule_k", "between_draws")}, indent=1
            )
        )
        return
    if a.cmd == "run":
        if a.stage == "smoke":
            methods = a.methods.split(",")
            root = data / "chapter2_additions/smoke"
            s = seeds[a.set][:5] if a.quick else seeds[a.set]
            for m in methods:
                p = root / rf.DATASET / m / f"set_{a.set}"
                if p.exists():
                    shutil.rmtree(p)
        else:
            set_clean_checked(reap, REPO)
            folder, methods = STAGES[a.stage]
            root, s = BENCH / folder, seeds[a.set]
        print(json.dumps(set_stage_run(reap, ref, s, a.set, root, methods)))
        return
    if a.cmd == "reliability":
        state = set_clean_checked(reap, REPO)
        root = BENCH / a.stage
        methods = ["reap"] if a.stage == "seed_agreement" else [*FULL_METHODS, "parametric_umap"]
        methods = [m for m in methods if (root / rf.DATASET / m).exists()]
        if a.stage == "full" and set(methods) != {*FULL_METHODS, "parametric_umap"}:
            print("methods present:", methods)
        set_reliability(reap, root, methods)
        notes = (
            []
            if a.stage == "seed_agreement"
            else [
                "Every method reads the reference's searched settings; "
                "the alternatives were not tuned separately."
            ]
        )
        print(set_stage_record(reap, root, a.stage, methods, state, seeds, ref, notes))
        return
    if a.cmd == "default-head":
        set_clean_checked(reap, REPO)
        p = set_default_head(reap, ref, a.set, BENCH / a.root)
        print(json.dumps({k: v["mean"] for k, v in p["cv_summary"].items()}))
        return


if __name__ == "__main__":
    main()
