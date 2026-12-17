"""The third case's reference map, checked row by row, and the seed sets of the chapter benchmark.

The reference is the core presidential map ``env_pres_unit_core_centred``: 2,174 environmental
units of presidential speech and written text, centred e5-large-v2 vectors, searched UMAP settings
18 dimensions, 30 neighbours, minimum distance 0. Its committed rows (sample, the chapter's 12
clusters) and its local vectors and texts must describe the same units in the same order; every
loader here stops when they do not.

Exports: ``NAME``, ``DATASET``, ``K_RANGE``, ``STATUS``, ``Case3Reference``,
``get_committed_reference``, ``set_alignment_checked``, ``get_case3_reference``,
``get_benchmark_seed_sets``, ``get_research_seeds``, ``get_snapshot``.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

NAME = "env_pres_unit_core_centred"
DATASET = "presidential_env_core"
K_RANGE = list(range(5, 31))
STATUS = (
    "EXPLORATORY. Added on 25 November 2026, after the AI-art and Korean "
    "benchmark results had been read. Protocol unchanged."
)
MAP_REL = Path("results/corporate_presidential/case3_rebuild/speech_map") / NAME
SEED_MANIFEST_SHA256 = "88cefb0271b5a3c2ae6ac3df4fa3aa9bcf76d06b9a268ceea8526d869a462699"
CLUSTER_SIZES = [351, 364, 497, 123, 173, 304, 107, 63, 120, 27, 26, 19]
SETTINGS = {"n_components": 18, "n_neighbors": 30, "min_dist": 0.0}


class Case3Reference(BaseModel):
    """The third case's reference, every array in the row order of the committed sample."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    x: np.ndarray = Field(..., description="(2174, 1024) centred unit vectors, float32")
    ids: list[str] = Field(..., description="unit ids, in row order")
    texts: list[str] = Field(
        ..., description="unit text; local only, never written to the repository"
    )
    group: np.ndarray = Field(..., description="pres_speech or pres_written")
    term: np.ndarray = Field(..., description="presidential term of the unit's date")
    subject: np.ndarray = Field(..., description="climate or environmental_other")
    parent: np.ndarray = Field(..., description="document id")
    chapter_clusters: np.ndarray = Field(..., description="the chapter's 12 clusters (rule_now)")
    settings: dict[str, float] = Field(
        ..., description="searched UMAP settings from selection.json"
    )
    x_sha256: str = Field(..., description="SHA-256 of the vector bytes")
    ids_sha256: str = Field(..., description="SHA-256 of the ids joined by newlines")


def get_committed_reference(repo: Path) -> pd.DataFrame:
    """Committed rows of the reference: id, group, term, subject, parent, chapter_cluster.

    Reads ``sample.csv`` and ``clusters_by_rule.csv`` of the map; raises ValueError when their ids
    differ. Reads files only."""
    d = repo / MAP_REL
    s = pd.read_csv(d / "sample.csv")
    c = pd.read_csv(d / "clusters_by_rule.csv")
    if list(s["id"]) != list(c["id"]):
        raise ValueError("sample.csv and clusters_by_rule.csv hold different rows")
    return pd.DataFrame(
        {
            "id": s["id"],
            "group": s["group"],
            "term": s["term"],
            "subject": s["subject"],
            "parent": s["parent"],
            "chapter_cluster": c["rule_now"].astype(int),
        }
    )


def set_alignment_checked(
    local_ids: list[str], committed_ids: list[str], cluster_ids: list[str], recorded_hash: str
) -> None:
    """Raise ValueError naming the first mismatch unless the three id lists agree and hash to the
    recorded value. Pure."""
    for name, other in (("committed sample", committed_ids), ("cluster file", cluster_ids)):
        if len(other) != len(local_ids):
            raise ValueError(f"{name} has {len(other)} rows, the local sample {len(local_ids)}")
        for i, (a, b) in enumerate(zip(local_ids, other)):
            if a != b:
                raise ValueError(f"row {i}: local id {a} differs from the {name} id {b}")
    h = hashlib.sha256("\n".join(local_ids).encode()).hexdigest()
    if h != recorded_hash:
        raise ValueError(f"id hash {h} differs from the recorded hash {recorded_hash}")


def get_case3_reference(repo: Path, data: Path) -> Case3Reference:
    """Load the reference and check it against every committed count. Reads local and committed
    files; raises ValueError on any mismatch."""
    d, local = repo / MAP_REL, data / "case3_rebuild" / "speech_map" / NAME
    x = np.load(local / "x.npy").astype(np.float32)
    sample = pd.read_parquet(local / "sample.parquet", columns=["id", "text"])
    committed = get_committed_reference(repo)
    clusters = pd.read_csv(d / "clusters_by_rule.csv")
    recorded = json.loads((d / "embedding.json").read_text())["ids_sha256"]
    set_alignment_checked(list(sample["id"]), list(committed["id"]), list(clusters["id"]), recorded)
    if x.shape != (len(committed), 1024):
        raise ValueError(f"vectors have shape {x.shape}")
    norms = np.linalg.norm(x, axis=1)
    if float(np.abs(norms - 1).max()) > 1e-4:
        raise ValueError("vectors are not of unit length")
    lab = committed["chapter_cluster"].to_numpy()
    if not np.array_equal(np.load(local / "clusters.npy"), lab):
        raise ValueError("local clusters.npy differs from rule_now")
    if np.bincount(lab).tolist() != CLUSTER_SIZES:
        raise ValueError(f"cluster sizes {np.bincount(lab).tolist()} differ from Table 2.6")
    chosen = json.loads((d / "selection.json").read_text())["chosen"]
    settings = {k: chosen[k] for k in ("n_components", "n_neighbors", "min_dist")}
    if settings != SETTINGS:
        raise ValueError(f"selection.json holds settings {settings}")
    if len(committed) != 2174 or committed["parent"].nunique() != 692:
        raise ValueError("unit or document count differs from the chapter")
    return Case3Reference(
        x=x,
        ids=list(sample["id"]),
        texts=[str(t) for t in sample["text"]],
        group=committed["group"].to_numpy(),
        term=committed["term"].to_numpy(),
        subject=committed["subject"].to_numpy(),
        parent=committed["parent"].to_numpy(),
        chapter_clusters=lab,
        settings=settings,
        x_sha256=hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest(),
        ids_sha256=recorded,
    )


def get_research_seeds(repo: Path) -> list[int]:
    """The 100 seeds of this repository's analysis manifest rr-analysis-v2. Reads one file."""
    m = json.loads((repo / "seeds/analysis_seed_manifest_v2.json").read_text())
    if m["set_id"] != "rr-analysis-v2":
        raise ValueError("unexpected analysis seed manifest")
    return [int(s) for s in m["seeds"]]


def get_benchmark_seed_sets(reap: Path, research_seeds: list[int]) -> dict[str, list[int]]:
    """Sets A, B, C of REAP's seed manifest. Raises ValueError on a wrong manifest hash, a set not
    of 30, an overlap between sets, or an overlap with ``research_seeds``. Reads one file."""
    path = reap / "manuscript/seeds/seed_manifest.json"
    h = hashlib.sha256(path.read_bytes()).hexdigest()
    if h != SEED_MANIFEST_SHA256:
        raise ValueError(f"seed manifest hash {h} differs from the recorded one")
    sets = {k: [int(s) for s in json.loads(path.read_text())["sets"][k]["seeds"]] for k in "ABC"}
    if any(len(v) != 30 for v in sets.values()):
        raise ValueError("a seed set does not hold 30 seeds")
    flat = [s for v in sets.values() for s in v]
    if len(set(flat)) != 90:
        raise ValueError("seed sets overlap")
    shared = sorted(set(flat) & set(research_seeds))
    if shared:
        raise ValueError(f"benchmark seeds overlap the map's search seeds: {shared}")
    return sets


def get_snapshot(ref: Case3Reference) -> Any:
    """REAP DatasetSnapshot of the reference, for REAP's benchmark driver. Pure."""
    from reap.datasets._schema import DatasetMetadata, DatasetSnapshot

    meta = DatasetMetadata(
        name=DATASET,
        version=NAME,
        n_samples=len(ref.ids),
        embedding_dim=int(ref.x.shape[1]),
        embedding_model="intfloat/e5-large-v2 (centred by source)",
        preprocessing_version="env-unit-v1",
        sha256=ref.x_sha256,
        license="research use",
        citation=None,
        source_url=None,
        notes=f"{STATUS} Ids SHA-256 {ref.ids_sha256}.",
    )
    return DatasetSnapshot(embeddings=ref.x, texts=ref.texts, labels=None, metadata=meta)
