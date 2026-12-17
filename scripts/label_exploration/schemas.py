"""Data schemas shared by every label-exploration step.

All structured data that crosses a function boundary in this package is one
of these frozen Pydantic models, so a step's output can be read back,
validated, and reused by a later step or another study.

Exports:

- passages: ``ExplorationPassage``, ``PassageSet``, ``ReserveSplit``
- embeddings: ``EncoderSpec``, ``EmbeddingRef``
- structure: ``Partition``, ``Agreement``, ``NeighbourProfile``,
  ``Separability``, ``CrossSourceProfile``, ``RelevanceTransfer``
- category systems: ``DimensionValue``, ``Dimension``, ``PassageLabel``,
  ``CategorySystem``
- records: ``CacheFile``, ``ExplorationRecord``
"""

from __future__ import annotations

from typing import Literal

from label_discovery.records import CodeState, FileDigest, ModelUse
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, JsonValue, model_validator

EXPLORATION_SCHEMA = "label-exploration-record/1.0"
Side = Literal["presidential", "corporate"]


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


# --- passages ---------------------------------------------------------------


class ExplorationPassage(_Frozen):
    """One passage with the metadata exploration may use (never shown to a blind coder)."""

    passage_id: str = Field(..., description="Pool passage id.")
    doc_id: str = Field(..., description="Source document (White House document or report).")
    side: Side = Field(..., description="Source of the passage.")
    stratum: str = Field(..., description="Administration (presidential) or industry (corporate).")
    keyword_kept: bool = Field(..., description="True when the keyword rule kept the passage.")
    keywords: list[str] = Field(..., description="Keyword ids the passage matched.")
    text: str = Field(..., min_length=1, description="Passage text, verbatim.")
    text_sha256: str = Field(..., description="SHA-256 of the text.")


class PassageSet(_Frozen):
    """A named, ordered set of passages used by one or more steps."""

    set_id: str = Field(..., description="Short id, e.g. 'discovery' or 'wide'.")
    description: str = Field(..., description="How the set was drawn.")
    passages: list[ExplorationPassage] = Field(..., min_length=1, description="Passages, in order.")
    seed: int | None = Field(default=None, description="Sampling seed, when the set is sampled.")

    @model_validator(mode="after")
    def _check_unique(self) -> PassageSet:
        ids = [p.passage_id for p in self.passages]
        if len(set(ids)) != len(ids):
            raise ValueError(f"passage set {self.set_id} repeats passage ids")
        return self


class ReserveSplit(_Frozen):
    """Document-level split of the pool into an explore side and a sealed reserve."""

    rule_id: str = Field(..., description="Id of the split rule, e.g. 'cp-reserve-v1'.")
    salt: str = Field(..., description="Prefix hashed with each document id.")
    reserve_fraction: float = Field(..., gt=0, lt=1, description="Target reserve share.")
    explore_doc_ids: list[str] = Field(..., description="Documents exploration may use.")
    reserve_doc_ids: list[str] = Field(..., description="Sealed documents.")
    forced_explore_doc_ids: list[str] = Field(
        ..., description="Documents moved to explore because the discovery sample uses them."
    )
    counts: dict[str, dict[str, int]] = Field(
        ..., description="Per stratum: documents and passages on each side."
    )

    @model_validator(mode="after")
    def _check_disjoint(self) -> ReserveSplit:
        if set(self.explore_doc_ids) & set(self.reserve_doc_ids):
            raise ValueError("a document is on both sides of the reserve split")
        return self


# --- embeddings -------------------------------------------------------------


class EncoderSpec(_Frozen):
    """How one encoder turns passage text into a vector."""

    encoder_id: str = Field(..., description="Short id used in file names.")
    kind: Literal["sentence_transformers", "openai", "tfidf"] = Field(..., description="Backend.")
    model_name: str = Field(..., description="Model id, or 'tfidf-svd' for the lexical baseline.")
    prefix: str = Field(default="", description="Text prepended to every passage.")
    max_seq_length: int | None = Field(default=None, description="Token limit applied.")
    settings: dict[str, JsonValue] = Field(default_factory=dict, description="Other settings.")


class EmbeddingRef(_Frozen):
    """A cached embedding matrix for one passage set and one encoder."""

    set_id: str = Field(..., description="Passage set embedded.")
    encoder_id: str = Field(..., description="Encoder used.")
    cache_path: str = Field(..., description="Path relative to the exploration cache root.")
    sha256: str = Field(..., description="SHA-256 of the cached .npz file.")
    n_passages: int = Field(..., ge=1, description="Rows.")
    dim: int = Field(..., ge=1, description="Columns.")
    n_truncated: int = Field(..., ge=0, description="Passages longer than the token limit.")
    device: str = Field(..., description="Where it was computed ('cpu', 'api', ...).")


# --- structure --------------------------------------------------------------


class Partition(_Frozen):
    """One labeling of a passage set (a clustering, a category system, or metadata)."""

    partition_id: str = Field(..., description="Unique id, e.g. 'mpnet/kmeans/k10/s20261120'.")
    family: str = Field(..., description="'embedding', 'reasoner', 'discovery', or 'reference'.")
    params: dict[str, JsonValue] = Field(default_factory=dict, description="How it was made.")
    labels: dict[str, str] = Field(..., description="Passage id to label.")


class Agreement(_Frozen):
    """Agreement between two partitions on the passages they share."""

    a: str = Field(..., description="First partition id.")
    b: str = Field(..., description="Second partition id.")
    n: int = Field(..., ge=0, description="Shared passages.")
    ari: float = Field(..., description="Adjusted Rand index.")
    ami: float = Field(..., description="Adjusted mutual information.")


class NeighbourProfile(_Frozen):
    """Who a passage's nearest neighbours are, summarised over a group of passages."""

    encoder_id: str = Field(..., description="Encoder.")
    group_by: str = Field(..., description="Labeling the groups come from.")
    group: str = Field(..., description="Group value.")
    n: int = Field(..., ge=1, description="Passages in the group.")
    k: int = Field(..., ge=1, description="Neighbours per passage.")
    same_group: float = Field(..., description="Mean share of neighbours in the same group.")
    other_source: float = Field(..., description="Mean share of neighbours from the other source.")


class Separability(_Frozen):
    """How well an embedding separates two labels (for example two directions)."""

    encoder_id: str = Field(..., description="Encoder.")
    label_a: str = Field(..., description="First label.")
    label_b: str = Field(..., description="Second label.")
    n_a: int = Field(..., ge=0, description="Passages with label a.")
    n_b: int = Field(..., ge=0, description="Passages with label b.")
    knn_accuracy: float = Field(..., description="Leave-one-out k-nearest-neighbour accuracy.")
    null_mean: float = Field(..., description="Mean accuracy under shuffled labels.")
    null_p95: float = Field(..., description="95th percentile under shuffled labels.")
    p_value: float = Field(..., description="Share of shuffles at least as accurate (add-one).")
    axis_auc: float = Field(..., description="AUC of the centroid-difference axis score.")
    axis_null_p95: float = Field(..., description="95th percentile of the axis AUC under shuffles.")
    axis_p_value: float = Field(..., description="Share of shuffles with an AUC at least as high.")


class CrossSourceProfile(_Frozen):
    """Whether a label survives the gap between sources: for passages with this label, the
    share of their nearest other-source passages carrying the same label.
    """

    encoder_id: str = Field(..., description="Encoder.")
    partition_id: str = Field(..., description="Labeling compared.")
    label: str = Field(..., description="Label value.")
    from_side: str = Field(..., description="Source of the passages profiled.")
    n: int = Field(..., ge=1, description="Passages profiled.")
    k: int = Field(..., ge=1, description="Other-source neighbours per passage.")
    same_label: float = Field(
        ..., description="Mean share of those neighbours with the same label."
    )
    chance: float = Field(..., description="Share of other-source passages with that label.")


class RelevanceTransfer(_Frozen):
    """Embedding-based relevance compared with the keyword rule, for one stratum."""

    encoder_id: str = Field(..., description="Encoder.")
    stratum: str = Field(..., description="Administration, 'corporate', or 'all'.")
    keyword_kept: bool = Field(..., description="Which side of the keyword rule.")
    n: int = Field(..., ge=0, description="Passages.")
    predicted_relevant: int = Field(..., ge=0, description="Passages the vote rates relevant.")


# --- category systems -------------------------------------------------------


class DimensionValue(_Frozen):
    """One value of a dimension, with its meaning and, for signed dimensions, its sign."""

    value: str = Field(..., min_length=1, description="Short value name.")
    definition: str = Field(..., min_length=1, description="What belongs here.")
    sign: int | None = Field(
        default=None, ge=-1, le=1, description="-1, 0 or +1 on a signed dimension; else None."
    )


class Dimension(_Frozen):
    """One way of classifying passages (a topic, a direction, a function, ...)."""

    name: str = Field(..., min_length=1, description="Dimension name.")
    description: str = Field(..., min_length=1, description="What the dimension captures.")
    kind: Literal["categorical", "signed", "ordinal"] = Field(..., description="Value type.")
    values: list[DimensionValue] = Field(..., min_length=2, description="Allowed values.")


class PassageLabel(_Frozen):
    """Every dimension's value for one passage, plus any edge-case note."""

    values: dict[str, str] = Field(..., description="Dimension name to value.")
    edge_case: bool = Field(..., description="True when the passage resists the scheme.")
    note: str = Field(default="", description="Short note, required for edge cases.")


class CategorySystem(_Frozen):
    """A full scheme proposed by one coder for one passage set, with its labels."""

    system_id: str = Field(..., description="Unique id, e.g. 'sol_taxonomy/A'.")
    coder: str = Field(..., description="Pass or coder id.")
    lens: str = Field(..., description="Instruction lens.")
    set_id: str = Field(..., description="Passage set or half labeled.")
    primary_dimension: str = Field(..., description="Dimension that partitions the passages.")
    dimensions: list[Dimension] = Field(..., min_length=1, description="Every dimension.")
    labels: dict[str, PassageLabel] = Field(..., description="Passage id to labels.")
    findings: list[str] = Field(..., description="Patterns the coder reports.")
    approaches: list[str] = Field(..., description="Ways to label or analyse it suggests.")

    @model_validator(mode="after")
    def _check_consistent(self) -> CategorySystem:
        dims = {d.name: d for d in self.dimensions}
        if len(dims) != len(self.dimensions):
            raise ValueError("dimension names repeat")
        if self.primary_dimension not in dims:
            raise ValueError(f"primary dimension {self.primary_dimension!r} is not defined")
        allowed = {name: {v.value for v in d.values} for name, d in dims.items()}
        for pid, label in self.labels.items():
            if set(label.values) != set(dims):
                raise ValueError(f"{pid}: labels must cover exactly the defined dimensions")
            for name, value in label.values.items():
                if value not in allowed[name]:
                    raise ValueError(f"{pid}: {value!r} is not a value of {name!r}")
        for d in self.dimensions:
            if d.kind == "signed" and any(v.sign is None for v in d.values):
                raise ValueError(f"signed dimension {d.name!r} needs a sign on every value")
        return self

    def get_partition(self, dimension: str | None = None) -> Partition:
        """The labels on one dimension (default: the primary one) as a ``Partition``. Pure."""
        name = dimension or self.primary_dimension
        return Partition(
            partition_id=f"{self.system_id}/{name}",
            family="reasoner",
            params={"coder": self.coder, "lens": self.lens, "dimension": name},
            labels={pid: lab.values[name] for pid, lab in self.labels.items()},
        )


# --- records ----------------------------------------------------------------


class CacheFile(_Frozen):
    """A file kept outside the repositories (an embedding matrix), named by content hash."""

    role: str = Field(..., description="What the file is to this step.")
    path: str = Field(..., description="Path relative to the exploration cache root.")
    sha256: str = Field(..., pattern=r"^[0-9a-f]{64}$", description="SHA-256 of the file.")


class ExplorationRecord(_Frozen):
    """The ``bundle.json`` record file next to every exploration artifact."""

    schema_id: Literal["label-exploration-record/1.0"] = Field(
        default=EXPLORATION_SCHEMA, description="Record format."
    )
    step: Literal["E0", "E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8", "E9", "E10", "E11"] = Field(
        ..., description="Step."
    )
    run_id: str = Field(..., min_length=1, description="Artifact id.")
    citability: Literal["exploratory"] = Field(
        default="exploratory", description="Exploration is never citable as a paper number."
    )
    script: str = Field(..., description="Repository-relative driver path.")
    code: CodeState = Field(..., description="Commit and working-tree state.")
    inputs: list[FileDigest] = Field(..., description="Every tracked file read.")
    cache_inputs: list[CacheFile] = Field(default_factory=list, description="Cached files read.")
    outputs: list[FileDigest] = Field(..., min_length=1, description="Every tracked file written.")
    cache_outputs: list[CacheFile] = Field(
        default_factory=list, description="Cached files written."
    )
    config: dict[str, JsonValue] = Field(..., description="Every setting.")
    seeds: list[int] = Field(..., description="Every random seed used.")
    models: list[ModelUse] = Field(..., description="Language models used; empty when none.")
    python_version: str = Field(..., description="Python version.")
    platform: str = Field(..., description="Platform string.")
    packages: dict[str, str] = Field(..., description="Versions of number-moving libraries.")
    run_status: Literal["completed", "failed"] = Field(..., description="Whether it finished.")
    failure_reason: str | None = Field(default=None, description="Required when failed.")
    started_at: AwareDatetime = Field(..., description="Start, timezone-aware.")
    finished_at: AwareDatetime = Field(..., description="End, timezone-aware.")

    @model_validator(mode="after")
    def _check_status(self) -> ExplorationRecord:
        if (self.run_status == "failed") != bool(self.failure_reason):
            raise ValueError("failure_reason is required exactly when the step failed")
        if self.finished_at < self.started_at:
            raise ValueError("finished_at is earlier than started_at")
        return self
