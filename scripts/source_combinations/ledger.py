"""Typed records of the case-3 written-reference results. EXPLORATORY until cited.

Every result of the case-3 workflow is written through one of these frozen
pydantic models, so that any person or session can read and validate the
results later without the sessions that made them. ``Case3Ledger`` is the
single file that ties them together; each entry names the files it came from
with their SHA-256.

Exports: ``FileHash``, ``ArmSetting``, ``RunSetSummary``, ``HeadQuality``,
``PlacementCalibration``, ``ProbeSetPlacement``, ``PlacementSetResult``,
``ArmResult``, ``CaseStudyRow``, ``Case3Ledger``.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

FROZEN = ConfigDict(frozen=True, extra="forbid")


class FileHash(BaseModel):
    """A file a result was read from."""

    model_config = FROZEN

    path: str = Field(..., description="Repository-relative path, or $REAP_DATA/<path>.")
    sha256: str = Field(..., description="SHA-256 of the file bytes.")


class ArmSetting(BaseModel):
    """The searched settings of one arm."""

    model_config = FROZEN

    arm: str = Field(..., description="Arm id, e.g. 'B', 'A', 'C-k13'.")
    description: str = Field(..., description="How the arm chose its setting and K, in plain words.")
    n_components: int = Field(..., description="UMAP dimensions.")
    n_neighbors: int = Field(..., description="UMAP neighbourhood size.")
    min_dist: float = Field(..., description="UMAP minimum distance.")
    k: int | None = Field(..., description="K fixed by the arm, or None when a rule picks it per run.")
    k_rule: str = Field(..., description="The K rule, in plain words.")
    search_record: FileHash = Field(..., description="The REAP search record the runs used.")


class RunSetSummary(BaseModel):
    """One seed set of one arm's REAP run, from REAP's own outputs."""

    model_config = FROZEN

    seed_set: str = Field(..., description="Protocol seed set: A, B or C.")
    k: int = Field(..., description="K used for the reference labels.")
    clusters_single_source: int = Field(..., description="Clusters with at most 15% or at least 85% presidential written.")
    clusters_mixed: int = Field(..., description="Clusters with both sources above 15%.")
    passages_in_mixed: int = Field(..., description="Reference passages in mixed clusters.")
    codebook_ari: float | None = Field(..., description="ARI of reference labels against codebook_v0 topics (other and cannot-tell excluded).")
    run_record: FileHash = Field(..., description="REAP's run_record.json for this set.")


class HeadQuality(BaseModel):
    """Projection-head quality on held-out reference passages, as REAP reported it."""

    model_config = FROZEN

    variant: str = Field(..., description="Head variant name.")
    metrics: dict[str, float] = Field(..., description="Metric name to value, as in REAP's head_cv.json.")
    source: FileHash = Field(..., description="File the metrics were read from.")


class PlacementCalibration(BaseModel):
    """Head-free placement calibration, from the reference alone."""

    model_config = FROZEN

    k: int = Field(..., description="Vote size chosen by leave-one-document-out agreement.")
    loo_ari_by_k: dict[int, float] = Field(..., description="Leave-one-document-out ARI for each candidate k.")
    inside_cutoff: float = Field(..., description="Nearest-reference cosine similarity at the reference's 1st percentile.")
    reference_median_top1: float = Field(..., description="Median nearest-other-document similarity in the reference.")


class ProbeSetPlacement(BaseModel):
    """Head-free placement of one probe set on one seed set's map."""

    model_config = FROZEN

    probe_set: str = Field(..., description="Probe set name.")
    n: int = Field(..., description="Passages placed.")
    share_inside: float = Field(..., description="Share with nearest-reference similarity at or above the cutoff.")
    share_inside_by_term: dict[str, float] = Field(..., description="Share inside per presidential term.")
    cluster_shares_inside: dict[int, float] = Field(..., description="Share of inside passages per reference cluster.")
    cluster_shares_inside_by_term: dict[str, dict[int, float]] = Field(..., description="The same, per term.")


class PlacementSetResult(BaseModel):
    """Head-free placement on one seed set of one arm."""

    model_config = FROZEN

    seed_set: str = Field(..., description="Protocol seed set.")
    main_final_seed: int = Field(..., description="Final-step seed of the reference labels used.")
    calibration: PlacementCalibration = Field(..., description="Calibration from the reference.")
    probes: list[ProbeSetPlacement] = Field(..., description="One entry per probe set.")
    reference_presidential_share_by_cluster: dict[int, float] = Field(..., description="Presidential written share of each reference cluster.")
    shared_clusters_by_term: dict[str, int] = Field(..., description="Clusters holding at least 10% of both presidential speech and call management passages inside, per term.")
    js_presidential_vs_calls_by_term: dict[str, float] = Field(..., description="Jensen-Shannon divergence of the two sides' inside cluster shares, per term.")
    per_passage: FileHash = Field(..., description="Per-passage placement table (ids, cluster, similarity, inside).")


class ArmResult(BaseModel):
    """Everything recorded for one arm."""

    model_config = FROZEN

    setting: ArmSetting = Field(..., description="Searched settings.")
    runs: list[RunSetSummary] = Field(..., description="One entry per seed set.")
    between_set_ari: dict[str, float] = Field(..., description="Reference-label ARI between seed sets, at the main final seed.")
    head_quality: list[HeadQuality] = Field(default_factory=list, description="Head variants checked on held-out reference passages.")
    placement: list[PlacementSetResult] = Field(default_factory=list, description="Head-free speech placement per seed set.")
    notes: list[str] = Field(default_factory=list, description="Plain-language caveats.")


class CaseStudyRow(BaseModel):
    """One row comparing a case study's REAP application."""

    model_config = FROZEN

    case_study: str = Field(..., description="AI-art, Korean forest or case 3.")
    encoder: str = Field(..., description="Embedding model.")
    n_reference: int | None = Field(..., description="Passages in the map.")
    setting: str = Field(..., description="n_components / n_neighbors / min_dist.")
    k: str = Field(..., description="K and how it was chosen.")
    selection: str = Field(..., description="How the setting was chosen.")
    head: str = Field(..., description="Projection head used.")
    key_numbers: dict[str, str] = Field(..., description="Headline numbers with their status.")
    source: str = Field(..., description="Where the row's facts come from.")


class Case3Ledger(BaseModel):
    """All case-3 written-reference results in one validated file."""

    model_config = FROZEN

    schema_version: str = Field(default="1.0", description="Version of this ledger format.")
    status: str = Field(default="EXPLORATORY", description="Citation status.")
    reference: FileHash = Field(..., description="The 530-row reference input.")
    reference_input_sha256: str = Field(..., description="REAP get_input_sha256 of the reference vectors.")
    arms: list[ArmResult] = Field(..., description="One entry per arm.")
    case_studies: list[CaseStudyRow] = Field(default_factory=list, description="Comparison with the earlier case studies.")
    corrections: list[str] = Field(default_factory=list, description="Claims withdrawn and why.")
    built_at_utc: str = Field(..., description="When the ledger was built.")
    code_commit: str = Field(..., description="REAP-research commit of the code that built it.")
