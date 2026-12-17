"""Schema for the case-3 company fixed-effects regression of hand-coded passages.

The regression asks how corporate environmental language changes across presidential terms and
venues once each company is compared only with itself. One passage is one row. Each outcome is a
0/1 indicator built from the codebook fields (for example "uses the ESG or sustainability
label"). The primary model is a linear probability model with company fixed effects, term and
venue indicators and their interaction, plus coding-batch fixed effects that absorb coder drift.
Intervals come from a bootstrap that resamples whole companies, and p-values are Holm-adjusted
across outcomes within each contrast.

This module holds the data models only, so the plan can be written, reviewed and registered
before anything is estimated:

- ``RegressionPlan``: what will be estimated (outcomes, models, contrasts, inference, data).
  A plan is ``draft`` until Oliver registers it; only a registered plan may produce citable
  results.
- ``RegressionRun``: what an estimation produced (one ``ModelFit`` per model and outcome), with
  the data snapshot, code commit and library versions needed to reproduce it.

Every model is frozen and rejects unknown fields. Validators fail closed on references that do
not resolve (an unknown term, venue, outcome or model id) and on an incomplete run.

Exports: ``Term``, ``Venue``, ``OutcomeSpec``, ``ContrastSpec``, ``InferenceSpec``,
``ModelSpec``, ``DataSnapshot``, ``RegressionPlan``, ``Coefficient``, ``ContrastEstimate``,
``SampleAccounting``, ``ModelFit``, ``RegressionRun``, ``get_plan_v1``, ``get_plan_v2``, ``main``.

Usage: python scripts/env_discourse_regression.py  (writes the draft plan JSON)
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Term = Literal["obama", "trump_1", "biden", "trump_2"]
Venue = Literal["calls_prepared", "calls_answers", "calls_questions", "reports"]
FixedEffect = Literal["company", "coding_batch", "company_venue", "sector_term"]
Reliability = Literal["stable", "re_coded", "drifted", "unreliable", "second_coder_checked"]
Prob = Annotated[float, Field(ge=0.0, le=1.0)]
TERMS: list[Term] = ["obama", "trump_1", "biden", "trump_2"]
VENUES: list[Venue] = ["calls_prepared", "calls_answers", "calls_questions", "reports"]
CALLS: list[Venue] = ["calls_prepared", "calls_answers", "calls_questions"]


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class OutcomeSpec(_Frozen):
    """One 0/1 outcome built from a codebook field."""

    name: str = Field(..., description="Outcome name used in tables, for example 'label'")
    field: str = Field(..., description="Codebook field the outcome is built from, for example 'label'")
    positive_values: list[str] = Field(..., min_length=1, description="Field values that count as 1; any other value is 0")
    negate: bool = Field(False, description="True when the outcome is 1 for values NOT in positive_values (for example label != 'neither')")
    reliability: Reliability = Field(..., description="Reliability of the field at the time the plan is written")
    description: str = Field(..., description="Plain-language meaning of the outcome")


class ContrastSpec(_Frozen):
    """A quantity of interest computed from the fitted coefficients."""

    name: str = Field(..., description="Contrast name, for example 'calls_biden_to_trump_2'")
    kind: Literal["term_change_in_venues", "calls_minus_reports_change"] = Field(
        ..., description="term_change_in_venues: change from term_a to term_z, averaged with equal weight over the listed venues; "
                         "calls_minus_reports_change: that change in calls (equal weight over the three call venues) minus the change in reports")
    term_a: Term = Field(..., description="Earlier term")
    term_z: Term = Field(..., description="Later term")
    venues: list[Venue] = Field(..., min_length=1, description="Venues averaged for term_change_in_venues; ignored for calls_minus_reports_change")
    sector_group: Literal["utilities_energy", "other", "difference"] | None = Field(
        None, description="For a sector-split model: the change within one sector group, or utilities and energy minus the other sectors")
    models: list[str] | None = Field(None, description="Model ids the contrast applies to; None means every model")

    @model_validator(mode="after")
    def _check(self) -> ContrastSpec:
        if self.term_a == self.term_z:
            raise ValueError(f"{self.name}: term_a and term_z are the same")
        return self


class InferenceSpec(_Frozen):
    """How uncertainty and multiple testing are handled."""

    resampling_unit: Literal["company"] = Field("company", description="Bootstrap draws whole companies with replacement")
    replicates: Annotated[int, Field(ge=200)] = Field(..., description="Bootstrap replicates")
    seed: int = Field(..., description="Seed of the bootstrap random generator")
    interval_level: Prob = Field(..., description="Coverage of the percentile interval, for example 0.95")
    cluster_robust_se: bool = Field(..., description="Also report analytic standard errors clustered by company (CR1)")
    adjustment: Literal["holm"] = Field("holm", description="Multiple-comparison adjustment")
    adjustment_family: Literal["outcomes_within_contrast_and_model"] = Field(
        "outcomes_within_contrast_and_model", description="Holm runs across the outcomes of one contrast in one model")


class ModelSpec(_Frozen):
    """One regression model, applied to every outcome in the plan."""

    model_id: str = Field(..., description="Short id, for example 'primary'")
    role: Literal["primary", "sensitivity"] = Field(..., description="The primary model carries the headline result")
    estimator: Literal["lpm_within", "conditional_logit"] = Field(
        ..., description="lpm_within: linear probability model, fixed effects removed by alternating demeaning; conditional_logit: logit conditioned on company")
    fixed_effects: list[FixedEffect] = Field(..., min_length=1, description="Fixed effects absorbed; 'company' must be present")
    reference_term: Term = Field(..., description="Term left out of the term indicators")
    reference_venue: Venue = Field(..., description="Venue left out of the venue indicators")
    term_by_venue: bool = Field(..., description="Include the term-by-venue interaction")
    sector_split: Literal["none", "utilities_energy_vs_other"] = Field(..., description="Add a term-by-sector-group interaction")
    weights: Literal["passage", "company_cell"] = Field(
        ..., description="passage: each passage counts once; company_cell: passages of one company, term and venue share a weight of 1")
    exclude_strata: list[str] = Field(..., description="Sampling strata left out (placement-drawn strata are always out)")
    description: str = Field(..., description="What the model adds or tests")
    replicates: Annotated[int, Field(ge=200)] | None = Field(None, description="Bootstrap replicates for this model if not the plan's (a slow model)")

    @model_validator(mode="after")
    def _check(self) -> ModelSpec:
        if "company" not in self.fixed_effects and "company_venue" not in self.fixed_effects:
            raise ValueError(f"{self.model_id}: a company fixed effect is required")
        if self.estimator == "conditional_logit" and {str(f) for f in self.fixed_effects} - {"company"}:
            raise ValueError(f"{self.model_id}: conditional logit conditions on company only")
        return self


class DataSnapshot(_Frozen):
    """The exact coded data a plan or run uses."""

    codes_file: str = Field(..., description="Repository-relative path of the committed codes table")
    codes_sha256: str = Field(..., pattern=r"^[0-9a-f]{64}$|^pending$", description="SHA-256 of the codes file, or 'pending' in a draft plan")
    codebook: str = Field(..., description="Codebook version, for example 'env-discourse-v1.2'")
    coding_pass: str = Field(..., description="Which coding the codes come from, for example 'first_pass' or 're_code_2026_11'")
    sector_file: str = Field(..., description="Repository-relative path of the company set that supplies sector")
    passages: Annotated[int, Field(ge=0)] = Field(..., description="Passages in the codes file (0 in a draft plan)")


class RegressionPlan(_Frozen):
    """The registered specification. Written and agreed before estimation."""

    plan_id: str = Field(..., description="Stable id, for example 'env-discourse-fe-v1'")
    status: Literal["draft", "registered"] = Field(..., description="draft until Oliver registers it")
    registered_by: str | None = Field(None, description="Who registered the plan; required when status is registered")
    question: str = Field(..., description="The question the regression answers, in one sentence")
    outcomes: list[OutcomeSpec] = Field(..., min_length=1, description="Outcomes; each model is fitted to each")
    models: list[ModelSpec] = Field(..., min_length=1, description="Primary model first, then sensitivity models")
    contrasts: list[ContrastSpec] = Field(..., min_length=1, description="Quantities reported for every model and outcome")
    inference: InferenceSpec = Field(..., description="Uncertainty and multiple-testing rules")
    data: DataSnapshot = Field(..., description="Input data")
    always_excluded_strata: list[str] = Field(..., description="Strata drawn because of their map placement, never in the regression")
    reporting_rules: list[str] = Field(..., description="Rules fixed in advance for what is reported and how")

    @model_validator(mode="after")
    def _check(self) -> RegressionPlan:
        ids = [m.model_id for m in self.models]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate model ids")
        if [m.role for m in self.models].count("primary") != 1:
            raise ValueError("exactly one primary model is required")
        names = [o.name for o in self.outcomes] + [c.name for c in self.contrasts]
        if len(set(names)) != len(names):
            raise ValueError("duplicate outcome or contrast names")
        for c in self.contrasts:
            if c.models is not None and set(c.models) - set(ids):
                raise ValueError(f"{c.name}: applies to unknown models {sorted(set(c.models) - set(ids))}")
        if self.status == "registered":
            if not self.registered_by:
                raise ValueError("a registered plan names who registered it")
            if self.data.codes_sha256 == "pending":
                raise ValueError("a registered plan pins the codes file hash")
        return self


class Coefficient(_Frozen):
    """One fitted coefficient."""

    name: str = Field(..., description="Coefficient name, for example 'term[trump_2]:venue[calls_prepared]'")
    estimate: float = Field(..., description="Point estimate, on the probability scale for lpm_within and the log-odds scale for conditional_logit")
    se_cluster: float | None = Field(None, ge=0.0, description="Company-clustered standard error, when requested")


class ContrastEstimate(_Frozen):
    """One contrast for one outcome in one model."""

    contrast: str = Field(..., description="ContrastSpec.name")
    estimate: float = Field(..., description="Point estimate")
    low: float = Field(..., description="Lower end of the bootstrap percentile interval")
    high: float = Field(..., description="Upper end of the bootstrap percentile interval")
    p_boot: Prob = Field(..., description="Two-sided bootstrap p-value")
    p_holm: Prob = Field(..., description="Holm-adjusted p across the plan's outcomes for this contrast and model")
    replicates_used: Annotated[int, Field(ge=0)] = Field(..., description="Replicates where the contrast was estimable")
    companies_identifying: Annotated[int, Field(ge=0)] = Field(..., description="Companies observed in both terms of the contrast in the relevant venues")

    @model_validator(mode="after")
    def _check(self) -> ContrastEstimate:
        if self.low > self.high:
            raise ValueError(f"{self.contrast}: interval low above high")
        if self.p_holm + 1e-12 < self.p_boot:
            raise ValueError(f"{self.contrast}: Holm p below raw p")
        return self


class SampleAccounting(_Frozen):
    """Where passages went between the codes file and the fitted model."""

    passages_in: Annotated[int, Field(ge=0)] = Field(..., description="Passages before any exclusion")
    excluded_by_stratum: dict[str, int] = Field(..., description="Passages removed per excluded stratum")
    dropped_singletons: Annotated[int, Field(ge=0)] = Field(..., description="Passages of companies seen in only one fixed-effect cell (they carry no within-company information)")
    passages_used: Annotated[int, Field(ge=0)] = Field(..., description="Passages in the fitted model")
    companies_used: Annotated[int, Field(ge=0)] = Field(..., description="Companies in the fitted model")
    cells: dict[str, int] = Field(..., description="Passages per 'term|venue' cell in the fitted model")

    @model_validator(mode="after")
    def _check(self) -> SampleAccounting:
        if self.passages_in - sum(self.excluded_by_stratum.values()) - self.dropped_singletons != self.passages_used:
            raise ValueError("sample accounting does not add up")
        if sum(self.cells.values()) != self.passages_used:
            raise ValueError("cells do not sum to passages_used")
        return self


class ModelFit(_Frozen):
    """One model fitted to one outcome."""

    model_id: str = Field(..., description="ModelSpec.model_id")
    outcome: str = Field(..., description="OutcomeSpec.name")
    sample: SampleAccounting = Field(..., description="Sample flow into this fit")
    outcome_mean: Prob = Field(..., description="Mean of the outcome in the fitted sample")
    r2_within: float | None = Field(None, description="Within R-squared for lpm_within; None for conditional_logit")
    coefficients: list[Coefficient] = Field(..., description="All fitted coefficients except absorbed fixed effects")
    contrasts: list[ContrastEstimate] = Field(..., description="One entry per ContrastSpec")
    warnings: list[str] = Field(..., description="Estimation warnings (non-convergence, empty cells); empty if none")


class RegressionRun(_Frozen):
    """One estimation of a plan, with everything needed to reproduce it."""

    plan: RegressionPlan = Field(..., description="The plan as estimated")
    plan_sha256: str = Field(..., pattern=r"^[0-9a-f]{64}$", description="SHA-256 of the plan JSON as committed")
    code_commit: str = Field(..., pattern=r"^[0-9a-f]{7,40}$", description="Commit of this repository the run used")
    script: str = Field(..., description="Repository-relative path of the estimating script")
    library_versions: dict[str, str] = Field(..., description="python, numpy, pandas and any estimation library")
    started_utc: str = Field(..., description="ISO time the run started")
    finished_utc: str = Field(..., description="ISO time the run finished")
    status: Literal["complete", "failed"] = Field(..., description="complete only when every model and outcome was fitted")
    failure_reason: str | None = Field(None, description="Why the run failed; None when complete")
    citable: bool = Field(..., description="True only for a complete run of a registered plan on re-coded data with a second-coder check")
    fits: list[ModelFit] = Field(..., description="One fit per model and outcome")

    @model_validator(mode="after")
    def _check(self) -> RegressionRun:
        want = {(m.model_id, o.name) for m in self.plan.models for o in self.plan.outcomes}
        got = [(f.model_id, f.outcome) for f in self.fits]
        if len(set(got)) != len(got):
            raise ValueError("duplicate fits")
        if self.status == "complete":
            if set(got) != want:
                raise ValueError(f"a complete run fits every model and outcome; missing {sorted(want - set(got))}, extra {sorted(set(got) - want)}")
            for f in self.fits:
                names = {c.name for c in self.plan.contrasts if c.models is None or f.model_id in c.models}
                if {c.contrast for c in f.contrasts} != names:
                    raise ValueError(f"{f.model_id}/{f.outcome}: contrasts do not match the plan")
            if self.failure_reason is not None:
                raise ValueError("a complete run has no failure reason")
        elif not self.failure_reason:
            raise ValueError("a failed run states its failure reason")
        if self.citable and (self.status != "complete" or self.plan.status != "registered"):
            raise ValueError("only a complete run of a registered plan can be citable")
        return self


def get_plan_v1() -> RegressionPlan:
    """The proposed plan, as a draft for Oliver to review and register. Pure."""
    placement = ["passing_cluster", "substantive_cluster", "passing_cluster_by_term"]
    census = ["company_panel_census", "company_panel_census2", "company_panel_census3"]

    def out(name: str, field: str, values: list[str], rel: Reliability, desc: str, negate: bool = False) -> OutcomeSpec:
        return OutcomeSpec(name=name, field=field, positive_values=values, negate=negate, reliability=rel, description=desc)
    outcomes = [
        out("label", "label", ["neither"], "stable", "uses the ESG or sustainability label", negate=True),
        out("climate_or_carbon", "climate_vocabulary", ["explicit_climate", "technical_carbon"], "stable", "explicit climate words or technical carbon terms"),
        out("explicit_climate", "climate_vocabulary", ["explicit_climate"], "stable", "names climate change, the climate crisis or global warming"),
        out("central", "env_role", ["central"], "drifted", "environment is the main subject"),
        out("passing_or_boilerplate", "env_role", ["passing", "boilerplate"], "drifted", "environment in passing or in stock wording"),
        out("policy_reference", "policy_reference", ["none"], "drifted", "refers to a law, rule, regulation, president or agreement", negate=True),
        out("any_anchor", "verifiability", ["none"], "stable", "offers a standard, assurance or company metric", negate=True),
        out("promotional", "tone", ["promotional"], "stable", "promotional tone"),
        out("claim_cue", "claim_cues", ["none"], "drifted", "a cue of a promotional or hard-to-check claim", negate=True),
    ]
    base = dict(estimator="lpm_within", reference_term="biden", reference_venue="reports", term_by_venue=True, sector_split="none", weights="passage")
    models = [
        ModelSpec(model_id="primary", role="primary", fixed_effects=["company", "coding_batch"], exclude_strata=[],
                  description="Company and coding-batch fixed effects; term, venue and term-by-venue indicators", **base),  # type: ignore[arg-type]
        ModelSpec(model_id="cell_weights", role="sensitivity", fixed_effects=["company", "coding_batch"], exclude_strata=[],
                  description="As primary, but each company-term-venue cell has weight 1, so talkative companies do not dominate",
                  **{**base, "weights": "company_cell"}),  # type: ignore[arg-type]
        ModelSpec(model_id="company_by_venue", role="sensitivity", fixed_effects=["company_venue", "coding_batch"], exclude_strata=[],
                  description="Separate company effects per venue: compares each company's calls with its own calls and reports with its own reports", **base),  # type: ignore[arg-type]
        ModelSpec(model_id="no_census", role="sensitivity", fixed_effects=["company", "coding_batch"], exclude_strata=census,
                  description="Drops the census strata, which were coded last", **base),  # type: ignore[arg-type]
        ModelSpec(model_id="sector_split", role="sensitivity", fixed_effects=["company", "coding_batch"], exclude_strata=[],
                  description="Adds a term-by-sector-group interaction: utilities and energy against all other sectors",
                  **{**base, "sector_split": "utilities_energy_vs_other"}),  # type: ignore[arg-type]
        ModelSpec(model_id="conditional_logit", role="sensitivity", estimator="conditional_logit", fixed_effects=["company"], reference_term="biden",
                  reference_venue="reports", term_by_venue=True, sector_split="none", weights="passage", exclude_strata=[], replicates=None,
                  description="Logit conditioned on company, for binary outcomes near 0 or 1 where a linear model fits poorly"),
    ]

    def c(name: str, kind: str, a: str, z: str, venues: list[Venue]) -> ContrastSpec:
        return ContrastSpec.model_validate({"name": name, "kind": kind, "term_a": a, "term_z": z, "venues": venues})
    contrasts = [c(f"calls_{a}_to_{z}", "term_change_in_venues", a, z, CALLS) for a, z in
                 [("obama", "trump_1"), ("trump_1", "biden"), ("biden", "trump_2"), ("trump_1", "trump_2")]]
    contrasts += [c(f"reports_{a}_to_{z}", "term_change_in_venues", a, z, ["reports"]) for a, z in [("biden", "trump_2"), ("trump_1", "trump_2")]]
    contrasts += [c(f"{v}_biden_to_trump_2", "term_change_in_venues", "biden", "trump_2", [v]) for v in CALLS]
    contrasts += [c(f"calls_minus_reports_{a}_to_{z}", "calls_minus_reports_change", a, z, CALLS) for a, z in [("biden", "trump_2"), ("trump_1", "trump_2")]]
    return RegressionPlan(
        plan_id="env-discourse-fe-v1", status="draft", registered_by=None,
        question="Within the same company, how do the shares of environmental language features change across presidential terms, and does the change differ between earnings calls and reports?",
        outcomes=outcomes, models=models, contrasts=contrasts,
        inference=InferenceSpec.model_validate({"replicates": 2000, "seed": 20261124, "interval_level": 0.95, "cluster_robust_se": True}),
        data=DataSnapshot(codes_file="results/corporate_presidential/env_discourse/inline/codes.csv", codes_sha256="pending",
                          codebook="env-discourse-v1.2", coding_pass="re_code_2026_11",
                          sector_file="results/corporate_presidential/case3_rebuild/extension/company_set.csv", passages=0),
        always_excluded_strata=placement,
        reporting_rules=[
            "The headline is the primary model's calls_biden_to_trump_2 and calls_minus_reports_biden_to_trump_2 contrasts; all others are reported in full alongside.",
            "Every contrast is reported for every outcome and model, significant or not.",
            "recast_as_efficiency is not an outcome until its definition is settled.",
            "Outcomes marked drifted are reported only after the re-code; their reliability is then updated to re_coded.",
            "Results are citable only after the second-coder check on the same codebook version.",
        ])


def get_plan_v2(codes_sha256: str, passages: int) -> RegressionPlan:
    """The plan as estimated: plan v1 with the re-coded fields marked re_coded, the merged v1.2
    codes pinned, three sector-group contrasts for the sector-split model, and registration by
    Oliver's instruction to run it. Pure."""
    v1 = get_plan_v1()
    outcomes = [o.model_copy(update={"reliability": "re_coded"}) if o.reliability == "drifted" else o for o in v1.outcomes]
    sector = [ContrastSpec.model_validate({"name": f"calls_biden_to_trump_2__{g}", "kind": "term_change_in_venues", "term_a": "biden",
                                           "term_z": "trump_2", "venues": CALLS, "sector_group": g, "models": ["sector_split"]})
              for g in ("utilities_energy", "other", "difference")]
    data = v1.data.model_copy(update={"codes_file": "results/corporate_presidential/env_discourse/inline/codes_v12.csv",
                                      "codes_sha256": codes_sha256, "coding_pass": "first pass, with eight fields re-coded under v1.2", "passages": passages})
    rules = v1.reporting_rules[:2] + [
        "recast_as_efficiency is not an outcome.",
        "The coding-batch effect is the sampling stratum, which is also the first-pass coding batch; the v1.2 fields were re-coded in one random order.",
        "Results stay exploratory and not citable until the second-coder check on the same codebook version.",
        "The conditional logit reports changes on the log-odds scale; every other model reports them on the probability scale."]
    models = [m.model_dump() | ({"replicates": 500} if m.estimator == "conditional_logit" else {}) for m in v1.models]
    rules.append("The conditional logit uses 500 bootstrap replicates (about 20 seconds per replicate across nine outcomes); the linear models use 2000.")
    d = v1.model_dump() | {"plan_id": "env-discourse-fe-v2", "status": "registered", "models": models,
                           "registered_by": "Oliver, by instruction to run the regression (TRACE trace_20261124_55b1a4 evt_001); specification written by Claude",
                           "outcomes": [o.model_dump() for o in outcomes], "contrasts": [c.model_dump() for c in [*v1.contrasts, *sector]],
                           "data": data.model_dump(), "reporting_rules": rules}
    return RegressionPlan.model_validate(d)  # validated, unlike model_copy


def main() -> None:
    """Side effect: writes the draft plan to ``results/.../env_discourse/regression/plan_v1.json``
    (temporary file, then rename)."""
    from pathlib import Path
    out = Path(__file__).resolve().parents[1] / "results" / "corporate_presidential" / "env_discourse" / "regression"
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "plan_v1.json.tmp"
    tmp.write_text(get_plan_v1().model_dump_json(indent=2) + "\n")
    tmp.replace(out / "plan_v1.json")


if __name__ == "__main__":
    main()
