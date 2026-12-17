"""Tests of the company fixed-effects regression schema (scripts/env_discourse_regression.py)
and its committed draft plan."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import env_discourse_regression as er  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
PLAN = REPO / "results/corporate_presidential/env_discourse/regression/plan_v1.json"


def get_fit(plan: er.RegressionPlan, model_id: str, outcome: str) -> er.ModelFit:
    """A minimal valid fit for one model and outcome. Pure."""
    sample = er.SampleAccounting(passages_in=10, excluded_by_stratum={"x": 2}, dropped_singletons=1, passages_used=7,
                                 companies_used=3, cells={"biden|reports": 4, "trump_2|reports": 3})
    cons = [er.ContrastEstimate(contrast=c.name, estimate=-0.1, low=-0.2, high=0.0, p_boot=0.04, p_holm=0.2,
                                replicates_used=2000, companies_identifying=3) for c in plan.contrasts]
    return er.ModelFit(model_id=model_id, outcome=outcome, sample=sample, outcome_mean=0.3, r2_within=0.1,
                       coefficients=[er.Coefficient(name="term[trump_2]", estimate=-0.1, se_cluster=0.05)], contrasts=cons, warnings=[])


def get_run(plan: er.RegressionPlan, fits: list[er.ModelFit], **kw: object) -> er.RegressionRun:
    """A run around ``fits``; keyword arguments override fields. Pure."""
    base: dict[str, object] = dict(plan=plan, plan_sha256="a" * 64, code_commit="abc1234", script="scripts/x.py",
                                   library_versions={"python": "3.12"}, started_utc="t0", finished_utc="t1",
                                   status="complete", failure_reason=None, citable=False, fits=fits)
    return er.RegressionRun.model_validate({**base, **kw})


def test_committed_plan_matches_code_and_is_a_draft():
    plan = er.get_plan_v1()
    assert er.RegressionPlan.model_validate_json(PLAN.read_text()) == plan
    assert plan.status == "draft" and plan.data.codes_sha256 == "pending"
    assert [m.role for m in plan.models].count("primary") == 1
    assert "recast_as_efficiency" not in {o.name for o in plan.outcomes}
    assert set(plan.always_excluded_strata) == {"passing_cluster", "substantive_cluster", "passing_cluster_by_term"}


def test_plan_rejects_bad_specs():
    plan = er.get_plan_v1()
    d = json.loads(plan.model_dump_json())
    with pytest.raises(ValidationError):
        er.RegressionPlan.model_validate({**d, "status": "registered", "registered_by": "oliver"})  # hash still pending
    with pytest.raises(ValidationError):
        er.RegressionPlan.model_validate({**d, "models": d["models"] + [d["models"][0]]})  # duplicate id
    with pytest.raises(ValidationError):
        er.ModelSpec.model_validate({**d["models"][0], "fixed_effects": ["coding_batch"]})  # no company effect
    with pytest.raises(ValidationError):
        er.ContrastSpec(name="x", kind="term_change_in_venues", term_a="biden", term_z="biden", venues=["reports"])
    with pytest.raises(ValidationError):
        er.OutcomeSpec.model_validate({**d["outcomes"][0], "extra": 1})


def test_run_must_be_complete_and_consistent():
    plan = er.get_plan_v1()
    fits = [get_fit(plan, m.model_id, o.name) for m in plan.models for o in plan.outcomes]
    run = get_run(plan, fits)
    assert er.RegressionRun.model_validate_json(run.model_dump_json()) == run
    with pytest.raises(ValidationError):
        get_run(plan, fits[:-1])  # a missing fit
    with pytest.raises(ValidationError):
        get_run(plan, fits, citable=True)  # draft plan cannot be citable
    with pytest.raises(ValidationError):
        get_run(plan, fits[:-1], status="failed")  # failed run without a reason
    assert get_run(plan, fits[:-1], status="failed", failure_reason="empty cell").status == "failed"
    with pytest.raises(ValidationError):
        er.SampleAccounting(passages_in=10, excluded_by_stratum={}, dropped_singletons=0, passages_used=9, companies_used=1, cells={"a": 9})
    with pytest.raises(ValidationError):
        er.ContrastEstimate(contrast="x", estimate=0, low=0.1, high=-0.1, p_boot=0.5, p_holm=0.5, replicates_used=1, companies_identifying=1)


def test_estimator_pieces():
    import numpy as np
    import run_env_discourse_regression as rr
    rng = np.random.default_rng(0)
    # Two-way demeaning removes both sets of means.
    g1, g2 = rng.integers(0, 5, 200), rng.integers(0, 3, 200)
    m = rng.normal(size=(200, 2)) + g1[:, None] + 2 * g2[:, None]
    d = rr.get_demeaned(m, [g1, g2], np.ones(200))
    for g in (g1, g2):
        for k in range(int(g.max()) + 1):
            assert np.allclose(d[g == k].mean(axis=0), 0, atol=1e-6)
    # With company effects only and one binary regressor, the estimate is the pooled within-company difference.
    comp = np.repeat(np.arange(40), 4)
    x = np.tile([0.0, 0.0, 1.0, 1.0], 40)[:, None]
    y = (0.3 + 0.2 * x[:, 0] + 0.01 * comp + rng.normal(scale=0.05, size=160))[:, None]
    b = rr.get_fit(x, y, [comp], np.ones(160))
    direct = np.mean([y[comp == c][x[comp == c, 0] == 1].mean() - y[comp == c][x[comp == c, 0] == 0].mean() for c in range(40)])
    assert abs(float(b[0, 0]) - direct) < 1e-9
    # Contrast weights: calls change averages the three call venues; calls minus reports subtracts the reports change.
    plan = er.get_plan_v2("a" * 64, 1)
    keys = [k for k in [(t, v) for t in er.TERMS for v in er.VENUES] if k != ("biden", "reports")]
    spec = {c.name: c for c in plan.contrasts}
    v = rr.get_contrast_vector(spec["calls_biden_to_trump_2"], keys)
    assert abs(v.sum()) < 1e-12 and abs(v[keys.index(("trump_2", "calls_prepared"))] - 1 / 3) < 1e-12
    w = rr.get_contrast_vector(spec["calls_minus_reports_biden_to_trump_2"], keys)
    assert abs(w[keys.index(("trump_2", "reports"))] + 1) < 1e-12  # biden|reports is the reference, so only trump_2|reports carries the reports term


def test_committed_run_is_complete_and_not_citable():
    path = REPO / "results/corporate_presidential/env_discourse/regression/run_v2.json"
    if not path.exists():
        pytest.skip("run not written yet")
    run = er.RegressionRun.model_validate_json(path.read_text())
    assert run.status == "complete" and not run.citable and run.plan.status == "registered"
    assert len(run.fits) == len(run.plan.models) * len(run.plan.outcomes)
