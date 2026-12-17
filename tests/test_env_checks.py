"""Tests for the checks and estimates of the environmental language measure (scripts/run_env_checks.py).

Small made-up inputs with known answers: the weighted share, the bootstrap interval around it,
the exclusion of reference-only passages, and the stratified check-sample allocation.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from run_env_checks import CHECK_ALLOC, MEASURES, get_check_sample, get_estimates, get_indicators, get_weighted_share  # noqa: E402


def get_codes(n: int, env_every: int) -> pd.DataFrame:
    """Made-up codes: every ``env_every``-th passage environmental. Pure."""
    return pd.DataFrame({
        "id": [f"p{i}" for i in range(n)], "environmental": [i % env_every == 0 for i in range(n)], "energy": False,
        "subtopics": ["climate" if i % env_every == 0 else "" for i in range(n)], "stance": ["pro_environmental" if i % env_every == 0 else "none" for i in range(n)],
        "disaster_weather": False, "reference_only": [i == 0 for i in range(n)]})


def test_weighted_share() -> None:
    """Weights count passages in proportion to their inverse selection probability."""
    assert get_weighted_share(np.array([1, 0]), np.array([1.0, 1.0])) == 0.5
    assert get_weighted_share(np.array([1, 0]), np.array([3.0, 1.0])) == 0.75


def test_indicators_and_reference_only() -> None:
    """Subtopic and stance indicators; reference-only passages drop out of every measure when asked."""
    ind = get_indicators(get_codes(10, 5))
    assert ind.environmental.sum() == 2 and ind.sub_climate.sum() == 2 and ind.stance_pro_environmental.sum() == 2
    ind_x = get_indicators(get_codes(10, 5), exclude_reference_only=True)
    assert ind_x.environmental.sum() == 1 and len(ind_x) == 10


def test_estimates_interval_contains_share_and_narrows() -> None:
    """The interval contains the point estimate and narrows with more documents."""
    def run(n_docs: int) -> pd.Series:
        codes = get_codes(n_docs * 4, 4)
        d = codes[["id"]].merge(get_indicators(codes), on="id").assign(
            parent=[f"d{i // 4}" for i in range(n_docs * 4)], w=1.0, part="calls", term="biden")
        e = get_estimates(d, ["part", "term"], 200, 1)
        return e[e.measure == "environmental"].iloc[0]

    small, big = run(10), run(200)
    assert small.lo95 <= small.share <= small.hi95
    assert abs(small.share - 0.25) < 1e-9
    assert (big.hi95 - big.lo95) <= (small.hi95 - small.lo95)
    assert set(MEASURES) >= {"environmental", "energy", "stance_anti_environmental"}


def test_check_sample_allocation() -> None:
    """Per part, term and stratum: the sol quota, with Claude's quota nested at the front."""
    rows = [{"id": f"x{i}", "part": "calls", "term": "obama", "matched": i % 2 == 0} for i in range(400)]
    c = get_check_sample(pd.DataFrame(rows), 3)
    m = c[c.matched]
    u = c[~c.matched]
    assert len(m) == CHECK_ALLOC["sol"][True] and len(u) == CHECK_ALLOC["sol"][False]
    assert int(m.to_claude.sum()) == CHECK_ALLOC["claude"][True] and int(u.to_claude.sum()) == CHECK_ALLOC["claude"][False]
