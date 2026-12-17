"""Power for the corporate panel: how many companies a within-company design needs.

The case study's corporate claim is a change in where a company's language
sits between administrations, measured within each company (each company is
compared with itself). Treating each company's change as one observation,
this is a one-sample t test on the company-level differences. Effects are
standardised (Cohen's d: mean change divided by the spread of changes across
companies). The script reports, for 80% and 90% power:

- the companies needed for d = 0.3, 0.4, 0.5, 0.6, 0.8, at alpha 0.05 and at
  alpha 0.05/3 (three administration changes, Bonferroni, the strictest step
  of Holm), and
- the smallest detectable d for 20, 30, 40, 60, 80, 100 and 130 companies;
- for a contrast between two sector groups of equal size (two-sample t), the
  companies needed per group for d = 0.6, 0.8 and 1.0.

Exact noncentral-t calculations (scipy). Output:
``results/corporate_presidential/source_updates/panel_power/`` (``power.json``,
``bundle.json``).

Side effects: writes the outputs above.
"""

from __future__ import annotations

import json
import math
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import scipy
from scipy import stats

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results" / "corporate_presidential" / "source_updates" / "panel_power"
ALPHAS = {"0.05": 0.05, "0.05/3": 0.05 / 3}
POWERS = (0.8, 0.9)


def get_power(n: float, d: float, alpha: float, groups: int = 1) -> float:
    """Two-sided power of a t test. Pure.

    ``groups=1``: one-sample test on ``n`` company-level changes (df n-1,
    noncentrality d*sqrt(n)). ``groups=2``: two groups of ``n`` each (df 2n-2,
    noncentrality d*sqrt(n/2)).
    """
    df = n - 1 if groups == 1 else 2 * n - 2
    nc = d * math.sqrt(n) if groups == 1 else d * math.sqrt(n / 2)
    crit = float(stats.t.ppf(1 - alpha / 2, df))
    return float(stats.nct.sf(crit, df, nc) + stats.nct.cdf(-crit, df, nc))


def get_n_needed(d: float, alpha: float, power: float, groups: int = 1) -> int:
    """Smallest n (companies, or companies per group) reaching ``power``. Pure."""
    n = 3
    while get_power(n, d, alpha, groups) < power:
        n += 1
    return n


def get_min_d(n: int, alpha: float, power: float) -> float:
    """Smallest standardised within-company change detectable with ``n`` companies. Pure."""
    lo, hi = 0.0, 5.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if get_power(n, mid, alpha) < power:
            lo = mid
        else:
            hi = mid
    return round(hi, 3)


def get_n_per_group(d: float, alpha: float, power: float) -> int:
    """Companies per group for a two-group contrast of equal sizes. Pure."""
    return get_n_needed(d, alpha, power, groups=2)


def main() -> int:
    """Compute and write the power tables. Side effects: writes files."""
    result = {
        "within_company_n_needed": {
            f"power {p}": {
                f"alpha {a}": {f"d {d}": get_n_needed(d, av, p) for d in (0.3, 0.4, 0.5, 0.6, 0.8)}
                for a, av in ALPHAS.items()
            }
            for p in POWERS
        },
        "within_company_min_d": {
            f"power {p}": {
                f"alpha {a}": {
                    f"n {n}": get_min_d(n, av, p) for n in (20, 30, 40, 60, 80, 100, 130)
                }
                for a, av in ALPHAS.items()
            }
            for p in POWERS
        },
        "two_group_n_per_group": {
            f"power {p}": {f"d {d}": get_n_per_group(d, 0.05, p) for d in (0.6, 0.8, 1.0)}
            for p in POWERS
        },
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "power.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    sha = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True
    ).stdout.strip()
    (OUT / "bundle.json").write_text(
        json.dumps(
            {
                "record_format": "source-census-record/1.0",
                "status": "EXPLORATORY",
                "script": "scripts/panel_power.py",
                "code": {"commit": sha},
                "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "method": "noncentral t, two-sided, scipy.stats.nct",
                "environment": {
                    "python": platform.python_version(),
                    "scipy": scipy.__version__,
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
