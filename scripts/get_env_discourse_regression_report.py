"""Tables of the company fixed-effects run for its README.

Reads ``results/corporate_presidential/env_discourse/regression/run_v2.json`` (validated as a
``RegressionRun``) and prints markdown tables of the headline contrasts for every model and
outcome. ``main`` writes them into the README between the markers ``<!-- tables -->`` and
``<!-- /tables -->``, so every number in the README is generated from the run.

Usage: python scripts/get_env_discourse_regression_report.py
Exports: ``get_table``, ``main``.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import env_discourse_regression as er  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results" / "corporate_presidential" / "env_discourse" / "regression"
HEADLINE = ["calls_biden_to_trump_2", "calls_trump_1_to_trump_2", "calls_obama_to_trump_1", "calls_trump_1_to_biden",
            "reports_biden_to_trump_2", "calls_minus_reports_biden_to_trump_2", "calls_prepared_biden_to_trump_2",
            "calls_answers_biden_to_trump_2", "calls_questions_biden_to_trump_2"]
SECTOR = ["calls_biden_to_trump_2__utilities_energy", "calls_biden_to_trump_2__other", "calls_biden_to_trump_2__difference"]


def _cell(c: er.ContrastEstimate) -> str:
    p = "<0.001" if c.p_holm < 0.001 else f"{c.p_holm:.3g}"
    return f"{c.estimate:+.3f} [{c.low:+.3f}, {c.high:+.3f}] p {p}"


def get_table(run: er.RegressionRun, model_id: str, contrasts: list[str]) -> str:
    """Markdown table: one row per outcome, one column per contrast (estimate, interval, Holm p). Pure."""
    fits = [f for f in run.fits if f.model_id == model_id]
    cols = [c for c in contrasts if any(x.contrast == c for f in fits for x in f.contrasts)]
    lines = ["| outcome | " + " | ".join(c.replace("_", " ") for c in cols) + " |", "|---|" + "---|" * len(cols)]
    for f in fits:
        by = {x.contrast: x for x in f.contrasts}
        lines.append(f"| {f.outcome} | " + " | ".join(_cell(by[c]) for c in cols) + " |")
    return "\n".join(lines)


def main() -> None:
    """Side effect: rewrites the tables section of the regression README."""
    run = er.RegressionRun.model_validate_json((OUT / "run_v2.json").read_text())
    parts = []
    for m in run.plan.models:
        s = next(f.sample for f in run.fits if f.model_id == m.model_id)
        scale = "log-odds" if m.estimator == "conditional_logit" else "probability"
        parts.append(f"### {m.model_id} ({scale} scale)\n\n{m.description}. Passages used {s.passages_used}, companies {s.companies_used}, "
                     f"dropped as single-cell companies {s.dropped_singletons}.\n\n" + get_table(run, m.model_id, HEADLINE + SECTOR))
    body = "\n\n".join(parts)
    readme = OUT / "README.md"
    text = readme.read_text()
    a, b = text.index("<!-- tables -->") + len("<!-- tables -->"), text.index("<!-- /tables -->")
    readme.write_text(text[:a] + "\n\n" + body + "\n\n" + text[b:])
    print(body[:3000])


if __name__ == "__main__":
    main()
