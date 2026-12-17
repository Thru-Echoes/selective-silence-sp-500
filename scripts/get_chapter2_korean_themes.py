"""Korean forest case: kept and flagged pledge sentences by theme, beside each theme's share of the
plan units. For Table 2.4 of dissertation Chapter 2 (what the pledges leave unsaid).

Reads the Korean study's own placement files, unchanged (Euclidean distance with pooled correction,
alpha 0.01, the filter the chapter reports): the 905 plan units with their theme, the 1,662 pledge
sentences with their theme, administration and keep flag, and the theme names from the per-president
placement workbooks. The folder is given by ``KOREAN_FOREST_SOURCE``. Writes counts only, no text.

Usage: python scripts/get_chapter2_korean_themes.py
Side effects: reads the source folder; writes ``results/korean_forest_pledges/themes.csv``,
``themes_by_administration.csv`` and ``record.json``.
Exports: ``get_theme_labels``, ``get_theme_table``, ``get_by_administration``, ``main``.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from source_combinations import records as rc  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results/korean_forest_pledges"
PLAN = "oos_viz_handoff_2026-06-18/reference_905_with_viz.csv"
PLEDGES = "oos_viz_handoff_2026-06-18/oos_pledges_1662_with_viz.csv"
WORKBOOKS = [
    f"projections_euclidean_filter_2026-05-14/{p}_projections_euclidean.xlsx"
    for p in ("Lee", "Park", "Moon")
]
STATUS = (
    "Counts computed for the chapter from the placement files of the Korean study "
    "(Euclidean distance, pooled correction, alpha 0.01). Pledge sentences, not legislators."
)


def get_source() -> Path:
    """The Korean study's folder from KOREAN_FOREST_SOURCE; stops when unset or incomplete."""
    v = os.environ.get("KOREAN_FOREST_SOURCE")
    if not v:
        raise SystemExit("set KOREAN_FOREST_SOURCE to the Korean study's placement folder")
    src = Path(v).expanduser()
    for rel in (PLAN, PLEDGES, *WORKBOOKS):
        if not (src / rel).is_file():
            raise SystemExit(f"missing {rel} in KOREAN_FOREST_SOURCE")
    return src


def get_theme_labels(source: Path) -> dict[int, str]:
    """Theme number (1 to 8) to name, from the three workbooks; raises ValueError when they name a
    theme differently. Reads three files."""
    out: dict[int, str] = {}
    for rel in WORKBOOKS:
        x = pd.read_excel(source / rel, usecols=["cluster_k", "cluster_label"])
        for k, lab in x.drop_duplicates("cluster_k").itertuples(index=False):
            if out.setdefault(int(k), str(lab)) != str(lab):
                raise ValueError(f"theme {k} is named differently in {rel}")
    if sorted(out) != list(range(1, 9)):
        raise ValueError(f"themes found: {sorted(out)}")
    return out


def get_theme_table(
    plan: pd.DataFrame, pledges: pd.DataFrame, labels: dict[int, str]
) -> pd.DataFrame:
    """One row per theme and a total row: plan units and pledges placed, kept and flagged, with
    shares. ``plan`` has cluster_k; ``pledges`` has cluster_k and keep_E_pooled_p99. Pure."""
    keep = pledges["keep_E_pooled_p99"].astype(bool)
    rows = []
    for k in sorted(labels):
        p, kept = pledges["cluster_k"] == k, keep & (pledges["cluster_k"] == k)
        rows.append(
            {
                "theme": k,
                "label": labels[k],
                "plan_units": int((plan["cluster_k"] == k).sum()),
                "pledges_placed": int(p.sum()),
                "pledges_kept": int(kept.sum()),
                "pledges_flagged": int((p & ~keep).sum()),
            }
        )
    t = pd.DataFrame(rows)
    t["plan_share"] = t.plan_units / t.plan_units.sum()
    t["share_of_kept"] = t.pledges_kept / t.pledges_kept.sum()
    t["share_of_flagged"] = t.pledges_flagged / t.pledges_flagged.sum()
    t["kept_rate"] = t.pledges_kept / t.pledges_placed
    t["kept_share_over_plan_share"] = t.share_of_kept / t.plan_share
    total = {
        "theme": "total",
        "label": "",
        **{
            c: int(t[c].sum())
            for c in ("plan_units", "pledges_placed", "pledges_kept", "pledges_flagged")
        },
        "plan_share": 1.0,
        "share_of_kept": 1.0,
        "share_of_flagged": 1.0,
        "kept_rate": t.pledges_kept.sum() / t.pledges_placed.sum(),
        "kept_share_over_plan_share": 1.0,
    }
    return pd.concat([t.astype({"theme": object}), pd.DataFrame([total])], ignore_index=True)


def get_by_administration(pledges: pd.DataFrame) -> pd.DataFrame:
    """Pledges placed, kept and flagged by administration and theme. Pure."""
    keep = pledges["keep_E_pooled_p99"].astype(bool)
    g = pledges.assign(kept=keep, flagged=~keep).groupby(["president", "cluster_k"])
    out = g.agg(
        pledges_placed=("kept", "size"),
        pledges_kept=("kept", "sum"),
        pledges_flagged=("flagged", "sum"),
    ).reset_index()
    return out.rename(columns={"president": "administration", "cluster_k": "theme"})


def main() -> None:
    """See the module docstring for side effects."""
    src = get_source()
    plan, pledges = pd.read_csv(src / PLAN), pd.read_csv(src / PLEDGES)
    labels = get_theme_labels(src)
    themes, by_admin = get_theme_table(plan, pledges, labels), get_by_administration(pledges)
    if (len(plan), len(pledges), int(pledges["keep_E_pooled_p99"].sum())) != (905, 1662, 1143):
        raise SystemExit(
            "the source files do not hold 905 plan units, 1,662 pledges and 1,143 kept"
        )
    OUT.mkdir(parents=True, exist_ok=True)
    for name, frame in (("themes.csv", themes), ("themes_by_administration.csv", by_admin)):
        tmp = OUT / (name + ".tmp")
        frame.to_csv(tmp, index=False)
        tmp.replace(OUT / name)
    commit, dirty = rc.get_code_state(REPO)
    record = rc.StepRecord(
        step="chapter2_korean_pledges_by_theme",
        script="scripts/get_chapter2_korean_themes.py",
        code_commit=commit,
        code_dirty=dirty,
        inputs=[
            rc.get_file_ref(r, src / rel, REPO, None)
            for r, rel in (
                ("plan_units", PLAN),
                ("pledges", PLEDGES),
                *(("theme_names", w) for w in WORKBOOKS),
            )
        ],
        outputs=[
            rc.get_file_ref("table", OUT / n, REPO, None)
            for n in ("themes.csv", "themes_by_administration.csv")
        ],
        seeds={},
        parameters={
            "filter": "Euclidean, pooled correction, alpha 0.01 (keep_E_pooled_p99)",
            "status": STATUS,
        },
        environment=rc.get_versions(),
        created_at_utc=rc.get_now(),
        notes=[
            "Theme names are the gpt-5.4-mini labels, which the Korean paper's Table 3 uses "
            "(its Table S3.1)."
        ],
    )
    rc.set_record(OUT, record)
    print(themes.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
