"""Candidates for the worked-example box of dissertation Chapter 2 (item E of
``docs/2026-11-25-chapter2-additions-plan.md``).

Three Korean sets, one for each of the three themes with the most plan units among those with at
least 30 kept and 30 flagged pledge sentences. Each set has a plan unit near the theme's centre
(distance below the theme's median on the 18-dimension map), a kept pledge with a filter score
below the median of the theme's kept pledges, and a flagged pledge with a score above the median
of its flagged pledges. Scores and filter decisions are the Korean study's own (Euclidean, pooled
correction, alpha 0.01). One AI-art set: the topic that receives the most artist probes on the
benchmark's seed-set A map, a public passage near its centre, an artist probe placed in it, and a
public passage from a topic that receives no artist probe.

Seeds: position 72 of ``seeds/analysis_seed_manifest_v2.json``.
Side effects: reads the Korean folder (``KOREAN_FOREST_SOURCE``), REAP's cached AI-art snapshots
and committed AI-art results; writes ``results/korean_forest_pledges/worked_example/candidates.csv``
and ``record.json`` (no text), and the local ``$REAP_DATA/chapter2_additions/worked_example/
candidates.md`` (the text).
Exports: ``get_thresholds``, ``get_korean_sets``, ``get_ai_art_set``, ``main``.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from chapter2_additions import reference as rf  # noqa: E402
from source_combinations import records as rc  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results/korean_forest_pledges/worked_example"
SEED_POSITION = 72
MIN_EACH, N_THEMES = 30, 3
PLAN = "oos_viz_handoff_2026-06-18/reference_905_with_viz.csv"
PLEDGES = "oos_viz_handoff_2026-06-18/oos_pledges_1662_with_viz.csv"


def get_thresholds(pledges: pd.DataFrame) -> dict[int, tuple[float, float]]:
    """For each theme, the largest kept score and the smallest flagged score. Raises ValueError
    naming the theme when a kept score is not below every flagged score, so that the keep flag is a
    threshold on the score. Pure."""
    out = {}
    for k, g in pledges.groupby("cluster_k"):
        keep = g["keep_E_pooled_p99"].to_numpy().astype(bool)
        score = g["d_E_pooled"].to_numpy().astype(float)
        hi = float(score[keep].max()) if keep.any() else -np.inf
        lo = float(score[~keep].min()) if (~keep).any() else np.inf
        if hi >= lo:
            raise ValueError(f"theme {k}: a kept score {hi} is not below the flagged score {lo}")
        out[int(str(k))] = (hi, lo)
    return out


def _draw(rng: np.random.Generator, frame: pd.DataFrame) -> pd.Series:
    return frame.iloc[int(rng.integers(len(frame)))]


def get_korean_sets(
    plan: pd.DataFrame, coords: np.ndarray, pledges: pd.DataFrame, labels: dict[int, str], seed: int
) -> pd.DataFrame:
    """Three candidate sets. ``plan`` holds cluster_k in the row order of ``coords``. Pure given
    the seed."""
    rng = np.random.default_rng(seed)
    thr = get_thresholds(pledges)
    keep = pledges["keep_E_pooled_p99"].astype(bool)
    counts = pd.DataFrame(
        {
            "units": plan.groupby("cluster_k").size(),
            "kept": pledges[keep].groupby("cluster_k").size(),
            "flagged": pledges[~keep].groupby("cluster_k").size(),
        }
    ).fillna(0)
    ok = counts[(counts.kept >= MIN_EACH) & (counts.flagged >= MIN_EACH)]
    themes = [
        int(str(t))
        for t in pd.DataFrame(ok).sort_values(by="units", ascending=False).index[:N_THEMES]
    ]
    rows = []
    for i, t in enumerate(themes):
        mask = (plan["cluster_k"] == t).to_numpy()
        dist = np.linalg.norm(coords[mask] - coords[mask].mean(axis=0), axis=1)
        units = plan[mask].assign(score=dist, row=np.flatnonzero(mask))
        unit = _draw(rng, pd.DataFrame(units[units.score < np.median(dist)]))
        pt = pd.DataFrame(pledges[pledges.cluster_k == t]).assign(row=lambda d: d.index)
        kept = pd.DataFrame(pt[pt.keep_E_pooled_p99.astype(bool)])
        flagged = pd.DataFrame(pt[~pt.keep_E_pooled_p99.astype(bool)])
        k_pick = _draw(rng, pd.DataFrame(kept[kept.d_E_pooled < kept.d_E_pooled.median()]))
        f_pick = _draw(rng, pd.DataFrame(flagged[flagged.d_E_pooled > flagged.d_E_pooled.median()]))
        common = {
            "set": f"korean_{i + 1}",
            "theme": t,
            "label": labels[t],
            "threshold_low": thr[t][0],
            "threshold_high": thr[t][1],
        }
        rows += [
            common
            | {
                "role": "reference",
                "row": int(unit.row),
                "score": float(unit.score),
                "score_kind": "distance to the theme's centre on the map",
            },
            common
            | {
                "role": "kept",
                "row": int(k_pick.row),
                "score": float(k_pick.d_E_pooled),
                "score_kind": "filter score d_E_pooled",
                "administration": k_pick.president,
            },
            common
            | {
                "role": "flagged",
                "row": int(f_pick.row),
                "score": float(f_pick.d_E_pooled),
                "score_kind": "filter score d_E_pooled",
                "administration": f_pick.president,
            },
        ]
    return pd.DataFrame(rows)


def get_ai_art_set(
    ref_labels: np.ndarray,
    ref_coords: np.ndarray,
    probe_topics: np.ndarray,
    probe_coords: np.ndarray,
    terms: dict[int, str],
    seed: int,
) -> pd.DataFrame:
    """The AI-art set on one seed set's map. Pure given the seed."""
    rng = np.random.default_rng(seed + 1)
    k = int(ref_labels.max()) + 1
    n = np.bincount(probe_topics, minlength=k)
    top = int(np.argmax(n))
    centre = ref_coords[ref_labels == top].mean(axis=0)
    idx = np.flatnonzero(ref_labels == top)
    dist = np.linalg.norm(ref_coords[idx] - centre, axis=1)
    near = idx[dist < np.median(dist)]
    ref_row = int(near[rng.integers(len(near))])
    probes = np.flatnonzero(probe_topics == top)
    probe_row = int(probes[rng.integers(len(probes))])
    empty = [t for t in range(k) if n[t] == 0]
    biggest_empty = max(empty, key=lambda t: int((ref_labels == t).sum()))
    pool = np.flatnonzero(ref_labels == biggest_empty)
    other = int(pool[rng.integers(len(pool))])

    def d(c: np.ndarray, t: int) -> float:
        return float(np.linalg.norm(c - ref_coords[ref_labels == t].mean(axis=0)))

    base = {
        "set": "ai_art",
        "label": "",
        "threshold_low": np.nan,
        "threshold_high": np.nan,
        "score_kind": "distance to the topic's centre on the seed-set A map",
    }
    return pd.DataFrame(
        [
            base
            | {
                "role": "reference",
                "theme": top,
                "row": ref_row,
                "score": d(ref_coords[ref_row], top),
                "topic_terms": terms[top],
                "probes_in_topic": int(n[top]),
            },
            base
            | {
                "role": "placed",
                "theme": top,
                "row": probe_row,
                "score": d(probe_coords[probe_row], top),
                "topic_terms": terms[top],
                "probes_in_topic": int(n[top]),
            },
            base
            | {
                "role": "reference_without_probes",
                "theme": biggest_empty,
                "row": other,
                "score": d(ref_coords[other], biggest_empty),
                "topic_terms": terms[biggest_empty],
                "probes_in_topic": 0,
            },
        ]
    )


def main() -> None:
    """See the module docstring for side effects."""
    import get_chapter2_korean_themes as kt
    from reap.datasets import load_ai_art, load_ai_art_oos_artist
    from reap.labeling import label_clusters_ctfidf

    src = kt.get_source()
    data = Path(os.environ["REAP_DATA"]).expanduser()
    seed = rf.get_research_seeds(REPO)[SEED_POSITION]
    plan, pledges = pd.read_csv(src / PLAN), pd.read_csv(src / PLEDGES)
    z = np.load(src / "reference.npz", allow_pickle=True)
    if not np.array_equal(z["cluster_labels"], plan["cluster_0idx"].to_numpy()):
        raise SystemExit("reference.npz and the plan-unit table are not in the same order")
    labels = kt.get_theme_labels(src)
    korean = get_korean_sets(plan, np.asarray(z["consensus_nd"]), pledges, labels, seed)
    art_ref, art_probe = load_ai_art(), load_ai_art_oos_artist()
    a_lab = np.load(REPO / "results/ai_art/reap/set_A/consensus_labels.npy")
    a_emb = np.load(REPO / "results/ai_art/reap/set_A/consensus_embedding.npy")
    head = REPO / "results/projection_head/ai_art/oos_demo/set_A"
    topics, coords = (
        np.load(head / "assignment_artist.npy"),
        np.load(head / "projection_artist.npy"),
    )
    terms = {
        int(r.cluster): ", ".join(t.term for t in r.top_terms[:8])
        for r in label_clusters_ctfidf(list(art_ref.texts or []), a_lab, top_n=8)
    }
    art = get_ai_art_set(a_lab, a_emb, topics, coords, terms, seed)
    cands = pd.concat([korean, art], ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = OUT / "candidates.csv.tmp"
    cands.to_csv(tmp, index=False)
    tmp.replace(OUT / "candidates.csv")
    lines = [
        "# Worked-example candidates (local, holds text)",
        "",
        "Korean text as in the study's files. English: machine draft, unchecked: a Korean reader "
        "must check it before the box is printed.",
        "",
    ]
    texts: dict[str, Any] = {
        "reference": plan["text"],
        "kept": pledges["text"],
        "flagged": pledges["text"],
    }
    for r in cands.to_dict("records"):
        if r["set"] == "ai_art":
            text = (
                (art_probe.texts or [])[r["row"]]
                if r["role"] == "placed"
                else (art_ref.texts or [])[r["row"]]
            )
            lines.append(
                f"## {r['set']} / {r['role']} / topic {r['theme']} ({r['topic_terms']}); "
                f"artist probes in topic: {r['probes_in_topic']}; score {r['score']:.3f}"
            )
        else:
            text = texts[r["role"]].iloc[r["row"]]
            lines.append(
                f"## {r['set']} / {r['role']} / theme {r['theme']} {r['label']}; "
                f"score {r['score']:.3f}; "
                f"theme threshold between {r['threshold_low']:.3f} and {r['threshold_high']:.3f}"
            )
        lines += ["", str(text), "", "English draft: (to add)", ""]
    local = data / "chapter2_additions/worked_example"
    local.mkdir(parents=True, exist_ok=True)
    (local / "candidates.md").write_text("\n".join(lines))
    commit, dirty = rc.get_code_state(REPO)
    rc.set_record(
        OUT,
        rc.StepRecord(
            step="chapter2_worked_example_candidates",
            script="scripts/get_chapter2_worked_example.py",
            code_commit=commit,
            code_dirty=dirty,
            inputs=[
                rc.get_file_ref(r, src / p, REPO, data)
                for r, p in (
                    ("plan_units", PLAN),
                    ("pledges", PLEDGES),
                    ("korean_map", "reference.npz"),
                )
            ]
            + [
                rc.get_file_ref("ai_art", p, REPO, data)
                for p in (
                    REPO / "results/ai_art/reap/set_A/consensus_labels.npy",
                    head / "assignment_artist.npy",
                )
            ],
            outputs=[
                rc.get_file_ref("candidates", OUT / "candidates.csv", REPO, data),
                rc.get_file_ref("local_text", local / "candidates.md", REPO, data),
            ],
            seeds={
                "manifest": "seeds/analysis_seed_manifest_v2.json",
                "positions": {"draw": SEED_POSITION},
                "values": {"draw": seed},
            },
            parameters={
                "min_kept_and_flagged": MIN_EACH,
                "themes": N_THEMES,
                "korean_filter": "Euclidean, pooled correction, alpha 0.01",
                "ai_art_map": "chapter benchmark seed set A, default head; not the paper's head",
            },
            environment=rc.get_versions(),
            created_at_utc=rc.get_now(),
            notes=[
                "Oliver chooses among the candidates. AI-art topics are shown by their terms; "
                "the human-verified topic labels are not on this branch."
            ],
        ),
    )
    print(cands.drop(columns=["label"]).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
