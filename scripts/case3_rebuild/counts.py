"""How often the subject comes up, over everything eligible. EXPLORATORY.

Cluster sizes on a map cannot say how often presidents or companies speak
about climate or energy: a map is formed from a designed sample. These counts
use every labelled passage of the labelling design. A passage labelled as part
of a random share stands for one over that share passages of its stratum (a
source group and candidate route), so totals are estimates for all eligible
text, with a standard error from the sampled strata.

Exports: ``FLAGS``, ``get_flags``, ``get_estimates``, ``get_parent_counts``, ``get_parent_flags``, ``get_flag_counts``, ``get_question_counts``,
``get_concentration``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

FLAGS = (
    "in_scope", "climate", "energy_only", "other_environment", "central", "part", "passing",
    "commitment", "action", "claim", "question", "boilerplate",
)


def get_flags(labels: pd.DataFrame) -> pd.DataFrame:
    """Indicator columns ``FLAGS`` for a frame of labels (climate, energy, other_environment, extent,
    kind, boilerplate). Extent and kind indicators count in-scope passages only. Pure."""
    out = labels.copy()
    scope = out["climate"].astype(bool) | out["energy"].astype(bool)
    out["in_scope"] = scope
    out["energy_only"] = out["energy"].astype(bool) & ~out["climate"].astype(bool)
    out["climate"] = out["climate"].astype(bool)
    out["other_environment"] = out["other_environment"].astype(bool)
    out["boilerplate"] = out["boilerplate"].astype(bool)
    for value in ("central", "part", "passing"):
        out[value] = scope & (out["extent"] == value)
    for value in ("commitment", "action", "claim", "question"):
        out[value] = scope & (out["kind"] == value)
    return out


def get_estimates(frame: pd.DataFrame, sizes: dict[str, int], rates: dict[str, float], flags: tuple[str, ...] = FLAGS) -> dict[str, Any]:
    """Estimated totals of each flag over all eligible passages of ``frame``'s strata. Pure.

    ``flags`` names the indicator columns to estimate (``FLAGS`` unless given).

    ``frame`` holds the labelled passages of the design (columns ``stratum`` and ``FLAGS``);
    ``sizes`` the number of eligible passages per stratum and ``rates`` the share of each stratum
    that was labelled by design (1.0: all of it). Per flag: ``total`` (sum over strata of stratum
    size times the labelled share with the flag), ``se`` (from the strata labelled in part,
    with the finite-population correction) and ``found`` (labelled passages with the flag).
    Also ``eligible`` and ``labelled``. A stratum with eligible passages and none labelled adds
    nothing and is listed in ``unlabelled_strata``.
    """
    out: dict[str, Any] = {"eligible": int(sum(sizes.values())), "labelled": int(len(frame)), "unlabelled_strata": []}
    totals = {f: 0.0 for f in flags}
    variances = {f: 0.0 for f in flags}
    found = {f: 0 for f in flags}
    groups = {str(k): v for k, v in frame.groupby("stratum")}
    for stratum, size in sizes.items():
        sub = groups.get(stratum)
        if sub is None or not len(sub):
            if size:
                out["unlabelled_strata"].append(stratum)
            continue
        n = len(sub)
        full = rates.get(stratum, 0.0) >= 1.0 or n >= size
        for f in flags:
            k = int(np.asarray(sub[f]).sum())
            p = k / n
            found[f] += k
            totals[f] += size * p
            if not full and n > 1:
                variances[f] += size * size * (1 - n / size) * p * (1 - p) / (n - 1)
    for f in flags:
        out[f] = {"total": round(totals[f]), "se": round(variances[f] ** 0.5), "found": found[f]}
    return out


def get_parent_counts(table: pd.DataFrame, labelled: pd.DataFrame) -> dict[str, int]:
    """Documents or calls with at least one labelled in-scope passage. Pure.

    ``table`` holds every eligible passage (parent); ``labelled`` the labelled ones with ``FLAGS``.
    Passages that were not labelled can only add documents, so these are lower bounds.
    """
    scope = labelled.loc[labelled["in_scope"]]
    return {
        "parents": len(set(table["parent"])),
        "with_in_scope": len(set(scope["parent"])),
        "with_climate": len(set(scope.loc[scope["climate"], "parent"])),
        "with_central_or_part": len(set(scope.loc[scope["central"] | scope["part"], "parent"])),
    }


def get_parent_flags(table: pd.DataFrame, labelled: pd.DataFrame) -> pd.DataFrame:
    """One row per document or call: what it is, when, whose, and whether any of its labelled
    passages is in scope or about climate. Pure.

    ``table`` holds every eligible passage (parent, group, owner, term, year); ``labelled`` the
    labelled ones with ``FLAGS``. Output columns: parent, kind ('calls' for the three call groups,
    else the group), owner, term, year, date when the table has one, in_scope, climate. Passages that were not labelled can only
    add documents, so the flags are lower bounds.
    """
    kind = ["calls" if str(g).startswith("calls_") else str(g) for g in table["group"]]
    keep = ["parent", "kind", "owner", "term", "year"] + (["date"] if "date" in table.columns else [])
    docs = pd.DataFrame(table.assign(kind=kind).drop_duplicates("parent")[keep]).reset_index(drop=True)
    scope = labelled.loc[labelled["in_scope"]]
    in_scope, climate = set(scope["parent"]), set(scope.loc[scope["climate"], "parent"])
    return docs.assign(in_scope=[p in in_scope for p in docs["parent"]], climate=[p in climate for p in docs["parent"]])


def get_flag_counts(docs: pd.DataFrame, by: list[str]) -> dict[str, dict[str, int]]:
    """Documents, and documents with an in-scope and with a climate statement, per value of ``by``
    (keys joined with '|'). Pure. ``docs`` comes from ``get_parent_flags``."""
    out: dict[str, dict[str, int]] = {}
    for key, sub in docs.groupby(by):
        name = "|".join(map(str, key if isinstance(key, tuple) else (key,)))
        out[name] = {"documents": int(len(sub)), "with_in_scope": int(np.asarray(sub["in_scope"]).sum()),
                     "with_climate": int(np.asarray(sub["climate"]).sum())}
    return out


def get_question_counts(table: pd.DataFrame, labelled: pd.DataFrame) -> dict[str, int]:
    """Analyst question turns on the subject and what the answers that follow them say. Pure.

    A question turn is on the subject when any of its labelled passages is in scope. Its answer is
    every passage whose ``answers_to`` names the turn. Counts: question turns in all; on the
    subject (found among labelled passages, a lower bound); of those, with any answer passage;
    with every answer passage labelled; with an in-scope answer; on climate; on climate with a
    climate answer.
    """
    questions = table.loc[table["group"] == "calls_questions"]
    lab = labelled.set_index("id")
    q = labelled.loc[(labelled["group"] == "calls_questions") & labelled["in_scope"]]
    on_subject = set(q["unit"])
    on_climate = set(q.loc[q["climate"], "unit"])
    answers = table.loc[table["answers_to"].isin(sorted(on_subject)), ["id", "answers_to"]]
    by_question: dict[str, list[str]] = {}
    for pid, unit in zip(answers["id"], answers["answers_to"]):
        by_question.setdefault(unit, []).append(pid)
    labelled_ids = set(lab.index)
    scope_ids = set(lab.index[lab["in_scope"]])
    climate_ids = set(lab.index[lab["climate"]])
    out = {"question_turns": len(set(questions["unit"])), "on_subject": len(on_subject), "on_subject_with_answer": 0,
           "on_subject_answer_fully_labelled": 0, "on_subject_answered_in_scope": 0, "on_climate": len(on_climate),
           "on_climate_answered_on_climate": 0}
    for unit in on_subject:
        ids = by_question.get(unit, [])
        if not ids:
            continue
        out["on_subject_with_answer"] += 1
        out["on_subject_answer_fully_labelled"] += int(all(i in labelled_ids for i in ids))
        out["on_subject_answered_in_scope"] += int(any(i in scope_ids for i in ids))
        if unit in on_climate:
            out["on_climate_answered_on_climate"] += int(any(i in climate_ids for i in ids))
    return out


def get_concentration(labelled: pd.DataFrame) -> dict[str, Any]:
    """How few companies account for the in-scope call passages that were found. Pure.

    Output: companies with any; the number of companies that together hold half; the share held by
    the ten companies with the most; the same for climate passages.
    """
    out: dict[str, Any] = {}
    calls = labelled.loc[labelled["group"].isin(["calls_prepared", "calls_answers", "calls_questions"])]
    for name, sub in (("in_scope", calls.loc[calls["in_scope"]]), ("climate", calls.loc[calls["climate"]])):
        per = sub.groupby("owner").size().sort_values(ascending=False)
        total = int(per.sum())
        cum = np.cumsum(per.to_numpy())
        out[name] = {
            "passages": total, "companies": int(len(per)),
            "companies_holding_half": int(np.searchsorted(cum, total / 2) + 1) if total else 0,
            "share_of_top_ten": round(float(per.head(10).sum()) / total, 4) if total else 0.0,
        }
    return out
