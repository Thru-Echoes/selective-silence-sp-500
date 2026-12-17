"""The extended company set of case 3, its sealed fifth and its read guard. EXPLORATORY.

The first build read calls of 100 companies, all from the readable side of an earlier split of
companies into a readable and a held-back side. The extension takes in every company with a
known sector and calls in at least three of the four presidential terms, on either side, and
keeps about a fifth of them sealed: never read, for a later test on companies nothing was tuned
on. The sealed companies are drawn from the held-back side only, so that no company already read
is called sealed.

Exports: ``SEALED_SHARE``, ``MIN_TERMS``, ``IN_USE``, ``ADDED``, ``get_company_set``,
``get_allowed_rows``, ``get_allowed_reports``, ``get_sealed_owners``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SEALED_SHARE = 0.2
MIN_TERMS = 3
FIRST, READABLE, OPENED, SEALED, OUT = "in_use_first_100", "in_use_added_readable", "in_use_opened", "sealed", "not_eligible"
IN_USE = (FIRST, READABLE, OPENED)
ADDED = (READABLE, OPENED)


def get_company_set(eligibility: pd.DataFrame, first: set[str], hashes: pd.Series) -> pd.DataFrame:
    """The status of every company unit. Pure.

    Inputs: the registry's eligibility table (``company_unit``, ``sector``, ``high_exposure``,
    ``side_company_option`` 'explore' for readable or 'reserve' for held back,
    ``terms_with_calls``, ``events``), the company units of the first build, and one hash in
    [0, 1) per row. Output: those columns plus ``status`` and ``reason``.

    A company is eligible with a known sector and calls in at least ``MIN_TERMS`` terms. Sealed
    companies number ``SEALED_SHARE`` of all eligible companies, rounded; they are the held-back
    companies with the smallest hashes, taken at the same rate among energy-exposed and other
    companies of that side (largest remainder). Every other eligible company is in use.

    Raises ValueError when a first-build company is not eligible and readable, or when the
    held-back side is too small to hold the sealed share.
    """
    cols = ["company_unit", "sector", "high_exposure", "side_company_option", "terms_with_calls", "events"]
    df = pd.DataFrame(eligibility[cols]).reset_index(drop=True).copy()
    df["_h"] = hashes.to_numpy()
    known = (df["sector"] != "unknown").to_numpy()
    enough = (df["terms_with_calls"] >= MIN_TERMS).to_numpy()
    eligible = known & enough
    held = eligible & (df["side_company_option"] == "reserve").to_numpy()
    is_first = df["company_unit"].isin(sorted(first)).to_numpy()
    if int(is_first.sum()) != len(first) or bool((is_first & ~(eligible & ~held)).any()):
        raise ValueError("a company of the first build is missing, not eligible or not on the readable side")
    n_sealed = int(round(SEALED_SHARE * int(eligible.sum())))
    if n_sealed > int(held.sum()):
        raise ValueError("the held-back side is too small to hold the sealed share")
    exposed = df["high_exposure"].astype(bool).to_numpy()
    sizes = {flag: int((held & (exposed == flag)).sum()) for flag in (True, False)}
    quota = {flag: n_sealed * sizes[flag] / max(int(held.sum()), 1) for flag in sizes}
    take = {flag: int(np.floor(q)) for flag, q in quota.items()}
    for flag in sorted(quota, key=lambda f: quota[f] - take[f], reverse=True)[: n_sealed - sum(take.values())]:
        take[flag] += 1
    sealed = np.zeros(len(df), dtype=bool)
    for flag, n in take.items():
        rows = np.flatnonzero(held & (exposed == flag))
        sealed[rows[np.argsort(df["_h"].to_numpy()[rows], kind="stable")[:n]]] = True
    df["status"] = np.select([~eligible, is_first, sealed, held], [OUT, FIRST, SEALED, OPENED], default=READABLE)
    df["reason"] = np.select([~enough, ~known], [f"calls in fewer than {MIN_TERMS} presidential terms", "sector unknown"], default="")
    return pd.DataFrame(df.drop(columns=["_h"]))


def get_allowed_rows(registry: pd.DataFrame, company_set: pd.DataFrame, statuses: tuple[str, ...]) -> pd.DataFrame:
    """Registry rows whose text may be read: kept rows of companies with one of ``statuses``. Pure.

    Raises ValueError when ``statuses`` names anything but in-use statuses, so that no caller can
    ask for sealed or ineligible companies.
    """
    if not statuses or set(statuses) - set(IN_USE):
        raise ValueError(f"only companies in use may be read, not {sorted(set(statuses) - set(IN_USE))}")
    units = set(company_set.loc[company_set["status"].isin(list(statuses)), "company_unit"])
    ok = (registry["excluded_reason"] == "") & registry["company_unit"].isin(sorted(units))
    return pd.DataFrame(registry.loc[ok])


def get_sealed_owners(owners: set[str], company_set: pd.DataFrame) -> list[str]:
    """Those of ``owners`` that are not in use (sealed, ineligible or unknown to the set). Pure.

    A table or sample built from the extended set must hold none; callers raise when this is
    not empty.
    """
    in_use = set(company_set.loc[company_set["status"].isin(list(IN_USE)), "company_unit"])
    return sorted(owners - in_use)


def get_allowed_reports(reports: pd.DataFrame, company_set: pd.DataFrame) -> pd.DataFrame:
    """Report files whose text may be read: files of companies in use, minus the files an earlier
    file-level hold-out vetoed. Pure.

    ``reports`` is the registry's report table (``company_unit``, ``reserve_veto``); reports of
    sealed or ineligible companies are never returned, whatever the registry's own read flag says.
    """
    in_use = set(company_set.loc[company_set["status"].isin(list(IN_USE)), "company_unit"])
    ok = reports["company_unit"].isin(sorted(in_use)) & ~reports["reserve_veto"].astype(bool)
    return pd.DataFrame(reports.loc[ok])

