"""Tests for the environmental-language label source of the case-3 map (``get_env_labels``).

Run on the real floor tranche: its committed draw and, when present, the local code store.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_case3_rebuild as rb  # noqa: E402

STORE = Path(os.environ.get("REAP_DATA", "")) / "env_coding" / rb.ENV_TRANCHE / "codes_full.jsonl"
DRAWN = ROOT / "results" / "corporate_presidential" / "env_coding" / rb.ENV_TRANCHE / "sample_ids.csv"


@pytest.mark.skipif(not STORE.exists(), reason="needs the local code store of the environmental-language tranche")
def test_env_labels_follow_the_codes() -> None:
    """One row per drawn passage; in scope is environmental or energy; eligible drops bare
    mentions; the subject is environmental whenever the passage is, else energy only."""
    lab = rb.get_env_labels()
    drawn = pd.read_csv(DRAWN, usecols=["id"])
    assert len(lab) == len(drawn) and set(lab["id"]) == set(drawn["id"])
    assert bool((lab["in_scope"] == (lab["environmental"] | lab["energy"])).all())
    assert bool((lab["eligible"] == (lab["in_scope"] & ~lab["reference_only"])).all())
    assert set(lab.loc[lab["environmental"], "subject"]) == {"environmental"}
    assert set(lab.loc[~lab["environmental"] & lab["energy"], "subject"]) == {"energy_only"}
    assert set(lab.loc[~lab["in_scope"], "subject"]) == {""}
    assert bool((~lab["climate"] | lab["environmental"]).all())  # climate is a subtopic of environmental


@pytest.mark.skipif(not STORE.exists(), reason="needs the local code store of the environmental-language tranche")
def test_env_only_scope_leaves_out_energy_only() -> None:
    """Under 'env_only' only environmental passages are in scope, split into climate and the rest;
    an unknown scope raises."""
    lab = rb.get_env_labels("env_only")
    assert bool((lab["in_scope"] == lab["environmental"]).all())
    assert bool((lab["eligible"] == (lab["environmental"] & ~lab["reference_only"])).all())
    assert set(lab.loc[lab["climate"], "subject"]) == {"climate"}
    assert set(lab.loc[lab["environmental"] & ~lab["climate"], "subject"]) == {"environmental_other"}
    assert set(lab.loc[~lab["environmental"], "subject"]) == {""}
    with pytest.raises(ValueError):
        rb.get_env_labels("energy")


def test_every_map_subject_has_a_colour_and_name() -> None:
    """The map picture colours and names every subject either label source can give a passage."""
    from case3_rebuild import figures as fg

    subjects = {"climate", "energy_only", "environmental", "environmental_other"}
    assert subjects <= set(fg.SUBJECT_COLOURS) and subjects <= set(fg.SUBJECT_NAMES)


def test_reference_groups_by_label_source() -> None:
    """A presidential reference map is formed from presidential speech and written text; every
    other label source forms a map from spoken language."""
    from case3_rebuild import speech_map as sm

    assert sm.get_reference_groups("env_pres") == ("pres_speech", "pres_written")
    assert sm.get_reference_groups("env") == sm.MAP_GROUPS == sm.get_reference_groups("production")


@pytest.mark.skipif(not STORE.exists(), reason="needs the local code store of the environmental-language tranche")
def test_env_pres_scope_matches_env() -> None:
    """'env_pres' reads the same codes and subjects as 'env'."""
    a, b = rb.get_env_labels("env"), rb.get_env_labels("env_pres")
    assert a.equals(b)


def test_env_pres_only_is_presidential_and_environmental() -> None:
    """'env_pres_only' forms a presidential reference map; where the code store is present, its
    subjects are those of 'env_only'."""
    from case3_rebuild import speech_map as sm

    assert sm.get_reference_groups("env_pres_only") == ("pres_speech", "pres_written")
    if STORE.exists():
        assert rb.get_env_labels("env_pres_only").equals(rb.get_env_labels("env_only"))


def test_reject_share_keeps_the_reference_share() -> None:
    """With a share to keep, the background comparison is loosened step by step until every
    reference source keeps at least that share of its map passages; without it the default holds;
    a share no step reaches stops the step."""
    import numpy as np
    import run_case3_placement as pc

    rng = np.random.default_rng(0)
    control = rng.normal(0.0, 1.0, 400)
    control_groups = np.array(["pres_speech", "pres_written"] * 200)
    ref = rng.normal(1.0, 1.0, 400)
    ref_groups = np.array(["pres_speech", "pres_written"] * 200)
    assert pc.get_reject_share(control, control_groups, ref, ref_groups, None) == (pc.REJECT_SHARE, {})
    share, tried = pc.get_reject_share(control, control_groups, ref, ref_groups, 0.75)
    assert min(tried[str(share)].values()) >= 0.75
    assert all(min(v.values()) < 0.75 for k, v in tried.items() if float(k) > share)
    with pytest.raises(SystemExit):
        pc.get_reject_share(control, control_groups, ref - 10, ref_groups, 0.75)


def test_full_grid_winner_on_the_edge_is_followed() -> None:
    """A winner at the top of the dimensions scored gets the setting 1.5 times further out."""
    from case3_rebuild import speech_map as sm

    scored = [(a, b, 0.0) for a in (5, 10, 18) for b in (10, 15, 30, 50)]
    assert (27, 15, 0.0) in sm.get_edge_extension({"n_components": 18, "n_neighbors": 15, "min_dist": 0.0}, scored)
