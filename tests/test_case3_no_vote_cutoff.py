"""Guard: case-3 placement never leaves a passage unplaced for a low vote share.

The case studies of REAP (AI-art, Korean forest) assign every out-of-sample passage to its nearest
reference cluster; a minimum vote share is not part of the method
(docs/2026-11-23-case3-analysis-on-final-maps.md, "Placement: no half-vote rule"). This test fails
when case-3 placement code under scripts/ brings one back: a constant named like a minimum vote or share, or a vote
share compared against a number. Exports: none.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from case3_rebuild import projection as pj  # noqa: E402
from case3_rebuild import speech_map as sm  # noqa: E402
PLACEMENT_CODE = sorted([*SCRIPTS.glob("case3_rebuild/*.py"), *SCRIPTS.glob("source_combinations/*.py"), *SCRIPTS.glob("run_case3_*.py")])
BANNED = (
    re.compile(r"\bMIN_(VOTE|SHARE)\w*\s*="),
    re.compile(r"\b(vote_)?share\w*\s*>=?\s*(0?\.\d+|\d+(\.\d+)?|MIN_\w+)"),
)


def test_no_minimum_vote_share_in_the_scripts() -> None:
    hits = [f"{p.relative_to(SCRIPTS)}:{i}: {line.strip()}"
            for p in PLACEMENT_CODE
            for i, line in enumerate(p.read_text().splitlines(), 1)
            if any(b.search(line) for b in BANNED) and "majority = share >= 0.5" not in line]
    assert not hits, "a minimum vote share is back in the placement code:\n" + "\n".join(hits)


def test_split_vote_goes_to_the_largest_cluster() -> None:
    ref, labels = np.eye(3), np.array([0, 1, 2])
    probe = np.array([[0.6, 0.55, 0.58]])
    probe = probe / np.linalg.norm(probe)
    cluster, _, share = sm.get_placement(probe, ref, labels, k=3, cutoff=-1.0)
    out = pj.get_projection(probe, ref, labels, np.eye(3)[:, :2], k=3, cutoff=-1.0)
    assert cluster[0] == 0 and share[0] < 0.5 and int(out["cluster"].iloc[0]) == 0
