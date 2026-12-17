"""Search records, in REAP v0.2.0's format, for the third case's reference map
(``env_pres_unit_core_centred``), so REAP's benchmark driver accepts the map's searched settings.

The records transcribe the search already run on this map by ``scripts/run_case3_rebuild.py``
(``results/corporate_presidential/case3_rebuild/speech_map/env_pres_unit_core_centred/``:
``search_*.jsonl`` and ``selection.json``); no setting is new. Two records:

- ``reap.json``: for REAP and the map-based baselines (which share REAP's per-seed maps);
- ``parametric_umap.json``: the same settings for parametric UMAP, which REAP's driver checks
  under its own method name. The third case's benchmark gives every method the reference's
  searched settings; this method had no search of its own, and the record says so.

The K rule is the benchmark's (highest silhouette for K 5 to 30); the map search scored K 3 to 40.

Side effects: reads the committed search files and the local map input (to hash it); writes
``results/corporate_presidential/case3_rebuild/benchmark/search_records/``.
Exports: ``get_records``, ``main``.
"""

from __future__ import annotations

import datetime
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from chapter2_additions import reference as rf  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
MAP = REPO / rf.MAP_REL
OUT = REPO / "results/corporate_presidential/case3_rebuild/benchmark/search_records"
SEARCH_SEEDS = 20  # draw 1 is seeds[0:10] and draw 2 seeds[10:20] of the analysis manifest
K_RULE = "K with the highest silhouette on the consensus map for K 5 to 30 (k-means seed 42)"
SELECTION = (
    "Score = equal weight of trustworthiness, silhouette at the best K and mean seed-to-seed ARI; "
    "settings whose best K is at an end of the K range (3 to 40) are ineligible; a first round over "
    "the full grid, a second round around the winner, then the top five re-scored on a second "
    "draw of 10 seeds; chosen: the best mean score over both draws among settings scored in both"
)


def get_records(
    rows: list[dict[str, Any]], selection: dict[str, Any], seeds: list[int], sha: str, n_rows: int
) -> dict[str, dict[str, Any]]:
    """The two records as plain dicts, from the search rows and selection. Raises ValueError when
    the chosen setting was not scored on both draws. Pure."""
    chosen = {k: selection["chosen"][k] for k in ("n_components", "n_neighbors", "min_dist")}
    scored = {(r["n_components"], r["n_neighbors"], r["min_dist"], r["draw"]) for r in rows}
    key = (chosen["n_components"], chosen["n_neighbors"], chosen["min_dist"])
    if not {(*key, 1), (*key, 2)} <= scored:
        raise ValueError(f"the chosen setting {key} was not scored on both draws")
    settings = sorted({(r["n_components"], r["n_neighbors"], r["min_dist"]) for r in rows})
    built = datetime.datetime.fromisoformat(selection["built_at_utc"])
    search = {
        "script": "scripts/run_case3_rebuild.py",
        "commit": selection["code_commit"],
        "run_id": f"case3-{rf.NAME}-map-search",
        "grid": {"settings": [list(s) for s in settings], "k_range_searched": [3, 40]},
        "selection_rule": SELECTION,
        "seeds": seeds,
        "finished_at": built.isoformat(),
    }
    base = {
        "schema_version": "1.0",
        "dataset": rf.DATASET,
        "variant": rf.NAME,
        "encoder": "e5-large-v2",
        "input_sha256": sha,
        "n_rows": n_rows,
        **chosen,
        "k_rule": K_RULE,
        "k_range": list(rf.K_RANGE),
        "k": None,
    }
    shared = SELECTION + (
        "; this method had no search of its own: the third case's benchmark gives every method "
        "the reference's searched settings"
    )
    return {
        "reap": base | {"method": "reap", "search": search},
        "parametric_umap": base
        | {"method": "parametric_umap", "search": search | {"selection_rule": shared}},
    }


def main() -> None:
    """See the module docstring for side effects."""
    from run_chapter2_case3_benchmark import get_reap_root

    sys.path.insert(0, str(get_reap_root() / "scripts"))
    from search_record import SearchRecord, get_input_sha256

    from run_chapter2_case3_benchmark import get_data

    ref = rf.get_case3_reference(REPO, get_data())
    x = np.asarray(rf.get_snapshot(ref).embeddings)
    rows = [json.loads(line) for f in sorted(MAP.glob("search_*.jsonl")) for line in f.read_text().splitlines()]
    selection = json.loads((MAP / "selection.json").read_text())
    seeds = rf.get_research_seeds(REPO)[:SEARCH_SEEDS]
    OUT.mkdir(parents=True, exist_ok=True)
    for name, rec in get_records(rows, selection, seeds, get_input_sha256(x), len(x)).items():
        checked = SearchRecord.model_validate(rec)
        tmp = OUT / f"{name}.json.tmp"
        tmp.write_text(checked.model_dump_json(indent=1) + "\n")
        tmp.replace(OUT / f"{name}.json")
        print(name, checked.n_components, checked.n_neighbors, checked.min_dist, checked.input_sha256[:12])


if __name__ == "__main__":
    main()
