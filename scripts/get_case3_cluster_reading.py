"""Build the structured record of a case-3 cluster reading: the reader's interpretation joined
with the committed metrics of the same map and cut (see ``case3_rebuild.cluster_reading``).

Reads ``reading/interpretations/<map>__<cut>.yaml`` and writes ``reading/<map>__<cut>.json``
under the case3_rebuild results tree. EXPLORATORY. Usage:
python scripts/get_case3_cluster_reading.py --name env_pres_unit_core_centred --cut two_level
python scripts/get_case3_cluster_reading.py --all
Exports: ``ROOT``, ``get_interpretation_paths``, ``main``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from case3_rebuild import cluster_reading as cr  # noqa: E402

ROOT = Path(__file__).resolve().parents[1] / "results" / "corporate_presidential" / "case3_rebuild"


def get_interpretation_paths(root: Path) -> list[Path]:
    """Every committed interpretation file, sorted. Pure apart from listing a directory."""
    return sorted((root / "reading" / "interpretations").glob("*__*.yaml"))


def main(argv: list[str] | None = None) -> list[Path]:
    """Build and write one reading or all of them. Side effect: writes JSON files under
    ``reading/``. Returns the paths written."""
    ap = argparse.ArgumentParser(description="Build the structured record of a case-3 cluster reading.")
    ap.add_argument("--name", help="map name")
    ap.add_argument("--cut", choices=["two_level", "islands", "islands_smaller", "rule_now"])
    ap.add_argument("--all", action="store_true", help="every interpretation file")
    a = ap.parse_args(argv)
    if a.all:
        paths = get_interpretation_paths(ROOT)
    elif a.name and a.cut:
        paths = [ROOT / "reading" / "interpretations" / f"{a.name}__{a.cut}.yaml"]
    else:
        ap.error("give --name and --cut, or --all")
    written = []
    for p in paths:
        reading = cr.get_map_reading(ROOT, p)
        written.append(cr.set_map_reading(reading, ROOT / "reading" / f"{reading.map}__{reading.cut}.json"))
        print(f"wrote {written[-1].relative_to(ROOT)}")
    return written


if __name__ == "__main__":
    main()
