"""Environmental units check: a person's codes for the 60 blind-check passages against the model's.

The model (gpt-6.1-terra, low effort, codebook env-unit-v1) cut every passage of the case-3 sample
into its environmental unit. That means it marked which sentences are environmental, how central
the environment is, the register and the position. Those codes decide what text forms the maps:
the core map takes only units coded central or partial.

The person coded the same 60 passages blind (10 per source). This script compares the two.
- **Environmental sentences, per passage:** exact match of the sentence sets, and their overlap
  (Jaccard; 1 when both mark none).
- **Environmental sentences, pooled:** agreement and Cohen's kappa over every numbered sentence
  (environmental or not).
- **Centrality:** four-level agreement and kappa.
- **Core-map membership:** central or partial against passing or none, which decides the core map.
- **Kept:** any environmental content and not boilerplate, which decides the all-units map.
- **Register and position:** agreement and kappa each.

Usage: python scripts/get_env_unit_blind_check.py <filled workbook>
Side effects: reads the filled workbook (local, holds text) and the committed model codes and row
key; writes the committed ``results/corporate_presidential/env_coding/unit/blind_check_human.json``
and ``blind_check_human_codes.csv`` (codes only, no text).
Exports: ``get_sentences``, ``get_jaccard``, ``get_human``, ``get_comparison``, ``main``.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from get_env_discourse_recode import get_agreement, get_kappa  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results" / "corporate_presidential" / "env_coding" / "unit"
COLS = {"env_sentences": "env_sentences (numbers, e.g. 2;3)", "centrality": "centrality (central/partial/passing/none)",
        "register": "register (substantive/boilerplate)", "position": "position (takes_position/describes_activity/neither)"}
ALLOWED = {"centrality": {"central", "partial", "passing", "none"}, "register": {"substantive", "boilerplate"},
           "position": {"takes_position", "describes_activity", "neither"}}


def get_sentences(v: object) -> frozenset[int]:
    """Sentence numbers from a cell such as '2;3', '[]', '' or NaN. Pure."""
    s = "" if pd.isna(v) else str(v)  # type: ignore[arg-type]
    return frozenset(int(x) for x in re.findall(r"\d+", s))


def get_jaccard(a: frozenset[int], b: frozenset[int]) -> float:
    """Overlap of two sentence sets; 1.0 when both are empty. Pure."""
    return 1.0 if not a and not b else len(a & b) / len(a | b)


def get_human(sheet: pd.DataFrame, key: pd.DataFrame) -> pd.DataFrame:
    """The person's codes with passage ids and sentence counts. Raises on a missing row, a source
    that does not match the key, or a value outside the codebook. Pure."""
    s = sheet.rename(columns={v: k for k, v in COLS.items()})
    if sorted(s["row"]) != sorted(key["row"]):
        raise ValueError("the filled sheet does not hold the 60 key rows")
    d = s.merge(key, on="row", suffixes=("", "_key"))
    if not (d["source"] == d["source_key"]).all():
        raise ValueError("a row's source does not match the key")
    for c, allowed in ALLOWED.items():
        d[c] = d[c].astype(str).str.strip().str.lower()
        bad = d.loc[~d[c].isin(sorted(allowed)), ["row", c]]
        if len(bad):
            raise ValueError(f"{c}: values outside the codebook in rows {list(bad['row'])}")
    d["n_sentences"] = [len(re.findall(r"^\[\d+\]", str(t), flags=re.M)) for t in d["numbered sentences"]]
    d["sentences"] = [get_sentences(v) for v in d["env_sentences"]]
    return pd.DataFrame(d[["row", "id", "source", "n_sentences", "sentences", "centrality", "register", "position"]])


def _kept(c: str, r: str) -> bool:
    return c != "none" and r == "substantive"


def get_comparison(h: pd.DataFrame, m: pd.DataFrame) -> dict[str, Any]:
    """Agreement between the person (``h``) and the model (``m``, the same ids with sentence sets). Pure."""
    d = h.merge(m, on="id", suffixes=("_h", "_m"))
    sent_h, sent_m = [], []
    for n, sh, sm in zip(d["n_sentences"], d["sentences_h"], d["sentences_m"]):
        for k in range(1, int(n) + 1):
            sent_h.append(str(k in sh))
            sent_m.append(str(k in sm))

    def pair(a: list[str], b: list[str]) -> dict[str, float | None]:
        return {"agreement": round(get_agreement(a, b), 3), "kappa": get_kappa(a, b)}
    core = lambda s: ["core" if x in ("central", "partial") else "not" for x in s]  # noqa: E731
    kept_h = [str(_kept(c, r)) for c, r in zip(d["centrality_h"], d["register_h"])]
    kept_m = [str(_kept(c, r)) for c, r in zip(d["centrality_m"], d["register_m"])]
    ct = pd.crosstab(d["centrality_m"], d["centrality_h"])
    by_source = {}
    for g, sub in d.groupby("source"):
        by_source[str(g)] = {"passages": int(len(sub)),
                             "core_agreement": round(get_agreement(core(sub["centrality_h"]), core(sub["centrality_m"])), 3),
                             "sentence_sets_exact": round(float((sub["sentences_h"] == sub["sentences_m"]).mean()), 3)}
    return {
        "passages": int(len(d)), "sentences": len(sent_h),
        "env_sentences_exact_match": round(float((d["sentences_h"] == d["sentences_m"]).mean()), 3),
        "env_sentences_mean_jaccard": round(float(pd.Series([get_jaccard(a, b) for a, b in zip(d["sentences_h"], d["sentences_m"])]).mean()), 3),
        "env_sentences_per_sentence": pair(sent_h, sent_m),
        "env_sentences_marked": {"person": sent_h.count("True"), "model": sent_m.count("True")},
        "centrality": pair(list(d["centrality_h"]), list(d["centrality_m"])),
        "core_map_membership": pair(core(d["centrality_h"]), core(d["centrality_m"])),
        "core_map_counts": {"person": core(d["centrality_h"]).count("core"), "model": core(d["centrality_m"]).count("core")},
        "kept_in_unit_maps": pair(kept_h, kept_m),
        "register": pair(list(d["register_h"]), list(d["register_m"])),
        "position": pair(list(d["position_h"]), list(d["position_m"])),
        "centrality_model_by_person": {str(r): {str(c): int(v) for c, v in row.items()} for r, row in ct.iterrows()},
        "by_source": by_source,
    }


def main() -> None:
    """Side effects: see the module docstring."""
    f = Path(sys.argv[1])
    key = pd.read_csv(OUT / "blind_check_ids.csv")
    h = get_human(pd.read_excel(f, sheet_name="passages"), key)
    codes = pd.read_csv(OUT / "codes.csv")
    m = codes.loc[codes["id"].isin(key["id"]), ["id", "centrality", "register", "position", "env_sentences"]].copy()
    m["sentences"] = [get_sentences(v) for v in m["env_sentences"]]
    res = get_comparison(h, pd.DataFrame(m.drop(columns=["env_sentences"])))
    record = {"status": "environmental units check (check 3): a person's blind codes against the model's (gpt-6.1-terra, low effort, env-unit-v1)",
              "filled_workbook_sha256": hashlib.sha256(f.read_bytes()).hexdigest(), **res}
    (OUT / "blind_check_human.json").write_text(json.dumps(record, indent=1) + "\n")
    out = h.drop(columns=["sentences"]).assign(env_sentences=[";".join(map(str, sorted(s))) for s in h["sentences"]])
    out.to_csv(OUT / "blind_check_human_codes.csv", index=False)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
