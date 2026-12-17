"""Stance of environmental and energy statements by presidential term and year, in three versions.

Reads the committed codes and draw of an environmental-language tranche
(``results/corporate_presidential/env_coding/<tranche>/codes.csv`` and ``sample_ids.csv``).
Every passage coded environmental or energy carries one stance for its main statement
(codebook env-concepts-v3.1): pro_environmental, neutral, non_environmental_framing or
anti_environmental. For each label (environmental, climate, energy, energy only, and each
subtopic) and each source and term or year, three versions are estimated:

- ``share_all``: the share of all passages that carry the label with a given stance (the four
  stances add up to the label's share of all passages);
- ``within_label``: the share of the label's passages with a given stance (the four add to 1);
- ``net``: within the label, pro-environmental minus anti-environmental minus non-environmental
  framing (from -1 to 1).

Shares are weighted by inverse inclusion probability. The 95% intervals come from 1,000 draws of
the documents of each cell with replacement (seed 7), as for the committed estimates.

Usage: python scripts/get_env_stance.py [--tranche floor] [--reps 1000]
Exports: ``LABELS``, ``STANCES``, ``get_flags``, ``get_cell``, ``get_estimates``, ``main``.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
STANCES = ("pro_environmental", "neutral", "non_environmental_framing", "anti_environmental")
SUBTOPICS = ("climate", "air", "water", "waste_toxics_cleanup", "land_nature", "environmental_justice",
             "regulation_compliance", "sustainability_esg")  # env-concepts-v3.1
LABELS = ("environmental", "climate", "energy", "energy_only") + tuple(f"sub_{s}" for s in SUBTOPICS if s != "climate")
SEED = 7  # the seed of the committed estimates' bootstrap


def get_flags(codes: pd.DataFrame) -> pd.DataFrame:
    """0/1 columns per label and per stance, one row per coded passage. Pure. Raises when a passage
    coded environmental or energy has no stance among ``STANCES``."""
    env, energy = codes["environmental"].astype(bool), codes["energy"].astype(bool)
    sub = codes["subtopics"].fillna("").astype(str).str.split(";")
    out = pd.DataFrame({"id": codes["id"], "environmental": env, "energy": energy, "energy_only": energy & ~env,
                        "climate": sub.map(lambda v: "climate" in v)})
    for s in SUBTOPICS:
        if s != "climate":
            out[f"sub_{s}"] = sub.map(lambda v, s=s: s in v)
    on = env | energy
    bad = on & ~codes["stance"].isin(list(STANCES))
    if bool(bad.any()):
        raise ValueError(f"{int(bad.sum())} environmental or energy passages have no stance")
    for st in STANCES:
        out[st] = codes["stance"].eq(st) & on
    return out


def get_cell(g: pd.DataFrame, reps: int, rng: np.random.Generator) -> list[dict[str, object]]:
    """Estimates of one cell (rows of one source and term or year, with ``w``, ``parent``, the label
    and stance flags). Pure apart from draws from ``rng``. One row per label, stance and version."""
    docs, idx = np.unique(g["parent"].to_numpy(), return_inverse=True)
    n_docs = len(docs)
    w = g["w"].to_numpy(float)

    def by_doc(x: np.ndarray) -> np.ndarray:
        return np.bincount(idx, weights=w * x, minlength=n_docs)

    counts = rng.multinomial(n_docs, np.full(n_docs, 1 / n_docs), size=reps)  # documents drawn with replacement
    total = by_doc(np.ones(len(g)))
    t_full, t_boot = total.sum(), counts @ total
    rows: list[dict[str, object]] = []
    for lab in LABELS:
        L = g[lab].to_numpy(float)
        lab_doc = by_doc(L)
        l_full, l_boot = lab_doc.sum(), counts @ lab_doc
        parts = {}
        for st in STANCES:
            d = by_doc(L * g[st].to_numpy(float))
            parts[st] = (d.sum(), counts @ d)
        net_full = parts["pro_environmental"][0] - parts["anti_environmental"][0] - parts["non_environmental_framing"][0]
        net_boot = parts["pro_environmental"][1] - parts["anti_environmental"][1] - parts["non_environmental_framing"][1]
        with np.errstate(invalid="ignore", divide="ignore"):
            series = [(st, "share_all", parts[st][0] / t_full, parts[st][1] / t_boot) for st in STANCES]
            series += [(st, "within_label", parts[st][0] / l_full if l_full else np.nan, parts[st][1] / l_boot) for st in STANCES]
            series.append(("net", "net", net_full / l_full if l_full else np.nan, net_boot / l_boot))
        for st, version, est, boot in series:
            ok = boot[np.isfinite(boot)]
            lo, hi = (np.percentile(ok, [2.5, 97.5]) if len(ok) else (np.nan, np.nan))
            rows.append({"label": lab, "stance": st, "version": version, "labelled_passages": int(L.sum()),
                         "passages": int(len(g)), "documents": n_docs, "share": round(float(est), 5),
                         "lo95": round(float(lo), 5), "hi95": round(float(hi), 5)})
    return rows


def get_estimates(d: pd.DataFrame, by: list[str], reps: int, seed: int) -> pd.DataFrame:
    """Estimates for every cell of ``by``. Pure apart from draws from ``seed``."""
    rng = np.random.default_rng(seed)
    rows = []
    for key, g in d.groupby(by, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        rows += [dict(zip(by, key)) | r for r in get_cell(g, reps, rng)]
    return pd.DataFrame(rows)


def main() -> None:
    """Side effects: reads the committed draw and codes; writes stance/by_part_term.csv,
    stance/by_part_year.csv and stance/record.json under the tranche's committed folder."""
    a = argparse.ArgumentParser(description="Stance of environmental and energy statements by term and year.")
    a.add_argument("--tranche", default="floor")
    a.add_argument("--reps", type=int, default=1000)
    args = a.parse_args()
    base = REPO / "results" / "corporate_presidential" / "env_coding" / args.tranche
    drawn = pd.read_csv(base / "sample_ids.csv")
    codes = pd.read_csv(base / "codes.csv", keep_default_na=False)
    if len(codes) != len(drawn) or set(codes["id"]) != set(drawn["id"]):
        raise SystemExit("the codes do not cover the draw one to one")
    d = drawn.merge(get_flags(codes), on="id").assign(w=lambda x: 1 / x["incl_p"])
    out = base / "stance"
    out.mkdir(exist_ok=True)
    for by, name in ((["part", "term"], "by_part_term"), (["part", "year"], "by_part_year")):
        get_estimates(d, by, args.reps, SEED).to_csv(out / f"{name}.csv", index=False)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()
    (out / "record.json").write_text(json.dumps({
        "inputs": {"draw": "sample_ids.csv", "codes": "codes.csv", "passages": len(d)}, "bootstrap_reps": args.reps, "seed": SEED,
        "interval": "2.5 and 97.5 percentiles of a bootstrap over documents within each cell", "weights": "inverse inclusion probability",
        "versions": {"share_all": "share of all passages with the label and the stance",
                     "within_label": "share of the label's passages with the stance",
                     "net": "within the label: pro-environmental minus anti-environmental minus non-environmental framing"},
        "code_commit": commit, "finished_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}, indent=1) + "\n")
    print("written", out)


if __name__ == "__main__":
    main()
