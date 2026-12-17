"""Compare a same-coder re-code of hand-coded passages with the original codes.

The re-code file (``$REAP_DATA/env_discourse/inline/recode_<name>.txt``) holds compact lines in the
format of ``get_env_discourse_inline.ORDER``, written from the blind passage text without looking
at the original codes. This script reads both, and writes per-field agreement and Cohen's kappa
(agreement corrected for chance, from the two codings' own marginal shares) to
``results/corporate_presidential/env_discourse/inline/self_check_<name>.json``. List fields
(framing, claim cues) count as agreeing only when the sets match. ``changes_by_field`` counts each
original -> re-code pair, to show whether disagreements run one way. ``headline_shares_by_term``
puts the original and re-code shares of the main reported fields side by side for each term
(term from the hidden key, read only after re-coding). ``evidence`` is not compared.

Usage: python scripts/get_env_discourse_recode.py --name c1b --drawn "<how the passages were drawn>" --caveat "<caveat>"
Exports: ``get_agreement``, ``get_kappa``, ``main``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import get_env_discourse_inline as gi  # noqa: E402
import pandas as pd  # noqa: E402

FIELDS = [f for f in gi.ORDER if f not in ("n", "evidence")]
HEADLINE = {"central": lambda c: c.env_role == "central", "passing_or_boilerplate": lambda c: c.env_role in ("passing", "boilerplate"),
            "recast_as_efficiency": lambda c: c.recast_as_efficiency, "esg_or_sustainability_label": lambda c: c.label != "neither",
            "climate_or_carbon_words": lambda c: c.climate_vocabulary in ("explicit_climate", "technical_carbon"), "promotional": lambda c: c.tone == "promotional"}


def get_value(code: object, field: str) -> str:
    """One field of a code as a comparable string; lists become sorted sets. Pure."""
    v = getattr(code, field)
    return "|".join(sorted(v)) if isinstance(v, list) else str(v)


def get_agreement(a: list[str], b: list[str]) -> float:
    """Share of positions where the two codings match. Pure."""
    if len(a) != len(b) or not a:
        raise ValueError("codings differ in length or are empty")
    return round(sum(x == y for x, y in zip(a, b)) / len(a), 3)


def get_kappa(a: list[str], b: list[str]) -> float | None:
    """Cohen's kappa of two codings; None when chance agreement is 1 (one value used throughout). Pure."""
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / n**2
    return None if pe == 1 else round((po - pe) / (1 - pe), 3)


def main() -> None:
    """Side effects: reads the local original codes, re-code file and key; writes the committed self-check JSON; prints it."""
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--drawn", required=True)
    p.add_argument("--caveat", required=True)
    args = p.parse_args()
    local = Path(os.environ["REAP_DATA"]).expanduser() / "env_discourse" / "inline"
    orig = {c.n: c for c in (gi.get_code(l) for l in (local / "codes_compact.txt").read_text().splitlines() if l.strip())}
    re_ = [gi.get_code(l) for l in (local / f"recode_{args.name}.txt").read_text().splitlines() if l.strip()]
    missing = [c.n for c in re_ if c.n not in orig]
    if missing or len({c.n for c in re_}) != len(re_):
        raise SystemExit(f"re-code passages missing from the original codes or repeated: {missing}")
    agree, kappa, differ, changes = {}, {}, {}, {}
    for f in FIELDS:
        a = [get_value(orig[c.n], f) for c in re_]
        b = [get_value(c, f) for c in re_]
        agree[f], kappa[f] = get_agreement(a, b), get_kappa(a, b)
        differ[f] = sum(x != y for x, y in zip(a, b))
        changes[f] = dict(Counter(f"{x} -> {y}" for x, y in zip(a, b) if x != y).most_common())
    key = pd.read_csv(local / "key.csv").set_index("n")
    by_term: dict[str, dict[str, dict[str, float]]] = {}
    for t in sorted({str(key.loc[c.n, "term"]) for c in re_}):
        cs = [c for c in re_ if key.loc[c.n, "term"] == t]
        by_term[t] = {"passages": {"original": float(len(cs)), "recode": float(len(cs))}}
        for name, test in HEADLINE.items():
            by_term[t][name] = {"original": round(sum(test(orig[c.n]) for c in cs) / len(cs), 3), "recode": round(sum(test(c) for c in cs) / len(cs), 3)}
    out = {"check": f"same-coder re-code {args.name}", "passages": len(re_), "drawn": args.drawn,
           "agreement_by_field": agree, "kappa_by_field": kappa, "disagreements_by_field": differ,
           "changes_by_field": changes, "headline_shares_by_term": by_term,
           "overall": round(sum(agree.values()) / len(agree), 3), "caveat": args.caveat}
    path = Path(__file__).resolve().parents[1] / "results" / "corporate_presidential" / "env_discourse" / "inline" / f"self_check_{args.name}.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
