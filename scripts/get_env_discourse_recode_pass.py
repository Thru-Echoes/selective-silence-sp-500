"""The v1.2 re-code of the eight drifted fields, run by a separate coding session.

The coder sees passages in one new random order (seed 20261126) under neutral ids (R0001...), with
only the source type and the first 100 words, as in the first pass. Codes go in through this
tool, which checks every line, so the coder never opens the code file. Every 400 passages the
tool sets a drift check: 20 passages drawn from the first 200, re-coded blind. If env_role
kappa against the first codes falls below 0.7, the tool says STOP.

Commands (local files under $REAP_DATA/env_discourse/recode/):
  prepare           write passages.txt (coder reads) and order.csv (coder must NOT read)
  next [--size 60]  print the next passages to code, or the drift-check passages when one is due
  add               read code lines from stdin, check them, append to recode.txt or monitor_<k>.txt
  status            progress, and whether a drift check is due or has failed
  finish            write the committed results/.../inline/codes_recode.csv and the drift checks
                    (run by the main session, not the coder)

Line format (letters as in ``get_env_discourse_inline.LETTERS``):
  rid|env_role|specificity|time_frame|framing|agency|policy_reference|claim_cues|recast
framing and claim_cues may hold several letters (for example ``gs``); recast is 0 or 1.

Exports: ``FIELDS``, ``SEED``, ``get_order``, ``get_line``, ``get_monitor_ids``, ``get_status``,
``get_recode_table``, ``main``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from env_discourse import CODEBOOK_V12  # noqa: E402
from get_env_discourse_inline import LETTERS  # noqa: E402
from get_env_discourse_recode import get_agreement, get_kappa  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
INLINE = REPO / "results" / "corporate_presidential" / "env_discourse" / "inline"
SEED = 20261126
FIELDS = ["env_role", "specificity", "time_frame", "framing", "agency", "policy_reference", "claim_cues", "recast_as_efficiency"]
MULTI = {"framing", "claim_cues"}
EVERY, CHECK_SIZE, CHECK_FROM, MIN_KAPPA, BLOCK = 400, 20, 200, 0.7, 60


def get_order(ids: list[str], seed: int) -> pd.DataFrame:
    """Neutral re-code ids in a random order of the first-pass passages. Pure."""
    perm = np.random.default_rng(seed).permutation(len(ids))
    return pd.DataFrame({"rid": [f"R{i:04d}" for i in range(1, len(ids) + 1)], "n": [int(p) + 1 for p in perm], "id": [ids[p] for p in perm]})


def get_line(line: str, known: set[str]) -> dict[str, str]:
    """One code line as field values. Raises on a wrong field count, an unknown id or letter. Pure."""
    f = line.strip().split("|")
    if len(f) != len(FIELDS) + 1:
        raise ValueError(f"expected {len(FIELDS) + 1} fields: {line}")
    if f[0] not in known:
        raise ValueError(f"unknown id {f[0]}")
    out = {"rid": f[0]}
    for k, v in zip(FIELDS, f[1:]):
        if k == "recast_as_efficiency":
            if v not in ("0", "1"):
                raise ValueError(f"{f[0]} recast must be 0 or 1")
            out[k] = "True" if v == "1" else "False"
        elif k in MULTI:
            if not v or any(x not in LETTERS[k] for x in v) or len(set(v)) != len(v):
                raise ValueError(f"{f[0]} {k}: bad letters {v!r}")
            out[k] = "|".join(LETTERS[k][x] for x in v)
        else:
            if v not in LETTERS[k]:
                raise ValueError(f"{f[0]} {k}: bad letter {v!r}")
            out[k] = LETTERS[k][v]
    return out


def get_monitor_ids(coded: list[str], k: int, seed: int) -> list[str]:
    """The ``CHECK_SIZE`` ids of drift check ``k`` (1, 2, ...), drawn from the first ``CHECK_FROM`` coded. Pure."""
    rng = np.random.default_rng(seed + k)
    first = coded[:CHECK_FROM]
    return [first[i] for i in sorted(rng.choice(len(first), CHECK_SIZE, replace=False))]


def get_status(coded: list[str], checks: dict[int, dict[str, float | None]], total: int) -> dict[str, object]:
    """Progress and the drift-check state. ``checks`` maps check number to its env_role kappa (None
    when not yet coded). Pure."""
    due = len(coded) // EVERY
    failed = [k for k, v in checks.items() if v.get("env_role_kappa") is not None and v["env_role_kappa"] < MIN_KAPPA]  # type: ignore[operator]
    pending = [k for k in range(1, due + 1) if k not in checks or checks[k].get("env_role_kappa") is None]
    return {"coded": len(coded), "total": total, "checks_due": due, "check_pending": pending[0] if pending else None,
            "failed_checks": failed, "stop": bool(failed), "done": len(coded) == total and not pending}


def get_recode_table(order: pd.DataFrame, lines: list[dict[str, str]]) -> pd.DataFrame:
    """The committed re-code table: first-pass id, re-code position and block, and the re-coded
    fields. Raises unless every passage is coded exactly once. Pure."""
    d = pd.DataFrame(lines)
    if d["rid"].duplicated().any() or set(d["rid"]) != set(order["rid"]):
        raise ValueError("the re-code must hold every passage exactly once")
    d = d.assign(position=range(1, len(d) + 1))
    d["block"] = (d["position"] - 1) // BLOCK + 1
    return pd.DataFrame(order[["rid", "id"]].merge(d, on="rid").sort_values("position")[["id", "position", "block", *FIELDS]])


def _paths() -> dict[str, Path]:
    base = Path(os.environ["REAP_DATA"]).expanduser() / "env_discourse"
    r = base / "recode"
    return {"inline": base / "inline", "dir": r, "passages": r / "passages.txt", "order": r / "order.csv", "codes": r / "recode.txt"}


def _read(path: Path, known: set[str]) -> list[dict[str, str]]:
    return [get_line(x, known) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []


def _checks(p: dict[str, Path], coded: list[dict[str, str]], known: set[str]) -> dict[int, dict[str, float | None]]:
    out: dict[int, dict[str, float | None]] = {}
    first = {c["rid"]: c for c in coded}
    for k in range(1, len(coded) // EVERY + 1):
        f = p["dir"] / f"monitor_{k}.txt"
        ids = get_monitor_ids([c["rid"] for c in coded], k, SEED)
        again = {c["rid"]: c for c in _read(f, known)}
        if set(again) != set(ids):
            out[k] = {"env_role_kappa": None}
            continue
        out[k] = {f"{fld}_kappa": get_kappa([first[i][fld] for i in ids], [again[i][fld] for i in ids]) for fld in FIELDS}
        out[k]["env_role_agreement"] = round(get_agreement([first[i]["env_role"] for i in ids], [again[i]["env_role"] for i in ids]), 3)
        if out[k]["env_role_kappa"] is None:  # one value throughout in both codings: kappa is undefined and agreement is 1
            out[k]["env_role_kappa"] = out[k]["env_role_agreement"]
    return out


def main() -> None:
    """Side effects: see the module docstring, per command."""
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prepare", "next", "add", "status", "finish"])
    ap.add_argument("--size", type=int, default=BLOCK)
    a = ap.parse_args()
    p = _paths()
    if a.cmd == "prepare":
        if p["order"].exists():
            raise SystemExit("already prepared; refusing to redraw the order")
        key = pd.read_csv(p["inline"] / "key.csv")
        blind = {int(x.split("]")[0][1:]): x.split("] ", 1)[1] for x in (p["inline"] / "blind_passages.txt").read_text().splitlines() if x.startswith("[")}
        key = key.sort_values("n")
        if list(key["n"]) != list(range(1, len(key) + 1)) or set(blind) != set(key["n"]):
            raise SystemExit("key and blind passages do not line up")
        order = get_order(list(key["id"]), SEED)
        p["dir"].mkdir(parents=True, exist_ok=True)
        order.to_csv(p["order"], index=False)
        p["passages"].write_text("".join(f"[{r}] {blind[n]}\n" for r, n in zip(order["rid"], order["n"])))
        print(f"prepared {len(order)} passages")
        return
    order = pd.read_csv(p["order"])
    known = set(order["rid"])
    coded = _read(p["codes"], known)
    checks = _checks(p, coded, known)
    st = get_status([c["rid"] for c in coded], checks, len(order))
    texts = {x.split("]")[0][1:]: x for x in p["passages"].read_text().splitlines()}
    if a.cmd == "status":
        print(json.dumps({**st, "checks": checks}, indent=1))
    elif a.cmd == "next":
        if st["stop"]:
            raise SystemExit("STOP: a drift check failed (env_role kappa below 0.7). Report to Oliver; do not code further.")
        k = st["check_pending"]
        if k is not None:
            print(f"DRIFT CHECK {k}: re-code these {CHECK_SIZE} passages blind, then pipe the lines to 'add'.\n")
            ids = get_monitor_ids([c["rid"] for c in coded], int(k), SEED)  # type: ignore[arg-type]
        else:
            done = {c["rid"] for c in coded}
            ids = [r for r in order["rid"] if r not in done][: a.size]
            if not ids:
                print("ALL PASSAGES CODED. Run status.")
                return
            print(f"PASSAGES {len(done) + 1}-{len(done) + len(ids)} of {len(order)}\n")
        print("\n".join(texts[i] for i in ids))
    elif a.cmd == "add":
        new = [get_line(x, known) for x in sys.stdin.read().splitlines() if x.strip()]
        k = st["check_pending"]
        if k is not None:
            ids = set(get_monitor_ids([c["rid"] for c in coded], int(k), SEED))  # type: ignore[arg-type]
            if {c["rid"] for c in new} != ids:
                raise SystemExit(f"drift check {k} needs exactly its {CHECK_SIZE} passages")
            target = p["dir"] / f"monitor_{k}.txt"
        else:
            done = {c["rid"] for c in coded}
            want = [r for r in order["rid"] if r not in done][: len(new)]
            if [c["rid"] for c in new] != want:
                raise SystemExit(f"lines must be the next passages in order, starting {want[0] if want else '(none)'}")
            target = p["codes"]
        with target.open("a") as fh:
            for c in new:
                fh.write("|".join([c["rid"], *[_letters(f, c[f]) for f in FIELDS]]) + "\n")
        print(f"added {len(new)} lines to {target.name}")
        st2 = get_status([c["rid"] for c in _read(p["codes"], known)], _checks(p, _read(p["codes"], known), known), len(order))
        print(json.dumps({k2: st2[k2] for k2 in ("coded", "total", "check_pending", "stop", "done")}))
    elif a.cmd == "finish":
        if not st["done"] or st["stop"]:
            raise SystemExit(f"not finished: {st}")
        table = get_recode_table(order, coded)
        table.to_csv(INLINE / "codes_recode.csv", index=False)
        (INLINE / "recode_drift_checks.json").write_text(json.dumps({"codebook": CODEBOOK_V12, "seed": SEED, "every": EVERY, "size": CHECK_SIZE,
                                                                     "drawn_from_first": CHECK_FROM, "stop_below_env_role_kappa": MIN_KAPPA,
                                                                     "checks": checks}, indent=1) + "\n")
        print(f"wrote codes_recode.csv ({len(table)} rows) and recode_drift_checks.json")


def _letters(field: str, value: str) -> str:
    """Field value back to its letters. Pure."""
    if field == "recast_as_efficiency":
        return "1" if value == "True" else "0"
    inv = {v: k for k, v in LETTERS[field].items()}
    return "".join(inv[x] for x in value.split("|"))


if __name__ == "__main__":
    main()
