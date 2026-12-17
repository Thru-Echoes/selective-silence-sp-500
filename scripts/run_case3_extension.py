"""Extension of the case-3 company set. EXPLORATORY.

Plan: docs/2026-11-21-case3-projection-and-extension-plan.md, section 3. Subcommands, in order:
    company-set  the status of every company (in use, sealed, not eligible), from the registry
    parse        parse and check the calls of the added companies and choose one version per
                 call event, by the rule of the call pilot's parse step
After these, ``run_case3_rebuild.py table`` reads the added calls next to the first build's.

The sealed companies are never read: ``parse`` takes its rows from
``case3_rebuild.extension.get_allowed_rows``, which refuses any status but an in-use one, and
every row read is written to the call pilot's access log. Text-bearing files go to
$REAP_DATA/case3_rebuild/extension/; committed outputs (no text) to
results/corporate_presidential/case3_rebuild/extension/. Seed position 41 of
seeds/analysis_seed_manifest_v2.json draws the sealed companies.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_case3_rebuild as rb  # noqa: E402
from case3_rebuild import extension as ex  # noqa: E402
from source_combinations import records as rc  # noqa: E402

OUT = rb.OUT / "extension"
P0 = rb.CP / "call_pilot/p0_registry"
FIRST_SAMPLE = rb.CP / "call_pilot/p0_sample_company_100/sample.csv"
STEP = "case3-extension-parse"
BATCH = 50  # companies read at a time, to bound memory
# Names under which an added company's own calls open, where the name check failed for at least
# three in ten of its call events: earlier names (Facebook before Meta, WellPoint and Anthem
# before Elevance, PerkinElmer before Revvity, Torchmark before Globe Life, McGraw-Hill before
# S&P Global, Mylan before Viatris, FLEETCOR before Corpay, Ensco before Valaris, Cabot Oil & Gas
# before Coterra, SAIC before Leidos, FMC Technologies before TechnipFMC, Michael Kors before
# Capri, Health Care REIT before Welltower, Rock-Tenn before WestRock, United Continental before
# United Airlines, CONSOL Energy before CNX, United Technologies and Raytheon Technologies
# before RTX, Boston Properties before BXP, National Oilwell Varco before NOV, Google before
# Alphabet, Discovery before Warner Bros. Discovery) and the short forms the calls use (BD,
# American Water, SBA, Wabtec, Smucker, Campbell, Air Products, Grainger, Schwab, onsemi, MPS).
# Each was read off the opening of the company's own failing calls and agrees with its public
# history. "Revitty" is how some transcripts spell Revvity.
FORMER_NAMES: dict[str, tuple[str, ...]] = {
    "EL": ("estée lauder", "estee lauder"), "CHRW": ("c.h. robinson",), "RVTY": ("perkinelmer", "revitty"), "BDX": ("bd",),
    "AWK": ("american water",), "ELV": ("wellpoint", "anthem"), "BXP": ("boston properties",), "GL": ("torchmark",),
    "DISCK+WBD": ("discovery",), "SPGI": ("mcgraw-hill", "mcgraw hill"), "SBAC": ("sba",), "WAB": ("wabtec",),
    "NOV": ("national oilwell",), "CPAY": ("fleetcor",), "VTRS": ("mylan",), "SJM": ("j.m. smucker", "smucker"),
    "VAL": ("ensco",), "GOOG+GOOGL": ("google",), "CPB": ("campbell",), "WMT": ("wal-mart", "wal mart"),
    "META": ("facebook",), "APD": ("air products",), "PH": ("parker hannifin",), "CTRA+XEC": ("cabot oil",),
    "LDOS": ("saic", "science applications"), "GWW": ("grainger",), "OI": ("owens-illinois", "o-i"),
    "FTI": ("fmc technologies",), "CPRI": ("michael kors",), "JBHT": ("j.b. hunt",), "WELL": ("health care reit",),
    "SW+WRK": ("rock-tenn", "rocktenn"), "MPWR": ("mps",), "SCHW": ("schwab",), "UAL": ("united continental",),
    "RCL": ("royal caribbean",), "CNX": ("consol energy",), "ON": ("onsemi",), "WRB": ("w.r. berkley", "berkley"),
    "RTX": ("raytheon technologies", "united technologies"),
}
CHECK_RULE = ("company name in the first 2,000 characters or the ticker there (for Fool: in the record's title), "
              "at least 10 speaker turns, at least 80% of characters inside turns")


def get_external() -> Path:
    """The external-datasets root from REAP_EXTERNAL_DATA. Raises when unset or missing."""
    raw = os.environ.get("REAP_EXTERNAL_DATA")
    if not raw or not Path(raw).expanduser().is_dir():
        raise SystemExit("set REAP_EXTERNAL_DATA to the external-datasets folder")
    return Path(raw).expanduser()


def get_company_set() -> pd.DataFrame:
    """The committed company set. Reads a file. Raises when it has not been drawn."""
    path = OUT / "company_set.csv"
    if not path.exists():
        raise SystemExit("run the company-set step first")
    return pd.read_csv(path)


def run_company_set(_: argparse.Namespace) -> None:
    """Draw the company set. Side effects: reads the registry's eligibility table and the first
    build's sample; writes extension/company_set.csv and company_set_summary.json. Refuses to
    overwrite a set whose statuses would change, since companies may already have been read."""
    seeds = rb.get_seeds()
    eligibility = pd.read_csv(P0 / "eligibility.csv")
    first = set(pd.read_csv(FIRST_SAMPLE)["company_unit"])
    hashes = pd.Series([rb.get_hash(f"c3-sealed-{seeds[41]}", u) for u in eligibility["company_unit"]])
    cs = ex.get_company_set(eligibility, first, hashes)
    path = OUT / "company_set.csv"
    if path.exists():
        old = pd.read_csv(path)
        if dict(zip(old["company_unit"], old["status"])) != dict(zip(cs["company_unit"], cs["status"])):
            raise SystemExit("a company set with other statuses is already committed; refusing to redraw it")
    rb._write_frame(path, cs)

    def by(cols: list[str]) -> dict[str, int]:
        return {"|".join(map(str, k if isinstance(k, tuple) else (k,))): int(len(v)) for k, v in cs.groupby(cols)}

    in_use = cs.loc[cs["status"].isin(list(ex.IN_USE))]
    rb._write_json(OUT / "company_set_summary.json", {
        "schema_version": "1.0",
        "rule": f"eligible: known sector and calls in at least {ex.MIN_TERMS} of the four presidential terms, on either side of the "
                f"earlier split. Sealed: {ex.SEALED_SHARE:.0%} of all eligible companies, drawn by hash from the held-back side only, "
                "at the same rate among energy-exposed and other companies of that side. No report is required.",
        "seed_position": 41, "company_units": int(len(cs)), "eligible": int((cs["status"] != ex.OUT).sum()),
        "in_use": int(len(in_use)), "sealed": int((cs["status"] == ex.SEALED).sum()),
        "by_status": by(["status"]), "by_status_and_energy_exposed": by(["status", "high_exposure"]),
        "by_status_and_earlier_side": by(["status", "side_company_option"]),
        "not_eligible_by_reason": by(["reason"]) | {"": 0},
        "call_events_by_status": {str(k): rb._n(v["events"]) for k, v in cs.groupby("status")},
        "energy_exposed_share": {"in_use": round(float(in_use["high_exposure"].mean()), 4),
                                 "sealed": round(float(cs.loc[cs["status"] == ex.SEALED, "high_exposure"].mean()), 4),
                                 "first_100": round(float(cs.loc[cs["status"] == ex.FIRST, "high_exposure"].mean()), 4)},
        "inputs": {"eligibility": rc.get_sha256(P0 / "eligibility.csv"), "first_sample": rc.get_sha256(FIRST_SAMPLE)},
        "built_at_utc": rc.get_now(), "code_commit": rc.get_code_state(rb.REPO)[0]})
    print(json.dumps(json.loads((OUT / "company_set_summary.json").read_text()), indent=1))


def get_aliases(units: list[str]) -> dict[str, tuple[str, ...]]:
    """Names each company's own calls use in their opening, built as the call pilot builds them:
    recorded aliases and former names (the call pilot's and ``FORMER_NAMES``), plus aliases from
    the collection's company names. A unit without any listed name gets none and is checked by
    its ticker alone. Reads two files."""
    import run_call_pilot as cpilot
    from call_pilot import parsers, pl_sets

    unit_ids = pd.read_csv(P0 / "company_units.csv", dtype=str)
    frame = pd.read_csv(cpilot.COLLECTION / "frame.csv", dtype=str)
    names = unit_ids.merge(frame[["company_id", "name"]], on="company_id", how="left")
    out = {}
    for u in units:
        listed = [str(x) for x in names.loc[names["company_unit"] == u, "name"] if str(x) != "nan"]
        own = pl_sets.COMPANY_ALIASES.get(u, ()) + cpilot.P1_FORMER_NAMES.get(u, ()) + FORMER_NAMES.get(u, ())
        out[u] = tuple(dict.fromkeys(own + parsers.get_company_aliases(listed)))
    return out


def get_parsed_batch(external: Path, rows: pd.DataFrame, aliases: dict[str, tuple[str, ...]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Parse and check every row of one batch and choose one version per call event.

    Returns (check rows without text, chosen calls with their turns). The parsing, the checks and
    the order of preference among versions are those of the call pilot's parse step. Side
    effects: reads the call text of ``rows`` (which must come from ``get_allowed_rows``) and
    appends one line per row to the access log.
    """
    from call_pilot import access, parsers, pl_sets

    turn_rows = pd.DataFrame(rows.loc[rows["dataset"] == "sp500_call_turns"])
    other_rows = pd.DataFrame(rows.loc[rows["dataset"] != "sp500_call_turns"])
    fool_rows = pd.DataFrame(other_rows.loc[other_rows["dataset"] == "fool_transcripts"])
    parsed: dict[str, tuple[str, list[dict]]] = dict(access.read_call_turns(external, turn_rows, rows)) if len(turn_rows) else {}
    raw = access.read_call_texts(external, other_rows, rows) if len(other_rows) else {}
    titles = access.read_call_texts(external, fool_rows, rows, column="title") if len(fool_rows) else {}
    access.set_access_entries(rb.REPO, STEP, rows)
    for d, key in zip(other_rows["dataset"], other_rows["native_key"]):
        text = raw[str(key)]
        parsed[str(key)] = (text, parsers.get_flat_turns(text) if d == "sp500_transcripts" else parsers.get_fool_turns(text))
    checks = []
    for r in rows.to_dict("records"):
        key, unit = str(r["native_key"]), str(r["company_unit"])
        content, turns = parsed[key]
        chk = pl_sets.get_call_check(key, unit, content, turns, aliases[unit], ticker=str(r["ticker"]), plain=True)
        in_title = None
        if r["dataset"] == "fool_transcripts":
            title = titles.get(key, "")
            plain_title = pl_sets.get_plain(title)
            in_title = bool(re.search(rf"\({re.escape(str(r['ticker']))}\)", title) or any(pl_sets.get_plain(a) in plain_title for a in aliases[unit]))
            chk = chk.model_copy(update={"passed": in_title and chk.n_turns >= 10 and chk.turn_coverage >= 0.8})
        checks.append({**chk.model_dump(), "dataset": r["dataset"], "group_id": r["group_id"], "call_date": r["call_date"],
                       "name_in_title": in_title})
    frame = pd.DataFrame(checks)
    rank = {d: i for i, d in enumerate(parsers.VERSION_PREFERENCE)}
    passed = pd.DataFrame(frame.loc[frame["passed"].astype(bool)]).assign(rank=lambda f: f["dataset"].map(rank))
    chosen = passed.sort_values(["group_id", "rank", "native_key"]).groupby("group_id", as_index=False).first()
    keys = set(chosen["native_key"])
    for c in checks:
        c["chosen"] = c["native_key"] in keys
    calls = [{"native_key": str(r["native_key"]), "dataset": str(r["dataset"]), "group_id": str(r["group_id"]),
              "company_unit": str(r["company_unit"]), "call_date": str(r["call_date"]), "turns": parsed[str(r["native_key"])][1]}
             for r in chosen.to_dict("records")]
    return checks, calls


def run_parse(args: argparse.Namespace) -> None:
    """Parse the calls of the added companies. Side effects: reads the registry (checked against
    its record), the company set and call text (logged); writes the chosen calls' turns under
    $REAP_DATA and extension/call_checks.csv.gz and parse_summary.json. With ``--check-first N``:
    parses N companies of the first build instead and compares the result with the turns the
    call pilot chose for them, writing extension/parser_check.json."""
    from call_pilot import access

    external = get_external()
    p0 = access.get_verified_outputs(rb.REPO, str(P0.relative_to(rb.REPO)))
    registry = access.get_registry(p0["registry"])
    cs = get_company_set()
    if args.check_first:
        units = sorted(cs.loc[cs["status"] == ex.FIRST, "company_unit"])[: args.check_first]
        allowed = ex.get_allowed_rows(registry, pd.DataFrame(cs.loc[cs["company_unit"].isin(units)]), (ex.FIRST,))
        _, calls = get_parsed_batch(external, allowed, get_aliases(units))
        mine = {c["native_key"]: c for c in calls}
        theirs = {}
        with open(rb.get_data() / "call_pilot/p1_parse/chosen_turns.jsonl", encoding="utf-8") as handle:
            for line in handle:
                c = json.loads(line)
                if c["company_unit"] in units:
                    theirs[c["native_key"]] = c
        same = set(mine) == set(theirs) and all(mine[k] == theirs[k] for k in mine)
        rb._write_json(OUT / "parser_check.json", {
            "schema_version": "1.0", "what": "calls of first-build companies parsed again and compared with the turns the call pilot chose",
            "companies": units, "calls_here": len(mine), "calls_in_call_pilot": len(theirs), "identical": bool(same),
            "built_at_utc": rc.get_now(), "code_commit": rc.get_code_state(rb.REPO)[0]})
        print("identical:", same, len(mine), len(theirs))
        if not same:
            raise SystemExit("the extension parser does not reproduce the call pilot's chosen turns")
        return
    allowed = ex.get_allowed_rows(registry, cs, ex.ADDED)
    units = sorted(set(allowed["company_unit"]))
    if args.limit:
        units = units[: args.limit]
    aliases = get_aliases(units)
    local = rb._dd("extension")
    tmp = local / "chosen_turns_added.jsonl.tmp"
    checks: list[dict[str, Any]] = []
    n_calls = 0
    with open(tmp, "w", encoding="utf-8") as handle:
        for i in range(0, len(units), BATCH):
            batch = units[i: i + BATCH]
            rows = pd.DataFrame(allowed.loc[allowed["company_unit"].isin(batch)])
            got, calls = get_parsed_batch(external, rows, aliases)
            checks.extend(got)
            for c in calls:
                handle.write(json.dumps(c, ensure_ascii=False) + "\n")
            n_calls += len(calls)
            print(f"companies {i + len(batch)}/{len(units)}  versions read {len(checks):,}  calls chosen {n_calls:,}", flush=True)
    if args.limit:
        print("limited run: nothing written to the results folder;", tmp)
        return
    tmp.replace(local / "chosen_turns_added.jsonl")
    frame = pd.DataFrame(checks)
    rb._write_frame(OUT / "call_checks.csv.gz", frame)
    status = dict(zip(cs["company_unit"], cs["status"]))
    chosen = pd.DataFrame(frame.loc[frame["chosen"]])
    events = frame.groupby("group_id")["passed"].any()
    fool = frame["dataset"] == "fool_transcripts"
    no_name = pd.Series([not bool(t) if f else not bool(o) for f, t, o in zip(fool, frame["name_in_title"], frame["name_in_opening"])])
    per_company = chosen.groupby("company_unit").size()
    calls_each = np.asarray(per_company)
    rb._write_json(OUT / "parse_summary.json", {
        "schema_version": "1.0", "check_rule": CHECK_RULE, "version_preference": "turn-level dataset, then the flat S&P 500 transcripts, then Fool",
        "companies": len(units), "companies_by_status": dict(Counter(status[u] for u in units)),
        "companies_without_a_listed_name": sorted(u for u in units if not aliases[u]),
        "companies_with_added_names": sorted(u for u in units if u in FORMER_NAMES),
        "versions_read_by_dataset": {str(k): int(v) for k, v in frame["dataset"].value_counts().items()},
        "versions_passed_by_dataset": {str(k): int(v) for k, v in frame.loc[frame["passed"].astype(bool), "dataset"].value_counts().items()},
        "versions_failed_name_by_dataset": {str(k): int(v) for k, v in frame.loc[no_name.to_numpy(), "dataset"].value_counts().items()},
        "call_events": int(len(events)), "call_events_chosen": rb._n(events), "call_events_with_no_passing_version": rb._n(~events),
        "chosen_by_dataset": {str(k): int(v) for k, v in chosen["dataset"].value_counts().items()},
        "chosen_by_status": dict(Counter(status[u] for u in chosen["company_unit"])),
        "chosen_before_20_january_2013": int((chosen["call_date"].astype(str).str[:10] < "2013-01-20").sum()),
        "companies_with_no_chosen_call": sorted(set(units) - set(per_company.index)),
        "chosen_calls_per_company": {"min": int(calls_each.min()), "median": float(np.median(calls_each)), "max": int(calls_each.max())},
        "inputs": {"registry": rc.get_sha256(p0["registry"]), "company_set": rc.get_sha256(OUT / "company_set.csv")},
        "chosen_turns_sha256": rc.get_sha256(local / "chosen_turns_added.jsonl"),
        "built_at_utc": rc.get_now(), "code_commit": rc.get_code_state(rb.REPO)[0]})
    print(json.dumps(json.loads((OUT / "parse_summary.json").read_text()), indent=1)[:2500])


def main() -> None:
    """Command-line entry point."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("company-set")
    pa = sub.add_parser("parse")
    pa.add_argument("--check-first", type=int, default=0, help="Parse this many first-build companies and compare with the call pilot.")
    pa.add_argument("--limit", type=int, default=0, help="Parse only this many added companies (a code check; results are not written).")
    args = p.parse_args()
    {"company-set": run_company_set, "parse": run_parse}[args.cmd](args)


if __name__ == "__main__":
    main()
