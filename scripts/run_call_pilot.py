"""Driver for the call pilot (docs/2026-11-19-pilot-plan-calls-and-report-measures.md).

Subcommands:

- ``p0``: isolation from call metadata only, before any call text is read.
  Writes ``results/corporate_presidential/call_pilot/p0_registry/``: the call
  registry, company units and merge evidence, the reserve split under both
  options (by company, by call event), the prior-exposure list, the
  eligibility table, a summary with every check, and the record file.
- ``sample --option company|event``: after Oliver chooses the reserve unit,
  draws the nested 10- and 50-company pilot samples from the P0 eligibility
  table and writes ``call_pilot/p0_sample_<option>/``.

Fails closed: a missing input, a duplicate key, or a candidate group split
across the reserve stops the run with an error and writes nothing citable
(all outputs are exploratory in any case).

Usage::

    conda activate reap && export KMP_DUPLICATE_LIB_OK=TRUE
    export REAP_EXTERNAL_DATA=<data folder>/external_datasets
    python scripts/run_call_pilot.py p0
    python scripts/run_call_pilot.py sample --option company --seed 20261119

Side effects: reads call metadata (named columns, never text) and committed
records; writes the output folders above.
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import os
import re
import sys
import tempfile
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

sys.path.insert(0, str(Path(__file__).resolve().parent))

from call_pilot import reap_summary as rs_names  # noqa: E402
from call_pilot import registry as rg  # noqa: E402
from call_pilot.records import get_start_code_state, set_pilot_record  # noqa: E402
from label_discovery.files import get_file_sha256, set_json, set_text  # noqa: E402
from label_discovery.passages import ChunkingRule  # noqa: E402
from label_discovery.records import FileDigest  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CP = ROOT / "results" / "corporate_presidential"
COLLECTION = CP / "source_updates" / "report_collection"
STAGE0_SUMMARY = CP / "extraction" / "stage0"
D0_SOURCES = CP / "label_discovery" / "d0_passage_pool" / "corporate_sources.jsonl.gz"
OLD_RESERVE = CP / "label_exploration" / "e0_reserve" / "split.json"
OUT = CP / "call_pilot"
SCRIPT = "scripts/run_call_pilot.py"
MIN_TERMS = 3
WINDOW_DAYS = 3


def set_csv(path: Path, df: pd.DataFrame) -> None:
    """Write a CSV atomically (gzip with a fixed timestamp when the name ends in .gz).

    Side effects: writes ``path``.
    """
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    payload = buf.getvalue().encode("utf-8")
    if path.suffix == ".gz":
        payload = gzip.compress(payload, mtime=0)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _n(mask: object) -> int:
    """Number of true values in a boolean array or Series. Pure."""
    return int(np.count_nonzero(np.asarray(mask, dtype=bool)))


def _s(df: pd.DataFrame, col: str) -> pd.Series:
    """One column as a Series. Pure."""
    return pd.Series(df[col])


def _counts(values: object) -> dict[str, int]:
    """Value counts as a plain dict. Pure."""
    return {str(k): int(v) for k, v in pd.Series(values).value_counts().items()}


def _digest(
    role: str, path: Path, n_rows: int | None = None, label: str | None = None
) -> FileDigest:
    """Digest of a file under its repository-relative path (or ``label``). Side effects: reads."""
    if label:
        shown = label
    else:
        try:
            shown = str(path.relative_to(ROOT))
        except ValueError:  # a scratch output folder outside the repository (tests)
            shown = f"out:{path.name}"
    return FileDigest(role=role, path=shown, sha256=get_file_sha256(path), n_rows=n_rows)


def _external_root(arg: str | None) -> Path:
    """The external-datasets root from the flag or REAP_EXTERNAL_DATA; fails closed."""
    raw = arg or os.environ.get("REAP_EXTERNAL_DATA")
    if not raw:
        raise SystemExit("set REAP_EXTERNAL_DATA or pass --external")
    root = Path(raw).expanduser()
    if not root.is_dir():
        raise SystemExit(f"external-datasets root not found: {root}")
    return root


def get_stage0_shas(summary_csv: Path, reports: pd.DataFrame) -> dict[str, str]:
    """PDF SHA-256 of each stage-0 report, matched from its 'rc-<12 hex>' id.

    Fails closed unless each id matches exactly one preferred report of the
    same company (one PDF may also be listed under another company).
    Side effects: reads ``summary_csv``.
    """
    stage0 = pd.read_csv(summary_csv)
    out = {}
    for doc_id, company in zip(stage0["doc_id"], stage0["company"]):
        prefix = str(doc_id).removeprefix("rc-")
        hits = reports.loc[
            reports["sha256"].str.startswith(prefix) & (reports["company_id"] == company)
        ]
        if len(hits) != 1:
            raise SystemExit(f"stage-0 report {doc_id} ({company}) does not match one report")
        out[str(doc_id)] = str(hits["sha256"].iloc[0])
    return out


def get_old_reserve_shas(split_path: Path, sources_path: Path) -> tuple[set[str], set[str]]:
    """PDF SHA-256s of corporate documents on each side of the existing reserve (cp-reserve-v1).

    Output: (explore-side hashes, reserve-side hashes). Explore-side documents
    were read in the earlier label discovery and exploration; reserve-side
    ones were not. Side effects: reads two files.
    """
    split = json.loads(split_path.read_text())
    sha_of = {}
    with gzip.open(sources_path, "rt") as handle:
        for line in handle:
            r = json.loads(line)
            sha_of[r["doc_id"]] = r["pdf_sha256"]
    explore = {sha_of[d] for d in split["explore_doc_ids"] if d in sha_of}
    reserve = {sha_of[d] for d in split["reserve_doc_ids"] if d in sha_of}
    return explore, reserve


def get_unit_sectors(
    units: pd.DataFrame, companies: pd.DataFrame, turns_meta: pd.DataFrame
) -> pd.DataFrame:
    """Sector per company unit: the collection's sector, else the turn-level dataset's most
    common sector for the unit's tickers, else 'unknown'. Pure.

    Output: columns company_unit, sector, sector_source.
    """
    sec = dict(zip(companies["company_id"], companies["sector"].fillna("")))
    rows = []
    for unit, g in units.groupby("company_unit"):
        tickers = sorted(g["company_id"])
        from_collection = sorted({sec[t] for t in tickers if sec[t]})
        if from_collection:
            rows.append(
                {"company_unit": unit, "sector": from_collection[0], "sector_source": "collection"}
            )
            continue
        s = turns_meta.loc[turns_meta["ticker"].isin(tickers), "sector"].dropna()
        if len(s):
            rows.append(
                {
                    "company_unit": unit,
                    "sector": str(s.mode().iloc[0]),
                    "sector_source": "call_turns",
                }
            )
        else:
            rows.append({"company_unit": unit, "sector": "unknown", "sector_source": "none"})
    return pd.DataFrame(rows)


def run_p0(args: argparse.Namespace) -> int:
    """Step P0. Side effects: reads call metadata and records; writes ``call_pilot/p0_registry``."""
    started = datetime.now(timezone.utc)
    code = get_start_code_state(ROOT)
    external = _external_root(args.external)
    out = Path(args.out) if args.out else OUT / "p0_registry"

    companies = pd.read_csv(COLLECTION / "coverage_sp500.csv", dtype={"company_id": str})
    reports_index = pd.read_csv(COLLECTION / "reports_index_sp500.csv", dtype={"company_id": str})
    metas = {s.label: rg.read_call_metadata(external, s) for s in rg.CALL_SOURCES}
    meta = pd.concat(metas.values(), ignore_index=True)

    units, pairs = rg.get_company_units(metas["sp500_call_turns"], companies, reports_index)
    registry = rg.get_registry(meta, units)
    registry = rg.get_candidate_groups(registry, WINDOW_DAYS)
    problems = rg.check_registry(registry)
    if problems:
        raise SystemExit("P0 check failed: " + "; ".join(problems))
    events = rg.get_event_table(registry)
    reports = rg.get_report_units(reports_index, units)

    stage0_csvs = sorted(STAGE0_SUMMARY.glob("summary_gpt-6.1-sol.fx-blocks-v2.csv"))
    if len(stage0_csvs) != 1:
        raise SystemExit(f"expected one stage-0 summary, found {len(stage0_csvs)}")
    stage0 = get_stage0_shas(stage0_csvs[0], reports)
    old_explore, old_reserve = get_old_reserve_shas(OLD_RESERVE, D0_SOURCES)
    exposed_shas = set(stage0.values()) | old_explore
    exposed_reports = reports.loc[reports["sha256"].isin(sorted(exposed_shas))]
    old_reserve_reports = reports.loc[reports["sha256"].isin(sorted(old_reserve))]

    rule_c, rule_e = rg.SPLIT_RULES["company"], rg.SPLIT_RULES["event"]
    company_sides = rg.get_sides(
        _s(units, "company_unit"),
        rule_c,
        forced_explore=set(exposed_reports["company_unit"]),
        forced_reserve=set(old_reserve_reports["company_unit"]),
    )
    event_units = pd.Series(
        pd.concat([_s(events, "group_id"), _s(reports, "report_unit")], ignore_index=True)
    )
    event_sides = rg.get_sides(
        event_units,
        rule_e,
        forced_explore=set(exposed_reports["report_unit"]),
        forced_reserve=set(old_reserve_reports["report_unit"]),
    )
    cside = dict(zip(company_sides["unit"], company_sides["side"]))
    eside = dict(zip(event_sides["unit"], event_sides["side"]))
    registry["side_company_option"] = _s(registry, "company_unit").map(lambda u: cside.get(u, ""))
    registry["side_event_option"] = _s(registry, "group_id").map(lambda g: eside.get(g, ""))
    split_groups = {
        "company": rg.check_groups_whole(registry, _s(registry, "side_company_option")),
        "event": rg.check_groups_whole(registry, _s(registry, "side_event_option")),
    }
    if any(split_groups.values()):
        raise SystemExit(
            f"P0 check failed: candidate groups split across the reserve: {split_groups}"
        )
    reports["side_company_option"] = _s(reports, "company_unit").map(lambda u: cside.get(u, ""))
    reports["side_event_option"] = _s(reports, "report_unit").map(lambda u: eside.get(u, ""))
    # A report whose file is on the reserve side of the earlier reserve is never read, even
    # when its company is on the explore side (document-level veto).
    vetoed = _s(reports, "sha256").isin(sorted(old_reserve))
    reports["reserve_veto"] = vetoed
    reports["read_allowed_company_option"] = (reports["side_company_option"] == "explore") & ~vetoed

    sectors = get_unit_sectors(units, companies, metas["sp500_call_turns"])
    eligibility = rg.get_eligibility(
        events,
        reports,
        pd.Series(sectors.set_index("company_unit")["sector"]),
        company_sides,
        event_sides,
        MIN_TERMS,
    )
    eligibility = eligibility.merge(sectors[["company_unit", "sector_source"]], on="company_unit")

    calls_vs_reports = pd.read_csv(COLLECTION / "review" / "calls_vs_reports_sp500.csv")
    review = json.loads((COLLECTION / "review" / "review_sp500.json").read_text())

    def _split_counts(sides: pd.DataFrame, kind: str) -> dict[str, object]:
        return {
            "units": len(sides),
            "by_side": _counts(sides["side"]),
            "by_reason": _counts(sides["reason"]),
            "unit_kind": kind,
        }

    in_sample = meta["ticker"].isin(sorted(set(units["company_id"])))
    elig_c = eligibility.loc[eligibility["eligible_company_option"]]
    elig_e = eligibility.loc[eligibility["eligible_event_option"]]
    summary = {
        "citability": "exploratory",
        "no_call_text_read": True,
        "source_rows": {k: len(v) for k, v in metas.items()},
        "source_rows_outside_sample": {
            k: _n(~np.asarray(in_sample, dtype=bool) & np.asarray(meta["dataset"] == k))
            for k in metas
        },
        "registry_rows": len(registry),
        "registry_rows_by_dataset": _counts(registry["dataset"]),
        "excluded_by_reason": {
            f"{ds}:{why}": int(n)
            for (ds, why), n in registry.loc[registry["excluded_reason"] != ""]
            .groupby(["dataset", "excluded_reason"])
            .size()
            .items()
        },
        "company_units": len(set(units["company_unit"])),
        "merged_units": sorted(u for u in units["company_unit"].unique() if "+" in u),
        "merge_pairs": json.loads(pairs.to_json(orient="records") or "[]"),
        "call_events": len(events),
        "call_events_by_size": dict(sorted(_counts(events["size"]).items())),
        "call_events_by_datasets": _counts(events["datasets"]),
        "call_events_ambiguous": _n(events["ambiguous"]),
        "call_events_fool_overlap": _n(events["fool_overlap"]),
        "call_events_by_term": _counts(events["term"]),
        "call_events_after_15_may_2025": _n(events["after_15_may_2025"]),
        "reports": len(reports),
        "split_company_option": {
            "rule_id": rule_c.rule_id,
            "reserve_fraction": rule_c.reserve_fraction,
            **_split_counts(company_sides, "company unit"),
            "explore_call_events": _n(
                _s(events, "company_unit").map(lambda u: cside.get(u, "")) == "explore"
            ),
            "explore_reports": _n(reports["side_company_option"] == "explore"),
            "explore_units_by_stratum": {
                "high_exposure": _n(
                    np.asarray(eligibility["side_company_option"] == "explore")
                    & np.asarray(eligibility["high_exposure"], dtype=bool)
                ),
                "other": _n(
                    np.asarray(eligibility["side_company_option"] == "explore")
                    & ~np.asarray(eligibility["high_exposure"], dtype=bool)
                ),
            },
            "eligible_units_by_stratum": {
                "high_exposure": _n(elig_c["high_exposure"]),
                "other": _n(~np.asarray(elig_c["high_exposure"], dtype=bool)),
            },
            "eligible_units_with_fool_overlap": _n(elig_c["events_fool_overlap"] > 0),
        },
        "split_event_option": {
            "rule_id": rule_e.rule_id,
            "reserve_fraction": rule_e.reserve_fraction,
            **_split_counts(event_sides, "call event or report"),
            "explore_call_events": _n(
                _s(events, "group_id").map(lambda g: eside.get(g, "")) == "explore"
            ),
            "explore_reports": _n(reports["side_event_option"] == "explore"),
            "eligible_units_by_stratum": {
                "high_exposure": _n(elig_e["high_exposure"]),
                "other": _n(~np.asarray(elig_e["high_exposure"], dtype=bool)),
            },
            "eligible_units_with_fool_overlap": _n(elig_e["explore_fool_overlap_event_option"] > 0),
        },
        "groups_split_across_reserve": split_groups,
        "sector_sources": {k: int(v) for k, v in sectors["sector_source"].value_counts().items()},
        "overlap_definitions": {
            "term_dates_review_sp500_json": review["earnings_calls"][
                "companies_with_reports_and_calls_in_trump1_biden_trump2"
            ],
            "term_dates_note": (
                "companies with a report published in each of Trump's first term, Biden's term "
                "and Trump's second term (publication year) and a call dated in each (exact "
                "ticker-date duplicates dropped), from review_sp500.json"
            ),
            "calendar_years_recount": rg.get_calendar_year_overlap(calls_vs_reports),
            "calendar_years_note": (
                "companies with a report and a call in the same calendar year, in each of the "
                "three terms (years placed by year), recounted from calls_vs_reports_sp500.csv"
            ),
        },
        "checks": {
            "registry_problems": problems,
            "groups_split_across_reserve": split_groups,
            "passed": not problems and not any(split_groups.values()),
        },
    }
    prior = {
        "rule": (
            "documents read in earlier work are forced to the explore side; "
            "exposure covers the whole unit; a report file on the reserve side of the "
            "earlier reserve is never read, even when its company is on the explore side"
        ),
        "stage0_reports": [
            {
                "doc_id": k,
                "sha256": v,
                "company_unit": str(reports.loc[reports["sha256"] == v, "company_unit"].iloc[0]),
            }
            for k, v in sorted(stage0.items())
        ],
        "reports_matching_explore_side_label_discovery_pdfs": sorted(
            set(
                exposed_reports.loc[
                    exposed_reports["sha256"].isin(sorted(old_explore)), "report_unit"
                ]
            )
        ),
        "reports_matching_reserve_side_label_discovery_pdfs": sorted(
            set(old_reserve_reports["report_unit"])
        ),
        "reports_under_document_veto": sorted(
            set(reports.loc[reports["reserve_veto"].astype(bool), "report_unit"])
        ),
        "company_option_conflicts": sorted(
            company_sides.loc[company_sides["reason"] == "conflict", "unit"]
        ),
        "event_option_conflicts": sorted(
            event_sides.loc[event_sides["reason"] == "conflict", "unit"]
        ),
        "known_non_analytic_exposure": [
            (
                "Every collected report had its opening pages read by a model to check company, "
                "document type and year (collection verification); this is identity checking, not"
                " analysis, and forces nothing."
            ),
            (
                "scripts/survey_external_datasets.py computed aggregate keyword and passage "
                "counts per company-year over the turn-level calls by code; no call text was read"
                " by a person or a model."
            ),
            (
                "The two auxiliary call sets (Kaggle Motley Fool 2019 to 2023, Seeking Alpha "
                "2020) were opened in another session; they are not in the registry and are used "
                "for nothing in this pilot."
            ),
        ],
    }

    reg_cols = [
        "dataset",
        "source_file",
        "source_row",
        "raw_ticker",
        "ticker",
        "company_unit",
        "call_date",
        "period_year",
        "period_quarter",
        "cik",
        "sector",
        "company_check",
        "flags",
        "native_key",
        "excluded_reason",
        "group_id",
        "group_size",
        "group_datasets",
        "group_ambiguous",
        "side_company_option",
        "side_event_option",
    ]
    set_csv(out / "registry.csv.gz", pd.DataFrame(registry[reg_cols]))
    set_csv(out / "company_units.csv", units)
    set_csv(out / "eligibility.csv", eligibility)
    set_csv(
        out / "reports.csv",
        pd.DataFrame(
            reports[
                [
                    "company_id",
                    "company_unit",
                    "reporting_year",
                    "sha256",
                    "document_type",
                    "report_unit",
                    "side_company_option",
                    "side_event_option",
                    "reserve_veto",
                    "read_allowed_company_option",
                ]
            ]
        ),
    )
    set_csv(out / "sides_company_option.csv", company_sides)
    set_csv(out / "sides_event_option.csv", event_sides)
    set_json(out / "prior_exposure.json", prior)
    set_json(out / "summary.json", summary)
    set_text(out / "README.md", P0_README)

    inputs = [
        _digest("sample_coverage", COLLECTION / "coverage_sp500.csv", len(companies)),
        _digest("reports_index", COLLECTION / "reports_index_sp500.csv", len(reports_index)),
        _digest(
            "calls_vs_reports",
            COLLECTION / "review" / "calls_vs_reports_sp500.csv",
            len(calls_vs_reports),
        ),
        _digest("collection_review", COLLECTION / "review" / "review_sp500.json"),
        _digest("stage0_summary", stage0_csvs[0]),
        _digest("label_discovery_corporate_sources", D0_SOURCES),
        _digest("existing_reserve_split", OLD_RESERVE),
    ]
    for s in rg.CALL_SOURCES:
        for f in sorted((external / s.folder).rglob("*.parquet")):
            if ".cache" in f.parts:
                continue
            inputs.append(
                FileDigest(
                    role=f"call_metadata:{s.label}",
                    path=f"external_datasets:{s.folder}/{f.relative_to(external / s.folder)}",
                    sha256=get_file_sha256(f),
                )
            )
    outputs = [
        _digest("registry", out / "registry.csv.gz", len(registry)),
        _digest("company_units", out / "company_units.csv", len(units)),
        _digest("eligibility", out / "eligibility.csv", len(eligibility)),
        _digest("reports", out / "reports.csv", len(reports)),
        _digest("sides_company_option", out / "sides_company_option.csv", len(company_sides)),
        _digest("sides_event_option", out / "sides_event_option.csv", len(event_sides)),
        _digest("prior_exposure", out / "prior_exposure.json"),
        _digest("summary", out / "summary.json"),
        _digest("readme", out / "README.md"),
    ]
    set_pilot_record(
        repo_root=ROOT,
        step="P0",
        run_id="corporate_presidential/call_pilot/p0_registry",
        script=SCRIPT,
        out_dir=out,
        inputs=inputs,
        outputs=outputs,
        config={
            "window_days": WINDOW_DAYS,
            "min_terms": MIN_TERMS,
            "excluded_company_checks": list(rg.EXCLUDED_CHECKS),
            "excluded_flags": list(rg.EXCLUDED_FLAGS),
            "high_exposure_sectors": list(rg.HIGH_EXPOSURE_SECTORS),
            "split_rules": {k: v.model_dump() for k, v in rg.SPLIT_RULES.items()},
            "call_sources": [s.model_dump() for s in rg.CALL_SOURCES],
            "text_columns_never_read": sorted(rg.TEXT_COLUMNS),
        },
        seeds=[],
        models=[],
        started_at=started,
        code=code,
    )
    print(
        json.dumps(
            {k: summary[k] for k in ("registry_rows", "company_units", "call_events", "checks")},
            indent=1,
            default=str,
        )
    )
    return 0


def run_sample(args: argparse.Namespace) -> int:
    """Draw the nested pilot samples under one split option.

    Side effects: reads P0 outputs; writes ``call_pilot/p0_sample_<option>``.
    """
    started = datetime.now(timezone.utc)
    code = get_start_code_state(ROOT)
    src = OUT / "p0_registry" / "eligibility.csv"
    if not src.is_file():
        raise SystemExit("run p0 first")
    eligibility = pd.read_csv(src)
    eligibility["eligible_sample"] = rg.get_sample_eligible(
        eligibility, args.option, rg.SAMPLE_RULE
    )
    stage3 = args.stage3_per_stratum
    sample = rg.get_pilot_sample(eligibility, args.option, args.seed, n_per_stratum_stage3=stage3)
    name = f"p0_sample_{args.option}" + (f"_{2 * stage3}" if stage3 else "")
    out = OUT / name
    merged = sample.merge(eligibility, on="company_unit", how="left")
    set_csv(out / "sample.csv", merged)
    readme = SAMPLE_README.format(option=args.option, seed=args.seed)
    if stage3:
        readme += SAMPLE_STAGE3_README.format(n=2 * stage3, per=stage3, seed=args.seed)
    set_text(out / "README.md", readme)
    set_pilot_record(
        repo_root=ROOT,
        step="P0-sample",
        run_id=f"corporate_presidential/call_pilot/{name}",
        script=SCRIPT,
        out_dir=out,
        inputs=[_digest("eligibility", src, len(eligibility))],
        outputs=[
            _digest("sample", out / "sample.csv", len(merged)),
            _digest("readme", out / "README.md"),
        ],
        config={
            "option": args.option,
            "n_per_stratum": 5,
            "n_per_stratum_stage2": 25,
            "n_per_stratum_stage3": stage3,
            "min_fool_overlap_companies": 3,
            "sample_rule": rg.SAMPLE_RULE.model_dump(),
            "eligible_by_stratum": {
                "high_exposure": _n(eligibility["eligible_sample"] & eligibility["high_exposure"]),
                "other": _n(eligibility["eligible_sample"] & ~eligibility["high_exposure"]),
            },
        },
        seeds=[args.seed],
        models=[],
        started_at=started,
        code=code,
    )
    print(
        merged.loc[
            merged["stage"] == 10,
            ["company_unit", "stratum", "sector", "terms_with_calls", "events_fool_overlap"],
        ].to_string(index=False)
    )
    return 0


SAMPLE_STAGE3_README = """
## The {n}-company stage

Drawn with `--stage3-per-stratum {per}` (seed {seed}): the 50 above plus the
next units of each stratum's order up to {per} per stratum, `stage` {n}. The 10
and the 50 are the same companies, in the same order, as in
`../p0_sample_company/`.
"""


P0_README = """# Call pilot, step P0: isolation from call metadata

EXPLORATORY. Nothing here is citable. Plan:
`docs/2026-11-19-pilot-plan-calls-and-report-measures.md` (sections 2 and 6).

Built from call metadata only (company, date, reporting period, SEC filer id,
quality flags); no call text was read. Driver: `scripts/run_call_pilot.py p0`.

- `registry.csv.gz`: one row per sample call per dataset, with its source file
  and row, company unit, the reason a row is left out (if any), its candidate
  duplicate group, and its side under each reserve option.
- `company_units.csv`: tickers merged into company units for the split (tickers
  whose calls in the turn-level dataset share an SEC filer id on the same date,
  or that the collection lists with the same report PDF, such as a predecessor
  and its successor); the evidence per pair is in `summary.json` (`merge_pairs`).
  A merged unit is a split unit, not a claim that the companies are one firm.
- `sides_company_option.csv`, `sides_event_option.csv`: the reserve split under
  each option (salted SHA-256 of the unit id, fraction 0.5), with forced
  assignments for documents read in earlier work.
- `reports.csv`: preferred reports of the collection with their units and sides;
  `read_allowed_company_option` is false for reserve-side companies and for any
  file on the reserve side of the earlier reserve (`reserve_veto`).
- Rows held back as `identity_unverified` in the registry are calls of other
  datasets dated before a ticker's first own turn-level call, where the
  turn-level dataset shows another company using the ticker before then.
- `prior_exposure.json`: documents read in earlier work and how they are forced.
- `eligibility.csv`: per company unit, call events per term and dataset,
  provider overlap, reports, sides, and eligibility for the pilot sample.
- `summary.json`: counts and the results of every check.

A candidate duplicate group (calls of one company unit within 3 days in
different datasets) is not proof that the calls are the same; texts are
compared on the explore side in step P1. Rows the turn-level dataset marks
as another company's call are grouped too, so that their copies in the
other datasets are excluded with them (`other_company_call`); a group that
mixes a company's own call with another company's is set aside
(`mixed_company_group`).
"""

SAMPLE_README = """# Call pilot: nested pilot samples (split option: {option})

EXPLORATORY. Drawn from call and report metadata only, before any call text
was read, by `scripts/run_call_pilot.py sample --option {option} --seed {seed}`.
`sample.csv` lists 50 company units; the 10 of the first pilot stage have
`stage` 10.

Rule (`SAMPLE_RULE` in `scripts/call_pilot/registry.py`): explore-side
units with a known sector, at least 4 call events in each of at least three
of the four terms, at least 3 reports in the collection, and a call after
15 May 2025; 5 (then 25) per stratum, high climate exposure (utilities,
energy, basic materials, industrials) or other, in a seeded random order;
at least 3 of the 10 with a call held in Fool and another dataset. The
eligible counts per stratum are in `bundle.json` (`config`).

Earlier draws, all from metadata before any call text was analysed, and why
each was replaced:

1. Rule needing only one call in each of three terms and no reports: 4 of
   its 10 companies had no reports and one had a single call in Trump's
   first term, so it could not exercise the report or over-time measures.
2. Current rule on the first registry: the registry then counted copies of
   other companies' calls as a company's own, which changed call counts and
   so the eligible pool once fixed.
3. Current rule on the second registry: replaced when reused-ticker calls
   were held back (which removed Healthpeak, whose earlier DOC calls are
   another company's) and the order became a salted hash of the company id,
   so that later pool changes no longer reorder the draw.

One call of one company from these draws (Best Buy) was opened to see the
transcript layout, and is in `../access_log.jsonl`.

Sector strata follow the collection's sector names, which are coarse:
"Industrials" includes business services and aerospace, so a high-exposure
company need not talk about climate.

This is a diagnostic sample chosen to exercise every part of the pipeline;
it favours companies with long call and report histories, and nothing from
it is generalized to the S&P 500.
"""


def _reap_data() -> Path:
    """The data folder outside the repository (REAP_DATA); fails closed."""
    raw = os.environ.get("REAP_DATA")
    if not raw or not Path(raw).expanduser().is_dir():
        raise SystemExit("set REAP_DATA to the data folder outside the repository")
    return Path(raw).expanduser()


def run_pl_sets(args: argparse.Namespace) -> int:
    """Step PL, version 0: code checks on turn-level calls, passage sets and author reference.

    Side effects: reads P0 outputs (verified against their record), call text of allowed
    turn-level calls of the 10-company stage, and the presidential passage pool; appends to
    the access log; writes passage text outside the repository and ids, hashes and checks
    to ``call_pilot/pl_sets``.
    """
    import gzip as _gz

    from call_pilot import access, pl_sets
    from label_discovery.passages import ChunkingRule

    started = datetime.now(timezone.utc)
    code = get_start_code_state(ROOT)
    external = _external_root(args.external)
    data_out = _reap_data() / "call_pilot" / "pl_v0"
    out = OUT / "pl_sets"
    p0 = access.get_verified_outputs(ROOT, "results/corporate_presidential/call_pilot/p0_registry")
    samp = access.get_verified_outputs(
        ROOT, "results/corporate_presidential/call_pilot/p0_sample_company"
    )
    registry = access.get_registry(p0["registry"])
    sample = pd.read_csv(samp["sample"])
    allowed = access.get_allowed_calls(registry, sample, stage=10)
    rows = pd.DataFrame(allowed.loc[allowed["dataset"] == "sp500_call_turns"])
    texts = access.read_call_turns(external, rows, allowed)
    access.set_access_entries(ROOT, "PL-sets-v0", rows)

    rule = ChunkingRule()
    checks, call_cands = [], []
    for key, unit, group in zip(rows["native_key"], rows["company_unit"], rows["group_id"]):
        content, turns = texts[str(key)]
        chk = pl_sets.get_call_check(str(key), str(unit), content, turns)
        checks.append(chk.model_dump())
        if chk.passed:
            call_cands += pl_sets.get_call_passages(str(key), str(group), str(unit), turns, rule)
    checks_df = pd.DataFrame(checks)
    calls = pd.DataFrame(call_cands)
    calls["source"] = "call"
    calls["admin"] = ""
    calls["doc_type"] = "earnings_call"

    split = json.loads(OLD_RESERVE.read_text())
    explore_docs = set(split["explore_doc_ids"])
    disc = CP / "label_discovery" / "d1_discovery_sample" / "discovery_ids.txt"
    used = set(disc.read_text().split())
    e1 = CP / "label_exploration" / "e1_sets"
    for name in ("claude_c1.json", "claude_c2.json", "discovery.json"):
        used |= {
            x if isinstance(x, str) else x["passage_id"]
            for x in json.loads((e1 / name).read_text())["passages"]
        }
    pool_path = CP / "label_discovery" / "d0_passage_pool" / "pool.jsonl.gz"
    with _gz.open(pool_path, "rt") as handle:
        pool = [json.loads(line) for line in handle]
    spoken = {"spoken_remarks", "interviews", "news_conferences"}
    pres = pd.DataFrame(
        [
            {
                "passage_id": x["passage_id"],
                "parent": x["doc_id"],
                "company_unit": "",
                "stratum": x["admin"],
                "text": x["text"],
                "text_sha256": x["text_sha256"],
                "n_words": x["n_words"],
                "keywords": ";".join(x["keywords"]),
                "source": "presidential",
                "admin": x["admin"],
                "doc_type": x["doc_type"],
            }
            for x in pool
            if x["side"] == "presidential"
            and x["doc_id"] in explore_docs
            and x["doc_type"] in spoken
            and x["passage_id"] not in used
        ]
    )
    candidates = pd.concat([pres, calls], ignore_index=True)
    high = set(sample.loc[sample["stratum"] == "high_exposure", "company_unit"])
    sets = pl_sets.get_set_draw(candidates, high)
    author = pl_sets.get_author_reference(sets)
    sets["author_reference"] = sets["passage_id"].isin(sorted(author))
    sets["neutral_id"] = [pl_sets.get_neutral_id(p) for p in sets["passage_id"]]
    if sets["neutral_id"].duplicated().any():
        raise SystemExit("neutral id collision")
    by_parent = sets.groupby("parent")["set"].nunique()
    if (by_parent > 1).any():
        raise SystemExit("a parent document or call event is in both sets")

    data_out.mkdir(parents=True, exist_ok=True)
    passages_path = data_out / "passages.jsonl"
    from label_discovery.files import set_jsonl

    set_jsonl(passages_path, json.loads(sets.to_json(orient="records") or "[]"))
    cols = [
        "passage_id",
        "neutral_id",
        "set",
        "source",
        "stratum",
        "parent",
        "company_unit",
        "admin",
        "doc_type",
        "author_reference",
        "n_words",
        "text_sha256",
        "keywords",
    ]
    set_csv(
        out / "sets.csv",
        pd.DataFrame(sets[cols]).sort_values(["set", "source", "stratum", "passage_id"]),
    )
    set_csv(out / "call_checks.csv", checks_df)
    counts = {
        "calls_read": len(rows),
        "calls_passed_checks": _n(checks_df["passed"]),
        "calls_failed_name": _n(~checks_df["name_in_opening"].astype(bool)),
        "call_candidates": len(calls),
        "call_candidates_by_stratum": _counts(calls["stratum"]),
        "presidential_candidates_by_term": _counts(pres["stratum"]),
        "sets": _counts(sets["set"] + "|" + sets["source"] + "|" + sets["stratum"]),
        "author_reference": len(author),
    }
    set_json(out / "summary.json", counts)
    set_text(out / "README.md", PL_README)
    outputs = [
        _digest("sets", out / "sets.csv", len(sets)),
        _digest("call_checks", out / "call_checks.csv", len(checks_df)),
        _digest("summary", out / "summary.json"),
        _digest("readme", out / "README.md"),
        FileDigest(
            role="passages_outside_repository",
            path="reap_data:call_pilot/pl_v0/passages.jsonl",
            sha256=get_file_sha256(passages_path),
            n_rows=len(sets),
        ),
    ]
    inputs = [
        _digest("p0_registry", p0["registry"]),
        _digest("p0_sample", samp["sample"]),
        _digest("existing_reserve_split", OLD_RESERVE),
        _digest("passage_pool", pool_path),
        _digest("discovery_ids", disc),
        _digest("codebook_v0", OUT / "pl_labels" / "codebook_v0.json"),
    ] + [
        FileDigest(
            role="call_text:sp500_call_turns",
            path=f"external_datasets:{f}",
            sha256=get_file_sha256(external / f),
        )
        for f in sorted(set(rows["source_file"]))
    ]
    set_pilot_record(
        repo_root=ROOT,
        step="PL",
        run_id="corporate_presidential/call_pilot/pl_sets",
        script=SCRIPT,
        out_dir=out,
        inputs=inputs,
        outputs=outputs,
        config={
            "quotas": json.loads(json.dumps(pl_sets.QUOTAS, default=str)),
            "max_per_parent": pl_sets.MAX_PER_PARENT,
            "ngram": pl_sets.NGRAM,
            "chunking_rule": rule.model_dump(),
            "aliases": {k: list(v) for k, v in pl_sets.COMPANY_ALIASES.items()},
            "stage": 10,
            "salts": ["pl-parent-v0", "pl-order-v0", "pl-author-v0", "pl-neutral-v0"],
        },
        seeds=[],
        models=[],
        started_at=started,
        code=code,
    )
    print(json.dumps(counts, indent=1))
    return 0


PL_README = """# Call pilot, step PL (version 0): passage sets

EXPLORATORY. Plan: `docs/2026-11-19-pilot-plan-calls-and-report-measures.md`,
step PL. Driver: `scripts/run_call_pilot.py pl-sets`.

- `sets.csv`: every passage of the generation set (240) and the labelling set
  (200), with its neutral id, source, stratum (presidential term, or call role
  and section), parent document or call event, and whether it is one of the
  60 author-reference passages. No passage text: the text is kept outside the
  repository (`reap_data:call_pilot/pl_v0/passages.jsonl`, hash in
  `bundle.json`).
- `call_checks.csv`: the P1 code checks on every turn-level call of the 10
  pilot companies (turn coverage, turns, Q&A found, repeated paragraphs,
  company name in the opening). Only calls that pass give passages.
- `summary.json`: counts.

Call passages come from the turn-level dataset only, for version 0.
Presidential passages come from explore-side spoken documents of the existing
passage pool, leaving out every passage an earlier model or person read. No
parent document or call event is in both sets, and no 8-word run is shared
between any two chosen passages.
"""


def run_author_sheet(args: argparse.Namespace) -> int:
    """Write the author-reference labelling sheet outside the repository.

    Side effects: reads the PL set outputs (verified against their record) and the passage
    text outside the repository; writes an HTML page and a CSV form outside the repository.
    """
    from call_pilot import access
    from call_pilot.author_sheet import SHEET_COLUMNS, get_author_sheet_html
    from call_pilot.labels import get_codebook
    from label_discovery.files import get_jsonl
    from label_exploration.passages import get_reserve_value

    pl = access.get_verified_outputs(ROOT, "results/corporate_presidential/call_pilot/pl_sets")
    record = json.loads((OUT / "pl_sets" / "bundle.json").read_text())
    passages_path = _reap_data() / "call_pilot" / "pl_v0" / "passages.jsonl"
    want = next(
        o["sha256"] for o in record["outputs"] if o["role"] == "passages_outside_repository"
    )
    if get_file_sha256(passages_path) != want:
        raise SystemExit("passages outside the repository do not match the PL record")
    sets = pd.read_csv(pl["sets"])
    author = set(sets.loc[sets["author_reference"].astype(bool), "neutral_id"])
    rows = [r for r in get_jsonl(passages_path) if r["neutral_id"] in author]
    rows.sort(key=lambda r: get_reserve_value("pl-sheet-v0", r["neutral_id"]))
    book = get_codebook(OUT / "pl_labels" / "codebook_v0.json")
    folder = _reap_data() / "call_pilot" / "pl_v0" / "author_reference"
    sheet = get_author_sheet_html(
        book, [{"neutral_id": r["neutral_id"], "text": r["text"]} for r in rows], "pl-v0-author-60"
    )
    set_text(folder / "label_sheet.html", sheet)
    form = pd.DataFrame([{"neutral_id": r["neutral_id"], "text": r["text"]} for r in rows]).assign(
        **{c: "" for c in SHEET_COLUMNS if c != "neutral_id"}
    )
    set_csv(folder / "label_form_fallback.csv", form)
    print(folder / "label_sheet.html", get_file_sha256(folder / "label_sheet.html"), len(rows))
    return 0


GEN_JOBS = (
    ("sol_taxonomy", "gpt-6.1-sol", "taxonomy"),
    ("sol_topic_direction", "gpt-6.1-sol", "topic_direction"),
    ("sol_minimal", "gpt-6.1-sol", "minimal"),
    ("terra_taxonomy", "gpt-6.1-terra", "taxonomy"),
)
OURS_JOBS = (
    ("sol_ours_a", "gpt-6.1-sol", "a"),
    ("sol_ours_b", "gpt-6.1-sol", "b"),
    ("terra_ours_a", "gpt-6.1-terra", "a"),
)
TOKEN_CAP = 5_000_000


def _openai_key() -> str:
    """This project's OpenAI key from the repository's .env (never printed). Side effects: reads."""
    for line in (ROOT / ".env").read_text().splitlines():
        if line.startswith("OPENAI_API_KEY="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit("OPENAI_API_KEY missing from .env")


def run_pl_runs(args: argparse.Namespace) -> int:
    """Blind GPT runs of step PL version 0, sealed: outputs outside the repository, hashes in it.

    Side effects: reads the PL sets (verified) and the frozen codebook; calls the OpenAI API;
    writes every reply, system and label file outside the repository; writes the sealed
    manifest and record to ``call_pilot/pl_runs``.
    """
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from call_pilot import access, pl_runs
    from call_pilot.labels import get_codebook
    from label_discovery.files import get_jsonl, set_jsonl
    from label_discovery.records import ModelUse
    from label_exploration.reasoner import run_reasoner_pass
    from openai import OpenAI

    started = datetime.now(timezone.utc)
    code = get_start_code_state(ROOT)
    pl = access.get_verified_outputs(ROOT, "results/corporate_presidential/call_pilot/pl_sets")
    passages = get_jsonl(pl["passages_outside_repository"])
    book_path = OUT / "pl_labels" / "codebook_v0.json"
    if get_file_sha256(book_path) not in (OUT / "pl_labels" / "README.md").read_text():
        raise SystemExit("codebook_v0.json does not match the hash recorded when it was frozen")
    book = get_codebook(book_path)
    gen = [p for p in passages if p["set"] == "generation"]
    lab = [p for p in passages if p["set"] == "labelling"]
    runs_dir = _reap_data() / "call_pilot" / "pl_v0" / "runs"
    client = OpenAI(api_key=_openai_key())
    lock = threading.Lock()
    manifest: list[dict] = []
    usage: dict[str, dict] = {}
    spent = [0]

    def _record(entry: dict, logs: list[dict]) -> None:
        with lock:
            entry["at"] = datetime.now(timezone.utc).isoformat()
            manifest.append(entry)
            u = usage.setdefault(entry["model"], {"n": 0, "p": 0, "c": 0, "r": 0, "rep": set()})
            for g in logs:
                u["n"] += 1
                u["p"] += g["prompt_tokens"]
                u["c"] += g["completion_tokens"]
                u["r"] += g["reasoning_tokens"]
                u["rep"].add(g["reported_model"])
                spent[0] += g["prompt_tokens"] + g["completion_tokens"]
            set_jsonl(runs_dir / "manifest.jsonl", manifest)
            if spent[0] > TOKEN_CAP:
                raise RuntimeError(f"token cap of {TOKEN_CAP} passed")

    def _write(path: Path, obj: object) -> str:
        set_text(path, json.dumps(obj, indent=1, ensure_ascii=False) + "\n")
        return get_file_sha256(path)

    def _gen(job: tuple[str, str, str]) -> None:
        name, model, lens = job
        folder = runs_dir / name
        rows = pl_runs.get_blind_rows(gen, f"pl-gen-{name}")
        ident = {r["id"]: r["id"] for r in rows}
        system, logs = run_reasoner_pass(
            client, model, "high", 64000, lens, rows, ident, name, "generation"
        )
        set_jsonl(folder / "generation_logs.jsonl", logs)
        if system is None:
            _record({"job": name, "model": model, "kind": "generation", "status": "failed"}, logs)
            return
        sha = _write(folder / "system.json", json.loads(system.model_dump_json()))
        _record(
            {
                "job": name,
                "model": model,
                "kind": "generation",
                "status": "frozen",
                "file": f"reap_data:call_pilot/pl_v0/runs/{name}/system.json",
                "sha256": sha,
            },
            logs,
        )
        rows_lab = pl_runs.get_blind_rows(lab, f"pl-lab-{name}")
        applied, alogs = pl_runs.run_apply_system(
            client, model, "high", 64000, system, rows_lab, "labelling"
        )
        set_jsonl(folder / "apply_logs.jsonl", alogs)
        if applied is None:
            _record({"job": name, "model": model, "kind": "apply_own", "status": "failed"}, alogs)
            return
        sha = _write(folder / "applied.json", json.loads(applied.model_dump_json()))
        _record(
            {
                "job": name,
                "model": model,
                "kind": "apply_own",
                "status": "done",
                "file": f"reap_data:call_pilot/pl_v0/runs/{name}/applied.json",
                "sha256": sha,
            },
            alogs,
        )

    def _ours(job: tuple[str, str, str]) -> None:
        name, model, order = job
        folder = runs_dir / name
        rows = pl_runs.get_blind_rows(lab, f"pl-ours-{order}")
        labels: dict[str, dict[str, str]] = {}
        all_logs: list[dict] = []
        for i in range(0, len(rows), 50):
            got, logs = pl_runs.run_codebook_batch(
                client, model, "high", 32000, book, rows[i : i + 50]
            )
            all_logs += logs
            if got is None:
                set_jsonl(folder / "logs.jsonl", all_logs)
                _record(
                    {
                        "job": name,
                        "model": model,
                        "kind": "ours_v0",
                        "status": "failed",
                        "batch": i // 50,
                    },
                    all_logs,
                )
                return
            labels.update(got)
        set_jsonl(folder / "logs.jsonl", all_logs)
        sha = _write(folder / "labels.json", {"codebook_id": book.codebook_id, "labels": labels})
        _record(
            {
                "job": name,
                "model": model,
                "kind": "ours_v0",
                "status": "done",
                "file": f"reap_data:call_pilot/pl_v0/runs/{name}/labels.json",
                "sha256": sha,
            },
            all_logs,
        )

    jobs = [("gen", j) for j in GEN_JOBS] + [("ours", j) for j in OURS_JOBS]
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = [ex.submit(_gen if kind == "gen" else _ours, j) for kind, j in jobs]
        errors = [str(f.exception()) for f in futures if f.exception() is not None]
    out = OUT / "pl_runs"
    sealed = {
        "sealed": "outputs are kept outside the repository and from Oliver until his 60 "
        "author-reference labels and review notes are saved and hashed",
        "codebook": {
            "file": "results/corporate_presidential/call_pilot/pl_labels/codebook_v0.json",
            "sha256": get_file_sha256(book_path),
        },
        "entries": sorted(manifest, key=lambda e: (e["job"], e["kind"])),
        "errors": errors,
        "tokens_spent": spent[0],
    }
    set_json(out / "sealed_manifest.json", sealed)
    set_text(out / "README.md", PL_RUNS_README)
    models = [
        ModelUse(
            provider="openai",
            requested_model=m,
            reported_models=sorted(u["rep"]),
            settings={
                "reasoning_effort": "high",
                "max_completion_tokens": "64000 (32000 for codebook batches)",
                "response_format": "strict json_schema",
            },
            n_calls=u["n"],
            prompt_tokens=u["p"],
            completion_tokens=u["c"],
            reasoning_tokens=u["r"],
        )
        for m, u in sorted(usage.items())
    ]
    set_pilot_record(
        repo_root=ROOT,
        step="PL",
        run_id="corporate_presidential/call_pilot/pl_runs",
        script=SCRIPT,
        out_dir=out,
        inputs=[
            _digest("pl_sets", pl["sets"]),
            _digest("codebook_v0", book_path),
            FileDigest(
                role="passages_outside_repository",
                path="reap_data:call_pilot/pl_v0/passages.jsonl",
                sha256=get_file_sha256(pl["passages_outside_repository"]),
            ),
        ],
        outputs=[
            _digest("sealed_manifest", out / "sealed_manifest.json"),
            _digest("readme", out / "README.md"),
        ],
        config={
            "generation_jobs": [list(j) for j in GEN_JOBS],
            "ours_jobs": [list(j) for j in OURS_JOBS],
            "batch_size": 50,
            "token_cap": TOKEN_CAP,
            "order_salts": "pl-gen-<job>, pl-lab-<job>, pl-ours-<a|b>",
        },
        seeds=[],
        models=models,
        started_at=started,
        code=code,
    )
    print(
        json.dumps(
            {
                "entries": [(e["job"], e["kind"], e["status"]) for e in sealed["entries"]],
                "errors": errors,
                "tokens": spent[0],
            },
            indent=1,
        )
    )
    return 0 if not errors else 1


PL_RUNS_README = """# Call pilot, step PL (version 0): blind GPT runs, sealed

EXPLORATORY. Plan: `docs/2026-11-19-pilot-plan-calls-and-report-measures.md`,
step PL. Driver: `scripts/run_call_pilot.py pl-runs`.

`sealed_manifest.json` lists every blind GPT run with the SHA-256 of its
output file, which is kept outside the repository: four generation passes
(each model's own label system on the generation set, hashed when frozen,
then applied by the same model to the labelling set) and three labelling
passes with version 0 of our label sets. The outputs stay sealed, outside
the repository and away from Oliver, until his 60 author-reference labels and
review notes are saved and hashed; only then are they compared and committed.
"""


CLAUDE_PACKETS = (
    ("reap-blind-c0-dummy", "dummy", None),
    ("reap-blind-c1-gen-taxonomy", "generation", "taxonomy"),
    ("reap-blind-c2-gen-topic-direction", "generation", "topic_direction"),
    ("reap-blind-c3-ours-v0", "labelling", None),
)


def run_claude_packets(args: argparse.Namespace) -> int:
    """Write the blind Claude packets, each in its own folder under the --base folder.

    Side effects: reads the PL sets (verified) and the frozen codebook; writes packet folders
    outside the repository; writes a manifest of packet hashes to ``call_pilot/pl_runs``.
    """
    from call_pilot import access, claude_packets, pl_runs
    from call_pilot.labels import get_codebook
    from label_discovery.files import get_jsonl

    pl = access.get_verified_outputs(ROOT, "results/corporate_presidential/call_pilot/pl_sets")
    passages = get_jsonl(pl["passages_outside_repository"])
    book = get_codebook(OUT / "pl_labels" / "codebook_v0.json")
    gen = [p for p in passages if p["set"] == "generation"]
    lab = [p for p in passages if p["set"] == "labelling"]
    base = Path(args.base).expanduser()
    entries = []
    for folder, kind, lens in CLAUDE_PACKETS:
        if kind == "dummy":
            files = claude_packets.get_dummy_packet()
        elif kind == "generation":
            rows = pl_runs.get_blind_rows(gen, f"pl-gen-claude_{lens}")
            files = claude_packets.get_generation_packet(str(lens), rows)
        else:
            rows = pl_runs.get_blind_rows(lab, "pl-ours-claude")
            files = claude_packets.get_labelling_packet(book, rows)
        target = base / folder
        if target.exists() and any(target.iterdir()):
            raise SystemExit(f"{target} is not empty; refusing to overwrite a packet")
        for name, text in files.items():
            set_text(target / name, text)
        entries.append(
            {
                "folder": f"developer:{folder}",
                "kind": kind,
                "lens": lens,
                "files": {n: get_file_sha256(target / n) for n in sorted(files)},
            }
        )
    set_json(OUT / "pl_runs" / "claude_packets.json", {"packets": entries})
    for e in entries:
        print(e["folder"], e["kind"], e["lens"] or "")
    return 0


PREP_MODEL = "gpt-6.2-sol"
PREP_TOKEN_CAP = 1_000_000
PREP_QUOTAS = {
    **{("presidential", t): 15 for t in ("obama", "trump_1", "biden", "trump_2")},
    **{("call", rs): 30 for rs in ("management_prepared", "management_answer", "analyst_question")},
}
PREP_EXCERPTS_PER_DATASET = 3
# Second round of the review. The first round (code at commit c90a412, results in
# call_pilot/prep_review and prep_runs) measured only small encoders cached on the machine.
PREP_CLAUDE_FOLDER = "reap-blind-c5-prep-review-v2"
PREP_DATA = ("call_pilot", "prep_review_v2")
PREP_OUT = "prep_review_v2"
PREP_RUNS_OUT = "prep_runs_v2"
EMBED_OUT = "prep_embed"
EMBED_CACHE = Path("~/.cache/reap/datasets/call_pilot_prep").expanduser()
EMBED_K = 10


class PrepCandidates(NamedTuple):
    """Every candidate passage of the pilot's REAP input and what was read to build it."""

    passages: pd.DataFrame
    allowed: pd.DataFrame
    inputs: list[FileDigest]
    rule: ChunkingRule


def _get_prep_candidates(external: Path, step: str) -> PrepCandidates:
    """Build every candidate passage: explore-side presidential spoken passages, and the
    keyword-matched passages of the pilot companies' turn-level calls that pass the code checks.

    Side effects: reads P0 outputs (verified), the allowed turn-level calls and the presidential
    passage pool; appends the calls read to the access log under ``step``.
    """
    import gzip as _gz

    from call_pilot import access, pl_sets

    p0 = access.get_verified_outputs(ROOT, "results/corporate_presidential/call_pilot/p0_registry")
    samp = access.get_verified_outputs(
        ROOT, "results/corporate_presidential/call_pilot/p0_sample_company"
    )
    registry = access.get_registry(p0["registry"])
    sample = pd.read_csv(samp["sample"])
    allowed = access.get_allowed_calls(registry, sample, stage=10)
    turn_rows = pd.DataFrame(allowed.loc[allowed["dataset"] == "sp500_call_turns"])
    texts = access.read_call_turns(external, turn_rows, allowed)
    access.set_access_entries(ROOT, step, turn_rows)
    rule = ChunkingRule()
    meta = registry.set_index("native_key")
    calls_list = []
    for key, unit, group in zip(
        turn_rows["native_key"], turn_rows["company_unit"], turn_rows["group_id"]
    ):
        content, turns = texts[str(key)]
        if pl_sets.get_call_check(str(key), str(unit), content, turns).passed:
            calls_list += pl_sets.get_call_passages(str(key), str(group), str(unit), turns, rule)
    calls = pd.DataFrame(calls_list)
    keys = [p.rsplit("|", 2)[0] for p in calls["passage_id"]]
    dates = pd.to_datetime(pd.Series([meta.loc[k, "call_date"] for k in keys]))
    calls["source"] = "call"
    calls["dataset"] = "sp500_call_turns"
    calls["doc_type"] = "earnings_call"
    calls["year"] = dates.dt.year.to_numpy()
    pool_terms = {"trump1": "trump_1", "trump2": "trump_2"}
    calls["term"] = [pool_terms.get(t, t) for t in (rg.get_term_of_date(d.date()) for d in dates)]

    split = json.loads(OLD_RESERVE.read_text())
    explore_docs = set(split["explore_doc_ids"])
    pool_path = CP / "label_discovery" / "d0_passage_pool" / "pool.jsonl.gz"
    with _gz.open(pool_path, "rt") as handle:
        pool = [json.loads(line) for line in handle]
    spoken = {"spoken_remarks", "interviews", "news_conferences"}
    pres = pd.DataFrame(
        [
            {
                "passage_id": x["passage_id"],
                "parent": x["doc_id"],
                "company_unit": "",
                "stratum": x["admin"],
                "text": x["text"],
                "text_sha256": x["text_sha256"],
                "n_words": x["n_words"],
                "keywords": ";".join(x["keywords"]),
                "source": "presidential",
                "dataset": "white_house",
                "doc_type": x["doc_type"],
                "year": int(x["year"]),
                "term": x["admin"],
            }
            for x in pool
            if x["side"] == "presidential"
            and x["doc_id"] in explore_docs
            and x["doc_type"] in spoken
        ]
    )
    df = pd.DataFrame(pd.concat([pres, calls], ignore_index=True))
    if df["passage_id"].duplicated().any():
        raise SystemExit("candidate passage ids are not unique")
    inputs = [
        _digest("p0_registry", p0["registry"]),
        _digest("p0_sample", samp["sample"]),
        _digest("existing_reserve_split", OLD_RESERVE),
        _digest("passage_pool", pool_path),
    ] + [
        FileDigest(
            role="call_text:sp500_call_turns",
            path=f"external_datasets:{f}",
            sha256=get_file_sha256(external / f),
        )
        for f in sorted(set(turn_rows["source_file"]))
    ]
    return PrepCandidates(passages=df, allowed=allowed, inputs=inputs, rule=rule)


def run_prep_embed(args: argparse.Namespace) -> int:
    """Embed every candidate passage with each encoder setup and write neighbour diagnostics.

    Side effects: those of ``_get_prep_candidates``; loads local models from the Hugging Face
    cache and calls the OpenAI embeddings API for setups not already cached; writes
    embeddings to the embedding cache outside both repositories; writes the diagnostics and
    record to ``call_pilot/prep_embed``.
    """
    from itertools import combinations

    from call_pilot import embed as em
    from label_discovery.records import ModelUse

    started = datetime.now(timezone.utc)
    code = get_start_code_state(ROOT)
    external = _external_root(args.external)
    cand = _get_prep_candidates(external, "PREP-embed")
    df = cand.passages
    texts = [str(t) for t in df["text"]]
    parents = [str(p) for p in df["parent"]]
    wanted = (
        args.encoders.split(",")
        if args.encoders
        else [s.key for s in em.ENCODER_SPECS if s.role == "candidate"]
    )
    specs = [s for s in em.ENCODER_SPECS if s.key in wanted]
    if len(specs) != len(wanted):
        raise SystemExit(f"unknown encoder setup in {wanted}")
    client = None
    encoders: dict[str, dict] = {}
    cache_outputs: list[FileDigest] = []
    models: list[ModelUse] = []
    nbrs: dict[str, np.ndarray] = {}
    for spec in specs:
        emb = em.get_cached_embeddings(EMBED_CACHE, spec, texts)
        made_now = emb is None
        if emb is None:
            if spec.provider == "openai":
                from openai import OpenAI

                client = client or OpenAI(api_key=_openai_key())
                emb, facts = em.get_openai_embeddings(client, spec, texts)
                models.append(
                    ModelUse(
                        provider="openai",
                        requested_model=spec.model,
                        reported_models=facts["reported_models"],
                        settings={"batch_size": 128, "dimensions": "model default"},
                        n_calls=facts["n_calls"],
                        prompt_tokens=facts["prompt_tokens"],
                        completion_tokens=0,
                        reasoning_tokens=0,
                    )
                )
            else:
                emb, facts = em.get_local_embeddings(spec, texts, batch_size=args.batch_size)
            em.set_cached_embeddings(EMBED_CACHE, spec, texts, emb, facts)
        meta = json.loads((EMBED_CACHE / spec.key / "meta.json").read_text())
        encoders[spec.key] = {
            **spec.model_dump(),
            "dimensions": int(emb.shape[1]),
            "embedded_in_this_run": made_now,
            "run": {
                k: meta[k]
                for k in ("device", "dtype", "seconds", "longest_input_tokens", "prompt_tokens")
                if k in meta
            },
        }
        cache_outputs.append(
            FileDigest(
                role=f"embeddings:{spec.key}",
                path=f"reap_cache:call_pilot_prep/{spec.key}/embeddings.npy",
                sha256=meta["embeddings_sha256"],
                n_rows=len(texts),
            )
        )
        nbrs[spec.key] = em.get_neighbors(emb, parents, EMBED_K)
        print(f"{spec.key}: {emb.shape}", file=sys.stderr)
        del emb

    src = [str(s) for s in df["source"]]
    rows = {
        "all": np.arange(len(df)),
        "presidential": np.flatnonzero(df["source"].to_numpy() == "presidential"),
        "call": np.flatnonzero(df["source"].to_numpy() == "call"),
    }
    props = {
        "same_source": src,
        "same_company": [str(u) for u in df["company_unit"]],
        "same_section": [str(s) for s in df["stratum"]],
        "same_source_and_term": [f"{a}|{b}" for a, b in zip(src, df["term"])],
        "same_doc_type": [str(d) for d in df["doc_type"]],
    }
    families = [set(str(k).split(";")) - {""} for k in df["keywords"]]
    wanted_props = {
        "all": ("same_source",),
        "presidential": ("same_source", "same_source_and_term", "same_doc_type"),
        "call": ("same_source", "same_company", "same_section", "same_source_and_term"),
    }
    sections = sorted(set(df.loc[df["source"] == "call", "stratum"]))
    diagnostics: dict[str, dict] = {}
    for key, nb in nbrs.items():
        d: dict[str, dict] = {}
        for group, names in wanted_props.items():
            d[group] = {n: em.get_neighbor_share(nb, props[n], parents, rows[group]) for n in names}
            if group != "all":
                d[group]["keyword_family"] = em.get_keyword_share(
                    nb, families, parents, rows[group]
                )
        for s in sections:
            r = np.flatnonzero(df["stratum"].to_numpy() == s)
            d[f"call:{s}"] = {
                n: em.get_neighbor_share(nb, props[n], parents, r)
                for n in ("same_source", "same_company")
            }
        diagnostics[key] = d
    overlap = {
        f"{a}|{b}": em.get_neighbor_overlap(nbrs[a], nbrs[b]) for a, b in combinations(nbrs, 2)
    }
    out = OUT / EMBED_OUT
    result = {
        "note": (
            f"{len(df)} candidate passages ({len(rows['presidential'])} presidential, "
            f"{len(rows['call'])} call). For each encoder setup, the {EMBED_K} nearest neighbours "
            "of every passage by cosine, passages of the same document or call excluded. "
            "observed: mean share of neighbours with the passage's value; baseline: share "
            "expected from passages of other documents drawn at random; excess: the difference. "
            "keyword_family: neighbours sharing at least one keyword family, a lexical proxy, "
            "not a topic label. neighbor_overlap: mean Jaccard overlap of two setups' neighbour "
            "sets."
        ),
        "k": EMBED_K,
        "texts_sha256": em.get_texts_sha256(texts),
        "encoders": encoders,
        "diagnostics": diagnostics,
        "neighbor_overlap": overlap,
    }
    set_json(out / "diagnostics.json", result)
    set_text(out / "README.md", EMBED_README)
    set_pilot_record(
        repo_root=ROOT,
        step="PREP",
        run_id=f"corporate_presidential/call_pilot/{EMBED_OUT}",
        script=SCRIPT,
        out_dir=out,
        inputs=cand.inputs,
        outputs=[
            _digest("diagnostics", out / "diagnostics.json"),
            _digest("readme", out / "README.md"),
        ]
        + cache_outputs,
        config={
            "encoders": [s.model_dump() for s in specs],
            "k": EMBED_K,
            "batch_size_local": args.batch_size,
            "chunking_rule": cand.rule.model_dump(),
            "stage": 10,
        },
        seeds=[],
        models=models,
        started_at=started,
        code=code,
    )
    print(json.dumps({"encoders": list(encoders), "neighbor_overlap": overlap}, indent=1))
    return 0


EMBED_README = """# Call pilot: encoder setups measured on the candidate REAP input

EXPLORATORY. Driver: `scripts/run_call_pilot.py prep-embed`.

Every candidate passage (explore-side presidential spoken passages and the
parsed call passages of the 10 pilot companies) is embedded with each
candidate encoder setup in `diagnostics.json`: e5-large-v2 with its
`query: ` prefix (the AI-art case study's encoder) and OpenAI's
`text-embedding-3-large`. A larger open-weight model (Qwen3-Embedding-8B) was
timed and left out: at about 1.9 seconds per passage on the machine used,
it would add hours for each run. The embeddings are kept in the embedding
cache outside the repository; their hashes are in `bundle.json`.

`diagnostics.json` describes what a passage's 10 nearest neighbours share
with it (source, company, call section, source and term, document type, a
keyword family), against the share expected from passages of other
documents drawn at random, and how much the neighbour sets of two setups
agree. These need no topic labels. The keyword family is a lexical proxy,
not a topic label. No REAP run uses these embeddings yet; the encoder is
chosen before any REAP run.
"""


def _get_token_counters() -> dict[str, tuple[Callable[[list[str]], list[int]], int, str]]:
    """Token counters of the local encoder setups: key -> (counter, maximum, prefix).

    Side effects: reads tokenizers from the local Hugging Face cache (no download).
    """
    from call_pilot.embed import ENCODER_SPECS
    from transformers import AutoTokenizer
    from transformers.utils import logging as hf_logging

    hf_logging.set_verbosity_error()
    out = {}
    for spec in ENCODER_SPECS:
        if spec.provider != "local":
            continue
        tok = AutoTokenizer.from_pretrained(
            spec.model, revision=spec.revision, local_files_only=True
        )

        def _count(batch: list[str], tok: Any = tok) -> list[int]:
            return [len(ids) for ids in tok(batch, add_special_tokens=True)["input_ids"]]

        out[spec.key] = (_count, spec.max_tokens, spec.prefix)
    return out


def run_prep_packet(args: argparse.Namespace) -> int:
    """Profile the pilot's REAP input and write the preprocessing-review packet (second round).

    Side effects: those of ``_get_prep_candidates``; reads the encoder diagnostics (verified),
    three raw transcripts per call dataset (allowlisted, logged) and local tokenizers; writes the
    packet outside the repository and a copy for the blind Claude session under ``--base``;
    writes the profile, sample ids and record to ``call_pilot/prep_review_v2``.
    """
    from call_pilot import access, pl_sets
    from call_pilot import prep_review as pr
    from label_exploration.passages import get_reserve_value

    started = datetime.now(timezone.utc)
    code = get_start_code_state(ROOT)
    external = _external_root(args.external)
    out = OUT / PREP_OUT
    packet_dir = _reap_data().joinpath(*PREP_DATA, "packet")
    claude_dir = Path(args.base).expanduser() / PREP_CLAUDE_FOLDER
    for d in (packet_dir, claude_dir):
        if d.exists() and any(d.iterdir()):
            raise SystemExit(f"{d} is not empty; refusing to overwrite a packet")
    embed = access.get_verified_outputs(
        ROOT, f"results/corporate_presidential/call_pilot/{EMBED_OUT}"
    )
    diagnostics = json.loads(embed["diagnostics"].read_text())
    cand = _get_prep_candidates(external, "PREP-packet-v2")
    df = cand.passages
    from call_pilot.embed import get_texts_sha256

    if get_texts_sha256([str(t) for t in df["text"]]) != diagnostics["texts_sha256"]:
        raise SystemExit("candidate passages differ from those the encoder diagnostics measured")

    feats = [
        pr.get_passage_features(t, pl_sets.COMPANY_ALIASES.get(str(u), ()) if u else ())
        for t, u in zip(df["text"], df["company_unit"])
    ]
    df = pd.concat([df, pd.DataFrame(feats).drop(columns=["n_words"])], axis=1)
    max_len = {}
    for key, (count, mx, prefix) in _get_token_counters().items():
        df[f"tokens__{key}"] = pr.get_token_counts(list(df["text"]), count, prefix)
        max_len[key] = mx
    repeats, top_runs = {}, {}
    for source in ("presidential", "call"):
        part = pd.DataFrame(df.loc[df["source"] == source])
        shared, top = pr.get_repeat_table(part)
        repeats.update(shared.to_dict())
        top_runs[source] = [{"run": r, "n_documents": n} for r, n in top]
    df["other_parents_shared"] = [repeats[p] for p in df["passage_id"]]
    pres_n = int((df["source"] == "presidential").sum())
    call_part = df.loc[df["source"] == "call"]
    profile = {
        "note": (
            f"All candidate passages: {pres_n} presidential passages of "
            f"{len(set(df.loc[df['source'] == 'presidential', 'parent']))} explore-side spoken "
            f"documents, and {len(call_part)} call passages of {len(set(call_part['parent']))} "
            f"turn-level calls of {len(set(call_part['company_unit']))} companies that passed "
            "the code checks. Counts are shares of passages unless named otherwise; 'repeat' "
            "shares count passages that share an 8-word run with at least 1 or at least 3 other "
            "documents of the same source. Tokens are counted for the local encoder setups; "
            "text-embedding-3-large accepts 8,191 tokens and rejects, not cuts, longer inputs, "
            "and it accepted every passage."
        ),
        "by_source": pr.get_profile(df, ["source"], max_len),
        "by_source_and_stratum": pr.get_profile(df, ["source", "stratum"], max_len),
        "presidential_by_doc_type": pr.get_profile(
            pd.DataFrame(df.loc[df["source"] == "presidential"]), ["doc_type"], max_len
        ),
        "calls_by_term_and_stratum": pr.get_profile(
            pd.DataFrame(df.loc[df["source"] == "call"]), ["term", "stratum"], max_len
        ),
        "calls_by_company": pr.get_profile(
            pd.DataFrame(df.loc[df["source"] == "call"]), ["company_unit"], max_len
        ),
        "patterns": pr.PATTERNS,
        "chunking_rule": cand.rule.model_dump(),
    }
    chosen = pr.get_review_sample(df, PREP_QUOTAS, "prep-sample-v0")

    allowed = cand.allowed
    excerpt_rows = []
    for dataset in ("sp500_call_turns", "sp500_transcripts", "fool_transcripts"):
        part = allowed.loc[allowed["dataset"] == dataset]
        order = sorted(part["native_key"], key=lambda k: get_reserve_value("prep-excerpt-v0", k))
        excerpt_rows.append(part.loc[part["native_key"].isin(order[:PREP_EXCERPTS_PER_DATASET])])
    ex_rows = pd.DataFrame(pd.concat(excerpt_rows, ignore_index=True))
    raw = access.read_call_texts(external, ex_rows, allowed)
    access.set_access_entries(ROOT, "PREP-packet-v2-excerpts", ex_rows)
    excerpts = [
        {"dataset": d, "company_unit": u, "call_date": c, **pr.get_excerpt(raw[str(k)])}
        for d, k, u, c in zip(
            ex_rows["dataset"], ex_rows["native_key"], ex_rows["company_unit"], ex_rows["call_date"]
        )
    ]
    sample_rows = [
        {
            "id": r["passage_id"],
            "source": r["source"],
            "dataset": r["dataset"],
            "stratum": r["stratum"],
            "doc_type": r["doc_type"],
            "term": r["term"],
            "year": int(r["year"]),
            "company_unit": r["company_unit"],
            "n_words": int(r["n_words"]),
            **{f"tokens_{k}": int(r[f"tokens__{k}"]) for k in max_len},
            "other_documents_sharing_8_word_runs": int(r["other_parents_shared"]),
            "text": r["text"],
        }
        for r in chosen.sort_values(["source", "stratum", "passage_id"]).to_dict("records")
    ]
    rel = OUT.relative_to(ROOT)
    explore_out = access.get_verified_outputs(ROOT, f"{rel}/{EXPLORE_OUT}/pilot")
    eda_out = access.get_verified_outputs(ROOT, f"{rel}/{EDA_OUT}/pilot")
    encoders_note = "; ".join(
        f"`{k}` ({e['model']}, {e['dimensions']} dimensions, prefix {e['prefix']!r})"
        for k, e in diagnostics["encoders"].items()
    )
    files = {
        "BRIEF.md": pr.get_brief(profile["note"], encoders_note, PREP_CONTEXT),
        "profile.json": json.dumps(profile, indent=1) + "\n",
        "diagnostics.json": json.dumps(diagnostics, indent=1) + "\n",
        "exploration.json": explore_out["neighbors"].read_text(),
        "eda.json": eda_out["eda"].read_text(),
        "sample.jsonl": "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in sample_rows),
        "excerpts.jsonl": "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in excerpts),
        "repeated_runs.json": json.dumps(top_runs, indent=1, ensure_ascii=False) + "\n",
        "schema.json": json.dumps(pr.get_analyst_format()["json_schema"]["schema"], indent=1)
        + "\n",
    }
    for name, text in files.items():
        set_text(packet_dir / name, text)
    claude_files = {
        "INSTRUCTIONS.md": PREP_CLAUDE_INSTRUCTIONS.format(
            n_lenses=len(pr.LENSES), lenses="\n\n".join(f"- {v}" for v in pr.LENSES.values())
        ),
        **files,
    }
    for name, text in claude_files.items():
        set_text(claude_dir / name, text)

    set_json(out / "profile.json", profile)
    cols = ["passage_id", "source", "dataset", "stratum", "parent", "company_unit", "term", "year"]
    set_csv(out / "sample.csv", pd.DataFrame(chosen[cols + ["n_words", "text_sha256"]]))
    set_csv(
        out / "excerpt_rows.csv",
        pd.DataFrame(ex_rows[["dataset", "native_key", "company_unit", "call_date"]]),
    )
    set_json(
        out / "claude_packet.json",
        {
            "folder": f"developer:{PREP_CLAUDE_FOLDER}",
            "files": {n: get_file_sha256(claude_dir / n) for n in sorted(claude_files)},
        },
    )
    set_text(out / "README.md", PREP_README)
    outputs = (
        [
            _digest("profile", out / "profile.json"),
            _digest("sample", out / "sample.csv", len(chosen)),
            _digest("excerpt_rows", out / "excerpt_rows.csv", len(ex_rows)),
            _digest("readme", out / "README.md"),
        ]
        + [
            FileDigest(
                role=f"packet:{n}",
                path=f"reap_data:{'/'.join(PREP_DATA)}/packet/{n}",
                sha256=get_file_sha256(packet_dir / n),
            )
            for n in sorted(files)
        ]
        + [_digest("claude_packet", out / "claude_packet.json")]
    )
    inputs = (
        cand.inputs
        + [
            _digest("encoder_diagnostics", embed["diagnostics"]),
            _digest("exploration", explore_out["neighbors"]),
            _digest("eda", eda_out["eda"]),
        ]
        + [
            FileDigest(
                role=f"call_text:{d}",
                path=f"external_datasets:{f}",
                sha256=get_file_sha256(external / f),
            )
            for d, f in sorted(set(zip(ex_rows["dataset"], ex_rows["source_file"])))
        ]
    )
    set_pilot_record(
        repo_root=ROOT,
        step="PREP",
        run_id=f"corporate_presidential/call_pilot/{PREP_OUT}",
        script=SCRIPT,
        out_dir=out,
        inputs=inputs,
        outputs=outputs,
        config={
            "quotas": {f"{s}|{t}": n for (s, t), n in PREP_QUOTAS.items()},
            "max_per_parent": 2,
            "excerpts_per_dataset": PREP_EXCERPTS_PER_DATASET,
            "salts": ["prep-sample-v0", "prep-excerpt-v0"],
            "chunking_rule": cand.rule.model_dump(),
            "token_counts": {k: {"max_tokens": m} for k, m in max_len.items()},
            "lenses": list(pr.LENSES),
            "ngram": 8,
            "stage": 10,
        },
        seeds=[],
        models=[],
        started_at=started,
        code=code,
    )
    print(
        json.dumps(
            {
                "presidential": pres_n,
                "call": len(call_part),
                "sample": len(chosen),
                "excerpts": len(excerpts),
                "packet": str(packet_dir),
                "claude_packet": str(claude_dir),
            },
            indent=1,
        )
    )
    return 0


PREP_CONTEXT = """
## Exploration results you also have

- `exploration.json`: about 580 passages from every dataset on hand
  (presidential spoken documents, the three call datasets of the 10 pilot
  companies split into turns, corporate report passages), embedded with
  e5-large-v2 and OpenAI's large and small models: where each dataset's
  and source's 10 nearest neighbours come from, against chance; same
  company, term and call section.
- `eda.json`: keyword-family shares by dataset and by source and term; a
  test of whether subtracting each source's mean vector lets neighbours
  cross sources while sharing a keyword family; k-means clusters of the
  pooled embeddings with their make-up and most over-represented words.

## Decisions already taken for the overnight runs

- 100 companies (the nested 100-company stage of the same hash order).
- All three call datasets, one version per call event, each passage keeping
  its dataset; the two datasets without turn structure get parsers with
  speaker, role and section.
- A GPT relevance filter after the keyword match: passages judged neither
  climate nor energy under the frozen relevance definition are left out.
- The whole pipeline runs twice, once with e5-large-v2 and once with
  OpenAI's text-embedding-3-large, and the two are compared afterwards.
- At most 5 passages per document or call event.

## Questions the author wants answered

Answer these in your summary and open questions, as well as through your
candidates:

(a) What obvious patterns in the labels (source, dataset, company, term,
    call section) appear within and across datasets?
(b) Is the preprocessing and preparation of the data appropriate and ready
    to go, and if not, what exactly must change first?
(c) What further exploratory analysis would show patterns that likely
    exist in the data?
(d) What should the chapter or methods paper show from this: for example an
    exploratory figure of corporate against presidential language, and
    which tables?
"""


PREP_CLAUDE_INSTRUCTIONS = """# Blind pass: preprocessing review of the REAP input

Rules for this session: work only with the files in this folder. Do not open, list or search
any other folder, any repository, any earlier conversation or any web page, and do not use
memory of earlier sessions. If a tool shows you anything from outside this folder, say so in
your final message. Write your answer to `review.json`, as one JSON object that follows
`schema.json` exactly, then reply with one line: the output file name and the model you are.

## Your role

You are an independent senior methods advisor for computational text analysis. You are
opinionated and concrete: every proposal is an exact, auditable rule, backed by evidence from
the material you were given, with a way to test it. You say plainly when something is not
needed.

## Task

Read `BRIEF.md` first, then `profile.json`, `diagnostics.json`, `exploration.json`,
`eda.json`, `sample.jsonl`, `excerpts.jsonl` and `repeated_runs.json`. Review the material
under all {n_lenses} of these lenses:

{lenses}

Cite passage ids from `sample.jsonl` and numbers from `profile.json` and `diagnostics.json` as
evidence.
"""


PREP_README = """# Call pilot: preprocessing review of the REAP input (second round)

EXPLORATORY. Driver: `scripts/run_call_pilot.py prep-packet`.

The second round of the review. The first round (`../prep_review`,
`../prep_runs`) measured only small encoders cached on the machine; this
round adds the encoder setups measured in `../prep_embed`, which the passes
read in full, and an encoder lens. Four `gpt-6.2-sol` analyst passes with
distinct lenses and one blind Claude session read a profile of the candidate
REAP input and a sample of it and propose preprocessing steps; three
adversarial passes attack them from different angles; a confirmation pass
checks the converged list. Candidates that survive are tested on embeddings
before any is adopted.

- `profile.json`: counts computed in code over every candidate passage
  (explore-side presidential spoken passages and the parsed call passages of
  the 10 pilot companies): lengths in words and in tokens under each local
  encoder setup with the share it would cut short, the share of passages
  with each non-content pattern (the patterns are listed in the file),
  shares of numbers, first-person plural pronouns and capitalized words, and
  the share of passages that share an 8-word run with other documents. By
  source, call section and presidential term, presidential document type,
  call term and company.
- `sample.csv`: ids and hashes of the 150 sample passages the passes read
  (15 per presidential term, 30 per call section, at most 2 per document,
  in salted-hash order; the same passages as the first round).
- `excerpt_rows.csv`: the calls whose raw transcripts were excerpted (three
  per call dataset, in salted-hash order among allowed calls).
- `claude_packet.json`: hashes of the files given to the blind Claude
  session (its instructions, and copies of the packet files).

Passage text, excerpts and the most repeated word runs are kept outside the
repository in the packet, whose file hashes are in `bundle.json`.
"""


def run_prep_runs(args: argparse.Namespace) -> int:
    """GPT passes of the preprocessing review (second round), one stage at a time.

    Stages: ``analysts`` (one pass per lens, concurrently), ``adversarial`` (one pass per angle
    of attack, concurrently, each seeing every analyst review and the blind Claude review),
    ``confirm`` (sees all reviews, the adversarial passes and the converged candidate list given
    with ``--converged``). Side effects: reads the packet (verified against its record); calls
    the OpenAI API; writes replies and logs outside the repository; writes a manifest of output
    hashes and a record to ``call_pilot/prep_runs_v2/<stage>``.
    """
    from concurrent.futures import ThreadPoolExecutor

    from call_pilot import access
    from call_pilot import prep_review as pr
    from label_discovery.files import set_jsonl
    from label_discovery.records import ModelUse
    from openai import OpenAI

    started = datetime.now(timezone.utc)
    code = get_start_code_state(ROOT)
    verified = access.get_verified_outputs(
        ROOT, f"results/corporate_presidential/call_pilot/{PREP_OUT}"
    )
    names = (
        "BRIEF.md",
        "profile.json",
        "diagnostics.json",
        "exploration.json",
        "eda.json",
        "sample.jsonl",
        "excerpts.jsonl",
        "repeated_runs.json",
    )
    files = {n: verified[f"packet:{n}"].read_text() for n in names}
    runs_dir = _reap_data().joinpath(*PREP_DATA, "runs")
    client = OpenAI(api_key=_openai_key())
    stage = args.stage
    inputs = [_digest("prep_review_record", OUT / PREP_OUT / "bundle.json")]

    def _load(path: Path, role: str) -> dict:
        if not path.is_file():
            raise SystemExit(f"{path} is missing; run the earlier stage first")
        inputs.append(FileDigest(role=role, path=role, sha256=get_file_sha256(path)))
        return json.loads(path.read_text())

    if stage == "analysts":
        jobs = [
            (lens, pr.REVIEW_SYSTEM, pr.get_analyst_prompt(lens, files), pr.get_analyst_format())
            for lens in pr.LENSES
        ]
    else:
        reviews = {
            f"gpt_{lens}": _load(runs_dir / lens / "review.json", f"reap_data:runs/{lens}")
            for lens in pr.LENSES
        }
        claude = Path(args.base).expanduser() / PREP_CLAUDE_FOLDER / "review.json"
        if claude.is_file():
            role = f"developer:{PREP_CLAUDE_FOLDER}/review.json"
            reviews["claude_all_lenses"] = _load(claude, role)
        elif not args.without_claude:
            raise SystemExit(f"{claude} is missing; pass --without-claude to go on without it")
        if stage == "adversarial":
            jobs = [
                (
                    f"adversarial_{angle}",
                    pr.ADVERSARIAL_SYSTEM,
                    pr.get_adversarial_prompt(angle, reviews, files),
                    pr.get_adversarial_format(),
                )
                for angle in pr.ATTACK_ANGLES
            ]
        else:
            if not args.converged:
                raise SystemExit("--converged is required for the confirm stage")
            attacks = {
                f"adversarial_{a}": _load(
                    runs_dir / f"adversarial_{a}" / "review.json", f"reap_data:runs/adversarial_{a}"
                )
                for a in pr.ATTACK_ANGLES
            }
            converged = Path(args.converged)
            inputs.append(_digest("converged", converged))
            prompt = (
                "Below are preprocessing reviews of the same material (analysts, then "
                "adversarial reviews from three angles), the converged list of candidates that "
                "resulted, and the material itself. For every objection an adversarial review "
                "raised, and every point where the analysts disagreed, say whether the converged "
                "list RESOLVED it, resolved it in PART, or did NOT_RESOLVE it, with a note. Then "
                "give a verdict (SHIP, SHIP_WITH_NITS, REVISE) on whether the converged list is "
                "ready to be tested on embeddings, and what must be fixed first. Answer in the "
                "JSON schema given.\n\n"
                + "\n\n".join(
                    f"===== review: {k} =====\n{json.dumps(v, indent=1, ensure_ascii=False)}"
                    for k, v in {**reviews, **attacks}.items()
                )
                + f"\n\n===== converged list =====\n{converged.read_text()}\n\n"
                + "\n\n".join(f"===== {n} =====\n{b}" for n, b in files.items())
            )
            jobs = [("confirm", pr.REVIEW_SYSTEM, prompt, pr.get_confirmation_format())]

    def _run(job: tuple[str, str, str, dict]) -> dict:
        name, system, prompt, fmt = job
        got, logs = pr.run_review_pass(client, PREP_MODEL, system, prompt, fmt)
        set_jsonl(runs_dir / name / "logs.jsonl", logs)
        entry: dict = {
            "job": name,
            "model": PREP_MODEL,
            "status": "failed" if got is None else "done",
            "logs": logs,
        }
        if got is not None:
            path = runs_dir / name / "review.json"
            set_text(path, json.dumps(got, indent=1, ensure_ascii=False) + "\n")
            entry["file"] = f"reap_data:{'/'.join(PREP_DATA)}/runs/{name}/review.json"
            entry["sha256"] = get_file_sha256(path)
        return entry

    with ThreadPoolExecutor(max_workers=len(jobs)) as ex:
        results = list(ex.map(_run, jobs))
    logs_all = [g for r in results for g in r["logs"]]
    spent = sum(g["prompt_tokens"] + g["completion_tokens"] for g in logs_all)
    entries = [{k: v for k, v in r.items() if k != "logs"} for r in results]
    for r, e in zip(results, entries):
        e["attempts"] = len(r["logs"])
        e["finish_reasons"] = [g["finish_reason"] for g in r["logs"]]
        e["tokens"] = sum(g["prompt_tokens"] + g["completion_tokens"] for g in r["logs"])
    out = OUT / PREP_RUNS_OUT / stage
    set_json(out / "manifest.json", {"stage": stage, "entries": entries, "tokens_spent": spent})
    set_text(out / "README.md", PREP_RUNS_README)
    models = [
        ModelUse(
            provider="openai",
            requested_model=PREP_MODEL,
            reported_models=sorted({g["reported_model"] for g in logs_all}),
            settings={
                "reasoning_effort": "high",
                "max_completion_tokens": "64000",
                "response_format": "strict json_schema",
            },
            n_calls=len(logs_all),
            prompt_tokens=sum(g["prompt_tokens"] for g in logs_all),
            completion_tokens=sum(g["completion_tokens"] for g in logs_all),
            reasoning_tokens=sum(g["reasoning_tokens"] for g in logs_all),
        )
    ]
    set_pilot_record(
        repo_root=ROOT,
        step="PREP",
        run_id=f"corporate_presidential/call_pilot/{PREP_RUNS_OUT}/{stage}",
        script=SCRIPT,
        out_dir=out,
        inputs=inputs,
        outputs=[_digest("manifest", out / "manifest.json"), _digest("readme", out / "README.md")],
        config={"stage": stage, "jobs": [j[0] for j in jobs], "token_cap": PREP_TOKEN_CAP},
        seeds=[],
        models=models,
        started_at=started,
        code=code,
    )
    print(json.dumps({"entries": entries, "tokens": spent}, indent=1))
    if spent > PREP_TOKEN_CAP:
        print(f"warning: token cap of {PREP_TOKEN_CAP} passed", file=sys.stderr)
    return 0 if all(e["status"] == "done" for e in entries) else 1


PREP_RUNS_README = """# Call pilot: preprocessing review passes (second round)

EXPLORATORY. Driver: `scripts/run_call_pilot.py prep-runs --stage <stage>`.

`manifest.json` lists each `gpt-6.2-sol` pass of this stage with the SHA-256
of its reply, which is kept outside the repository because replies quote
passage text. Stages: `analysts` (four lenses: non-content text; signal other
than subject matter that would drive the embedding geometry; changes that
would erase or manufacture what the experiments measure; the encoder and its
input format), `adversarial` (three angles of attack on every candidate of
the analysts and of the blind Claude review: over-cleaning and unequal
treatment; what still contaminates the input; the encoder choice and the
tests), and `confirm` (checks the converged candidate list against every
objection).
"""


EXPLORE_OUT = "embed_explore"
EXPLORE_CACHE = Path("~/.cache/reap/datasets/call_pilot_explore").expanduser()
EXPLORE_ENCODERS = ("e5_large_v2", "openai_3_large", "openai_3_small")
EXPLORE_MAX_PER_PARENT = 3


def get_explore_quotas(n: int) -> dict[tuple[str, str], int]:
    """Sample quotas per (dataset, stratum) for about ``n`` passages per dataset. Pure."""
    q = {("white_house", t): -(-n // 4) for t in ("obama", "trump_1", "biden", "trump_2")}
    sections = ("management_prepared", "management_answer", "analyst_question")
    q.update({("sp500_call_turns", s): -(-n // 3) for s in sections})
    q.update({(d, "unknown"): n for d in ("sp500_transcripts", "fool_transcripts")})
    q[("reports", "report")] = n
    return q


def get_quota_capacity(df: pd.DataFrame, quotas: dict[tuple[str, str], int], cap: int) -> dict:
    """Quotas cut to what each cell can give at ``cap`` passages per parent. Pure."""
    out = {}
    for (d, s), n in quotas.items():
        cell = df.loc[(df["dataset"] == d) & (df["stratum"] == s)]
        room = int(cell.groupby("parent").size().clip(upper=cap).sum())
        out[(d, s)] = min(n, room)
    return out


def run_embed_explore(args: argparse.Namespace) -> int:
    """Exploration: where the nearest neighbours of passages from every dataset come from.

    Side effects: those of ``_get_prep_candidates``; reads the allowed calls of the two call
    datasets without a parser (logged) and the report passages of the existing pool; runs
    e5-large-v2 locally and calls the OpenAI embeddings API; writes embeddings to the cache
    outside both repositories, passage text under REAP_DATA, and the sample ids, neighbour
    tables, figure and record to ``call_pilot/embed_explore/<run>``.
    """
    import gzip as _gz

    from call_pilot import access
    from call_pilot import embed as em
    from call_pilot import explore as ex
    from call_pilot import prep_review as pr
    from label_discovery.files import set_jsonl
    from label_discovery.records import ModelUse

    started = datetime.now(timezone.utc)
    code = get_start_code_state(ROOT)
    external = _external_root(args.external)
    step = f"EXPLORE-{args.run}"
    cand = _get_prep_candidates(external, step)
    allowed = cand.allowed
    flat = pd.DataFrame(
        allowed.loc[allowed["dataset"].isin(["sp500_transcripts", "fool_transcripts"])]
    )
    raw = access.read_call_texts(external, flat, allowed)
    access.set_access_entries(ROOT, step, flat)
    pool_terms = {"trump1": "trump_1", "trump2": "trump_2"}
    others, parse = [], []
    for d, key, unit, group, date in zip(
        flat["dataset"],
        flat["native_key"],
        flat["company_unit"],
        flat["group_id"],
        flat["call_date"],
    ):
        text = raw[str(key)]
        turns = ex.get_flat_turns(text) if d == "sp500_transcripts" else ex.get_fool_turns(text)
        ps = ex.get_turn_passages(str(key), str(group), str(unit), str(d), turns, cand.rule)
        when = datetime.strptime(str(date)[:10], "%Y-%m-%d").date()
        term = rg.get_term_of_date(when)
        for p in ps:
            p.update(
                source="call",
                doc_type="earnings_call",
                year=when.year,
                term=pool_terms.get(term, term),
            )
        others += ps
        speech = sum(len(t["text"]) for t in turns)
        parse.append(
            {
                "dataset": d,
                "turns": len(turns),
                "passages": len(ps),
                "speech_share": round(speech / len(text), 4) if text else 0.0,
            }
        )
    split = json.loads(OLD_RESERVE.read_text())
    explore_docs = set(split["explore_doc_ids"])
    pool_path = CP / "label_discovery" / "d0_passage_pool" / "pool.jsonl.gz"
    with _gz.open(pool_path, "rt") as handle:
        reports = [
            {
                "passage_id": x["passage_id"],
                "parent": x["doc_id"],
                "company_unit": f"report:{x['company_slug']}",
                "dataset": "reports",
                "stratum": "report",
                "text": x["text"],
                "text_sha256": x["text_sha256"],
                "n_words": x["n_words"],
                "keywords": ";".join(x["keywords"]),
                "source": "report",
                "doc_type": "report",
                "year": int(x["year"]) if x["year"] else 0,
                "term": "none",
            }
            for x in map(json.loads, handle)
            if x["side"] == "corporate" and x["doc_id"] in explore_docs
        ]
    df = pd.DataFrame(
        pd.concat([cand.passages, pd.DataFrame(others), pd.DataFrame(reports)], ignore_index=True)
    )
    quotas = get_quota_capacity(df, get_explore_quotas(args.per_dataset), EXPLORE_MAX_PER_PARENT)
    chosen = pr.get_review_sample(
        df.assign(source_kept=df["source"], source=df["dataset"]),
        quotas,
        f"explore-{args.run}",
        max_per_parent=EXPLORE_MAX_PER_PARENT,
    )
    chosen = pd.DataFrame(
        chosen.assign(source=chosen["source_kept"]).drop(columns=["source_kept"])
    ).sort_values("passage_id", ignore_index=True)
    texts = [str(t) for t in chosen["text"]]
    parents = [str(p) for p in chosen["parent"]]

    cache = EXPLORE_CACHE / args.run
    specs = [s for s in em.ENCODER_SPECS if s.key in EXPLORE_ENCODERS]
    client = None
    models, encoders, cache_outputs, nbrs, embs = [], {}, [], {}, {}
    for spec in specs:
        emb = em.get_cached_embeddings(cache, spec, texts)
        if emb is None:
            if spec.provider == "openai":
                from openai import OpenAI

                client = client or OpenAI(api_key=_openai_key())
                emb, facts = em.get_openai_embeddings(client, spec, texts)
                models.append(
                    ModelUse(
                        provider="openai",
                        requested_model=spec.model,
                        reported_models=facts["reported_models"],
                        settings={"batch_size": 128, "dimensions": "model default"},
                        n_calls=facts["n_calls"],
                        prompt_tokens=facts["prompt_tokens"],
                        completion_tokens=0,
                        reasoning_tokens=0,
                    )
                )
            else:
                emb, facts = em.get_local_embeddings(spec, texts)
            em.set_cached_embeddings(cache, spec, texts, emb, facts)
        meta = json.loads((cache / spec.key / "meta.json").read_text())
        encoders[spec.key] = {
            **spec.model_dump(),
            "dimensions": int(emb.shape[1]),
            "seconds": meta.get("seconds"),
        }
        cache_outputs.append(
            FileDigest(
                role=f"embeddings:{spec.key}",
                path=f"reap_cache:call_pilot_explore/{args.run}/{spec.key}/embeddings.npy",
                sha256=meta["embeddings_sha256"],
                n_rows=len(texts),
            )
        )
        nbrs[spec.key] = em.get_neighbors(emb, parents, args.k)
        embs[spec.key] = emb

    lab = {c: [str(v) for v in chosen[c]] for c in ("dataset", "source", "company_unit")}
    lab["source_and_term"] = [f"{a}|{b}" for a, b in zip(chosen["source"], chosen["term"])]
    lab["section"] = [str(s) for s in chosen["stratum"]]
    is_call = chosen["source"].to_numpy() == "call"
    call_rows = np.flatnonzero(is_call)
    turn_rows = np.flatnonzero(chosen["dataset"].to_numpy() == "sp500_call_turns")
    ds = np.asarray(lab["dataset"])
    co = np.asarray(lab["company_unit"])
    tables = {}
    for key, nb in nbrs.items():
        nc = nb[call_rows]
        same_co = co[nc] == co[call_rows, None]
        tables[key] = {
            "by_dataset": ex.get_neighbor_table(nb, lab["dataset"], parents),
            "by_source": ex.get_neighbor_table(nb, lab["source"], parents),
            "calls_same_company": em.get_neighbor_share(
                nb, lab["company_unit"], parents, call_rows
            ),
            "calls_same_company_other_dataset": round(
                float((same_co & (ds[nc] != ds[call_rows, None])).mean()), 4
            ),
            "calls_same_source_and_term": em.get_neighbor_share(
                nb, lab["source_and_term"], parents, call_rows
            ),
            "presidential_same_term": em.get_neighbor_share(
                nb,
                lab["source_and_term"],
                parents,
                np.flatnonzero(chosen["source"].to_numpy() == "presidential"),
            ),
            "turn_dataset_same_section": em.get_neighbor_share(
                nb, lab["section"], parents, turn_rows
            ),
        }
    from itertools import combinations

    overlap = {
        f"{a}|{b}": em.get_neighbor_overlap(nbrs[a], nbrs[b]) for a, b in combinations(nbrs, 2)
    }
    out = OUT / EXPLORE_OUT / args.run
    figure = out / "umap_by_dataset.png"
    _set_explore_figure(figure, embs, lab["dataset"])
    parse_df = pd.DataFrame(parse)
    summary = {
        "note": EXPLORE_NOTE.format(k=args.k, cap=EXPLORE_MAX_PER_PARENT),
        "k": args.k,
        "quotas_used": {f"{d}|{s}": n for (d, s), n in quotas.items()},
        "passages_by_dataset": _counts(chosen["dataset"]),
        "candidates_by_dataset": _counts(df["dataset"]),
        "parse_check": {
            str(d): {
                "calls": len(g),
                "calls_without_turns": _n(g["turns"] == 0),
                "median_turns": float(np.median(g["turns"].to_numpy())),
                "median_speech_share": float(np.median(g["speech_share"].to_numpy())),
                "passages": int(g["passages"].to_numpy().sum()),
            }
            for d, g in parse_df.groupby("dataset")
        },
        "encoders": encoders,
        "neighbors": tables,
        "neighbor_overlap": overlap,
    }
    set_json(out / "neighbors.json", summary)
    cols = ["passage_id", "dataset", "source", "stratum", "parent", "company_unit", "term", "year"]
    set_csv(out / "sample.csv", pd.DataFrame(chosen[cols + ["n_words", "text_sha256"]]))
    text_path = _reap_data() / "call_pilot" / EXPLORE_OUT / args.run / "passages.jsonl"
    set_jsonl(
        text_path,
        json.loads(chosen[["passage_id", "dataset", "text"]].to_json(orient="records") or "[]"),
    )
    set_text(out / "README.md", EXPLORE_README)
    set_pilot_record(
        repo_root=ROOT,
        step="EXPLORE",
        run_id=f"corporate_presidential/call_pilot/{EXPLORE_OUT}/{args.run}",
        script=SCRIPT,
        out_dir=out,
        inputs=cand.inputs
        + [
            FileDigest(
                role=f"call_text:{d}",
                path=f"external_datasets:{f}",
                sha256=get_file_sha256(external / f),
            )
            for d, f in sorted(set(zip(flat["dataset"], flat["source_file"])))
        ],
        outputs=[
            _digest("neighbors", out / "neighbors.json"),
            _digest("sample", out / "sample.csv", len(chosen)),
            _digest("figure", figure),
            _digest("readme", out / "README.md"),
            FileDigest(
                role="passages_outside_repository",
                path=f"reap_data:call_pilot/{EXPLORE_OUT}/{args.run}/passages.jsonl",
                sha256=get_file_sha256(text_path),
                n_rows=len(chosen),
            ),
            *cache_outputs,
        ],
        config={
            "run": args.run,
            "per_dataset": args.per_dataset,
            "k": args.k,
            "max_per_parent": EXPLORE_MAX_PER_PARENT,
            "salt": f"explore-{args.run}",
            "encoders": [s.model_dump() for s in specs],
            "umap": {"n_neighbors": 15, "min_dist": 0.1, "metric": "cosine", "random_state": 0},
            "stage": 10,
        },
        seeds=[0],
        models=models,
        started_at=started,
        code=code,
    )
    print(json.dumps({k: summary[k] for k in ("passages_by_dataset", "parse_check")}, indent=1))
    return 0


def _set_explore_figure(
    path: Path,
    embs: dict[str, np.ndarray],
    datasets: list[str],
    columns: int = 0,
    colour_name: str = "dataset",
    metric: str = "cosine",
) -> None:
    """Two-dimensional UMAP of each encoder's embeddings, coloured by dataset.

    One fixed seed (0); exploratory only. Side effects: writes ``path``.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import umap

    names = sorted(set(datasets))
    palette = (
        "#3b6ea8",
        "#d9822b",
        "#5a9e5a",
        "#b54a4a",
        "#7d5ba6",
        "#8c6d31",
        "#d16ba5",
        "#6b6b6b",
        "#2a9d8f",
        "#e9c46a",
    )
    colors = {n: palette[i % len(palette)] for i, n in enumerate(names)}
    cols = columns or len(embs)
    rows_n = -(-len(embs) // cols)
    fig, axes = plt.subplots(rows_n, cols, figsize=(5.2 * cols, 5.2 * rows_n))
    axes = np.atleast_1d(axes).ravel()
    ds = np.asarray(datasets)
    for ax, (key, emb) in zip(axes, embs.items()):
        xy = umap.UMAP(n_neighbors=15, min_dist=0.1, metric=metric, random_state=0).fit_transform(
            emb
        )
        xy = np.asarray(xy)
        for n in names:
            m = ds == n
            ax.scatter(
                xy[m, 0], xy[m, 1], s=7, alpha=0.75, color=colors[n], label=f"{n} ({m.sum()})"
            )
        ax.set_title(key)
        ax.set_xticks([])
        ax.set_yticks([])
    axes[0].legend(loc="best", fontsize=8, markerscale=2)
    fig.suptitle(f"Passages coloured by {colour_name}, UMAP (seed 0, exploratory)")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


EXPLORE_NOTE = (
    "For each encoder, the {k} nearest neighbours of every sample passage by cosine, passages of "
    "the same document or call event excluded (a call copied in two datasets is one event). "
    "by_dataset and by_source: for passages of each label value, observed is the mean share of "
    "their neighbours with each label value, expected the share a neighbour drawn at random "
    "from other documents of the sample would have. Sample: about the same number of passages "
    "per dataset, at most {cap} per document, in salted-hash order. Calls of the two datasets "
    "without a parser were split into speaker turns by a minimal exploratory splitter."
)

EXPLORE_README = """# Call pilot: nearest neighbours across datasets and encoders

EXPLORATORY. Driver: `scripts/run_call_pilot.py embed-explore --run <run>`.

Do a passage's nearest neighbours in embedding space come from the same
dataset, source, company or term as the passage? Passages are drawn from
every dataset on hand: explore-side presidential spoken documents
(`white_house`), the three call datasets of the 10 pilot companies
(`sp500_call_turns`, `sp500_transcripts`, `fool_transcripts`), and the
explore-side corporate report passages of the existing pool (`reports`).
Each is embedded with e5-large-v2 (`query: ` prefix), OpenAI's
`text-embedding-3-large` and `text-embedding-3-small`.

- `neighbors.json`: for each encoder, where the neighbours of each dataset's
  and each source's passages come from, observed against expected; the share
  of a call passage's neighbours from the same company (and from the same
  company in another dataset); same term; same call section in the
  turn-level dataset; the overlap of neighbour sets between encoders; and a
  check of the minimal turn splitter used for the two call datasets that have
  no parser yet.
- `sample.csv`: ids, labels and hashes of the sample passages; their text is
  kept outside the repository (hash in `bundle.json`).
- `umap_by_dataset.png`: a two-dimensional UMAP of each encoder's
  embeddings coloured by dataset, one seed, for looking only.
"""


EDA_OUT = "embed_eda"


def _get_kmeans_labels(emb: np.ndarray, k: int) -> np.ndarray:
    """k-means labels of an embedding (10 starts, seed 0). Pure."""
    from sklearn.cluster import KMeans

    kmeans: Any = KMeans  # the installed stubs type n_init as a string only
    return np.asarray(kmeans(n_clusters=k, n_init=10, random_state=0).fit_predict(emb))


def run_embed_eda(args: argparse.Namespace) -> int:
    """Exploratory analysis of an exploration run's cached embeddings: keyword families by
    group, a test of whether subtracting each source's mean vector lets neighbours cross
    sources, and clusters of the pooled map with their make-up and distinctive words.

    Side effects: reads the exploration run's outputs (verified against its record: sample,
    cached embeddings, passage text under REAP_DATA); writes the results, a figure and a
    record to ``call_pilot/embed_eda/<run>``.
    """
    from call_pilot import access
    from call_pilot import embed as em
    from call_pilot import explore as ex
    from label_discovery.files import get_jsonl
    from sklearn.metrics import silhouette_score

    started = datetime.now(timezone.utc)
    code = get_start_code_state(ROOT)
    folder = f"{OUT.relative_to(ROOT)}/{EXPLORE_OUT}/{args.run}"
    got = access.get_verified_outputs(ROOT, folder)
    sample = pd.read_csv(got["sample"], dtype=str, keep_default_na=False)
    text_of = {r["passage_id"]: r["text"] for r in get_jsonl(got["passages_outside_repository"])}
    texts = [text_of[p] for p in sample["passage_id"]]
    parents = list(sample["parent"])
    datasets, sources = list(sample["dataset"]), list(sample["source"])
    terms = [f"{s}|{t}" for s, t in zip(sources, sample["term"])]
    from label_discovery.passages import get_keyword_matches

    families = [set(get_keyword_matches(t)) for t in texts]
    result: dict = {
        "note": EDA_NOTE,
        "keyword_families": {
            "by_dataset": ex.get_family_shares(families, datasets),
            "by_source_and_term": ex.get_family_shares(families, terms),
        },
        "encoders": {},
    }
    panels: dict[str, np.ndarray] = {}
    for role, path in got.items():
        if not role.startswith("embeddings:"):
            continue
        key = role.split(":", 1)[1]
        emb = np.load(path)
        centered = ex.get_centered(emb, sources)
        r_all = np.arange(len(emb))
        enc: dict = {}
        for name, e in (("raw", emb), ("centered_by_source", centered)):
            nb = em.get_neighbors(e, parents, args.k)
            cross = np.asarray(sources)[nb] != np.asarray(sources)[:, None]
            shared = np.array(
                [[bool(families[i] & families[j]) for j in row] for i, row in enumerate(nb)]
            )
            enc[name] = {
                "same_source": em.get_neighbor_share(nb, sources, parents, r_all),
                "same_company_calls": em.get_neighbor_share(
                    nb,
                    list(sample["company_unit"]),
                    parents,
                    np.flatnonzero(np.asarray(sources) == "call"),
                ),
                "cross_source_neighbours_sharing_a_keyword_family": round(
                    float(shared[cross].mean()) if cross.any() else 0.0, 4
                ),
                "same_source_neighbours_sharing_a_keyword_family": round(
                    float(shared[~cross].mean()), 4
                ),
            }
        scores = {}
        for k in range(4, 13):
            lab = _get_kmeans_labels(emb, k)
            scores[k] = round(float(silhouette_score(emb, lab, metric="cosine")), 4)
        best = max(scores, key=lambda k: (scores[k], -k))
        lab = _get_kmeans_labels(emb, best)
        clusters = []
        for c in range(best):
            rows = np.flatnonzero(lab == c)
            clusters.append(
                {
                    "cluster": c,
                    "n": int(len(rows)),
                    "dataset": ex.get_composition(datasets, rows),
                    "company_top": dict(
                        list(ex.get_composition(list(sample["company_unit"]), rows).items())[:3]
                    ),
                    "term": ex.get_composition(terms, rows),
                    "distinctive_words": ex.get_distinctive_words(texts, lab == c),
                }
            )
        enc["kmeans"] = {"silhouette_by_k": scores, "k": best, "clusters": clusters}
        result["encoders"][key] = enc
        panels[f"{key} raw"] = emb
        panels[f"{key} centered by source"] = centered
    out = OUT / EDA_OUT / args.run
    figure = out / "umap_raw_and_centered.png"
    _set_explore_figure(figure, panels, datasets, columns=2)
    set_json(out / "eda.json", result)
    set_text(out / "README.md", EDA_README)
    set_pilot_record(
        repo_root=ROOT,
        step="EXPLORE",
        run_id=f"corporate_presidential/call_pilot/{EDA_OUT}/{args.run}",
        script=SCRIPT,
        out_dir=out,
        inputs=[_digest("explore_record", ROOT / folder / "bundle.json")],
        outputs=[
            _digest("eda", out / "eda.json"),
            _digest("figure", figure),
            _digest("readme", out / "README.md"),
        ],
        config={
            "run": args.run,
            "k_neighbours": args.k,
            "kmeans_k_range": [4, 12],
            "kmeans": {"n_init": 10, "random_state": 0},
            "silhouette_metric": "cosine",
            "umap": {"n_neighbors": 15, "min_dist": 0.1, "metric": "cosine", "random_state": 0},
        },
        seeds=[0],
        models=[],
        started_at=started,
        code=code,
    )
    print(json.dumps({k: v["kmeans"]["k"] for k, v in result["encoders"].items()}))
    return 0


EDA_NOTE = (
    "Exploratory, on the sample of an exploration run. keyword_families: share of passages "
    "matching each keyword family, by dataset and by source and term. raw vs "
    "centered_by_source: neighbour make-up before and after subtracting each source's mean "
    "vector; if the sources differed only by a constant offset, centering would let "
    "neighbours cross sources while still sharing a keyword family. kmeans: K from 4 to 12 "
    "chosen by cosine silhouette (one seed), each cluster's make-up and the words most "
    "over-represented in it."
)

EDA_README = """# Call pilot: exploratory analysis of the cross-dataset embeddings

EXPLORATORY. Driver: `scripts/run_call_pilot.py embed-eda --run <run>`, on the
cached embeddings of `../embed_explore/<run>`.

- `eda.json`: keyword-family shares by dataset and by source and term; for
  each encoder, nearest-neighbour make-up before and after subtracting each
  source's mean vector (does the separation of sources behave like a
  constant offset?); and k-means clusters of the pooled embeddings (K from
  4 to 12 by silhouette, one seed) with each cluster's datasets, top
  companies, terms and most over-represented words.
- `umap_raw_and_centered.png`: a two-dimensional UMAP of each encoder's
  embeddings before and after centering by source, coloured by dataset, one
  seed, for looking only.
"""


REPORT_OUT = "report"


def _get_record_commit(folder: Path) -> str:
    """Short commit of a step's record, or '' when the step has no record yet. Reads a file."""
    path = folder / "bundle.json"
    if not path.is_file():
        return ""
    return json.loads(path.read_text())["code"]["commit"][:7]


def get_pipeline_rows(out: Path) -> list[dict]:
    """Status rows of the overnight pipeline, from committed summaries; 'pending' where a step
    has not run. Side effects: reads result files."""
    rows = []

    def add(step: str, folder: str, result) -> None:
        f = out / folder
        commit = _get_record_commit(f)
        try:
            text = result(f) if commit else "not run yet"
        except (KeyError, FileNotFoundError, ValueError) as exc:
            text = f"unreadable: {exc}"
        rows.append(
            {
                "step": step,
                "status": "done" if commit else "pending",
                "result": text,
                "commit": commit,
            }
        )

    def j(f: Path, name: str) -> dict:
        return json.loads((f / name).read_text())

    add(
        "Sample of 100 companies",
        "p0_sample_company_100",
        lambda f: "50 per stratum; the first 10 and 50 unchanged",
    )
    add(
        "Call parsing and checks",
        P1_OUT,
        lambda f: _get_p1_result(j(f, "summary.json")),
    )
    add(
        "Passage pool",
        POOL_OUT,
        lambda f: (
            f"{j(f, 'summary.json')['passages_by_source']['call']:,} call and "
            f"{j(f, 'summary.json')['passages_by_source']['presidential']:,} presidential passages"
        ),
    )
    add(
        "Relevance filter, pilot",
        f"{RELEVANCE_OUT}/pilot",
        lambda f: (
            f"models agree on {_pct_text(j(f, 'result.json')['agreement']['binary'])} (gate 90%); "
            f"projected {j(f, 'result.json')['projected_full_tokens']:,} tokens (gate 15,000,000)"
        ),
    )
    add(
        "Relevance filter, full",
        f"{RELEVANCE_OUT}/full",
        lambda f: (
            f"{j(f, 'result.json')['passages']:,} passages labelled, "
            f"{len(j(f, 'result.json')['failed_batches'])} failed batches"
        ),
    )
    add(
        "Frozen input and snapshots",
        FROZEN_OUT,
        lambda f: (
            f"{j(f, 'summary.json')['frozen']:,} relevant passages frozen; "
            f"{len(j(f, 'summary.json')['snapshots'])} snapshots"
        ),
    )
    add(
        "Exploration, 2,000-passage sample",
        f"{FROZEN_EDA_OUT}/smoke-2000",
        lambda f: f"{j(f, 'eda.json')['n']:,} passages, both encoders",
    )
    add(
        "Exploration, full sample",
        f"{FROZEN_EDA_OUT}/{SNAPSHOT_FULL_VERSION}",
        lambda f: f"{j(f, 'eda.json')['n']:,} passages, both encoders",
    )
    add("REAP smoke test", "../reap_runs/smoke", lambda f: _get_runs_result(j(f, "run_log.json")))
    add("REAP full runs", "../reap_runs/full", lambda f: _get_runs_result(j(f, "run_log.json")))
    return rows


def _get_runs_result(log: dict) -> str:
    """One-line result of a REAP run log. Pure."""
    jobs = log["jobs"]
    walls = [j["wall_seconds"] for j in jobs if j.get("wall_seconds")]
    peaks = [j["peak_memory_gb"] for j in jobs if j.get("peak_memory_gb")]
    longest = f"{max(walls) / 60:.0f} min" if walls else "n/a"
    peak = f"{max(peaks):.1f} GB" if peaks else "n/a"
    return f"{len(jobs) - log['failed']} of {len(jobs)} jobs done; longest {longest}; peak {peak}"


def _get_p1_result(summary: dict) -> str:
    """One-line result of step P1. Pure."""
    agree = summary["role_agreement"]
    return (
        f"{summary['call_events_chosen']:,} calls kept; parsed roles match the turn-level "
        f"dataset for {_pct_text(agree['sp500_transcripts']['share_agree'])} (flat) and "
        f"{_pct_text(agree['fool_transcripts']['share_agree'])} (Fool)"
    )


def _pct_text(x: float) -> str:
    return f"{100 * x:.1f}%"


def get_frozen_section(eda: dict, version: str) -> str:
    """Report section on a frozen REAP sample: headline rows and figures. Pure."""
    import html as _html

    rows = []
    for key, e in eda["encoders"].items():
        bs = e["by_source"]
        rows.append(
            "<tr>"
            + "".join(
                f"<td>{_html.escape(str(c))}</td>"
                for c in (
                    key,
                    f"{_pct_text(bs['presidential']['observed']['presidential'])} "
                    f"(chance {_pct_text(bs['presidential']['expected']['presidential'])})",
                    f"{_pct_text(bs['call']['observed']['call'])} "
                    f"(chance {_pct_text(bs['call']['expected']['call'])})",
                    f"{_pct_text(e['calls_same_company']['observed'])} "
                    f"(chance {_pct_text(e['calls_same_company']['baseline'])})",
                    f"{_pct_text(e['presidential_same_term']['observed'])} "
                    f"(chance {_pct_text(e['presidential_same_term']['baseline'])})",
                )
            )
            + "</tr>"
        )
    figs = "".join(
        f'<figure><img src="../{FROZEN_EDA_OUT}/{version}/umap_by_{c}.png" alt="UMAP by {c}">'
        f"<figcaption>The REAP sample under both encoders, coloured by {c} (one seed, for "
        "looking only).</figcaption></figure>"
        for c in ("source", "term", "dataset")
    )
    head = (
        "<tr><th>encoder</th><th>presidential: neighbours presidential</th>"
        "<th>calls: neighbours from calls</th><th>calls: same company</th>"
        "<th>presidential: same term</th></tr>"
    )
    return (
        f"<h2>The frozen REAP sample ({eda['n']:,} passages: "
        f"{_html.escape(', '.join(f'{k} {v:,}' for k, v in eda['by_source'].items()))})</h2>"
        f"<table><thead>{head}</thead><tbody>{''.join(rows)}</tbody></table>{figs}"
    )


# What must happen before any number from the overnight runs is cited (plain language; from
# docs/2026-11-19-preprocessing-decisions.md, confirmation verdict).
BEFORE_CITING = (
    (
        "Presidential unit",
        "register that only the sitting president's own turns are used, and "
        "build an all-speaker version as a comparison.",
    ),
    ("Parsers", "check every parser against hand-coded full transcripts, by layout and period."),
    (
        "Keyword hits",
        "show, for every keyword hit, which speaker said it and that nothing was "
        "spliced around it.",
    ),
    (
        "Relevance filter",
        "check it against human coding by source and call dataset, not only "
        "against a second model.",
    ),
    (
        "Encoder inputs",
        "done in part: e5's longest input is 384 tokens (limit 512) and OpenAI "
        "accepted all 10,112 inputs; one frozen manifest for both encoders is still to be written.",
    ),
    (
        "Cleaning",
        "rebuild the input with cleaning rule cp-clean-v2, which removes the notes v1 missed "
        "(see the section on notes left by cleaning), and rerun REAP on it.",
    ),
    ("Protocol", "ratify the v1.7 amendment (REAP PR #27) and audit each result tree."),
)


def get_marker_section(summary: dict) -> str:
    """Report section on the notes cleaning v1 left in the REAP snapshot. Pure.

    Input: ``marker_check/summary.json``. Headlines give, per source, the
    passages with a leftover note, and per encoder, how far the changed
    passages' embeddings move and how many of their neighbours change, with
    the re-embedding control.
    """
    import html as _html

    def esc(x: object) -> str:
        return _html.escape(str(x))

    heads = []
    for src, b in summary["by_source"].items():
        heads.append(
            f"<li><b>Leftover notes ({esc(src)}):</b> {b['changed']:,} of {b['passages']:,} "
            f"passages ({b['share_changed']:.1%}) hold a note cleaning v1 missed.</li>"
        )
    for enc, e in summary["encoders"].items():
        c = e["cosine_as_is_vs_v2"]
        heads.append(
            f"<li><b>Embedding shift ({esc(enc)}):</b> median cosine {c['median']:.3f} between "
            f"a changed passage as it is and cleaned by v2 (lowest {c['min']:.3f}).</li>"
        )
    for enc, e in summary["encoders"].items():
        parts = []
        for src, g in e["changed_passages"].items():
            share = g["same_source_share"]
            parts.append(
                f"{esc(src)} passages keep {g['neighbour_overlap_with_snapshot']['v2']:.1%} of "
                f"their neighbours (control {g['neighbour_overlap_with_snapshot']['as_is']:.1%}), "
                f"and {share['snapshot']:.1%} then {share['v2']:.1%} of them are the same source"
            )
        heads.append(
            f"<li><b>Neighbour change ({esc(enc)}):</b> of their {summary['k']} nearest "
            f"neighbours, {'; '.join(parts)}.</li>"
        )
    kinds = list(next(iter(summary["by_source"].values()))["by_kind_passages"])
    th = "".join(f"<th>{esc(h)}</th>" for h in ["kind of note"] + list(summary["by_source"]))
    tb = "".join(
        "<tr>"
        + f"<td>{esc(k.replace('_', ' '))}</td>"
        + "".join(
            f"<td>{b['by_kind_passages'][k]:,} passages ({b['by_kind_notes'][k]:,} notes)</td>"
            for b in summary["by_source"].values()
        )
        + "</tr>"
        for k in kinds
    )
    return (
        "<h2>Notes left by cleaning</h2><p>Cleaning rule cp-clean-v1, which built the input of "
        "both full REAP runs, missed some stage directions and transcriber notes. Rule "
        "cp-clean-v2 removes them; this check re-embeds the changed passages with both "
        "encoders. The control re-embeds them unchanged, to show the encoders' own noise.</p>"
        f'<ul class="heads">{"".join(heads)}</ul>'
        f"<table><thead><tr>{th}</tr></thead><tbody>{tb}</tbody></table>"
    )


def get_before_citing_section() -> str:
    """Report section listing what must happen before results are cited. Pure."""
    import html as _html

    items = "".join(
        f"<li><b>{_html.escape(a)}:</b> {_html.escape(b)}</li>" for a, b in BEFORE_CITING
    )
    return (
        "<h2>Before any number here is cited</h2><p>The preprocessing review's confirmation "
        "pass returned <b>revise</b>: the input is fine for development runs, not yet for "
        f'citable ones.</p><ul class="heads">{items}</ul>'
    )


_METHOD_NAMES = rs_names.METHOD_NAMES


def get_reap_section(summary: dict, run: str) -> str:
    """Report section on a REAP run: headlines, method, reliability and test tables. Pure.

    Headlines come from ``reap_summary.get_reap_headlines``; a headline good
    for REAP is marked ``up``, one bad for REAP ``down``. Tests on metrics
    with no difference by design are left out of the test table and named
    in a note.
    """
    import html as _html

    from call_pilot import reap_summary as rs

    def esc(x: object) -> str:
        return _html.escape(str(x))

    def num(x: object, d: int = 3) -> str:
        return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"

    def get_table(head: list[str], rows: list[list[str]]) -> str:
        th = "".join(f"<th>{esc(h)}</th>" for h in head)
        tb = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
        return f"<table><thead><tr>{th}</tr></thead><tbody>{tb}</tbody></table>"

    tone = {True: ' class="up"', False: ' class="down"', None: ""}
    heads = "".join(
        f"<li{tone[h.favours_reap]}><b>{esc(h.label)}"
        f"{'' if h.encoder == 'both' else f' ({esc(h.encoder)})'}:</b> {esc(h.detail)}</li>"
        for h in rs.get_reap_headlines(summary)
    )
    parts = [
        f"<h2>REAP results ({esc(run)} run)</h2>"
        + (
            '<p class="note">Smoke run: 5 seeds of one seed set, 2,000 passages, for sizing; '
            "the full run replaces it.</p>"
            if run == "smoke"
            else ""
        )
        + '<p class="note">Green: better for REAP than every baseline. Red: worse than every '
        "baseline. Silhouette says how tight and separate the clusters are on a method's own "
        "map; trustworthiness says how many of each passage's nearest neighbours the map keeps; "
        "between-seed-set ARI says how closely the clusters repeat when the whole run is redone "
        "with 30 new seeds; seed-to-consensus ARI says how closely the method's clusters match "
        "each single seed's clusters.</p>" + f'<ul class="heads">{heads}</ul>'
    ]
    cols = [
        ("consensus_silhouette", "consensus silhouette"),
        ("consensus_trustworthiness", "consensus trustworthiness"),
        ("s2c_ari_mean", "seed-to-consensus ARI"),
        ("s2s_ari_mean", "seed-to-seed ARI"),
        ("consensus_k", "K"),
        ("runtime_seconds", "seconds"),
    ]
    for e in summary["datasets"].values():
        rows = []
        for m in e["methods"]:
            cells = [esc(_METHOD_NAMES.get(m["method"], m["method"]))]
            for c, _ in cols:
                d = 1 if c == "consensus_k" else 0 if c == "runtime_seconds" else 3
                sd = m.get(f"{c}_sd")
                cells.append(num(m.get(c), d) + (f" ± {num(sd, d)}" if sd is not None else ""))
            rows.append(cells)
        parts.append(
            f"<h3>{esc(e['encoder'])}: methods (mean ± SD over {len(e['sets'])} seed sets)</h3>"
            + get_table(["method"] + [c[1] for c in cols], rows)
            + '<p class="note">Single seed has no consensus, so its consensus columns are '
            "empty.</p>"
        )
        if e.get("reliability"):
            parts.append(
                f"<h3>{esc(e['encoder'])}: how well clusters repeat across seed sets</h3>"
                + get_table(
                    ["method", "between-seed-set ARI", "between-seed-set AMI"],
                    [
                        [
                            esc(_METHOD_NAMES.get(r["method"], r["method"])),
                            num(r["ari"]),
                            num(r["ami"]),
                        ]
                        for r in e["reliability"]
                    ],
                )
                + '<p class="note">Mean over the three pairs of seed sets (A-B, A-C, B-C).</p>'
            )
        if e.get("tests"):
            live = [t for t in e["tests"] if not t.get("no_difference")]
            empty = sorted({t["metric"] for t in e["tests"] if t.get("no_difference")})
            parts.append(
                f"<h3>{esc(e['encoder'])}: REAP against each baseline (paired tests)</h3>"
                + get_table(
                    [
                        "metric",
                        "baseline",
                        "mean difference (REAP minus baseline)",
                        "sets where REAP is better",
                        "of those, significant after Holm",
                        "sets where the baseline is better",
                        "Cliff's delta",
                    ],
                    [
                        [
                            esc(t["metric"]),
                            esc(_METHOD_NAMES.get(t["comparator"], t["comparator"])),
                            num(t["mean_diff"]),
                            f"{int(t['sets_favouring_reap'])} of {int(t['sets'])}",
                            str(int(t["sets_significant_holm"])),
                            f"{int(t['sets_against_reap'])} of {int(t['sets'])}",
                            num(t["cliffs_delta"], 2),
                        ]
                        for t in live
                    ],
                )
                + '<p class="note">silhouette_C: silhouette of the method\'s consensus clusters '
                "measured on each single seed's map. s2c_ari and s2c_ami: agreement of each "
                "single seed's clusters with the method's consensus clusters. Wilcoxon "
                "signed-rank tests over the 30 paired seeds of each seed set, one-sided (REAP "
                "better), Holm-corrected; Cliff's delta of -1 means the baseline is better on all "
                "30 seeds. Left out, with no difference by design "
                f"(measured on the seed maps every method shares): {esc(', '.join(empty))}.</p>"
            )
    return "".join(parts)


def run_report(args: argparse.Namespace) -> int:
    """Rebuild the running visual report from committed results (each checked against its
    record). Side effects: reads result files; writes ``call_pilot/report/index.html``.
    """
    from call_pilot import access
    from call_pilot.report import get_report_html

    rel = OUT.relative_to(ROOT)
    explore = access.get_verified_outputs(ROOT, f"{rel}/{EXPLORE_OUT}/{args.run}")
    eda = access.get_verified_outputs(ROOT, f"{rel}/{EDA_OUT}/{args.run}")
    cand = access.get_verified_outputs(ROOT, f"{rel}/{EMBED_OUT}")
    figures = {
        f"../{EXPLORE_OUT}/{args.run}/umap_by_dataset.png": "UMAP of each encoder's embeddings, "
        "coloured by dataset (one seed, exploratory).",
        f"../{EDA_OUT}/{args.run}/umap_raw_and_centered.png": "The same, before and after "
        "subtracting each source's mean vector.",
    }
    extra = []
    for run in ("full", "smoke"):
        summary_dir = REAP_RUNS / run / "summary"
        if (summary_dir / "bundle.json").is_file():
            got_s = access.get_verified_outputs(ROOT, str(summary_dir.relative_to(ROOT)))
            extra.append(get_reap_section(json.loads(got_s["summary"].read_text()), run))
            for name, cap in (
                ("consensus_by_source.png", "REAP's consensus embedding, coloured by source"),
                ("consensus_e5_by_cluster.png", "e5: REAP's consensus clusters"),
                ("consensus_openai_by_cluster.png", "OpenAI: REAP's consensus clusters"),
            ):
                if (summary_dir / name).is_file():
                    extra.append(
                        f'<figure><img src="../../reap_runs/{run}/summary/{name}" alt="{cap}">'
                        f"<figcaption>{cap} ({run} run; one seed of the view, for looking "
                        "only).</figcaption></figure>"
                    )
            for enc in ("e5", "openai"):
                f = next(iter(sorted(summary_dir.glob(f"clusters_{enc}_set_*.csv"))), None)
                if f is not None:
                    tab = pd.read_csv(f)
                    extra.append(
                        f"<h3>{enc}: what REAP's clusters contain ({run} run)</h3>"
                        + tab.to_html(index=False, border=0)
                    )
            break
    fixed_dir = REAP_RUNS / "full" / "fixed_k"
    if (fixed_dir / "bundle.json").is_file():
        got_f = access.get_verified_outputs(ROOT, str(fixed_dir.relative_to(ROOT)))
        extra.append(get_fixed_k_section(json.loads(got_f["summary"].read_text())))
    marker_dir = OUT / MARKER_OUT
    if (marker_dir / "bundle.json").is_file():
        got_m = access.get_verified_outputs(ROOT, str(marker_dir.relative_to(ROOT)))
        extra.append(get_marker_section(json.loads(got_m["summary"].read_text())))
    extra.append(get_before_citing_section())
    for version in (SNAPSHOT_FULL_VERSION, "smoke-2000"):
        if (OUT / FROZEN_EDA_OUT / version / "bundle.json").is_file():
            got = access.get_verified_outputs(ROOT, f"{rel}/{FROZEN_EDA_OUT}/{version}")
            extra.append(get_frozen_section(json.loads(got["eda"].read_text()), version))
            break
    page = get_report_html(
        json.loads(explore["neighbors"].read_text()),
        json.loads(eda["eda"].read_text()),
        json.loads(cand["diagnostics"].read_text()),
        figures,
        pipeline=get_pipeline_rows(OUT),
        extra_sections=extra,
    )
    out = OUT / REPORT_OUT / "index.html"
    set_text(out, page)
    print(out)
    return 0


P1_OUT = "p1_parse"
P1_SAMPLE = "p0_sample_company_100"
P1_STAGE = 100
P1_ROLE_GATE = 0.90
# Former names under which a 100-company unit's earlier calls open, found where the name
# check failed and taken from the companies' public histories: Coach became Tapestry (2017);
# Symantec became NortonLifeLock (2019), then Gen Digital (2022); Avago bought Broadcom and took
# its name (2016); The Bank of New York Mellon calls itself BNY Mellon or BNY; Harris merged with
# L3 to form L3Harris (2019); TASER International became Axon (2017); Northeast Utilities became
# Eversource (2015).
P1_FORMER_NAMES: dict[str, tuple[str, ...]] = {
    "TPR": ("coach",),
    "GEN": ("symantec", "nortonlifelock", "norton"),
    "AVGO": ("avago",),
    "BK": ("bny mellon", "bny"),
    "LHX": ("harris",),
    "AXON": ("taser",),
    "ES": ("northeast utilities",),
}


def get_unit_aliases(units: list[str]) -> dict[str, tuple[str, ...]]:
    """Names each company unit's own calls use in their opening: the recorded aliases of the
    first pilot companies, plus aliases built from the collection's company names.

    Side effects: reads the company units and the collection frame.
    """
    from call_pilot import parsers, pl_sets

    unit_ids = pd.read_csv(OUT / "p0_registry" / "company_units.csv", dtype=str)
    frame = pd.read_csv(COLLECTION / "frame.csv", dtype=str)
    names = unit_ids.merge(frame[["company_id", "name"]], on="company_id", how="left")
    out = {}
    for u in units:
        listed = [str(n) for n in names.loc[names["company_unit"] == u, "name"] if str(n) != "nan"]
        own = pl_sets.COMPANY_ALIASES.get(u, ()) + P1_FORMER_NAMES.get(u, ())
        out[u] = tuple(dict.fromkeys(own + parsers.get_company_aliases(listed)))
        if not out[u]:
            raise SystemExit(f"no name or alias for company unit {u}")
    return out


def run_p1_parse(args: argparse.Namespace) -> int:
    """Step P1 at the 100-company stage: parse and check every allowed call of all three
    datasets, check parsed roles against the turn-level dataset, and choose one version per
    call event.

    Side effects: reads P0 outputs and the 100-company sample (verified) and the full text of
    every allowed call (logged); writes turns of the chosen versions outside the repository,
    and the checks, role agreement, versions and record to ``call_pilot/p1_parse``.
    """
    from call_pilot import access, parsers, pl_sets
    from label_discovery.files import set_jsonl

    started = datetime.now(timezone.utc)
    code = get_start_code_state(ROOT)
    external = _external_root(args.external)
    rel = OUT.relative_to(ROOT)
    p0 = access.get_verified_outputs(ROOT, f"{rel}/p0_registry")
    samp = access.get_verified_outputs(ROOT, f"{rel}/{P1_SAMPLE}")
    registry = access.get_registry(p0["registry"])
    sample = pd.read_csv(samp["sample"])
    allowed = access.get_allowed_calls(registry, sample, stage=P1_STAGE)
    aliases = get_unit_aliases(sorted(set(allowed["company_unit"])))
    turn_rows = pd.DataFrame(allowed.loc[allowed["dataset"] == "sp500_call_turns"])
    other_rows = pd.DataFrame(allowed.loc[allowed["dataset"] != "sp500_call_turns"])
    turn_texts = access.read_call_turns(external, turn_rows, allowed)
    access.set_access_entries(ROOT, "P1-parse", turn_rows)
    raw = access.read_call_texts(external, other_rows, allowed)
    access.set_access_entries(ROOT, "P1-parse", other_rows)
    fool_rows = pd.DataFrame(other_rows.loc[other_rows["dataset"] == "fool_transcripts"])
    titles = access.read_call_texts(external, fool_rows, allowed, column="title")

    parsed: dict[str, tuple[str, list[dict]]] = {}
    for key in turn_rows["native_key"]:
        content, turns = turn_texts[str(key)]
        parsed[str(key)] = (content, turns)
    for d, key in zip(other_rows["dataset"], other_rows["native_key"]):
        text = raw[str(key)]
        turns = (
            parsers.get_flat_turns(text)
            if d == "sp500_transcripts"
            else parsers.get_fool_turns(text)
        )
        parsed[str(key)] = (text, turns)
    checks = []
    for r in allowed.to_dict("records"):
        key, unit = str(r["native_key"]), str(r["company_unit"])
        content, turns = parsed[key]
        chk = pl_sets.get_call_check(
            key, unit, content, turns, aliases[unit], ticker=str(r["ticker"]), plain=True
        )
        # Fool records often start partway into the call, so their title (for example
        # "Acme (ACM) Q2 2025 Earnings Call Transcript") is the identity check instead.
        in_title = None
        if r["dataset"] == "fool_transcripts":
            title = titles.get(key, "")
            plain_title = pl_sets.get_plain(title)
            in_title = bool(
                re.search(rf"\({re.escape(str(r['ticker']))}\)", title)
                or any(pl_sets.get_plain(a) in plain_title for a in aliases[unit])
            )
            ok = in_title and chk.n_turns >= 10 and chk.turn_coverage >= 0.8
            chk = chk.model_copy(update={"passed": ok})
        roles = [t.get("role") for t in turns]
        checks.append(
            {
                **chk.model_dump(),
                "dataset": r["dataset"],
                "group_id": r["group_id"],
                "call_date": r["call_date"],
                "n_management_turns": roles.count("management"),
                "n_analyst_turns": roles.count("analyst"),
                "n_operator_turns": roles.count("operator"),
                "name_in_title": in_title,
            }
        )
    checks_df = pd.DataFrame(checks)

    agreement: dict[str, dict[str, int]] = {}
    per_call = []
    ref_by_group = {
        str(g): parsed[str(k)][1] for g, k in zip(turn_rows["group_id"], turn_rows["native_key"])
    }
    for d, key, g in zip(other_rows["dataset"], other_rows["native_key"], other_rows["group_id"]):
        ref = ref_by_group.get(str(g))
        if ref is None:
            continue
        a = parsers.get_role_agreement(ref, parsed[str(key)][1])
        tot = agreement.setdefault(str(d), {k: 0 for k in a})
        for k, v in a.items():
            tot[k] += v
        per_call.append({"dataset": d, "native_key": key, **a})
    role_summary = {
        d: {
            **a,
            "share_agree": round(a["agree"] / a["compared"], 4) if a["compared"] else None,
            "share_management_agree": round(a["ref_management_agree"] / a["ref_management"], 4)
            if a["ref_management"]
            else None,
            "share_analyst_agree": round(a["ref_analyst_agree"] / a["ref_analyst"], 4)
            if a["ref_analyst"]
            else None,
            "calls_compared": sum(1 for c in per_call if c["dataset"] == d),
        }
        for d, a in agreement.items()
    }
    gate = {
        d: (s["share_agree"] is not None and s["share_agree"] >= P1_ROLE_GATE)
        for d, s in role_summary.items()
    }

    passed = checks_df.loc[checks_df["passed"].astype(bool)].copy()
    rank = {d: i for i, d in enumerate(parsers.VERSION_PREFERENCE)}
    passed["rank"] = passed["dataset"].map(rank)
    chosen = (
        passed.sort_values(["group_id", "rank", "native_key"])
        .groupby("group_id", as_index=False)
        .first()
    )
    checks_df["chosen"] = checks_df["native_key"].isin(list(chosen["native_key"]))
    turns_path = _reap_data() / "call_pilot" / P1_OUT / "chosen_turns.jsonl"
    set_jsonl(
        turns_path,
        [
            {
                "native_key": str(r["native_key"]),
                "dataset": str(r["dataset"]),
                "group_id": str(r["group_id"]),
                "company_unit": str(r["company_unit"]),
                "call_date": str(r["call_date"]),
                "turns": parsed[str(r["native_key"])][1],
            }
            for r in chosen.to_dict("records")
        ],
    )
    out = OUT / P1_OUT
    set_csv(out / "call_checks.csv.gz", checks_df)
    set_csv(out / "role_agreement_by_call.csv", pd.DataFrame(per_call))
    summary = {
        "calls_by_dataset": _counts(checks_df["dataset"]),
        "passed_by_dataset": _counts(passed["dataset"]),
        "failed_name_by_dataset": _counts(
            checks_df.loc[
                np.where(
                    checks_df["dataset"] == "fool_transcripts",
                    ~checks_df["name_in_title"].fillna(False).astype(bool),
                    ~checks_df["name_in_opening"].astype(bool),
                ),
                "dataset",
            ]
        ),
        "failed_turns_or_coverage_by_dataset": _counts(
            checks_df.loc[
                checks_df["name_in_opening"].astype(bool) & ~checks_df["passed"].astype(bool),
                "dataset",
            ]
        ),
        "qa_found_share_by_dataset": {
            str(d): round(float(np.mean(g["qa_found"].astype(bool))), 4)
            for d, g in checks_df.groupby("dataset")
        },
        "call_events_chosen": len(chosen),
        "chosen_by_dataset": _counts(chosen["dataset"]),
        "role_agreement": role_summary,
        "role_gate": {"threshold": P1_ROLE_GATE, "passed": gate},
        "companies": len(set(allowed["company_unit"])),
    }
    set_json(out / "summary.json", summary)
    set_json(out / "aliases.json", {u: list(a) for u, a in sorted(aliases.items())})
    set_text(out / "README.md", P1_README)
    set_pilot_record(
        repo_root=ROOT,
        step="P1",
        run_id=f"corporate_presidential/call_pilot/{P1_OUT}",
        script=SCRIPT,
        out_dir=out,
        inputs=[
            _digest("p0_registry", p0["registry"]),
            _digest("sample_100", samp["sample"]),
            _digest("company_units", OUT / "p0_registry" / "company_units.csv"),
            _digest("collection_frame", COLLECTION / "frame.csv"),
        ]
        + [
            FileDigest(
                role=f"call_text:{d}",
                path=f"external_datasets:{f}",
                sha256=get_file_sha256(external / f),
            )
            for d, f in sorted(set(zip(allowed["dataset"], allowed["source_file"])))
        ],
        outputs=[
            _digest("call_checks", out / "call_checks.csv.gz", len(checks_df)),
            _digest("role_agreement_by_call", out / "role_agreement_by_call.csv", len(per_call)),
            _digest("summary", out / "summary.json"),
            _digest("aliases", out / "aliases.json"),
            _digest("readme", out / "README.md"),
            FileDigest(
                role="chosen_turns_outside_repository",
                path=f"reap_data:call_pilot/{P1_OUT}/chosen_turns.jsonl",
                sha256=get_file_sha256(turns_path),
                n_rows=len(chosen),
            ),
        ],
        config={
            "stage": P1_STAGE,
            "version_preference": list(parsers.VERSION_PREFERENCE),
            "role_gate": P1_ROLE_GATE,
            "check_rule": "company name in the first 2,000 characters (for Fool: in the "
            "record's title), at least 10 speaker turns, at least 80% of characters inside turns",
        },
        seeds=[],
        models=[],
        started_at=started,
        code=code,
    )
    print(json.dumps(summary, indent=1))
    return 0


P1_README = """# Call pilot, step P1: parsed and checked calls of the 100 companies

EXPLORATORY. Driver: `scripts/run_call_pilot.py p1-parse`.

Every allowed call of the 100-company stage in all three call datasets is
split into speaker turns with a role (management, analyst, operator) and a
section (prepared remarks, questions and answers): the turn-level dataset
states them; `scripts/call_pilot/parsers.py` parses the flat S&P 500
transcripts and both layouts of the Fool transcripts.

- `call_checks.csv.gz`: per call, the code checks (company name in the
  opening, or for Fool records, which often start partway into the call, in
  the record's title; at least 10 speaker turns, at least 80% of characters inside
  turns), turns by role, and whether the call is the chosen version of its
  event.
- `role_agreement_by_call.csv` and `summary.json` (`role_agreement`): for
  call events held in the turn-level dataset and another dataset, how often
  the parsed role of a speaker matches the turn-level dataset's role for the
  same person (matched by first initial and surname). The gate is 90%.
- `summary.json`: counts per dataset, checks failed, the share of calls with
  a questions-and-answers section, and the chosen versions: one per call
  event, the first passing version in the order turn-level, flat S&P 500,
  Fool.
- `aliases.json`: the company names each call's opening is checked for.

The chosen versions' turns are kept outside the repository (hash in
`bundle.json`).
"""


POOL_OUT = "input_pool"
RELEVANCE_OUT = "relevance"
RELEVANCE_MODELS = ("gpt-6.1-terra", "gpt-6.1-sol")  # the first runs the full filter
RELEVANCE_EFFORT = "low"
RELEVANCE_BATCH = 50
# At most this many passages per document or call event are labelled (salted-hash order);
# the frozen input keeps at most 5 relevant ones per parent.
RELEVANCE_PRE_CAP = 10
RELEVANCE_PILOT = {
    "white_house": 100,
    "sp500_call_turns": 100,
    "sp500_transcripts": 50,
    "fool_transcripts": 50,
}


def run_input_pool(args: argparse.Namespace) -> int:
    """Build the passage pool of the frozen REAP input: cleaned, keyword-matched passages from
    the president's own turns and from management and analyst turns of each chosen call.

    Side effects: reads the P1 chosen turns (verified), the White House source documents under
    ``--white-house-root`` (each checked against its recorded SHA-256) and the passage-pool
    source list; writes the pool's text outside the repository and its ids, labels, hashes,
    counts and record to ``call_pilot/input_pool``.
    """
    import gzip as _gz
    import hashlib

    from call_pilot import access, clean
    from call_pilot import relevance as rv
    from label_discovery.files import get_jsonl, set_jsonl

    started = datetime.now(timezone.utc)
    code = get_start_code_state(ROOT)
    rel = OUT.relative_to(ROOT)
    build = INPUT_BUILDS[args.build]
    clean_call = clean.get_clean_text if build.build == "v1" else clean.get_clean_text_v3
    p1 = access.get_verified_outputs(ROOT, f"{rel}/{P1_OUT}")
    rule = ChunkingRule()
    pool_terms = {"trump1": "trump_1", "trump2": "trump_2"}
    rows: list[dict] = []
    for call in get_jsonl(p1["chosen_turns_outside_repository"]):
        when = datetime.strptime(str(call["call_date"])[:10], "%Y-%m-%d").date()
        term = rg.get_term_of_date(when)
        for p in rv.get_call_pool_passages(
            call["dataset"],
            call["native_key"],
            call["group_id"],
            call["company_unit"],
            call["turns"],
            rule,
            clean_text=clean_call,
        ):
            rows.append(
                {
                    **p,
                    "source": "call",
                    "doc_type": "earnings_call",
                    "date": str(when),
                    "year": when.year,
                    "term": pool_terms.get(term, term),
                }
            )
    wh_root = Path(args.white_house_root).expanduser()
    sources_path = CP / "label_discovery" / "d0_passage_pool" / "white_house_sources.jsonl.gz"
    split = json.loads(OLD_RESERVE.read_text())
    explore_docs = set(split["explore_doc_ids"])
    spoken = {"spoken_remarks", "interviews", "news_conferences"}
    with _gz.open(sources_path, "rt") as handle:
        docs = [
            d
            for d in map(json.loads, handle)
            if d["doc_id"] in explore_docs and d["doc_type"] in spoken
        ]
    speaker = []
    for d in docs:
        raw = (wh_root / d["source_path"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != d["sha256"]:
            raise SystemExit(f"{d['source_path']} differs from its recorded SHA-256")
        raw_text = raw.decode("utf-8", "replace")
        if build.build == "v1":
            kept, counts = clean.get_president_turns(raw_text, d["admin"])
        else:
            title = Path(d["source_path"]).stem
            kept, counts = clean.get_president_turns_v3(raw_text, d["admin"], title)
        speaker.append(
            {"doc_id": d["doc_id"], "term": d["admin"], "doc_type": d["doc_type"], **counts}
        )
        for p in rv.get_president_pool_passages(d["doc_id"], d["admin"], kept, rule):
            rows.append(
                {
                    **p,
                    "source": "presidential",
                    "doc_type": d["doc_type"],
                    "date": "",
                    "year": int(d["year"]),
                    "term": d["admin"],
                }
            )
    pool = pd.DataFrame(rows)
    if pool["passage_id"].duplicated().any():
        raise SystemExit("pool passage ids are not unique")
    text_path = _reap_data() / "call_pilot" / build.pool_out / "pool.jsonl"
    set_jsonl(text_path, json.loads(pool.to_json(orient="records") or "[]"))
    out = OUT / build.pool_out
    cols = [c for c in pool.columns if c != "text"]
    set_csv(out / "pool.csv.gz", pd.DataFrame(pool[cols]))
    sp = pd.DataFrame(speaker)
    set_csv(out / "white_house_speakers.csv", sp)
    summary = {
        "passages_by_source": _counts(pool["source"]),
        "passages_by_dataset": _counts(pool["dataset"]),
        "passages_by_stratum": _counts(pool["source"] + "|" + pool["stratum"]),
        "parents_by_source": {str(s): len(set(g["parent"])) for s, g in pool.groupby("source")},
        "companies": len(set(pool.loc[pool["source"] == "call", "company_unit"])),
        "white_house": {
            "documents": len(sp),
            "documents_without_labels": _n(sp["labelled_turns"] == 0),
            "documents_with_no_presidential_turn": _n(
                (sp["labelled_turns"] > 0) & (sp["kept_turns"] == 0)
            ),
            "share_of_characters_kept": round(
                float(
                    sp["chars_kept"].sum() / (sp["chars_kept"].sum() + sp["chars_dropped"].sum())
                ),
                4,
            ),
        },
    }
    set_json(out / "summary.json", summary)
    set_text(out / "README.md", POOL_README + (POOL_V3_NOTE if build.build == "v3" else ""))
    set_pilot_record(
        repo_root=ROOT,
        step="P2",
        run_id=f"corporate_presidential/call_pilot/{build.pool_out}",
        script=SCRIPT,
        out_dir=out,
        inputs=[
            FileDigest(
                role="p1_chosen_turns",
                path=f"reap_data:call_pilot/{P1_OUT}/chosen_turns.jsonl",
                sha256=get_file_sha256(p1["chosen_turns_outside_repository"]),
            ),
            _digest("white_house_sources", sources_path),
            _digest("existing_reserve_split", OLD_RESERVE),
            FileDigest(
                role="white_house_tree",
                path="white_house_root:",
                sha256=hashlib.sha256(
                    "".join(sorted(d["sha256"] for d in docs)).encode()
                ).hexdigest(),
                n_rows=len(docs),
            ),
        ],
        outputs=[
            _digest("pool", out / "pool.csv.gz", len(pool)),
            _digest("white_house_speakers", out / "white_house_speakers.csv", len(sp)),
            _digest("summary", out / "summary.json"),
            _digest("readme", out / "README.md"),
            FileDigest(
                role="pool_outside_repository",
                path=f"reap_data:call_pilot/{build.pool_out}/pool.jsonl",
                sha256=get_file_sha256(text_path),
                n_rows=len(pool),
            ),
        ],
        config={
            "build": build.build,
            "cleaning_rule": build.cleaning_rule,
            "chunking_rule": rule.model_dump(),
            "keyword_list": "cp-keywords-v1",
            "president_names": clean.PRESIDENT_NAMES,
            "call_strata": ["management_prepared", "management_answer", "analyst_question"],
        },
        seeds=[],
        models=[],
        started_at=started,
        code=code,
    )
    print(json.dumps(summary, indent=1))
    return 0


POOL_README = """# Passage pool of the frozen REAP input (100 companies)

EXPLORATORY until the protocol amendment is approved. Driver:
`scripts/run_call_pilot.py input-pool`. Plan:
`docs/2026-11-19-overnight-run-plan.md`.

Keyword-matched passages (`cp-keywords-v1`, chunking rule `cp-chunk-v1`)
cut from cleaned speech only (`cp-clean-v1`: stage directions,
transcription notes, time stamps and editorial notes removed; spoken words
kept), so that every keyword comes from an eligible speaker and no passage
crosses a speaker turn:

- Calls: management prepared remarks, management answers and analyst
  questions of the chosen version of each call event of the 100 companies
  (`../p1_parse`).
- Presidential: the president's own turns in explore-side spoken White
  House documents: turns labelled "THE PRESIDENT" or with the sitting
  president's name; reporters, interviewers, guests and editorial notes are
  left out; documents with no speaker labels are one speaker's remarks and
  kept whole. `white_house_speakers.csv` gives, per document, labelled and
  kept turns and the characters kept and left out.

`pool.csv.gz` lists every passage with its dataset, company, stratum, date
or year, term, words, keywords and text hash; the text is kept outside the
repository (hash in `bundle.json`). The relevance filter (`../relevance`)
is applied next.
"""


POOL_V3_NOTE = """
## Build v3 (`input_pool_v3`)

Rebuilt with rule `cp-clean-v3` (`scripts/call_pilot/clean.py`), which fixes
defects of v1 found by scanning every v1 pool passage:

- Presidential speaker turns: period-style speaker labels ("Prime Minister
  Renzi. Thank you...") and bracketed notes that hand the floor to someone
  ("[At this point, Prime Minister Renzi spoke in English as follows.]") now
  end the president's turn, so other speakers' words are no longer kept as
  presidential. A label counts only with evidence, since presidents often
  name people at the start of a sentence; v1's false colon labels
  ("Remember:", "FEMA:") no longer drop presidential speech.
- Presidential text: the Presidency Project page text ("About Search", the
  citation line and footer), editorial subject headings of news
  conferences, and every square-bracket note are removed.
- Both sources: the notes v1 missed ("[ Laughter ]", "[ph]", inline time
  stamps, "[Author ID1: ...]" edit stamps, "[Multiple Speakers]", "(?)").

Passage ids follow the same scheme as v1, so a passage whose turn and text
are unchanged keeps its id.
"""


def run_relevance(args: argparse.Namespace) -> int:
    """The GPT relevance filter: ``pilot`` (two models on a fixed sample, gate checked) or
    ``full`` (the first model on the whole pool, only if the pilot passed its gate). With
    ``--build v3``, the full stage labels the v3 pool: a passage whose id and text hash match
    the v1 pool keeps its v1 label, and every other passage is labelled anew by the same model
    and prompt; the pilot ran once, on v1, and its gate still applies.

    Side effects: reads the pool (verified) and the frozen codebook; calls the OpenAI API;
    writes labels and logs outside the repository, and labels, agreement, gate and record to
    ``call_pilot/relevance/<stage>``.
    """
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from call_pilot import access
    from call_pilot import relevance as rv
    from call_pilot.labels import get_codebook
    from label_discovery.files import get_jsonl, set_jsonl
    from label_discovery.records import ModelUse
    from label_exploration.passages import get_reserve_value
    from openai import OpenAI

    started = datetime.now(timezone.utc)
    code = get_start_code_state(ROOT)
    rel = OUT.relative_to(ROOT)
    build = INPUT_BUILDS[args.build]
    if args.stage == "pilot" and build.build != "v1":
        raise SystemExit("the relevance pilot ran once, on v1; later builds reuse its gate")
    stage_dir = "pilot" if args.stage == "pilot" else build.relevance_stage
    got = access.get_verified_outputs(ROOT, f"{rel}/{build.pool_out}")
    full_pool = get_jsonl(got["pool_outside_repository"])
    full_pool.sort(key=lambda p: get_reserve_value("relevance-cap-v0", p["passage_id"]))
    per_parent: dict[str, int] = {}
    pool = []
    for p in full_pool:
        if per_parent.get(p["parent"], 0) < RELEVANCE_PRE_CAP:
            per_parent[p["parent"]] = per_parent.get(p["parent"], 0) + 1
            pool.append(p)
    book_path = OUT / "pl_labels" / "codebook_v0.json"
    if get_file_sha256(book_path) not in (OUT / "pl_labels" / "README.md").read_text():
        raise SystemExit("codebook_v0.json does not match the hash recorded when it was frozen")
    book = get_codebook(book_path)
    out = OUT / RELEVANCE_OUT / stage_dir
    data_dir = _reap_data() / "call_pilot" / RELEVANCE_OUT / stage_dir
    if args.stage == "pilot":
        chosen = []
        for dataset, n in RELEVANCE_PILOT.items():
            part = [p for p in pool if p["dataset"] == dataset]
            part.sort(key=lambda p: get_reserve_value("relevance-pilot-v0", p["passage_id"]))
            chosen += part[:n]
        models = list(RELEVANCE_MODELS)
    else:
        pilot = access.get_verified_outputs(ROOT, f"{rel}/{RELEVANCE_OUT}/pilot")
        gate = json.loads(pilot["gate"].read_text())
        if not gate["passed"]:
            raise SystemExit("the pilot did not pass its gate; the full run stays stopped")
        chosen = pool
        models = [RELEVANCE_MODELS[0]]
    earlier: dict[str, str] = {}
    earlier_inputs: list[FileDigest] = []
    if args.resume:
        if args.stage != "full":
            raise SystemExit("--resume applies to the full stage only")
        prior = access.get_verified_outputs(ROOT, f"{rel}/{RELEVANCE_OUT}/{stage_dir}")
        prior_table = pd.read_csv(prior["labels"], dtype=str, keep_default_na=False)
        earlier = {p: v for p, v in zip(prior_table["passage_id"], prior_table[models[0]]) if v}
        earlier_inputs = [
            _digest("earlier_labels", prior["labels"]),
            _digest("earlier_result", prior["result"]),
        ]
        chosen = [p for p in pool if p["passage_id"] not in earlier]
        print(f"resuming: {len(earlier)} labelled before, {len(chosen)} to label", file=sys.stderr)
    elif args.stage == "full" and build.build != "v1":
        v1_pool = access.get_verified_outputs(ROOT, f"{rel}/{POOL_OUT}")
        v1_labels = access.get_verified_outputs(ROOT, f"{rel}/{RELEVANCE_OUT}/full")
        v1_rows = pd.read_csv(v1_pool["pool"], dtype=str, keep_default_na=False)
        v1_hash = dict(zip(v1_rows["passage_id"], v1_rows["text_sha256"]))
        v1_table = pd.read_csv(v1_labels["labels"], dtype=str, keep_default_na=False)
        v1_label = {p: v for p, v in zip(v1_table["passage_id"], v1_table[models[0]]) if v}
        earlier = {
            p["passage_id"]: v1_label[p["passage_id"]]
            for p in pool
            if p["passage_id"] in v1_label and v1_hash.get(p["passage_id"]) == p["text_sha256"]
        }
        earlier_inputs = [
            _digest("v1_pool", v1_pool["pool"]),
            _digest("v1_labels", v1_labels["labels"]),
        ]
        chosen = [p for p in pool if p["passage_id"] not in earlier]
        print(f"v1 labels carried: {len(earlier)}, to label: {len(chosen)}", file=sys.stderr)
    carry = bool(earlier_inputs)
    rows = [{"id": p["passage_id"], "text": p["text"]} for p in chosen]
    all_rows = rows if not carry else [{"id": p["passage_id"]} for p in pool]
    batches = [rows[i : i + RELEVANCE_BATCH] for i in range(0, len(rows), RELEVANCE_BATCH)]
    client = OpenAI(api_key=_openai_key())
    lock = threading.Lock()
    labels: dict[str, dict[str, str]] = {m: {} for m in models}
    logs: dict[str, list[dict]] = {m: [] for m in models}
    failed: list[tuple[str, int]] = []

    def _one(job: tuple[str, int]) -> None:
        model, b = job
        got_labels, batch_logs = rv.run_relevance_batch(
            client, model, RELEVANCE_EFFORT, book, batches[b]
        )
        with lock:
            logs[model] += [{**g, "batch": b} for g in batch_logs]
            if got_labels is None:
                failed.append((model, b))
            else:
                labels[model].update(got_labels)

    jobs = [(m, b) for m in models for b in range(len(batches))]
    t0 = datetime.now(timezone.utc)
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        list(ex.map(_one, jobs))
    seconds = (datetime.now(timezone.utc) - t0).total_seconds()
    for m in models:
        set_jsonl(data_dir / f"logs_{m}.jsonl", logs[m])
    tokens = {m: sum(g["prompt_tokens"] + g["completion_tokens"] for g in logs[m]) for m in models}
    for m in models:
        labels[m] = {**earlier, **labels[m]} if carry else labels[m]
    table = pd.DataFrame(
        {"passage_id": [r["id"] for r in all_rows]}
        | {m: [labels[m].get(r["id"], "") for r in all_rows] for m in models}
    )
    set_csv(out / "labels.csv.gz", table)
    result: dict = {
        "stage": args.stage,
        "build": build.build,
        "passages": len(all_rows),
        "labelled_in_this_run": len(rows),
        "carried_over_from_earlier_run": len(earlier),
        "unlabelled": int((table[models[0]] == "").sum()),
        "batches": len(batches),
        "failed_batches": [list(f) for f in failed],
        "tokens": tokens,
        "seconds": round(seconds, 1),
        "label_counts": {m: _counts(table[m]) for m in models},
    }
    if args.stage == "pilot":
        agree = rv.get_agreement(labels[models[0]], labels[models[1]])
        per_passage = tokens[models[0]] / max(1, len(rows))
        projected = int(per_passage * len(pool))
        by_dataset = {
            d: rv.get_agreement(
                {k: v for k, v in labels[models[0]].items() if k.startswith(d + "|")},
                {k: v for k, v in labels[models[1]].items() if k.startswith(d + "|")},
            )
            for d in RELEVANCE_PILOT
        }
        passed = not failed and agree["binary"] >= rv.AGREEMENT_GATE and projected <= rv.TOKEN_GATE
        result |= {
            "agreement": agree,
            "agreement_by_dataset": by_dataset,
            "projected_full_tokens": projected,
            "pool_size": len(pool),
        }
        set_json(
            out / "gate.json",
            {
                "passed": passed,
                "agreement_binary": agree["binary"],
                "agreement_gate": rv.AGREEMENT_GATE,
                "projected_full_tokens": projected,
                "token_gate": rv.TOKEN_GATE,
                "failed_batches": len(failed),
            },
        )
    set_json(out / "result.json", result)
    note = RELEVANCE_V3_NOTE if carry and not args.resume else ""
    set_text(out / "README.md", RELEVANCE_README + note)
    reported = {m: sorted({g["reported_model"] for g in logs[m]}) for m in models}
    outputs = [
        _digest("labels", out / "labels.csv.gz", len(table)),
        _digest("result", out / "result.json"),
        _digest("readme", out / "README.md"),
    ]
    if args.stage == "pilot":
        outputs.append(_digest("gate", out / "gate.json"))
    set_pilot_record(
        repo_root=ROOT,
        step="P2",
        run_id=f"corporate_presidential/call_pilot/{RELEVANCE_OUT}/{stage_dir}",
        script=SCRIPT,
        out_dir=out,
        inputs=[
            FileDigest(
                role="pool_outside_repository",
                path=f"reap_data:call_pilot/{build.pool_out}/pool.jsonl",
                sha256=get_file_sha256(got["pool_outside_repository"]),
                n_rows=len(full_pool),
            ),
            _digest("codebook_v0", book_path),
            *earlier_inputs,
        ],
        outputs=outputs,
        config={
            "stage": args.stage,
            "build": build.build,
            "carried_over_from": "v1 labels where passage id and text hash match"
            if carry and not args.resume
            else None,
            "models": models,
            "reasoning_effort": RELEVANCE_EFFORT,
            "batch_size": RELEVANCE_BATCH,
            "relevant_values": sorted(rv.RELEVANT),
            "agreement_gate": rv.AGREEMENT_GATE,
            "token_gate": rv.TOKEN_GATE,
            "resume": bool(args.resume),
            "short_ids_in_prompts": True,
            "pilot_sample": RELEVANCE_PILOT,
            "pilot_salt": "relevance-pilot-v0",
            "pre_cap_per_parent": RELEVANCE_PRE_CAP,
            "pre_cap_salt": "relevance-cap-v0",
            "passages_after_pre_cap": len(pool),
        },
        seeds=[],
        models=[
            ModelUse(
                provider="openai",
                requested_model=m,
                reported_models=reported[m],
                settings={
                    "reasoning_effort": RELEVANCE_EFFORT,
                    "batch_size": RELEVANCE_BATCH,
                    "response_format": "strict json_schema",
                },
                n_calls=len(logs[m]),
                prompt_tokens=sum(g["prompt_tokens"] for g in logs[m]),
                completion_tokens=sum(g["completion_tokens"] for g in logs[m]),
                reasoning_tokens=sum(g["reasoning_tokens"] for g in logs[m]),
            )
            for m in models
        ],
        started_at=started,
        code=code,
    )
    print(json.dumps({k: v for k, v in result.items() if k != "agreement_by_dataset"}, indent=1))
    return 0 if not failed else 1


RELEVANCE_README = """# GPT relevance filter of the frozen REAP input

EXPLORATORY until the protocol amendment is approved. Driver:
`scripts/run_call_pilot.py relevance --stage <pilot|full>`.

Each pool passage (`../input_pool`) is labelled with the frozen relevance
definition of codebook version 0 (`../pl_labels/codebook_v0.json`): climate,
energy, both, neither, or cannot tell. Climate, energy and both count as
relevant; neither and cannot tell are left out of the REAP input.

- `pilot/`: a fixed sample (100 presidential, 100 turn-level call, 50 flat
  S&P 500 call and 50 Fool call passages, in salted-hash order) labelled by
  `gpt-6.1-terra` and `gpt-6.1-sol`. `gate.json` records whether the two
  agree on relevant against not relevant for at least 90% of the sample and
  whether the full run is projected to stay under 15 million tokens; the
  full run starts only if both hold.
- `full/`: every passage labelled by `gpt-6.1-terra`, after a pre-cap of at
  most 10 passages per document or call event (salted-hash order), since the
  frozen input keeps at most 5 relevant passages per parent. The pilot
  samples from the same capped pool.

`labels.csv.gz` holds passage ids and labels only; `result.json` counts,
tokens and time. Raw replies are not kept in the repository.
"""


RELEVANCE_V3_NOTE = """
## Build v3 (`full_v3`)

Labels of the v3 pool (`../../input_pool_v3`). A passage whose id and text
hash match the v1 pool keeps its v1 label (`result.json`:
`carried_over_from_earlier_run`); every other passage, new or with changed
text, is labelled by the same model with the same prompt and settings
(`labelled_in_this_run`). The pilot gate of `pilot/` applies unchanged.
"""


FROZEN_OUT = "frozen_input"
FROZEN_CAP = 5
FROZEN_ENCODERS = ("e5_large_v2", "openai_3_large")
SNAPSHOT_ENCODER = {"e5_large_v2": "e5", "openai_3_large": "openai"}
SNAPSHOT_FULL_VERSION = "2026-11-20"
FROZEN_CACHE = Path("~/.cache/reap/datasets/call_pilot_frozen").expanduser()


class InputBuild(BaseModel):
    """One build of the frozen REAP input: its cleaning rule and where each step writes."""

    model_config = ConfigDict(frozen=True)

    build: str = Field(..., description="Build key: 'v1' or 'v3'.")
    cleaning_rule: str = Field(..., description="Cleaning and speaker-selection rule id.")
    pool_out: str = Field(..., description="Folder of the passage pool under call_pilot/.")
    relevance_stage: str = Field(..., description="Folder of the full labels under relevance/.")
    frozen_out: str = Field(..., description="Folder of the frozen input under call_pilot/.")
    frozen_cache: Path = Field(..., description="Embedding cache, outside the repositories.")
    smoke_versions: dict[str, int] = Field(..., description="Smoke snapshot version: passages.")
    full_version: str = Field(..., description="Snapshot version of the full sample.")
    sample_salts: dict[str, str] = Field(..., description="Snapshot version: sample salt.")


# v3 rebuilds the input with rule cp-clean-v3 and draws its samples with v1's salts, so the
# two builds hold the same passages wherever cleaning left a passage's id and relevance alone.
INPUT_BUILDS = {
    "v1": InputBuild(
        build="v1",
        cleaning_rule="cp-clean-v1",
        pool_out=POOL_OUT,
        relevance_stage="full",
        frozen_out=FROZEN_OUT,
        frozen_cache=FROZEN_CACHE,
        smoke_versions={"smoke-1000": 1000, "smoke-2000": 2000},
        full_version=SNAPSHOT_FULL_VERSION,
        sample_salts={
            v: f"reap-sample-{v}" for v in ("smoke-1000", "smoke-2000", SNAPSHOT_FULL_VERSION)
        },
    ),
    "v3": InputBuild(
        build="v3",
        cleaning_rule="cp-clean-v3",
        pool_out="input_pool_v3",
        relevance_stage="full_v3",
        frozen_out="frozen_input_v3",
        frozen_cache=Path("~/.cache/reap/datasets/call_pilot_frozen_v3").expanduser(),
        smoke_versions={"smoke-1000-v3": 1000, "smoke-2000-v3": 2000},
        full_version="2026-11-20-v3",
        sample_salts={
            "smoke-1000-v3": "reap-sample-smoke-1000",
            "smoke-2000-v3": "reap-sample-smoke-2000",
            "2026-11-20-v3": f"reap-sample-{SNAPSHOT_FULL_VERSION}",
        },
    ),
}


def get_reap_sample(frozen: pd.DataFrame, n: int, salt: str) -> pd.DataFrame:
    """A REAP input sample of ``n`` passages from the frozen input. Pure.

    Presidential passages take up to a third of the sample (all of them if
    fewer); calls fill the rest, spread evenly across companies: each
    company contributes at most ``ceil(n_calls / companies)`` passages, taken
    in salted-hash order, and any shortfall is filled from the remaining call
    passages in the same order. Output: the chosen rows, in salted-hash
    order.

    Raises
    ------
    ValueError : If the frozen input has fewer than ``n`` passages.
    """
    if len(frozen) < n:
        raise ValueError(f"frozen input has {len(frozen)} passages, sample needs {n}")
    from label_exploration.passages import get_reserve_value

    order = frozen.assign(_o=[get_reserve_value(salt, p) for p in frozen["passage_id"]])
    order = order.sort_values("_o")
    pres = order.loc[order["source"] == "presidential"]
    calls = order.loc[order["source"] == "call"]
    n_pres = min(len(pres), n // 3)
    n_call = n - n_pres
    per_co = -(-n_call // max(1, calls["company_unit"].nunique()))
    taken = calls.groupby("company_unit", sort=False).head(per_co)
    taken = taken.sort_values("_o").head(n_call)
    if len(taken) < n_call:
        rest = calls.loc[~calls["passage_id"].isin(taken["passage_id"])]
        taken = pd.concat([taken, rest.head(n_call - len(taken))])
    out = pd.concat([pres.head(n_pres), taken]).sort_values("_o")
    return pd.DataFrame(out.drop(columns="_o")).reset_index(drop=True)


def get_leftover_notes(texts: list[str], sources: list[str]) -> dict[str, int]:
    """Notes rule ``cp-clean-v3`` removes that are still in ``texts``, by kind. Pure.

    Counts every v1, v2 and v3 note kind (``clean.get_marker_counts_v3``) in any text, and,
    in presidential texts, square brackets and Presidency Project page text. Output: kinds
    with a count above zero (empty when the texts are clean).
    """
    from call_pilot import clean as cl

    out: dict[str, int] = {}
    for text, source in zip(texts, sources):
        counts = cl.get_marker_counts_v3(text)
        if source == "presidential":
            counts["square_bracket"] = text.count("[")
            counts["page_text"] = int("About Search" in text or "Presidency Project" in text)
        for kind, n in counts.items():
            if n:
                out[kind] = out.get(kind, 0) + n
    return out


def run_frozen_input(args: argparse.Namespace) -> int:
    """Freeze the REAP input, embed it with both encoders, and write REAP snapshots.

    The frozen input is every relevant pool passage (climate, energy or both), at most
    ``FROZEN_CAP`` per document or call event in salted-hash order. Each encoder embeds it
    once; REAP snapshots of the requested sizes are subsets of those embeddings.

    Side effects: reads the pool and the relevance labels (verified); runs e5-large-v2 locally
    and calls the OpenAI embeddings API for inputs not already cached; writes embeddings to the
    embedding cache and REAP snapshots to the REAP cache, both outside the repositories; writes
    the frozen input's manifest, each snapshot's row order and the record to
    ``call_pilot/frozen_input`` (``--build v1``) or the build's own folder. A v3 build stops
    before embedding if any frozen passage still holds a note that rule ``cp-clean-v3``
    removes, or a presidential passage holds a square bracket or page text.
    """
    from call_pilot import access
    from call_pilot import embed as em
    from call_pilot import relevance as rv
    from label_discovery.files import get_jsonl
    from label_discovery.records import ModelUse
    from label_exploration.passages import get_reserve_value
    from reap.datasets._cache import compute_payload_sha256, write_snapshot
    from reap.datasets._schema import DatasetMetadata, DatasetSnapshot
    from reap.datasets.calls_presidential import DATASET_NAMES

    started = datetime.now(timezone.utc)
    code = get_start_code_state(ROOT)
    rel = OUT.relative_to(ROOT)
    build = INPUT_BUILDS[args.build]
    cache_dir = build.frozen_cache
    pool_out = access.get_verified_outputs(ROOT, f"{rel}/{build.pool_out}")
    labels_out = access.get_verified_outputs(ROOT, f"{rel}/{RELEVANCE_OUT}/{build.relevance_stage}")
    pool = pd.DataFrame(get_jsonl(pool_out["pool_outside_repository"]))
    labels = pd.read_csv(labels_out["labels"], dtype=str, keep_default_na=False)
    model = RELEVANCE_MODELS[0]
    rel_col = pd.DataFrame({"passage_id": labels["passage_id"], "relevance": labels[model]})
    pool = pool.merge(rel_col, on="passage_id")
    relevant = pool.loc[pool["relevance"].isin(sorted(rv.RELEVANT))].copy()
    relevant["_o"] = [get_reserve_value("frozen-cap-v0", p) for p in relevant["passage_id"]]
    frozen = (
        relevant.sort_values("_o")
        .groupby("parent", sort=False)
        .head(FROZEN_CAP)
        .sort_values("passage_id")
        .drop(columns="_o")
        .reset_index(drop=True)
    )
    texts = [str(t) for t in frozen["text"]]
    if build.build != "v1":
        left = get_leftover_notes(texts, list(frozen["source"]))
        if left:
            raise SystemExit(f"frozen passages still hold notes: {left}")
    specs = [s for s in em.ENCODER_SPECS if s.key in FROZEN_ENCODERS]
    client = None
    models, cache_outputs, embs, enc_info = [], [], {}, {}
    for spec in specs:
        emb = em.get_cached_embeddings(cache_dir, spec, texts)
        if emb is None:
            if spec.provider == "openai":
                from openai import OpenAI

                client = client or OpenAI(api_key=_openai_key())
                emb, facts = em.get_openai_embeddings(client, spec, texts)
                models.append(
                    ModelUse(
                        provider="openai",
                        requested_model=spec.model,
                        reported_models=facts["reported_models"],
                        settings={"batch_size": 128, "dimensions": "model default"},
                        n_calls=facts["n_calls"],
                        prompt_tokens=facts["prompt_tokens"],
                        completion_tokens=0,
                        reasoning_tokens=0,
                    )
                )
            else:
                emb, facts = em.get_local_embeddings(spec, texts, batch_size=args.batch_size)
            em.set_cached_embeddings(cache_dir, spec, texts, emb, facts)
        meta = json.loads((cache_dir / spec.key / "meta.json").read_text())
        enc_info[spec.key] = {
            **spec.model_dump(),
            "dimensions": int(emb.shape[1]),
            "seconds": meta.get("seconds"),
        }
        cache_outputs.append(
            FileDigest(
                role=f"embeddings:{spec.key}",
                path=f"reap_cache:{cache_dir.name}/{spec.key}/embeddings.npy",
                sha256=meta["embeddings_sha256"],
                n_rows=len(texts),
            )
        )
        embs[spec.key] = emb
        print(f"{spec.key}: {emb.shape}", file=sys.stderr)

    out = OUT / build.frozen_out
    cols = [
        "passage_id",
        "source",
        "dataset",
        "stratum",
        "parent",
        "company_unit",
        "doc_type",
        "date",
        "year",
        "term",
        "n_words",
        "keywords",
        "relevance",
        "text_sha256",
    ]
    set_csv(out / "frozen_input.csv.gz", pd.DataFrame(frozen[cols]))
    index = {p: i for i, p in enumerate(frozen["passage_id"])}
    sizes = dict(build.smoke_versions)
    if args.full_size:
        sizes[build.full_version] = args.full_size
    snapshots = {}
    for version, n in sizes.items():
        sample = get_reap_sample(frozen, n, build.sample_salts[version])
        rows = [index[p] for p in sample["passage_id"]]
        set_csv(out / f"rows_{version}.csv", pd.DataFrame(sample[cols]))
        for key, emb in embs.items():
            sub = np.ascontiguousarray(emb[rows])
            sub_texts = [texts[i] for i in rows]
            enc = SNAPSHOT_ENCODER[key]
            meta = DatasetMetadata(
                name=DATASET_NAMES[enc],
                version=version,
                n_samples=len(rows),
                embedding_dim=int(sub.shape[1]),
                embedding_model=f"{enc_info[key]['model']} @ {enc_info[key]['revision']} "
                f"(prefix {enc_info[key]['prefix']!r})",
                preprocessing_version=f"{build.cleaning_rule} + cp-chunk-v1 + cp-keywords-v1 + "
                f"relevance ({model}, codebook v0) + cap {FROZEN_CAP} per parent",
                sha256=compute_payload_sha256(sub, None, sub_texts),
                license="NOASSERTION",
                citation=None,
                source_url=None,
                notes="Calls and presidential speech, call pilot frozen input; row order in "
                f"REAP-research call_pilot/{build.frozen_out}/rows_{version}.csv. "
                "Citation pending.",
            )
            path = write_snapshot(
                DatasetSnapshot(embeddings=sub, texts=sub_texts, labels=None, metadata=meta)
            )
            snapshots[f"{DATASET_NAMES[enc]}/{version}"] = {
                "n": len(rows),
                "sha256": meta.sha256,
                "path": f"reap_cache:{path.name}",
            }
    summary = {
        "pool": len(pool),
        "relevant": len(relevant),
        "frozen": len(frozen),
        "frozen_by_source": _counts(frozen["source"]),
        "frozen_by_dataset": _counts(frozen["dataset"]),
        "frozen_by_stratum": _counts(frozen["source"] + "|" + frozen["stratum"]),
        "frozen_by_term": _counts(frozen["source"] + "|" + frozen["term"].astype(str)),
        "frozen_parents_by_source": {
            str(s): len(set(g["parent"])) for s, g in frozen.groupby("source")
        },
        "relevance_by_source": {str(s): _counts(g["relevance"]) for s, g in pool.groupby("source")},
        "encoders": enc_info,
        "snapshots": snapshots,
    }
    set_json(out / "summary.json", summary)
    full = f"{args.full_size:,}" if args.full_size else "(not yet written)"
    readme = FROZEN_README.format(full=full) + (FROZEN_V3_NOTE if build.build == "v3" else "")
    set_text(out / "README.md", readme)
    set_pilot_record(
        repo_root=ROOT,
        step="P3",
        run_id=f"corporate_presidential/call_pilot/{build.frozen_out}",
        script=SCRIPT,
        out_dir=out,
        inputs=[
            FileDigest(
                role="pool_outside_repository",
                path=f"reap_data:call_pilot/{build.pool_out}/pool.jsonl",
                sha256=get_file_sha256(pool_out["pool_outside_repository"]),
                n_rows=len(pool),
            ),
            _digest("relevance_labels", labels_out["labels"]),
        ],
        outputs=[
            _digest("frozen_input", out / "frozen_input.csv.gz", len(frozen)),
            _digest("summary", out / "summary.json"),
            _digest("readme", out / "README.md"),
            *[_digest(f"rows_{v}", out / f"rows_{v}.csv", n) for v, n in sizes.items()],
            *cache_outputs,
        ],
        config={
            "build": build.build,
            "cleaning_rule": build.cleaning_rule,
            "cap_per_parent": FROZEN_CAP,
            "cap_salt": "frozen-cap-v0",
            "relevant_values": sorted(rv.RELEVANT),
            "relevance_model": model,
            "encoders": [s.model_dump() for s in specs],
            "snapshot_sizes": sizes,
            "sample_rule": "presidential up to a third; calls spread evenly across companies; "
            "salted-hash order",
            "sample_salts": {v: build.sample_salts[v] for v in sizes},
        },
        seeds=[],
        models=models,
        started_at=started,
        code=code,
    )
    print(
        json.dumps(
            {
                k: summary[k]
                for k in (
                    "pool",
                    "relevant",
                    "frozen",
                    "frozen_by_source",
                    "frozen_by_dataset",
                    "snapshots",
                )
            },
            indent=1,
        )
    )
    return 0


FROZEN_README = """# Frozen REAP input (calls and presidential speech, 100 companies)

EXPLORATORY until the protocol amendment is approved. Driver:
`scripts/run_call_pilot.py frozen-input`. Plan:
`docs/2026-11-19-overnight-run-plan.md`.

- `frozen_input.csv.gz`: every relevant pool passage (relevance climate,
  energy or both by `gpt-6.1-terra`, `../relevance/full`), at most 5 per
  document or call event in salted-hash order, with its source, dataset,
  stratum, company, date or year, term, words, keywords, relevance and text
  hash. Text stays outside the repository.
- `rows_<version>.csv`: the passages of each REAP snapshot, in the order of
  the snapshot's rows: `smoke-1000` and `smoke-2000` for sizing runs, and
  the full sample of {full} passages. Presidential passages take up to a
  third of a sample; calls fill the rest, spread evenly across companies.
- Each snapshot exists once per encoder (`calls_presidential_e5`,
  `calls_presidential_openai`) with identical rows, in the REAP cache; REAP
  loads it with `reap.datasets.load_calls_presidential`. Embedding and
  snapshot hashes are in `bundle.json` and `summary.json`.
"""


FROZEN_V3_NOTE = """
## Build v3 (`frozen_input_v3`)

The same rules as v1 (relevance from `../relevance/full_v3`, at most 5
passages per parent, the same sample rule), applied to the v3 pool
(`../input_pool_v3`, rule `cp-clean-v3`). Samples are drawn with v1's
salts, so v1 and v3 snapshots share every passage whose id, text and
relevance cleaning left unchanged. Snapshot versions: `smoke-1000-v3`,
`smoke-2000-v3` and the full sample `2026-11-20-v3`. The build stops before
embedding if any frozen passage still holds a note that v3 removes.
"""


FROZEN_EDA_OUT = "frozen_eda"


def run_frozen_eda(args: argparse.Namespace) -> int:
    """Exploratory analysis of one REAP sample of the frozen input, for both encoders.

    Neighbour make-up by source, dataset, company, term and call section against chance;
    keyword families by source and term; and UMAP views coloured by source, dataset and term.
    Side effects: reads the frozen input's record, its row file and the cached embeddings
    (verified); writes tables, figures and a record to ``call_pilot/frozen_eda/<version>``.
    """
    from call_pilot import access
    from call_pilot import embed as em
    from call_pilot import explore as ex

    started = datetime.now(timezone.utc)
    code = get_start_code_state(ROOT)
    rel = OUT.relative_to(ROOT)
    got = access.get_verified_outputs(ROOT, f"{rel}/{FROZEN_OUT}")
    frozen = pd.read_csv(got["frozen_input"], dtype=str, keep_default_na=False)
    rows = pd.read_csv(got[f"rows_{args.version}"], dtype=str, keep_default_na=False)
    index = {p: i for i, p in enumerate(frozen["passage_id"])}
    take = np.array([index[p] for p in rows["passage_id"]])
    parents = list(rows["parent"])
    src = list(rows["source"])
    labels = {
        "source": src,
        "dataset": list(rows["dataset"]),
        "term": [f"{s}|{t}" for s, t in zip(src, rows["term"])],
    }
    families = [set(k.split(";")) - {""} for k in rows["keywords"]]
    call_rows = np.flatnonzero(np.asarray(src) == "call")
    pres_rows = np.flatnonzero(np.asarray(src) == "presidential")
    result: dict = {
        "version": args.version,
        "n": len(rows),
        "by_source": _counts(rows["source"]),
        "by_dataset": _counts(rows["dataset"]),
        "by_term": _counts(pd.Series(labels["term"])),
        "keyword_families_by_source_and_term": ex.get_family_shares(families, labels["term"]),
        "encoders": {},
    }
    embs = {}
    for key in FROZEN_ENCODERS:
        emb = np.load(got[f"embeddings:{key}"])[take]
        embs[key] = emb
        nb = em.get_neighbors(emb, parents, args.k)
        result["encoders"][key] = {
            "by_source": ex.get_neighbor_table(nb, src, parents),
            "by_dataset": ex.get_neighbor_table(nb, labels["dataset"], parents),
            "calls_same_company": em.get_neighbor_share(
                nb, list(rows["company_unit"]), parents, call_rows
            ),
            "calls_same_section": em.get_neighbor_share(
                nb, list(rows["stratum"]), parents, call_rows
            ),
            "calls_same_term": em.get_neighbor_share(nb, labels["term"], parents, call_rows),
            "presidential_same_term": em.get_neighbor_share(nb, labels["term"], parents, pres_rows),
            "keyword_family": em.get_keyword_share(nb, families, parents, np.arange(len(rows))),
        }
    from itertools import combinations

    nbs = {k: em.get_neighbors(e, parents, args.k) for k, e in embs.items()}
    result["neighbor_overlap"] = {
        f"{a}|{b}": em.get_neighbor_overlap(nbs[a], nbs[b]) for a, b in combinations(nbs, 2)
    }
    out = OUT / FROZEN_EDA_OUT / args.version
    figures = {}
    for colour in ("source", "dataset", "term"):
        path = out / f"umap_by_{colour}.png"
        _set_explore_figure(path, embs, labels[colour], colour_name=colour)
        figures[colour] = path
    set_json(out / "eda.json", result)
    set_text(out / "README.md", FROZEN_EDA_README.format(version=args.version))
    set_pilot_record(
        repo_root=ROOT,
        step="EXPLORE",
        run_id=f"corporate_presidential/call_pilot/{FROZEN_EDA_OUT}/{args.version}",
        script=SCRIPT,
        out_dir=out,
        inputs=[_digest("frozen_input_record", OUT / FROZEN_OUT / "bundle.json")],
        outputs=[
            _digest("eda", out / "eda.json"),
            *[_digest(f"figure_{c}", p) for c, p in figures.items()],
            _digest("readme", out / "README.md"),
        ],
        config={
            "version": args.version,
            "k": args.k,
            "umap": {"n_neighbors": 15, "min_dist": 0.1, "metric": "cosine", "random_state": 0},
        },
        seeds=[0],
        models=[],
        started_at=started,
        code=code,
    )
    print(json.dumps({"n": result["n"], "by_source": result["by_source"]}))
    return 0


FROZEN_EDA_README = """# Exploratory analysis of the frozen REAP input ({version})

EXPLORATORY. Driver: `scripts/run_call_pilot.py frozen-eda --version {version}`,
on the REAP sample `../frozen_input/rows_{version}.csv` and its embeddings
under both encoders.

- `eda.json`: for each encoder, where each source's and dataset's 10 nearest
  neighbours come from against chance (passages of the same document or call
  event excluded), the share of call passages' neighbours from the same
  company, call section and term, presidential passages' neighbours from the
  same term, neighbours sharing a keyword family; the overlap of the two
  encoders' neighbour sets; and keyword-family shares by source and term.
- `umap_by_source.png`, `umap_by_dataset.png`, `umap_by_term.png`: one
  two-dimensional UMAP per encoder (one seed, for looking only), coloured
  three ways.
"""


REAP_RUNS = CP / "reap_runs"
RUN_DATASETS = {
    "smoke": {f"calls_presidential_{e}_smoke2000": (e, "smoke-2000") for e in ("e5", "openai")},
    "full": {f"calls_presidential_{e}": (e, SNAPSHOT_FULL_VERSION) for e in ("e5", "openai")},
}


def run_reap_summary(args: argparse.Namespace) -> int:
    """Summarize a REAP run: method tables, reliability, paired tests, REAP's consensus clusters
    and the two encoders' agreement, with figures.

    Side effects: reads REAP's outputs under ``reap_runs/<run>``, the frozen input's row files
    and the snapshots' texts from the REAP cache (integrity-checked); writes tables, figures and
    a record to ``reap_runs/<run>/summary``.
    """
    from call_pilot import reap_summary as rs
    from reap.datasets import load_calls_presidential

    started = datetime.now(timezone.utc)
    code = get_start_code_state(ROOT)
    run_dir = REAP_RUNS / args.run
    out = run_dir / "summary"
    result: dict = {"run": args.run, "datasets": {}}
    labels_by_enc: dict[str, dict[str, np.ndarray]] = {}
    embs: dict[str, np.ndarray] = {}
    colour_rows = None
    inputs = []
    for dataset, (enc, version) in RUN_DATASETS[args.run].items():
        root = run_dir / dataset
        sets = sorted(p.name.split("_")[-1] for p in root.glob("combined_set_*"))
        if not sets:
            raise SystemExit(f"{root} has no finished seed set")
        per_set = {s: pd.read_csv(root / f"combined_set_{s}" / "all_methods.csv") for s in sets}
        entry: dict = {
            "encoder": enc,
            "snapshot_version": version,
            "sets": sets,
            "methods": json.loads(rs.get_method_table(per_set).to_json(orient="records") or "[]"),
        }
        if (root / "between_set_reliability.csv").is_file():
            rel = pd.read_csv(root / "between_set_reliability.csv")
            rel_json = rs.get_reliability_table(rel).to_json(orient="records") or "[]"
            entry["reliability"] = json.loads(rel_json)
        if (root / "pairwise_tests.csv").is_file():
            tests = pd.read_csv(root / "pairwise_tests.csv")
            entry["tests"] = json.loads(rs.get_test_table(tests).to_json(orient="records") or "[]")
        rows = pd.read_csv(
            OUT / FROZEN_OUT / f"rows_{version}.csv", dtype=str, keep_default_na=False
        )
        snap = load_calls_presidential(enc, version)
        texts = list(snap.texts or [])
        if len(texts) != len(rows):
            raise SystemExit(f"{dataset}: snapshot rows differ from the row file")
        labels_by_enc[enc] = {}
        for s in sets:
            lab = np.load(root / "reap" / f"set_{s}" / "consensus_labels.npy")
            labels_by_enc[enc][s] = lab
            inputs.append(
                _digest(
                    f"{dataset}:{s}:consensus_labels",
                    root / "reap" / f"set_{s}" / "consensus_labels.npy",
                )
            )
        first = sets[0]
        clusters = rs.get_cluster_table(labels_by_enc[enc][first], rows, texts)
        set_csv(out / f"clusters_{enc}_set_{first}.csv", clusters)
        entry["clusters_set"] = first
        entry["n_clusters"] = len(clusters)
        entry["clusters_mostly_one_source"] = int(
            (
                (clusters["share_presidential"] >= 0.9) | (clusters["share_presidential"] <= 0.1)
            ).sum()
        )
        embs[f"{enc} REAP consensus (set {first})"] = np.load(
            root / "reap" / f"set_{first}" / "consensus_embedding.npy"
        )
        colour_rows = rows
        result["datasets"][dataset] = entry
    encs = list(labels_by_enc)
    if len(encs) == 2:
        shared = sorted(set(labels_by_enc[encs[0]]) & set(labels_by_enc[encs[1]]))
        result["encoder_agreement"] = {
            s: rs.get_label_agreement(labels_by_enc[encs[0]][s], labels_by_enc[encs[1]][s])
            for s in shared
        }
    assert colour_rows is not None
    for colour in ("source", "cluster"):
        if colour == "source":
            values = list(colour_rows["source"])
            _set_explore_figure(
                out / "consensus_by_source.png",
                embs,
                values,
                colour_name="source",
                metric="euclidean",
            )
        else:
            for name, emb in embs.items():
                enc = name.split(" ")[0]
                lab = labels_by_enc[enc][sorted(labels_by_enc[enc])[0]]
                _set_explore_figure(
                    out / f"consensus_{enc}_by_cluster.png",
                    {name: emb},
                    [f"c{int(x):02d}" for x in lab],
                    colour_name="REAP cluster",
                    metric="euclidean",
                )
    set_json(out / "summary.json", result)
    set_text(out / "README.md", REAP_SUMMARY_README.format(run=args.run))
    figures = sorted(out.glob("*.png"))
    set_pilot_record(
        repo_root=ROOT,
        step="P3",
        run_id=f"corporate_presidential/reap_runs/{args.run}/summary",
        script=SCRIPT,
        out_dir=out,
        inputs=[_digest("run_log", run_dir / "run_log.json")] + inputs,
        outputs=[_digest("summary", out / "summary.json"), _digest("readme", out / "README.md")]
        + [_digest(f"clusters:{p.name}", p) for p in sorted(out.glob("clusters_*.csv"))]
        + [_digest(f"figure:{p.name}", p) for p in figures],
        config={
            "run": args.run,
            "datasets": {k: list(v) for k, v in RUN_DATASETS[args.run].items()},
            "umap_view": {
                "n_neighbors": 15,
                "min_dist": 0.1,
                "metric": "euclidean",
                "random_state": 0,
            },
        },
        seeds=[0],
        models=[],
        started_at=started,
        code=code,
    )
    print(
        json.dumps(
            {
                k: {"sets": v["sets"], "n_clusters": v["n_clusters"]}
                for k, v in result["datasets"].items()
            }
        )
    )
    return 0


REAP_SUMMARY_README = """# Summary of the REAP runs ({run})

EXPLORATORY until the protocol v1.7 amendment is ratified. Built by
`scripts/run_call_pilot.py reap-summary --run {run}` from REAP's own outputs
in the folders above (one per encoder).

- `summary.json`: per encoder, each method's headline metrics averaged over
  seed sets (consensus silhouette and trustworthiness, seed-to-consensus
  and seed-to-seed agreement, K, runtime); between-set reliability and REAP
  against each baseline (paired tests, Holm correction) when all seed sets
  ran; how many REAP consensus clusters hold mostly one source; and the
  agreement of the two encoders' REAP consensus clusterings on the same rows.
- `clusters_<encoder>_set_<set>.csv`: each REAP consensus cluster's size,
  share of presidential passages, top terms, companies and datasets, and its
  most over-represented words.
- `consensus_by_source.png`, `consensus_<encoder>_by_cluster.png`: a
  two-dimensional view of REAP's consensus embedding (one seed, for looking
  only), coloured by source and by consensus cluster.
"""


FIXED_K = (5, 7, 10, 15, 20)
FIXED_K_METHODS = (
    "reap",
    "procrustes",
    "best_of_n",
    "naive_average",
    "bertopic",
    "parametric_umap",
)

FIXED_K_README = """# REAP runs ({run}): repeatability across seed sets at fixed K

EXPLORATORY. Written by `scripts/run_call_pilot.py reap-fixed-k`.

The protocol's K rule picks K separately for each method and seed set, so
between-seed-set agreement mixes two things: how stable a method's map is,
and how stable its K choice is. This check removes the second. For each
encoder, method and seed set, it clusters the method's consensus embedding
with k-means at each K of {ks} (scikit-learn, `random_state=0`,
`n_init=10`), then averages the ARI between the three pairs of seed sets.

- `fixed_k.csv`: encoder, method, K and mean between-set ARI.
- `summary.json`: the same, plus each method's chosen K per seed set and,
  for REAP, how much its averaged distance matrices differ between seed
  sets (relative Frobenius norm, from REAP's driver).
"""


def run_reap_fixed_k(args: argparse.Namespace) -> int:
    """Between-seed-set agreement of each method's consensus clusters at fixed K.

    Side effects: reads the committed consensus embeddings and tables under
    ``reap_runs/<run>``; writes a table, a summary and a record to
    ``reap_runs/<run>/fixed_k``.
    """
    from sklearn.metrics import adjusted_rand_score

    started = datetime.now(timezone.utc)
    code = get_start_code_state(ROOT)
    run_dir = REAP_RUNS / args.run
    out = run_dir / "fixed_k"
    rows, chosen, frob, inputs = [], {}, {}, []
    sets = ("A", "B", "C")
    for dataset, (enc, _version) in RUN_DATASETS[args.run].items():
        root = run_dir / dataset
        chosen[enc] = {}
        for s in sets:
            table = pd.read_csv(root / f"combined_set_{s}" / "all_methods.csv").set_index("method")
            for m in FIXED_K_METHODS:
                chosen[enc].setdefault(m, []).append(int(table.loc[m, "consensus_k"]))
        rel = pd.read_csv(root / "between_set_reliability.csv")
        frob[enc] = [
            round(float(x), 6) for x in rel.loc[rel["method"] == "reap", "frobenius_relative"]
        ]
        for m in FIXED_K_METHODS:
            embs = {}
            for s in sets:
                path = root / m / f"set_{s}" / "consensus_embedding.npy"
                embs[s] = np.load(path)
                inputs.append(_digest(f"{enc}:{m}:{s}:consensus_embedding", path))
            for k in FIXED_K:
                labels = {s: _get_kmeans_labels(embs[s], k) for s in sets}
                ari = np.mean(
                    [
                        adjusted_rand_score(labels[a], labels[b])
                        for a, b in (("A", "B"), ("A", "C"), ("B", "C"))
                    ]
                )
                rows.append(
                    {"encoder": enc, "method": m, "k": k, "between_set_ari": round(float(ari), 4)}
                )
        print(f"{enc}: done", file=sys.stderr)
    table = pd.DataFrame(rows)
    summary = {
        "run": args.run,
        "ks": list(FIXED_K),
        "kmeans": {"random_state": 0, "n_init": 10},
        "fixed_k": json.loads(table.to_json(orient="records") or "[]"),
        "chosen_k": chosen,
        "reap_distance_matrix_frobenius_relative": frob,
    }
    set_csv(out / "fixed_k.csv", table)
    set_json(out / "summary.json", summary)
    set_text(
        out / "README.md", FIXED_K_README.format(run=args.run, ks=", ".join(map(str, FIXED_K)))
    )
    set_pilot_record(
        repo_root=ROOT,
        step="P3",
        run_id=f"corporate_presidential/reap_runs/{args.run}/fixed_k",
        script=SCRIPT,
        out_dir=out,
        inputs=[_digest("run_log", run_dir / "run_log.json")] + inputs,
        outputs=[
            _digest("fixed_k", out / "fixed_k.csv", n_rows=len(table)),
            _digest("summary", out / "summary.json"),
            _digest("readme", out / "README.md"),
        ],
        config={
            "run": args.run,
            "ks": list(FIXED_K),
            "methods": list(FIXED_K_METHODS),
            "kmeans": summary["kmeans"],
        },
        seeds=[0],
        models=[],
        started_at=started,
        code=code,
    )
    print(table.pivot_table(index=["encoder", "method"], columns="k", values="between_set_ari"))
    return 0


def get_fixed_k_section(summary: dict) -> str:
    """Report section on between-seed-set agreement at fixed K. Pure.

    One headline per encoder: at how many of the fixed K values REAP's
    clusters repeat less than every baseline's, and REAP's chosen K per seed
    set; then a table of the agreement by method and K.
    """
    import html as _html

    def esc(x: object) -> str:
        return _html.escape(str(x))

    table = pd.DataFrame(summary["fixed_k"])
    heads = []
    for enc, g in table.groupby("encoder", sort=False):
        wide = g.pivot_table(index="method", columns="k", values="between_set_ari")
        reap = wide.loc["reap"]
        others = wide.drop(index="reap")
        lowest = int((reap < others.min()).sum())
        highest = int((reap > others.max()).sum())
        cls = ' class="down"' if lowest * 2 > len(reap) else ""
        heads.append(
            f"<li{cls}><b>Fixed K ({esc(enc)}):"
            f"</b> REAP's clusters repeat less than every baseline's at {lowest} of {len(reap)} "
            f"K values and more than every baseline's at {highest}; REAP's own K rule chose "
            f"{', '.join(map(str, summary['chosen_k'][enc]['reap']))} in seed sets A, B and C, "
            "and its averaged distance matrices differ between seed sets by "
            f"{min(summary['reap_distance_matrix_frobenius_relative'][enc]):.1%} to "
            f"{max(summary['reap_distance_matrix_frobenius_relative'][enc]):.1%}.</li>"
        )
    parts = [
        "<h2>Is it the K choice? Repeatability at fixed K</h2><p>Each method's consensus map "
        "clustered by k-means at the same K in every seed set, then compared across seed sets "
        "(mean ARI of the three pairs).</p>",
        f'<ul class="heads">{"".join(heads)}</ul>',
    ]
    for enc, g in table.groupby("encoder", sort=False):
        wide = g.pivot_table(index="method", columns="k", values="between_set_ari")
        wide = wide.reindex([m for m in FIXED_K_METHODS if m in wide.index])
        th = "".join(f"<th>{esc(h)}</th>" for h in ["method"] + [f"K={k}" for k in wide.columns])
        tb = "".join(
            "<tr>"
            + f"<td>{esc(_METHOD_NAMES.get(str(m), str(m)))}</td>"
            + "".join(f"<td>{v:.3f}</td>" for v in r)
            + "</tr>"
            for m, r in zip(wide.index, wide.to_numpy())
        )
        parts.append(
            f"<h3>{esc(enc)}</h3><table><thead><tr>{th}</tr></thead><tbody>{tb}</tbody></table>"
        )
    return "".join(parts)


MARKER_OUT = "marker_check"
MARKER_CACHE = Path("~/.cache/reap/datasets/call_pilot_marker").expanduser()
MARKER_ENCODERS = {"e5": "e5_large_v2", "openai": "openai_3_large"}

MARKER_README = """# Notes left in the REAP input by cleaning (cp-clean-v1 against cp-clean-v2)

EXPLORATORY. Written by `scripts/run_call_pilot.py marker-check`.

Cleaning rule `cp-clean-v1`, which built the frozen input of 2026-11-20 and
the snapshot both full REAP runs used, missed some editorial and
transcription notes: markers with spaces inside the brackets ("[ Laughter ]"),
"[ph]" and "(sic)" notes, "(overtalk)" and "(indiscernible)" in round
brackets, time stamps inside a line, descriptions of the room, and White
House corrections. Rule `cp-clean-v2` (`scripts/call_pilot/clean.py`) also
removes them. This check applies v2 to the snapshot's {n} passages and
measures what the leftover notes do to each encoder's embeddings.

- `summary.json`: passages changed, by source and by kind of note; for each
  encoder, how similar each changed passage's embedding is before and after
  (cosine), with a control that re-embeds the unchanged text to show the
  encoder's own noise; and what happens to the passages' 10 nearest
  neighbours (same-source share, overlap of neighbour sets) when the changed
  passages are re-embedded.
- `changed_passages.csv`: passage id, source, dataset, term and the count of
  each kind of note (no text).

The embeddings of changed passages are cached outside the repository
(`~/.cache/reap/datasets/call_pilot_marker/`).
"""


def run_marker_check(args: argparse.Namespace) -> int:
    """Measure what the notes cp-clean-v1 left in the REAP snapshot do to the embeddings.

    Applies ``cp-clean-v2`` to every passage of the snapshot, counts the notes
    it removes, re-embeds the changed passages with both encoders (as they
    are, as a control for encoder noise, and cleaned by v2), and compares
    embeddings and 10-nearest-neighbour sets. Side effects: reads the
    snapshot from the REAP cache; runs e5 locally and calls the OpenAI
    embeddings API for texts not already cached; writes embeddings to the
    embedding cache outside the repository and a summary, a table and a
    record to ``call_pilot/marker_check``.
    """
    from call_pilot import clean as cl
    from call_pilot import embed as em
    from label_discovery.records import ModelUse
    from reap.datasets import load_calls_presidential

    started = datetime.now(timezone.utc)
    code = get_start_code_state(ROOT)
    version = args.version
    rows_path = OUT / FROZEN_OUT / f"rows_{version}.csv"
    rows = pd.read_csv(rows_path, dtype=str, keep_default_na=False)
    snaps = {enc: load_calls_presidential(enc, version) for enc in MARKER_ENCODERS}
    texts = list(snaps["e5"].texts or [])
    if texts != list(snaps["openai"].texts or []) or len(texts) != len(rows):
        raise SystemExit("snapshots and the row file do not hold the same passages")
    v1 = [cl.get_clean_text(t) for t in texts]
    if v1 != texts:
        raise SystemExit("snapshot text is not cp-clean-v1 output")
    v2 = [cl.get_clean_text_v2(t) for t in texts]
    changed = np.array([i for i in range(len(texts)) if v1[i] != v2[i]], dtype=np.int64)
    counts = pd.DataFrame([cl.get_marker_counts_v2(texts[i]) for i in changed])
    table = pd.concat(
        [
            rows.loc[changed, ["passage_id", "source", "dataset", "term"]].reset_index(drop=True),
            counts,
        ],
        axis=1,
    )
    kinds = list(cl.MARKER_KINDS_V2)
    by_source = {}
    for src, g in table.groupby("source"):
        n_src = int((rows["source"] == src).sum())
        by_source[str(src)] = {
            "passages": n_src,
            "changed": int(len(g)),
            "share_changed": round(len(g) / n_src, 4),
            "by_kind_passages": {k: int((g[k] > 0).sum()) for k in kinds},
            "by_kind_notes": {k: int(np.asarray(g[k], dtype=np.int64).sum()) for k in kinds},
        }
    parents = list(rows["parent"])
    source = list(rows["source"])
    client = None
    models, encoders = [], {}
    for enc, key in MARKER_ENCODERS.items():
        spec = next(s for s in em.ENCODER_SPECS if s.key == key)
        got = {}
        for name, batch in (("as_is", [v1[i] for i in changed]), ("v2", [v2[i] for i in changed])):
            root = MARKER_CACHE / name
            emb = em.get_cached_embeddings(root, spec, batch)
            if emb is None:
                if spec.provider == "openai":
                    from openai import OpenAI

                    client = client or OpenAI(api_key=_openai_key())
                    emb, facts = em.get_openai_embeddings(client, spec, batch)
                    models.append(
                        ModelUse(
                            provider="openai",
                            requested_model=spec.model,
                            reported_models=facts["reported_models"],
                            settings={"batch_size": 128, "texts": name},
                            n_calls=facts["n_calls"],
                            prompt_tokens=facts["prompt_tokens"],
                            completion_tokens=0,
                            reasoning_tokens=0,
                        )
                    )
                else:
                    emb, facts = em.get_local_embeddings(spec, batch)
                em.set_cached_embeddings(root, spec, batch, emb, facts)
            got[name] = emb
        old = np.asarray(snaps[enc].embeddings, dtype=np.float64)
        old = old / np.linalg.norm(old, axis=1, keepdims=True)
        noise = np.sum(old[changed] * got["as_is"], axis=1)
        shift = np.sum(got["as_is"] * got["v2"], axis=1)
        nb = {"snapshot": em.get_neighbors(old, parents, k=args.k)}
        for name in ("as_is", "v2"):
            e = old.copy()
            e[changed] = got[name]
            nb[name] = em.get_neighbors(e, parents, k=args.k)

        def get_overlap(a: np.ndarray, b: np.ndarray, idx: np.ndarray) -> float:
            """Mean share of neighbours two neighbour tables share on rows ``idx``. Pure."""
            return round(float(np.mean([len(set(a[i]) & set(b[i])) / a.shape[1] for i in idx])), 4)

        every = np.arange(len(texts))
        per_source = {}
        for src in sorted(set(source)):
            idx = changed[np.asarray(source)[changed] == src]
            if not len(idx):
                continue
            per_source[src] = {
                "n": int(len(idx)),
                "same_source_share": {
                    name: em.get_neighbor_share(nb[name], source, parents, idx)["observed"]
                    for name in ("snapshot", "as_is", "v2")
                },
                "neighbour_overlap_with_snapshot": {
                    name: get_overlap(nb["snapshot"], nb[name], idx) for name in ("as_is", "v2")
                },
            }
        encoders[enc] = {
            "model": spec.model,
            "cosine_snapshot_vs_reembedded": {
                "min": round(float(noise.min()), 6),
                "median": round(float(np.median(noise)), 6),
            },
            "cosine_as_is_vs_v2": {
                "min": round(float(shift.min()), 6),
                "median": round(float(np.median(shift)), 6),
                "max": round(float(shift.max()), 6),
            },
            "changed_passages": per_source,
            "all_passages_neighbour_overlap_with_snapshot": {
                name: get_overlap(nb["snapshot"], nb[name], every) for name in ("as_is", "v2")
            },
        }
        print(f"{enc}: median cosine as-is vs v2 {np.median(shift):.4f}", file=sys.stderr)
    out = OUT / MARKER_OUT
    summary = {
        "snapshot_version": version,
        "rules": {"before": cl.CLEANING_RULE_ID, "after": cl.CLEANING_RULE_ID_V2},
        "passages": len(texts),
        "changed": int(len(changed)),
        "by_source": by_source,
        "k": args.k,
        "encoders": encoders,
    }
    set_json(out / "summary.json", summary)
    set_csv(out / "changed_passages.csv", table)
    set_text(out / "README.md", MARKER_README.format(n=f"{len(texts):,}"))
    set_pilot_record(
        repo_root=ROOT,
        step="PREP",
        run_id="corporate_presidential/call_pilot/marker_check",
        script=SCRIPT,
        out_dir=out,
        inputs=[_digest(f"rows_{version}", rows_path, n_rows=len(rows))],
        outputs=[
            _digest("summary", out / "summary.json"),
            _digest("changed_passages", out / "changed_passages.csv", n_rows=len(table)),
            _digest("readme", out / "README.md"),
        ],
        config={
            "snapshot_version": version,
            "k": args.k,
            "rules": summary["rules"],
            "encoders": MARKER_ENCODERS,
            "cache": "reap_cache:call_pilot_marker",
        },
        seeds=[],
        models=models,
        started_at=started,
        code=code,
    )
    print(
        json.dumps(
            {"changed": len(changed), "by_source": {k: v["changed"] for k, v in by_source.items()}}
        )
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and run a subcommand. Side effects: those of the subcommand."""
    p = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("p0", help="isolation from call metadata")
    a.add_argument("--external", help="external-datasets root (default REAP_EXTERNAL_DATA)")
    a.add_argument(
        "--out",
        help="output folder (default results/corporate_presidential/call_pilot/p0_registry)",
    )
    b = sub.add_parser("sample", help="draw the pilot samples after the reserve unit is chosen")
    b.add_argument("--option", choices=("company", "event"), required=True)
    b.add_argument("--seed", type=int, required=True)
    b.add_argument(
        "--stage3-per-stratum", type=int, help="also draw a third stage of this many per stratum"
    )
    c = sub.add_parser("pl-sets", help="step PL version 0: passage sets and author reference")
    c.add_argument("--external", help="external-datasets root (default REAP_EXTERNAL_DATA)")
    sub.add_parser("author-sheet", help="write the author-reference labelling sheet")
    e = sub.add_parser("claude-packets", help="write the blind Claude packets")
    e.add_argument("--base", default=".", help="parent folder of the packet folders")
    d = sub.add_parser("pl-runs", help="blind GPT runs of step PL, sealed")
    d.add_argument("--workers", type=int, default=4)
    f = sub.add_parser("prep-packet", help="profile the REAP input and write the review packet")
    f.add_argument("--external", help="external-datasets root (default REAP_EXTERNAL_DATA)")
    f.add_argument("--base", default=".", help="parent folder of the Claude packet")
    h = sub.add_parser("prep-embed", help="embed the REAP input with each encoder setup")
    h.add_argument("--external", help="external-datasets root (default REAP_EXTERNAL_DATA)")
    h.add_argument("--encoders", help="comma-separated setup keys (default: all)")
    h.add_argument("--batch-size", type=int, default=8, help="batch size of local encoders")
    rsum = sub.add_parser("reap-summary", help="summarize a REAP run for the report")
    rsum.add_argument("--run", choices=("smoke", "full"), required=True)
    fk = sub.add_parser("reap-fixed-k", help="between-set agreement of REAP runs at fixed K")
    fk.add_argument("--run", choices=("smoke", "full"), required=True)
    mk = sub.add_parser("marker-check", help="what notes left by cleaning v1 do to the embeddings")
    mk.add_argument("--version", default="2026-11-20", help="snapshot version (row file)")
    mk.add_argument("--k", type=int, default=10, help="neighbours per passage")
    fe = sub.add_parser("frozen-eda", help="exploratory analysis of a frozen REAP sample")
    fe.add_argument("--version", default="2026-11-20", help="snapshot version (row file)")
    fe.add_argument("--k", type=int, default=10, help="neighbours per passage")
    fz = sub.add_parser("frozen-input", help="freeze the REAP input, embed it, write snapshots")
    fz.add_argument(
        "--full-size", type=int, default=0, help="passages in the full sample (0: smoke only)"
    )
    fz.add_argument("--batch-size", type=int, default=16, help="batch size of the local encoder")
    fz.add_argument("--build", choices=sorted(INPUT_BUILDS), default="v1", help="input build")
    ip = sub.add_parser("input-pool", help="build the passage pool of the frozen REAP input")
    ip.add_argument("--white-house-root", required=True, help="folder holding <year>/whitehouse/")
    ip.add_argument("--build", choices=sorted(INPUT_BUILDS), default="v1", help="input build")
    rv = sub.add_parser("relevance", help="GPT relevance filter of the pool")
    rv.add_argument("--stage", choices=("pilot", "full"), required=True)
    rv.add_argument("--workers", type=int, default=8)
    rv.add_argument("--resume", action="store_true", help="label only passages still unlabelled")
    rv.add_argument("--build", choices=sorted(INPUT_BUILDS), default="v1", help="input build")
    q = sub.add_parser("p1-parse", help="parse and check the 100 companies' calls")
    q.add_argument("--external", help="external-datasets root (default REAP_EXTERNAL_DATA)")
    r = sub.add_parser("report", help="rebuild the running visual report")
    r.add_argument("--run", default="pilot", help="exploration run to show")
    y = sub.add_parser("embed-eda", help="exploratory analysis of an exploration run")
    y.add_argument("--run", required=True, help="exploration run name")
    y.add_argument("--k", type=int, default=10, help="neighbours per passage")
    x = sub.add_parser("embed-explore", help="nearest neighbours across datasets and encoders")
    x.add_argument("--external", help="external-datasets root (default REAP_EXTERNAL_DATA)")
    x.add_argument("--run", required=True, help="run name, e.g. smoke or pilot")
    x.add_argument("--per-dataset", type=int, required=True, help="passages per dataset")
    x.add_argument("--k", type=int, default=10, help="neighbours per passage")
    g = sub.add_parser("prep-runs", help="GPT passes of the preprocessing review")
    g.add_argument("--stage", choices=("analysts", "adversarial", "confirm"), required=True)
    g.add_argument("--base", default=".", help="parent folder of the Claude packet")
    g.add_argument("--without-claude", action="store_true", help="go on without the Claude review")
    g.add_argument("--converged", help="the converged candidate list (confirm stage)")
    args = p.parse_args(argv)
    commands = {
        "p0": run_p0,
        "sample": run_sample,
        "pl-sets": run_pl_sets,
        "author-sheet": run_author_sheet,
        "pl-runs": run_pl_runs,
        "claude-packets": run_claude_packets,
        "prep-packet": run_prep_packet,
        "prep-embed": run_prep_embed,
        "embed-explore": run_embed_explore,
        "embed-eda": run_embed_eda,
        "report": run_report,
        "p1-parse": run_p1_parse,
        "input-pool": run_input_pool,
        "frozen-input": run_frozen_input,
        "frozen-eda": run_frozen_eda,
        "reap-summary": run_reap_summary,
        "marker-check": run_marker_check,
        "reap-fixed-k": run_reap_fixed_k,
        "relevance": run_relevance,
        "prep-runs": run_prep_runs,
    }
    return commands[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
