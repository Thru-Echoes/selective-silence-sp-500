"""Names companies use for sustainability reports, and whether the collection searched for them.

Two steps:

- ``ask``: one independent OpenAI pass, with web search, that lists the names
  US and global companies have given their sustainability, ESG, environmental
  and related reports since 2012. The prompt says nothing about how the
  collection searched, so the list does not echo it. Writes
  ``report_collection/term_review/gpt_report_terms.json`` (prompt, model,
  answer, token use, cost at listed prices).
- ``compare``: checks each listed name against the collection's search
  instructions (first search and retry), the page-scan rule that keeps report
  links on a company's report page, the rule that drops non-report links, and
  the links actually collected (accepted reports and all candidate links,
  matched on the link's file name and title). Writes
  ``term_review/term_coverage_<sample>.csv`` and ``term_coverage_<sample>.json``.

Exports: ``ANSWER_SCHEMA``, ``get_terms_prompt``, ``get_tokens``,
``get_distinct_tokens``, ``get_variants``, ``get_prompt_coverage``, ``get_link_words``,
``get_term_in_link``, ``main``.
Side effects of ``main``: ``ask`` calls the OpenAI API (key from ``.env``);
both steps read records and write the files above.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent))

from report_collection.discover import (  # noqa: E402
    NOT_REPORT_WORDS,
    REPORT_WORDS,
    get_discovery_prompt,
    get_retry_prompt,
)
from report_collection.guards import get_cost_usd  # noqa: E402
from report_collection.store import RECORDS, read_jsonl  # noqa: E402
from review_report_collection import get_name_family  # noqa: E402

OUT = RECORDS / "term_review"
KINDS = [
    "main_report_name",
    "environment_or_climate_report",
    "framework_or_regulatory_disclosure",
    "data_supplement_or_index",
    "summary_or_web_format",
    "social_or_governance_report",
    "other",
]
ANSWER_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["terms", "naming_trends", "search_advice"],
    "properties": {
        "terms": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "term",
                    "kind",
                    "years_in_use",
                    "still_common",
                    "example_companies",
                    "notes",
                ],
                "properties": {
                    "term": {"type": "string"},
                    "kind": {"type": "string", "enum": KINDS},
                    "years_in_use": {"type": "string"},
                    "still_common": {"type": "boolean"},
                    "example_companies": {"type": "string"},
                    "notes": {"type": "string"},
                },
            },
        },
        "naming_trends": {"type": "string"},
        "search_advice": {"type": "string"},
    },
}
MAIN_KINDS = ("main_report_name", "environment_or_climate_report")
# Word stems the first search and the retry named for report kinds.
SEARCHED_STEMS = ("sustainab", "esg", "responsib", "impact", "climate", "citizenship", "csr")
GENERIC = {
    "report",
    "reports",
    "reporting",
    "corporate",
    "annual",
    "the",
    "and",
    "of",
    "our",
    "a",
    "on",
    "for",
    "company",
    "global",
}


def get_terms_prompt() -> str:
    """The independent instruction for the names pass. Pure."""
    return (
        "List, as completely as you can, the names that large US-listed and global companies "
        "have given to their sustainability, ESG, corporate responsibility, environmental, "
        "climate and related public reports from 2012 to today. Include the main annual report "
        "names (for example the words in the title), environment- and climate-specific reports, "
        "reports driven by frameworks or regulation (for example TCFD, CDP, SASB, GRI, ISSB, "
        "CSRD/ESRS, transition plans), data supplements and indexes, summary or web-only "
        "formats, and adjacent social or governance reports that sometimes replace or sit "
        "beside the main report. Say when each name was in use, whether it is still common, "
        "and give example companies where you know them. Search the web to check names and "
        "recent changes, including renamings since 2023. Then describe how naming changed over "
        "the period and give advice on search phrases that would find each company's reports "
        "for every year, including older years."
    )


def get_tokens(text: str) -> list[str]:
    """Lower-case word tokens (letters and digits; '&' kept as 'and'). Pure."""
    return re.findall(r"[a-z0-9]+", text.lower().replace("&", " and "))


def get_distinct_tokens(term: str) -> list[str]:
    """Tokens of a name without generic words such as 'report' or 'corporate'. Pure."""
    return [t for t in get_tokens(term) if t not in GENERIC]


def get_variants(term: str) -> list[str]:
    """Spellings in a name group written as 'A / B / C', without bracketed notes. Pure."""
    parts = [re.sub(r"\([^)]*\)", "", x).strip() for x in term.split("/")]
    return [x for x in parts if x]


def get_prompt_coverage(term: str, prompt: str) -> str:
    """'all', 'some' or 'none' of a name's distinct tokens appear in a prompt. Pure."""
    words = set(get_tokens(prompt))
    need = get_distinct_tokens(term) or get_tokens(term)
    hits = sum(1 for t in need if t in words)
    return "all" if hits == len(need) else "some" if hits else "none"


def get_link_words(url: str, title: str = "") -> set[str]:
    """Words of a link's file name and its title, split at separators and case changes. Pure."""
    stem = unquote(Path(urlparse(url.split("id_/")[-1]).path).stem)
    stem = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", stem)
    return set(get_tokens(stem + " " + title))


def get_term_in_link(term: str, words: set[str]) -> bool:
    """Whether every distinct token of a name is among a link's words. Pure."""
    need = get_distinct_tokens(term) or get_tokens(term)
    return bool(need) and all(t in words for t in need)


def _ask(model: str) -> int:
    from run_label_exploration import get_openai_client

    repo = Path(__file__).resolve().parents[1]
    client = get_openai_client(repo)
    prompt = get_terms_prompt()
    t0 = time.time()
    r = client.responses.create(
        model=model,
        tools=[{"type": "web_search"}],
        input=prompt,
        text={
            "format": {
                "type": "json_schema",
                "name": "report_terms",
                "schema": ANSWER_SCHEMA,
                "strict": True,
            }
        },
    )
    usage = {
        "input_tokens": r.usage.input_tokens,
        "output_tokens": r.usage.output_tokens,
        "web_search_calls": sum(1 for o in r.output if o.type == "web_search_call"),
    }
    record = {
        "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": model,
        "prompt": prompt,
        "seconds": round(time.time() - t0, 1),
        "usage": usage,
        "token_cost_usd": round(get_cost_usd([{"model": model, **usage}]), 4),
        "answer": json.loads(r.output_text),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "gpt_report_terms.json").write_text(json.dumps(record, indent=1) + "\n", "utf-8")
    print(f"{len(record['answer']['terms'])} terms; {usage}; {record['token_cost_usd']} USD")
    return 0


def _compare(sample: str) -> int:
    path = OUT / "gpt_report_terms.json"
    if not path.is_file():
        raise SystemExit("run the ask step first")
    terms = json.loads(path.read_text("utf-8"))["answer"]["terms"]
    ids = {r["company_id"] for r in csv.DictReader((RECORDS / f"sample_{sample}.csv").open())}
    discovery = get_discovery_prompt("NAME", "TICKER", 2015, 2025)
    retry = get_retry_prompt("NAME", "TICKER", [2015], [])
    latest: dict[tuple[str, str], dict[str, Any]] = {}
    for v in read_jsonl(RECORDS / "verifications.jsonl"):
        if v["company_id"] in ids:
            latest[(v["sha256"], v["company_id"])] = v
    acc_links = [(v["company_id"], v["source_url"]) for v in latest.values() if v["accepted"]]
    cand = [
        (c["company_id"], c["url"], c.get("title") or "")
        for c in read_jsonl(RECORDS / "candidates.jsonl")
        if c["company_id"] in ids and c["kind"] == "pdf"
    ]
    acc_words = [(cid, get_link_words(u)) for cid, u in acc_links]
    cand_words = [(cid, get_link_words(u, t)) for cid, u, t in cand]
    rows = []
    for gi, t in enumerate(terms):
        for variant in get_variants(t["term"]):
            acc_cos = {cid for cid, w in acc_words if get_term_in_link(variant, w)}
            cand_cos = {cid for cid, w in cand_words if get_term_in_link(variant, w)}
            rows.append(
                {
                    "group": gi + 1,
                    "name": variant,
                    "kind": t["kind"],
                    "years_in_use": t["years_in_use"],
                    "still_common": t["still_common"],
                    "distinct_words": " ".join(get_distinct_tokens(variant)),
                    "in_first_search": get_prompt_coverage(variant, discovery),
                    "in_retry_search": get_prompt_coverage(variant, retry),
                    "kept_by_page_scan_rule": bool(REPORT_WORDS.search(variant)),
                    "dropped_as_non_report": bool(NOT_REPORT_WORDS.search(variant)),
                    "companies_with_accepted_link_named_so": len(acc_cos),
                    "companies_with_any_link_named_so": len(cand_cos),
                    "example_companies": t["example_companies"],
                }
            )
    groups: dict[int, list[dict[str, Any]]] = {}
    for r in rows:
        groups.setdefault(r["group"], []).append(r)

    def named(rs: list[dict[str, Any]]) -> bool:
        return any("all" in (r["in_first_search"], r["in_retry_search"]) for r in rs)

    def found(rs: list[dict[str, Any]]) -> bool:
        return any(r["companies_with_any_link_named_so"] for r in rs)

    label = {g: terms[g - 1]["term"] for g in groups}
    unsearched = [
        (cid, u)
        for cid, u in acc_links
        if not any(w.startswith(SEARCHED_STEMS) for w in get_link_words(u))
    ]
    summary = {
        "status": "exploratory data review; not a paper result",
        "sample": sample,
        "name_groups": len(groups),
        "names": len(rows),
        "groups_by_kind": dict(Counter(terms[g - 1]["kind"] for g in groups)),
        "names_fully_named_in_first_search": sum(r["in_first_search"] == "all" for r in rows),
        "names_fully_named_in_retry_search": sum(r["in_retry_search"] == "all" for r in rows),
        "names_kept_by_page_scan_rule": sum(r["kept_by_page_scan_rule"] for r in rows),
        "names_dropped_as_non_report": [r["name"] for r in rows if r["dropped_as_non_report"]],
        "groups_named_in_a_search": sum(named(rs) for rs in groups.values()),
        "groups_not_named_but_found_in_collected_links": [
            label[g] for g, rs in groups.items() if not named(rs) and found(rs)
        ],
        "groups_not_named_and_not_found": [
            label[g] for g, rs in groups.items() if not named(rs) and not found(rs)
        ],
        "main_report_spellings_missed_by_page_scan_rule": [
            r["name"] for r in rows if r["kind"] in MAIN_KINDS and not r["kept_by_page_scan_rule"]
        ],
        "accepted_reports": len(acc_links),
        "accepted_reports_whose_link_has_no_searched_word": len(unsearched),
        "searched_words": list(SEARCHED_STEMS),
        "top_link_names_without_a_searched_word": dict(
            Counter(get_name_family(u) for _, u in unsearched).most_common(25)
        ),
        "matching_note": (
            "each name group is split into its spellings; a spelling counts as named when "
            "all its distinct words (generic words such as 'report', 'corporate' and "
            "'global' removed) appear in the search instruction, and as found when they "
            "all appear in a collected link's file name or title"
        ),
    }
    with (OUT / f"term_coverage_{sample}.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (OUT / f"term_coverage_{sample}.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))
    return 0


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description="Report names: ask, then compare.")
    sub = ap.add_subparsers(dest="command", required=True)
    a = sub.add_parser("ask")
    a.add_argument("--model", default="gpt-6.2-sol")
    c = sub.add_parser("compare")
    c.add_argument("--sample", required=True)
    args = ap.parse_args(argv)
    return _ask(args.model) if args.command == "ask" else _compare(args.sample)


if __name__ == "__main__":
    raise SystemExit(main())
