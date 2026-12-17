# ruff: noqa: E501  (HTML template)
"""A running visual report of the call pilot's exploratory results: tables and figures.

Built only from committed result files (each read with its record checked),
so it can be rebuilt at any time and every number in it traces to a file.
Figures are linked by relative path from the report folder. The report
holds no passage text: only counts, shares, labels and over-represented
single words.

Exports: ``get_headlines``, ``get_report_html``.
"""

from __future__ import annotations

import html
from typing import Any


def _table(head: list[str], rows: list[list[Any]]) -> str:
    th = "".join(f"<th>{html.escape(str(h))}</th>" for h in head)
    body = "".join(
        "<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in r) + "</tr>" for r in rows
    )
    return f"<table><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table>"


def _pct(x: float) -> str:
    return f"{100 * x:.0f}%"


def get_headlines(explore: dict, eda: dict) -> list[tuple[str, str]]:
    """Headline findings of the exploration, each as (label, plain sentence). Pure.

    Every item has the same shape: a short label naming the finding first,
    then one sentence with the range across encoders and the chance level.
    """
    nb = list(explore["neighbors"].values())
    t0 = nb[0]

    def rng(values: list[float]) -> str:
        return f"{_pct(min(values))} to {_pct(max(values))}"

    pres = rng([t["by_source"]["presidential"]["observed"]["presidential"] for t in nb])
    pres_chance = _pct(t0["by_source"]["presidential"]["expected"]["presidential"])
    company = rng([t["calls_same_company"]["observed"] for t in nb])
    company_chance = _pct(t0["calls_same_company"]["baseline"])
    other = rng([t["calls_same_company_other_dataset"] for t in nb])
    term = rng([t["presidential_same_term"]["observed"] for t in nb])
    term_chance = _pct(t0["presidential_same_term"]["baseline"])
    kf = eda["keyword_families"]["by_dataset"]
    wh, calls = kf["white_house"], kf["sp500_call_turns"]
    return [
        (
            "Sources separate",
            f"{pres} of a presidential passage's nearest neighbours are presidential "
            f"(chance {pres_chance}), with every encoder.",
        ),
        (
            "Companies cluster",
            f"{company} of a call passage's nearest neighbours come from the same company "
            f"(chance {company_chance}).",
        ),
        (
            "Providers mix",
            f"{other} of a call passage's neighbours are the same company in another transcript "
            "dataset, so the provider is not what groups calls.",
        ),
        (
            "Presidents differ",
            f"{term} of a presidential passage's neighbours come from the same president's term "
            f"(chance {term_chance}).",
        ),
        (
            "Vocabularies differ",
            f"'Climate' appears in {_pct(wh['climate'])} of presidential passages and "
            f"{_pct(calls['climate'])} of call passages; 'energy' in {_pct(wh['energy'])} and "
            f"{_pct(calls['energy'])}.",
        ),
    ]


def _pipeline_table(pipeline: list[dict]) -> str:
    return "<h2>Where the overnight pipeline stands</h2>" + _table(
        ["step", "status", "result", "record commit"],
        [[p["step"], p["status"], p["result"], p["commit"]] for p in pipeline],
    )


def get_report_html(
    explore: dict,
    eda: dict,
    candidates: dict,
    figures: dict[str, str],
    pipeline: list[dict] | None = None,
    extra_sections: list[str] | None = None,
) -> str:
    """The report page. Pure.

    Inputs: the exploration run's ``neighbors.json``, the analysis run's
    ``eda.json``, the candidate-input ``diagnostics.json``, figure captions
    keyed by relative path, the pipeline status rows (step, status, result,
    commit), and further HTML sections (built by the caller from committed
    results) placed after the headlines. Output: one HTML document.
    """
    heads = "".join(
        f"<li><b>{html.escape(a)}:</b> {html.escape(b)}</li>"
        for a, b in get_headlines(explore, eda)
    )
    sections = [
        f'<h2>Headlines (exploration, about 580 passages, three encoders)</h2><ul class="heads">{heads}</ul>'
    ]
    if pipeline:
        sections.append(_pipeline_table(pipeline))
    sections += extra_sections or []
    sections.append("<h2>Details of the exploration</h2>")
    enc = list(explore["neighbors"])
    rows = []
    for label, get in (
        (
            "Presidential passages: neighbours presidential",
            lambda t: t["by_source"]["presidential"]["observed"]["presidential"],
        ),
        (
            "Report passages: neighbours from reports",
            lambda t: t["by_source"]["report"]["observed"]["report"],
        ),
        (
            "Call passages: neighbours from calls",
            lambda t: t["by_source"]["call"]["observed"]["call"],
        ),
        (
            "Call passages: neighbours from the same company",
            lambda t: t["calls_same_company"]["observed"],
        ),
        ("… same company, another call dataset", lambda t: t["calls_same_company_other_dataset"]),
        ("Presidential passages: same term", lambda t: t["presidential_same_term"]["observed"]),
        (
            "Turn-level calls: same call section",
            lambda t: t["turn_dataset_same_section"]["observed"],
        ),
    ):
        rows.append([label] + [_pct(get(explore["neighbors"][e])) for e in enc])
    t0 = explore["neighbors"][enc[0]]
    chance = [
        _pct(t0["by_source"]["presidential"]["expected"]["presidential"]),
        _pct(t0["by_source"]["report"]["expected"]["report"]),
        _pct(t0["by_source"]["call"]["expected"]["call"]),
        _pct(t0["calls_same_company"]["baseline"]),
        "",
        _pct(t0["presidential_same_term"]["baseline"]),
        _pct(t0["turn_dataset_same_section"]["baseline"]),
    ]
    rows = [r + [c] for r, c in zip(rows, chance)]
    sample = ", ".join(f"{k} {v}" for k, v in explore["passages_by_dataset"].items())
    sections.append(
        "<h2>1. Where do a passage's nearest neighbours come from?</h2>"
        f"<p>Sample: {html.escape(sample)}. {explore['k']} nearest neighbours by cosine; passages of the same document or call event are never neighbours.</p>"
        + _table(["Share of the 10 nearest neighbours", *enc, "chance"], rows)
    )
    ds = ["white_house", "sp500_call_turns", "sp500_transcripts", "fool_transcripts", "reports"]
    for e in enc:
        bd = explore["neighbors"][e]["by_dataset"]
        mrows = [
            [a] + [f"{_pct(bd[a]['observed'][b])} ({_pct(bd[a]['expected'][b])})" for b in ds]
            for a in ds
            if a in bd
        ]
        sections.append(
            f"<h3>{html.escape(e)}: neighbours by dataset, observed (chance)</h3>"
            + _table(["passage from", *ds], mrows)
        )
    for path, caption in figures.items():
        sections.append(
            f'<figure><img src="{html.escape(path)}" alt="{html.escape(caption)}"><figcaption>{html.escape(caption)}</figcaption></figure>'
        )
    kf = eda["keyword_families"]["by_dataset"]
    fams = sorted(next(iter(kf.values())), key=lambda f: -max(v[f] for v in kf.values()))[:14]
    sections.append(
        "<h2>2. Which keyword families each dataset matches</h2><p>Share of passages matching each family (a passage can match several).</p>"
        + _table(["family", *kf], [[f] + [_pct(kf[d][f]) for d in kf] for f in fams])
    )
    crow = []
    for e, v in eda["encoders"].items():
        for variant in ("raw", "centered_by_source"):
            x = v[variant]
            crow.append(
                [
                    e,
                    variant,
                    _pct(x["same_source"]["observed"]),
                    _pct(x["same_company_calls"]["observed"]),
                    _pct(x["cross_source_neighbours_sharing_a_keyword_family"]),
                    _pct(x["same_source_neighbours_sharing_a_keyword_family"]),
                ]
            )
    sections.append(
        "<h2>3. Is the separation of sources a constant offset?</h2><p>Each source's mean vector subtracted. If the sources differed only by an offset, cross-source neighbours would then share keyword families as often as same-source ones.</p>"
        + _table(
            [
                "encoder",
                "embeddings",
                "same source",
                "calls: same company",
                "cross-source pairs sharing a family",
                "same-source pairs sharing a family",
            ],
            crow,
        )
    )
    for e, v in eda["encoders"].items():
        km = v["kmeans"]
        krows = [
            [
                c["cluster"],
                c["n"],
                ", ".join(f"{k} {_pct(s)}" for k, s in list(c["dataset"].items())[:3]),
                ", ".join(f"{k or '(none)'} {_pct(s)}" for k, s in c["company_top"].items()),
                ", ".join(c["distinctive_words"][:8]),
            ]
            for c in km["clusters"]
        ]
        sections.append(
            f"<h3>{html.escape(e)}: k-means clusters (K={km['k']} by silhouette, best {max(km['silhouette_by_k'].values()):.3f})</h3>"
            + _table(
                ["cluster", "n", "datasets", "top companies", "most over-represented words"], krows
            )
        )
    cd = candidates["diagnostics"]
    rows = [
        [
            e,
            _pct(cd[e]["all"]["same_source"]["observed"]),
            _pct(cd[e]["call"]["same_company"]["observed"]),
            _pct(cd[e]["call"]["same_section"]["observed"]),
            _pct(cd[e]["presidential"]["same_source_and_term"]["observed"]),
        ]
        for e in cd
    ]
    sections.append(
        f"<h2>4. The candidate REAP input (all {candidates['note'].split(' ')[0]} passages)</h2>"
        + _table(
            [
                "encoder",
                "same source",
                "calls: same company",
                "calls: same section",
                "presidential: same term",
            ],
            rows,
        )
        + f"<p>Neighbour-set overlap between encoders (Jaccard): {html.escape(str(candidates['neighbor_overlap']))}.</p>"
    )
    return _TEMPLATE.replace("__BODY__", "\n".join(sections))


_TEMPLATE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Call pilot exploration</title>
<style>
:root{--bg:#fbfaf7;--fg:#1d1d1b;--muted:#6b6a65;--line:#dedbd2;--card:#fff;--accent:#2f5d50;--up:#2c6e3f;--down:#a33a2a}
@media (prefers-color-scheme: dark){:root{--bg:#171716;--fg:#ecebe6;--muted:#a3a19a;--line:#33322f;--card:#201f1d;--accent:#8cc2b0;--up:#7fc495;--down:#f0907f}}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}
main{max-width:1100px;margin:0 auto;padding:16px}ul.heads{font-size:16px;line-height:1.6}ul.heads li{margin:4px 0}h1{font-size:22px}h2{margin-top:32px;border-bottom:1px solid var(--line);padding-bottom:4px}
table{border-collapse:collapse;width:100%;margin:8px 0 16px;background:var(--card);font-size:13.5px;display:block;overflow-x:auto}
th,td{border:1px solid var(--line);padding:4px 8px;text-align:left;vertical-align:top}th{background:var(--bg)}
figure{margin:16px 0}img{max-width:100%;border:1px solid var(--line);background:#fff}figcaption{color:var(--muted);font-size:13px}
.note{color:var(--muted)}li.up b{color:var(--up)}li.down b{color:var(--down)}
</style></head><body><main>
<h1>Call pilot: exploratory results</h1>
<p class="note">EXPLORATORY, not citable. Built by <code>scripts/run_call_pilot.py report</code> from committed result files; no passage text.</p>
__BODY__
</main></body></html>
"""
