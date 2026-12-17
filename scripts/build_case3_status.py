"""Build the status page of the case-3 work. EXPLORATORY.

The page shows only what is current: what is running, the decisions that wait for the researcher,
the main findings, the map on the extended company set, and the counts. Numbers in tables and
charts are read from the committed result files under results/corporate_presidential/case3_rebuild/;
the hand-kept notes (what is running, open decisions, findings in words, steps, files for the
chapter, decisions taken) are in docs/status/case3_rebuild_content.json. The page holds no passage
text. Run it again whenever a result or a decision changes; remove a note when it stops being true.

Usage: python scripts/build_case3_status.py
"""

from __future__ import annotations

import csv
import html
import json
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
RES = REPO / "results/corporate_presidential/case3_rebuild"
OUT = REPO / "docs/status/case3_rebuild_status.html"
MAP = "extended_centred"
SOURCE_NAMES = {"pres_speech": "Presidential speech", "pres_written": "Presidential written", "calls_prepared": "Calls: prepared remarks",
                "calls_answers": "Calls: answers", "calls_questions": "Calls: analyst questions", "reports": "Reports"}
TERM_ORDER = ("obama", "trump_1", "biden", "trump_2")
TERM_NAMES = {"obama": "Obama, second term", "trump_1": "Trump, first term", "biden": "Biden", "trump_2": "Trump, second term so far"}
TERM_SHORT = {"obama": "Obama", "trump_1": "Trump I", "biden": "Biden", "trump_2": "Trump II"}
CHART_SERIES = (("pres_speech", "Presidential speech"), ("calls_prepared", "Calls: prepared remarks"), ("calls_answers", "Calls: answers"),
                ("calls_questions", "Calls: analyst questions"))
ENV = REPO / "results/corporate_presidential/env_coding"
ENV_TRANCHE = "floor"
ENV_PARTS = (("calls", "Earnings calls"), ("pres_speech", "Presidential speech"), ("pres_written", "Presidential written"),
             ("reports", "Company reports"))
ENV_SUBTOPICS = (("sub_climate", "Climate"), ("sub_air", "Air"), ("sub_water", "Water"), ("sub_waste_toxics_cleanup", "Waste, toxics, cleanup"),
                 ("sub_land_nature", "Land and nature"), ("sub_environmental_justice", "Environmental justice"),
                 ("sub_regulation_compliance", "Regulation and compliance"), ("sub_sustainability_esg", "Sustainability and ESG"))
ENV_MAPS = (("env_centred", "Environmental and energy statements"), ("env_only_centred", "Environmental statements only"))
MIN_DOCS_YEAR = 20  # a year is drawn for a source only when its estimate rests on at least this many documents
FINER = (("two_level", "Two-level k-means: split cutoff silhouette 0.5, smallest cluster 2%"),
         ("two_level_bar_0.4", "Two-level k-means: split cutoff silhouette 0.4, smallest cluster 2%"),
         ("two_level_bar_0.3", "Two-level k-means: split cutoff silhouette 0.3, smallest cluster 2%"),
         ("two_level_bar_0.3_small", "Two-level k-means: split cutoff silhouette 0.3, smallest cluster 1%"),
         ("islands", "HDBSCAN: smallest cluster 2%"), ("islands_1pct", "HDBSCAN: smallest cluster 1%"),
         ("islands_0.5pct", "HDBSCAN: smallest cluster 0.5%"))


def get_json(path: Path) -> Any:
    """A committed JSON file. Reads a file."""
    return json.loads(path.read_text())


def n(value: float) -> str:
    """A count with thousands separators. Pure."""
    return f"{int(round(value)):,}"


def e(text: Any) -> str:
    """HTML-escaped text. Pure."""
    return html.escape(str(text))


def pct(a: float, b: float) -> str:
    """a as a share of b, in whole percent; empty when b is zero. Pure."""
    return f"{100 * a / b:.0f}%" if b else ""


def get_table(heads: list[str], rows: list[list[str]], text_columns: int = 1, first_min: int = 0) -> str:
    """An HTML table inside a scroll container. Pure.

    ``rows`` hold ready HTML cells. The first ``text_columns`` columns hold text and are aligned
    left; the others hold numbers and are aligned right. ``first_min`` is a least width in pixels
    for the first column, for tables whose first column holds a phrase.
    """
    def attr(i: int) -> str:
        style = f' style="min-width:{first_min}px"' if (i == 0 and first_min) else ""
        return style if i < text_columns else ' class="num"'

    th = "".join(f"<th{attr(i)}>{e(h)}</th>" for i, h in enumerate(heads))
    body = "".join("<tr>" + "".join(f"<td{attr(i)}>{c}</td>" for i, c in enumerate(r)) + "</tr>" for r in rows)
    return f'<div class="scroll"><table><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table></div>'


def get_line_chart(labels: list[str], series: list[tuple[str, list[float | None]]], marks: dict[float, str], label_every: int,
                   aria: str, radius: float = 4.0) -> str:
    """A line chart as inline SVG: one line per series over ``labels``, values in percent. Pure.

    One axis; each line has a legend entry (given by the caller) and a label at its end; every
    point carries its value as a hover title. ``marks`` maps a position between labels (an index,
    possibly fractional) to the name written there, for changes of administration. A missing value
    breaks the line.
    """
    w, h, left, right, top, bottom = 760, 300, 40, 176, 22, 28
    highest = max(v for _, values in series for v in values if v is not None)
    top_value = 10.0 * (int(highest // 10) + 1)

    def x(index: float) -> float:
        return left + index / max(len(labels) - 1, 1) * (w - left - right)

    def y(value: float) -> float:
        return top + (1 - value / top_value) * (h - top - bottom)

    parts = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{e(aria)}" style="width:100%;height:auto;display:block">']
    for tick in range(0, int(top_value) + 1, 10):
        parts.append(f'<line x1="{left}" x2="{w - right}" y1="{y(tick):.1f}" y2="{y(tick):.1f}" stroke="var(--line)" stroke-width="1"/>'
                     f'<text x="{left - 6}" y="{y(tick) + 4:.1f}" text-anchor="end" font-size="11" fill="var(--ink2)">{tick}%</text>')
    for k, label in enumerate(labels):
        if k % label_every == 0:
            parts.append(f'<text x="{x(k):.1f}" y="{h - 8}" text-anchor="middle" font-size="11" fill="var(--ink2)">{e(label)}</text>')
    for position, name in marks.items():
        if position > 0:
            parts.append(f'<line x1="{x(position):.1f}" x2="{x(position):.1f}" y1="{top - 8}" y2="{h - bottom}" stroke="var(--ink2)" '
                         'stroke-width="1" stroke-dasharray="3 4" opacity="0.6"/>')
        parts.append(f'<text x="{x(max(position, 0)) + 4:.1f}" y="{top - 8}" font-size="11" fill="var(--ink2)">{e(name)}</text>')
    ends = []
    for i, (name, values) in enumerate(series):
        path, pen = [], "M"
        for k, value in enumerate(values):
            if value is None:
                pen = "M"
                continue
            path.append(f"{pen}{x(k):.1f},{y(value):.1f}")
            pen = "L"
        parts.append(f'<path d="{" ".join(path)}" fill="none" stroke="var(--s{i + 1})" stroke-width="2" stroke-linejoin="round"/>')
        parts += [f'<circle cx="{x(k):.1f}" cy="{y(value):.1f}" r="{radius}" fill="var(--s{i + 1})" stroke="var(--surface)" stroke-width="{radius / 2}">'
                  f'<title>{e(name)}, {e(labels[k])}: {value:.1f}%</title></circle>' for k, value in enumerate(values) if value is not None]
        last = next(v for v in reversed(values) if v is not None)
        ends.append([y(last), i, name])
    ends.sort()
    for k in range(1, len(ends)):  # keep the labels at the line ends at least 14 px apart
        ends[k][0] = max(ends[k][0], ends[k - 1][0] + 14)
    for pos, i, name in ends:
        parts.append(f'<rect x="{w - right + 10}" y="{pos - 5:.1f}" width="10" height="10" rx="2" fill="var(--s{i + 1})"/>'
                     f'<text x="{w - right + 25}" y="{pos + 4:.1f}" font-size="11.5" fill="var(--ink)">{e(name)}</text>')
    return "".join(parts) + "</svg>"


def get_charts(m: dict[str, Any]) -> tuple[str, str]:
    """(chart by quarter, chart by year) with their legends, as HTML. Pure."""
    rows = {(r["source"], r["period_kind"], r["period"]): r for r in m["rows"]}
    quarters = {(q["kind"], q["quarter"]): q for q in m["quarters"]}
    labels = sorted({k[1] for k in quarters if k[0] == "calls"})
    series = [(name, [100 * quarters[(kind, x)]["with_climate"] / quarters[(kind, x)]["documents"] if (kind, x) in quarters else None for x in labels])
              for kind, name in (("pres_speech", "Presidential speech"), ("calls", "Company calls, any part"))]
    starts = ((int(labels[0][:4]), "Obama"), (2017, "Trump"), (2021, "Biden"), (2025, "Trump"))
    by_quarter = get_line_chart(labels, series, {labels.index(f"{y}Q1") - 0.5: name for y, name in starts}, 8,
                                "Share of documents with a climate statement by quarter: presidential speech and company calls", radius=3.0)
    years = sorted({k[2] for k in rows if k[0] == "pres_speech" and k[1] == "year"})
    by_year = get_line_chart(years, [(name, [100 * rows[(src, "year", y)]["share_documents_with_climate"] for y in years]) for src, name in CHART_SERIES],
                             {years.index(str(y)) - 0.5: name for y, name in starts}, 2,
                             "Share of documents with a climate statement by year, four kinds of speech")

    def legend(names: list[str]) -> str:
        return '<div class="legend">' + "".join(f'<span class="key"><i class="seg s{i + 1}"></i>{e(x)}</span>' for i, x in enumerate(names)) + "</div>"

    return (legend([x for x, _ in series]) + f'<figure class="chart">{by_quarter}<figcaption>Share of spoken presidential documents and of company '
            'calls with at least one climate statement, by calendar quarter. Dashed lines mark changes of administration. Calls are thin from '
            'the third quarter of 2025.</figcaption></figure>',
            legend([x for _, x in CHART_SERIES]) + f'<figure class="chart">{by_year}<figcaption>The same by year, with calls split into their three '
            'parts.</figcaption></figure>')


def get_counts(m: dict[str, Any]) -> dict[str, str]:
    """The count tables, as HTML by name. Pure."""
    rows = {(r["source"], r["period_kind"], r["period"]): r for r in m["rows"]}
    calls = {(c["period_kind"], c["period"]): c for c in m["calls"]}
    out = {}
    out["by_source"] = get_table(["Source", *[TERM_SHORT[t] for t in TERM_ORDER]], [
        [e(name)] + [f'{n(rows[(src, "term", t)]["documents_with_climate"])} of {n(rows[(src, "term", t)]["documents"])} '
                     f'({pct(rows[(src, "term", t)]["documents_with_climate"], rows[(src, "term", t)]["documents"])})' for t in TERM_ORDER]
        for src, name in SOURCE_NAMES.items()])
    out["detail"] = get_table(["Source and term", "Passages on subject", "Of which climate", "Climate as a passing mention",
                               "Climate statements that are commitments", "Other environment"], [
        [f"{e(name)}, {e(TERM_SHORT[t])}", n(r["on_subject"]["total"]), n(r["climate"]["total"]),
         "" if r["share_tangential_of_climate"] is None else f'{100 * r["share_tangential_of_climate"]:.0f}%',
         "" if r["share_commitment_of_climate"] is None else f'{100 * r["share_commitment_of_climate"]:.0f}%', n(r["other_environment"]["total"])]
        for src, name in SOURCE_NAMES.items() for t in TERM_ORDER for r in [rows[(src, "term", t)]]])
    out["who"] = get_table(["Term", "Calls", "Climate anywhere", "In the prepared remarks", "In an analyst's question", "Only after the prepared remarks"], [
        [e(TERM_NAMES[t]), n(c["calls"])] + [f'{n(c[k])} ({pct(c[k], c["calls"])})' for k in
                                             ("climate_anywhere", "climate_in_prepared", "climate_in_questions", "climate_only_after_prepared")]
        for t in TERM_ORDER for c in [calls[("term", t)]]])
    sectors = {(x["sector"], x["period"]): x for x in m["sectors"]}
    order = sorted({k[0] for k in sectors}, key=lambda name: -sectors[(name, "biden")]["with_climate"] / sectors[(name, "biden")]["calls"])
    out["sectors"] = get_table(["Sector", *[TERM_SHORT[t] for t in TERM_ORDER]], [
        [e(name)] + [f'{n(sectors[(name, t)]["with_climate"])} of {n(sectors[(name, t)]["calls"])} '
                     f'({pct(sectors[(name, t)]["with_climate"], sectors[(name, t)]["calls"])})' for t in TERM_ORDER] for name in order])
    panel = {x["period"]: x for x in m["panel"] if x["panel"] == "calls in all four terms"}
    out["panel"] = get_table(["Term", "Calls with a climate statement", "Companies with at least one"], [
        [e(TERM_NAMES[t]), f'{n(panel[t]["with_climate"])} of {n(panel[t]["calls"])} ({pct(panel[t]["with_climate"], panel[t]["calls"])})',
         f'{n(panel[t]["companies_with_climate"])} of {n(panel[t]["companies"])}'] for t in TERM_ORDER])
    out["changes"] = get_table(["From one term to the next", "Companies with calls in both", "Share rose", "Share fell", "Unchanged"], [
        [f'{e(TERM_SHORT[c["from_term"]])} to {e(TERM_SHORT[c["to_term"]])}', n(c["companies"]), n(c["rose"]), n(c["fell"]), n(c["unchanged"])]
        for c in m["changes"]])
    phrases = {(q["phrase"], q["kind"], q["period_kind"], q["period"]): q for q in m["phrases"]}

    def cell(phrase: str, kind: str, term: str) -> str:
        q = phrases[(phrase, kind, "term", term)]
        return f'{100 * q["documents_with_phrase"] / q["documents"]:.1f}%'

    out["phrases"] = get_table(["Phrase", *[f"Presidents: {TERM_SHORT[t]}" for t in TERM_ORDER], *[f"Calls: {TERM_SHORT[t]}" for t in TERM_ORDER]], [
        [e(ph)] + [cell(ph, kind, t) for kind in ("pres_speech", "calls") for t in TERM_ORDER] for ph in m["phrase_patterns"]])
    return out


def get_map_parts(name: str = MAP) -> dict[str, str]:
    """One map: its summary sentence, cluster table, finer cuts and placement, as HTML by name.
    Reads the committed files of the map and of its placement."""
    base, place = RES / "speech_map" / name, RES / "placement" / name
    sel, summary = get_json(base / "selection.json"), get_json(place / "placement_summary.json")
    chosen, both = sel["chosen"], sel["two_draws"][0]
    out = {"summary": (
        f'Formed from {n(summary["map_passages"])} passages of speech, with each kind of speech\'s average removed. The search scored '
        f'{sel["settings_scored_draw1"]} settings and chose {chosen["n_components"]} dimensions and {chosen["n_neighbors"]} neighbours. The '
        f'consensus map scores {both["draw1"]:.3f} and {both["draw2"]:.3f} on two sets of seeds, against {sel["single_umap_baseline"]["score"]:.3f} '
        'for the best single run.')}
    with open(place / "clusters_two_level.csv", newline="") as handle:
        clusters = list(csv.DictReader(handle))
    who = {"presidents": "Presidents", "shared": "Shared", "companies": "Companies"}
    out["clusters"] = get_table(
        ["Cluster", "Who", "Passages", *[f"Presidents, {TERM_SHORT[t]}" for t in TERM_ORDER], *[f"Companies, {TERM_SHORT[t]}" for t in TERM_ORDER]],
        [[f'<b>{e(c["cluster"])}</b> {e(", ".join(c["words"].split(", ")[:5]))}', who[c["kind"]], n(int(c["passages"]))]
         + [n(int(c[f"presidential_{t}"])) for t in TERM_ORDER] + [n(int(c[f"company_{t}"])) for t in TERM_ORDER] for c in clusters],
        text_columns=2, first_min=240)
    finer = get_json(base / "finer_clusters.json")["versions"]

    def presidential(v: dict[str, Any]) -> int:
        return sum(1 for d in v["clusters_detail"].values() if d["by_group"].get("pres_speech", 0) >= 0.9 * d["passages"])

    out["finer"] = get_table(["Version", "Clusters", "Of which presidential", "Agreement across seeds", "Passages left unassigned"], [
        [e(name), n(finer[key]["clusters"]), n(presidential(finer[key])), f'{finer[key]["seed_agreement"]:.2f}', pct(finer[key]["unassigned"], 1) or "0%"]
        for key, name in FINER])
    fine = finer["two_level_bar_0.3_small"]["clusters_detail"]
    out["fine_presidents"] = "".join(
        f'<li><b>{e(", ".join(d["words"][:5]))}</b>: ' + ", ".join(f'{TERM_SHORT[t]} {n(d["presidential_by_term"].get(t, 0))}' for t in TERM_ORDER) + "</li>"
        for d in fine.values() if d["by_group"].get("pres_speech", 0) >= 0.9 * d["passages"])
    by = summary["versions"]["two_level"]["by_kind_and_source"]
    keys = {"speech|pres_speech": "Presidential speech", "speech|calls_prepared": "Calls: prepared remarks", "speech|calls_answers": "Calls: answers",
            "speech|calls_questions": "Calls: analyst questions", "written|pres_written": "Presidential written", "written|reports": "Reports"}
    out["placement"] = get_table(["Source", "Out-of-sample passages", "Closer to the reference map than to the background", "Projected into a cluster"], [
        [e(name), n(by[k]["passages"]), f'{n(by[k]["pass_the_background_comparison"])} ({pct(by[k]["pass_the_background_comparison"], by[k]["passages"])})',
         f'{n(by[k]["placed"])} ({pct(by[k]["placed"], by[k]["passages"])})'] if k in by
        else [e(name), "0", "none: the reference map holds every eligible passage", ""] for k, name in keys.items()])
    control = summary["controls_on_the_reporting_half"]
    out["controls"] = (f'{sum(v["pass"] for v in control["unrelated"].values())} of {sum(v["passages"] for v in control["unrelated"].values())} '
                       f'unrelated passages pass, and {sum(v["pass"] for v in control["near_miss"].values())} of '
                       f'{sum(v["passages"] for v in control["near_miss"].values())} passages that match a search word but are off subject')
    return out


def get_env_rows(kind: str) -> list[dict[str, str]]:
    """Rows of one estimate table of the environmental-language tranche ('by_part_term' or
    'by_part_year'). Reads a committed file."""
    with open(ENV / ENV_TRANCHE / "estimates" / f"{kind}.csv", newline="") as handle:
        return list(csv.DictReader(handle))


def get_ci(r: dict[str, str]) -> str:
    """A share with its 95% interval, in percent with one decimal. Pure."""
    return f'{100 * float(r["share"]):.1f} <span class="mini">({100 * float(r["lo95"]):.1f}-{100 * float(r["hi95"]):.1f})</span>'


def get_env_parts() -> dict[str, str]:
    """The environmental-language measure: charts by term and by year, interval tables, label
    occurrences, stance, reader agreement and the sample, as HTML by name. Reads committed files."""
    term = {(r["part"], r["term"], r["measure"]): r for r in get_env_rows("by_part_term")}
    year = {(r["part"], int(r["year"]), r["measure"]): r for r in get_env_rows("by_part_year")}
    years = sorted({y for _, y, _ in year})
    out: dict[str, str] = {}

    def legend() -> str:
        return '<div class="legend">' + "".join(f'<span class="key"><i class="seg s{i + 1}"></i>{e(name)}</span>' for i, (_, name) in enumerate(ENV_PARTS)) + "</div>"

    def by_term(measure: str, title: str) -> str:
        series: list[tuple[str, list[float | None]]] = [(name, [100 * float(term[(p, t, measure)]["share"]) for t in TERM_ORDER]) for p, name in ENV_PARTS]
        chart = get_line_chart([TERM_SHORT[t] for t in TERM_ORDER], series, {}, 1, f"{title} by presidential term and source")
        table = get_table(["Source", *[TERM_SHORT[t] for t in TERM_ORDER]], [[e(name)] + [get_ci(term[(p, t, measure)]) for t in TERM_ORDER] for p, name in ENV_PARTS])
        return f'<h3>{e(title)}</h3>{legend()}<figure class="chart">{chart}</figure>{table}'

    def by_year(measure: str, title: str) -> str:
        def value(p: str, y: int) -> float | None:
            r = year.get((p, y, measure))
            return 100 * float(r["share"]) if r and int(r["documents"]) >= MIN_DOCS_YEAR else None
        series = [(name, [value(p, y) for y in years]) for p, name in ENV_PARTS]
        marks = {0: "Obama", years.index(2017) - 0.5: "Trump", years.index(2021) - 0.5: "Biden", years.index(2025) - 0.5: "Trump"}
        chart = get_line_chart([str(y) for y in years], series, marks, 2, f"{title} by year and source", radius=3.0)
        return f'<h3>{e(title)}</h3>{legend()}<figure class="chart">{chart}<figcaption>Weighted share of passages by calendar year. A year is left out for a source when fewer than {MIN_DOCS_YEAR} documents carry it. Hover a point for its value.</figcaption></figure>'

    out["term_env"] = by_term("environmental", "Environmental statements, share of passages")
    out["term_climate"] = by_term("sub_climate", "Climate statements, share of passages")
    out["term_energy"] = by_term("energy", "Energy statements, share of passages")
    out["year_env"] = by_year("environmental", "Environmental statements by year")
    out["year_climate"] = by_year("sub_climate", "Climate statements by year")
    out["year_energy"] = by_year("energy", "Energy statements by year")
    out["stance"] = get_table(["Source", "Stance", *[TERM_SHORT[t] for t in TERM_ORDER]], [
        [e(name), e(label)] + [get_ci(term[(p, t, m)]) for t in TERM_ORDER]
        for p, name in ENV_PARTS for m, label in (("stance_pro_environmental", "Pro-environmental"), ("stance_anti_environmental", "Anti-environmental"),
                                                  ("stance_non_environmental_framing", "Non-environmental framing"))], text_columns=2)
    out["subtopics"] = "".join(
        f'<details{" open" if p == "pres_speech" else ""}><summary>{e(name)}</summary>'
        + get_table(["Label", *[TERM_SHORT[t] for t in TERM_ORDER]],
                    [[e(label)] + [get_ci(term[(p, t, m)]) for t in TERM_ORDER] for m, label in (("environmental", "Any environmental statement"), *ENV_SUBTOPICS,
                                                                                                ("energy", "Energy"), ("disaster_weather", "Disaster or weather"))])
        + "</details>" for p, name in ENV_PARTS)
    agree = get_json(ENV / "tranche1" / "checks" / "agreement.json")
    pairs = (("terra_vs_sol", "GPT-6.1-terra against GPT-6.2-sol"), ("terra_vs_claude", "GPT-6.1-terra against Claude"), ("claude_vs_sol", "Claude against GPT-6.2-sol"))
    out["agreement"] = get_table(["Readers", "Passages", "Environmental: agreement", "Kappa", "Energy: agreement", "Stance: agreement"], [
        [e(label), n(agree[k]["n"]), f'{agree[k]["environmental_agreement"]:.3f}', f'{agree[k]["environmental_kappa"]:.3f}', f'{agree[k]["energy_agreement"]:.3f}',
         f'{agree[k]["stance_agreement_both_in_scope"]:.3f}'] for k, label in pairs])
    draw = get_json(ENV / ENV_TRANCHE / "runs" / "draw.json")
    docs = {p: max(int(term[(p, t, "environmental")]["documents"]) for t in TERM_ORDER) for p, _ in ENV_PARTS}
    out["sample"] = get_table(["Source", "Passages coded", "Documents, largest term"], [
        [e(name), n(draw["by_part"][p]), n(docs[p])] for p, name in ENV_PARTS] + [["<b>All</b>", f'<b>{n(draw["passages_drawn"])}</b>', ""]])
    return out


def get_env_map_section(name: str, title: str) -> str:
    """One map formed from the environmental-language sample: what has finished, as HTML. Reads
    the committed files of the map, its placement and its review; says what is still running."""
    base, place, review = RES / "speech_map" / name, RES / "placement" / name, RES / "review" / name
    if not (base / "map_summary.json").exists():
        sample = get_json(base / "sample_summary.json")["sample"] if (base / "sample_summary.json").exists() else {}
        size = f"{n(sum(sample.values()))} passages of speech" if sample else "its passages"
        return (f'<h3>{e(title)}</h3><p>Not finished. The parameter search for this map, on {size}, is running or waiting its turn. '
                'Its picture, clusters and placement appear here when they are done.</p>')
    sel, summary = get_json(base / "selection.json"), get_json(base / "map_summary.json")
    chosen, both = sel["chosen"], sel["two_draws"][0]
    parts = [f'<h3>{e(title)}</h3>', f'<p>The search scored {sel["settings_scored_draw1"]} settings and chose {chosen["n_components"]} dimensions, '
             f'{chosen["n_neighbors"]} neighbours and a minimum distance of {chosen["min_dist"]}. The consensus map scores {both["draw1"]:.3f} and '
             f'{both["draw2"]:.3f} on two sets of seeds, against {sel["single_umap_baseline"]["score"]:.3f} for the best single run. '
             f'Two-level k-means (split cutoff silhouette 0.5, smallest cluster 2%) cuts it into '
             f'{get_json(base / "cluster_rules.json")["maps"][name]["two_level"]["clusters"]} clusters. '
             f'The picture is coloured by single-level k-means with K chosen by silhouette and seed agreement, which gives {summary["k"]}'
             f'{", the smallest K allowed (5 to 30)" if summary["k_at_edge"] else ""}.</p>',
             f'<figure><img src="maps/{e(name)}.png" alt="The reference map {e(title)}"><figcaption>The reference map: who speaks, single-level k-means clusters, '
             'subject and presidential term.</figcaption></figure>']
    if (place / "placement_summary.json").exists() and (base / "finer_clusters.json").exists():
        p = get_map_parts(name)
        parts += ["<h4>Ways of cutting the reference map into clusters</h4>", p["finer"], "<h4>Clusters and passages by term</h4>", p["clusters"],
                  "<h4>Projecting the out-of-sample data onto the reference map</h4>", p["placement"], f'<p class="mini">Controls on the reporting half: {p["controls"]}.</p>']
    held_path = RES / "head" / name / "heldout.json"
    if held_path.exists():
        held = get_json(held_path)
        k2, kf = held["clusters"]["two_level"], held["clusters"]["fine"]
        parts += ["<h4>Projection head against the neighbour rule (held-out check)</h4>", get_table(
            ["Method", f"In own cluster, {k2} clusters", f"In own cluster, {kf} clusters", "Neighbour recall", "Trustworthiness"],
            [[e(HEAD_NAMES[m]), f'{100 * v["in_own_cluster"]:.1f}%', f'{100 * v["in_own_cluster_fine_cut"]:.1f}%', f'{v["neighbour_recall"]:.2f}',
              f'{v["trustworthiness"]:.2f}'] for m in HEAD_NAMES for v in [held["methods"][m]]])]
    if (review / "map__two_level__neighbour.png").exists():
        parts.append('<div class="pair">' + "".join(
            f'<figure><img src="maps/{e(name)}__{rule}.png" alt="Out-of-sample data projected onto the reference map by {label}"><figcaption>Out-of-sample data projected by {label} (two-level k-means, split cutoff 0.5).</figcaption></figure>'
            for rule, label in (("neighbour", "the neighbour rule"), ("reap_1024_256_d0.1", "the projection head (1,024 and 256 units)"))) + "</div>")
    return "".join(parts)


HEAD_NAMES = {"neighbour": "Neighbour rule", "reap_128_64_d0.3": "REAP head: 128 and 64 units, dropout 0.3",
              "reap_512_128_d0.3": "REAP head: 512 and 128 units, dropout 0.3", "reap_512_128_d0.1": "REAP head: 512 and 128 units, dropout 0.1",
              "reap_1024_256_d0.1": "REAP head: 1,024 and 256 units, dropout 0.1", "linear": "Linear head (baseline)"}
HEAD_SHOWN = "reap_512_128_d0.1"  # the head setting whose placement the page shows beside the neighbour rule; every setting is in the files


def get_head_parts() -> dict[str, str]:
    """The projection head against the neighbour rule: the held-out check, agreement by source and
    the clusters the findings rest on, as HTML by name. Reads the committed files under head/."""
    base = RES / "head" / MAP
    held, proj = get_json(base / "heldout.json"), get_json(base / "projection.json")
    rows = [[e(HEAD_NAMES[k]), f'{100 * v["in_own_cluster"]:.1f}%', f'{100 * v["in_own_cluster_fine_cut"]:.1f}%', f'{v["neighbour_recall"]:.2f}',
             f'{v["miss"]:.0f}', f'{v["distance_correlation"]:.2f}', f'{v["trustworthiness"]:.2f}'] for k in HEAD_NAMES for v in [held["methods"][k]]]
    top = held["true_position"]
    rows.append(["True position (the ceiling)", f'{100 * top["in_own_cluster"]:.1f}%', f'{100 * top["in_own_cluster_fine_cut"]:.1f}%', "1.00", "0", "1.00",
                 f'{top["trustworthiness"]:.2f}'])
    out = {"check": get_table(["Method", "In own cluster, 11 clusters", "In own cluster, 23 clusters", "Neighbour recall", "Miss", "Distance correlation",
                               "Trustworthiness"], rows)}
    mine, base_rule = proj["results"]["two_level"][HEAD_SHOWN]["by_kind_and_source"], proj["results"]["two_level"]["neighbour"]["by_kind_and_source"]
    keys = {"speech|pres_speech": "Presidential speech", "speech|calls_prepared": "Calls: prepared remarks", "speech|calls_answers": "Calls: answers",
            "speech|calls_questions": "Calls: analyst questions", "written|pres_written": "Presidential written", "written|reports": "Reports"}
    out["by_source"] = get_table(["Source", "Placed by the neighbour rule", "Placed by the head", "Same cluster, of those both place"], [
        [e(name), n(base_rule[k]["placed"]), n(mine[k]["placed"]),
         f'{n(mine[k]["of_those_in_the_same_cluster"])} of {n(mine[k]["placed_by_this_rule_and_the_neighbour_rule"])} '
         f'({pct(mine[k]["of_those_in_the_same_cluster"], mine[k]["placed_by_this_rule_and_the_neighbour_rule"])})'] for k, name in keys.items()])
    tables = {}
    for rule in ("neighbour", HEAD_SHOWN):
        with open(base / f"clusters__{rule}__two_level.csv", newline="") as handle:
            tables[rule] = {int(r["cluster"]): r for r in csv.DictReader(handle)}
    picks = ((9, "calls", "calls"), (10, "calls", "calls"), (9, "reports", "reports"), (10, "reports", "reports"), (2, "presidential", "presidential text"),
             (2, "calls", "calls"))
    out["by_term"] = get_table(["Cluster and source", "Rule", *[TERM_SHORT[t] for t in TERM_ORDER]], [
        [f'<b>{c}</b> {e(", ".join(tables[rule][c]["words"].split(", ")[:3]))}: {e(label)}', "Neighbour rule" if rule == "neighbour" else "Head"]
        + [n(int(tables[rule][c][f"{part}_{t}"])) for t in TERM_ORDER] for c, part, label in picks for rule in ("neighbour", HEAD_SHOWN)], text_columns=2)
    return out


def get_data_table() -> str:
    """The sources: documents and passages in the table. Reads table/summary.json."""
    by = get_json(RES / "table/summary.json")["by_group"]
    return get_table(["Source", "Documents, calls or report files", "Passages"],
                     [[e(name), n(by[src]["parents"]), n(by[src]["passages"])] for src, name in SOURCE_NAMES.items()])


PAGE = """<title>Case 3 Rebuild</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Space+Grotesk:wght@500;600&display=swap">
<style>
/* layout: one reading column; decisions first, then workflow, data, maps */
:root {{ --bg:#f7f8f6; --surface:#ffffff; --ink:#15191c; --ink2:#4d565c; --line:#d8dcd6; --accent:#1f5a7a; --soft:#e9eef0;
  --ok:#0f7a3c; --wait:#8a6a00; --owed:#b3261e; --s1:#2a78d6; --s2:#eb6834; --s3:#1baf7a; --s4:#eda100;
  --display:'Space Grotesk', 'Inter', system-ui, sans-serif; --body:'Inter', system-ui, -apple-system, 'Segoe UI', sans-serif; }}
@media (prefers-color-scheme: dark) {{ :root:not([data-theme="light"]) {{ --bg:#14171a; --surface:#1c2024; --ink:#eceeed; --ink2:#aab2b6; --line:#353b40;
  --accent:#8cc4e0; --soft:#252b30; --ok:#5ccf8a; --wait:#e0bd4a; --owed:#ff8a80; --s1:#3987e5; --s2:#d95926; --s3:#199e70; --s4:#c98500; color-scheme:dark }} }}
:root[data-theme="dark"] {{ --bg:#14171a; --surface:#1c2024; --ink:#eceeed; --ink2:#aab2b6; --line:#353b40; --accent:#8cc4e0; --soft:#252b30;
  --ok:#5ccf8a; --wait:#e0bd4a; --owed:#ff8a80; --s1:#3987e5; --s2:#d95926; --s3:#199e70; --s4:#c98500; color-scheme:dark }}
body {{ background:var(--bg); color:var(--ink); font:15px/1.55 var(--body); padding-block:28px 64px;
  padding-left:max(16px, env(safe-area-inset-left, 0px)); padding-right:max(16px, env(safe-area-inset-right, 0px)); }}
main {{ max-width:1080px; margin:0 auto; display:flex; flex-direction:column; gap:36px; }}
h1 {{ font:600 30px/1.15 var(--display); margin:0; text-wrap:balance; }}
h2 {{ font:600 21px/1.2 var(--display); margin:0 0 4px; text-wrap:balance; }}
h3 {{ font:600 15px/1.3 var(--body); margin:0; }}
h4 {{ font:600 13.5px/1.3 var(--body); margin:4px 0 0; color:var(--ink2); }}
p {{ margin:0; max-width:70ch; }}
a {{ color:var(--accent); }}
.lede {{ font-size:17px; color:var(--ink2); max-width:70ch; }}
.mini {{ font-size:12.5px; color:var(--ink2); }}
section {{ display:flex; flex-direction:column; gap:12px; min-width:0; }}
.tag {{ font:600 11.5px/1 var(--body); letter-spacing:.08em; text-transform:uppercase; color:var(--ink2); }}
.grid {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(300px, 1fr)); gap:12px; }}
.decision {{ background:var(--surface); border:1px solid var(--line); border-radius:8px; padding:14px 16px; display:flex; flex-direction:column; gap:8px; min-width:0; }}
.decision header {{ display:flex; justify-content:space-between; gap:10px; align-items:flex-start; }}
.rec {{ color:var(--ink2); }}
.chip {{ display:inline-block; font:600 11.5px/1 var(--body); padding:4px 8px; border-radius:999px; border:1px solid var(--line); white-space:nowrap; color:var(--ink2); background:var(--soft); }}
.st-done {{ color:var(--ok); }} .st-owed {{ color:var(--owed); }} .st-open, .st-to-confirm, .st-waiting {{ color:var(--wait); }} .st-next, .st-running {{ color:var(--accent); }}
.k-shared {{ color:var(--accent); }} .k-presidents, .k-companies {{ color:var(--ink2); }}
ol.steps {{ list-style:none; margin:0; padding:0; display:flex; flex-direction:column; gap:0; border:1px solid var(--line); border-radius:8px; background:var(--surface); }}
.step {{ display:grid; grid-template-columns:86px 1fr; gap:12px; padding:10px 14px; border-bottom:1px solid var(--line); align-items:start; }}
.step:last-child {{ border-bottom:0; }}
.scroll {{ overflow-x:auto; border:1px solid var(--line); border-radius:8px; background:var(--surface); }}
table {{ border-collapse:collapse; width:100%; font-size:14px; font-variant-numeric:tabular-nums; }}
th, td {{ text-align:left; padding:8px 10px; border-bottom:1px solid var(--line); vertical-align:top; }}
th {{ font:600 12.5px/1.3 var(--body); color:var(--ink2); background:var(--soft); }}
tr:last-child td {{ border-bottom:0; }}
td.num, th.num {{ text-align:right; white-space:nowrap; }}
td.words {{ min-width:190px; }} td.barcell {{ min-width:170px; }}
.bar {{ display:flex; gap:2px; height:12px; background:var(--surface); border-radius:4px; overflow:hidden; margin-bottom:3px; }}
.seg {{ display:block; min-width:2px; }} .s1 {{ background:var(--s1); }} .s2 {{ background:var(--s2); }} .s3 {{ background:var(--s3); }} .s4 {{ background:var(--s4); }}
.legend {{ display:flex; flex-wrap:wrap; gap:6px 16px; font-size:13px; color:var(--ink2); }}
.key i {{ display:inline-block; width:12px; height:12px; border-radius:3px; margin-right:6px; vertical-align:-1px; }}
figure {{ margin:0; background:#ffffff; border:1px solid var(--line); border-radius:8px; padding:8px; }}
figure img {{ display:block; width:100%; height:auto; }}
figcaption {{ font-size:12.5px; color:#4d565c; padding:6px 4px 2px; }}
figure.chart {{ background:var(--surface); }} figure.chart figcaption {{ color:var(--ink2); }}
figure.wide {{ overflow-x:auto; }} figure.wide img {{ min-width:1100px; }}
dl.findings {{ margin:0; display:grid; grid-template-columns:minmax(120px, 190px) 1fr; gap:10px 18px; max-width:900px; }}
dl.findings dt {{ font-weight:600; }} dl.findings dd {{ margin:0; color:var(--ink2); }}
@media (max-width:560px) {{ dl.findings {{ grid-template-columns:1fr; gap:2px 0; }} dl.findings dd {{ margin-bottom:10px; }} }}
.pair {{ display:grid; grid-template-columns:1fr; gap:12px; max-width:860px; }} .pair figure {{ margin:0; min-width:0; }}
details > div.pad {{ padding:0 14px 12px; display:flex; flex-direction:column; gap:10px; }}
details {{ border:1px solid var(--line); border-radius:8px; background:var(--surface); }}
details > summary {{ cursor:pointer; padding:10px 14px; font-weight:600; }}
details > .scroll {{ border:0; border-top:1px solid var(--line); border-radius:0 0 8px 8px; }}
.reading {{ background:var(--surface); border:1px solid var(--line); border-radius:8px; padding:14px 16px; display:flex; flex-direction:column; gap:6px; min-width:0; }}
ul.plain {{ margin:0; padding-left:18px; display:flex; flex-direction:column; gap:4px; max-width:75ch; }}
:focus-visible {{ outline:2px solid var(--accent); outline-offset:2px; }}
</style>

<main>
<header style="display:flex;flex-direction:column;gap:10px">
  <span class="tag">Case 3: presidential and corporate language on climate and energy · exploratory · updated {updated}</span>
  <h1>Case 3 Rebuild</h1>
  <p class="lede">{lede}</p>
</header>

<section><h2>Running now</h2>{running}</section>

<section><h2>Decisions waiting for you</h2><div class="grid">{decisions}</div></section>

<section><h2>Environmental language: the newly labelled sample</h2>
<p>{env_intro}</p>
{env_sample}
<p class="mini">Shares are weighted by each passage's inclusion probability; intervals are 2.5 and 97.5 percentiles of 1,000 bootstrap draws over documents. Exploratory until the review of the 147 passages where readers disagree.</p>
{env_term_env}
{env_year_env}
{env_term_climate}
{env_year_climate}
{env_more}
</section>

<section><h2>Maps formed from the new sample</h2>
<p>{env_maps_intro}</p>
{env_maps}
</section>

<section><h2>Main findings so far (earlier labels)</h2><dl class="findings">{findings}</dl>
<p class="mini">Every figure and its source file: SIDE_FINDINGS.md in the results folder. Counts of documents with a statement are lower bounds.</p></section>

<section><h2>Timing: presidents and companies</h2>{by_quarter}</section>

<section><h2>The current map on 430 companies (earlier labels)</h2>
<p>{map_summary}</p>
<p>{map_note}</p>
<figure class="wide"><img src="maps/finer.png" alt="The map coloured by who is speaking and by five ways of cutting it into clusters">
<figcaption>The same map cut five ways. First panel: who is speaking. Then two-level k-means with a split cutoff of silhouette 0.5 (11 clusters), with a cutoff of 0.3 (18), with a cutoff of 0.3 and a smallest cluster of 1% of the reference map (23), and HDBSCAN with a smallest cluster of 1% and 0.5% (18 and 68). Scroll sideways on a narrow screen.</figcaption></figure>
<h3>Ways of cutting the map</h3>{finer}
<p class="mini">Agreement across seeds: how far the clusters repeat when the map is rebuilt from a single seed (1 is identical). HDBSCAN leaves passages outside dense areas unassigned.</p>
<h3>What the finest two-level cut separates among presidents</h3>
<ul class="plain">{fine_presidents}</ul>
<p class="mini">Presidential passages that form the map, by term, in the clusters that are almost only presidential. In the 11-cluster cut Obama and Biden share one cluster.</p>
<h3>The 11 clusters: what they are about, and passages by term</h3>{clusters}
<p class="mini">Passages that form the map and passages placed on it, together. Company columns hold calls and reports together. Terms differ in length: the second Trump term has about a quarter as many calls as each of the others.</p>
<h3>Placing the rest of the text</h3>{placement}
<p class="mini">A passage is placed when it is closer to the map than to a background of off-subject text; it then joins the cluster with the largest share of its nearest map passages' vote. Controls, on the half not used to set the thresholds: {controls}.</p>
</section>

<section><h2>REAP's projection head against the neighbour rule</h2>
<p>{head_intro}</p>
{head_check}
<p class="mini">In own cluster: share of unseen map passages whose predicted position is voted into their own cluster. Neighbour recall: how many of the ten map passages nearest the true position are also nearest the predicted one. Miss: median distance between predicted and true position, in units of the map's nearest-neighbour distance. Higher is better except for the miss.</p>
<dl class="findings">{head_points}</dl>
<div class="pair">
<figure><img src="maps/head_neighbour.png" alt="Where each source's passages land on the map under the neighbour rule"><figcaption>Placed by the neighbour rule, one panel per source.</figcaption></figure>
<figure><img src="maps/head_512.png" alt="Where each source's passages land on the map under the projection head"><figcaption>Placed by the {head_shown}. The other three settings have their own picture in the results folder.</figcaption></figure>
</div>
{head_more}
</section>

<section><h2>How often climate comes up</h2>
<p>Documents, calls or report files with at least one climate statement, by presidential term.</p>
{by_source}
{more_counts}
</section>

<section><h2>The data</h2>{data}<p class="mini">{data_note}</p></section>

<section><h2>Where the work stands</h2><ol class="steps">{steps}</ol></section>

<section><h2>Files to use in the chapter</h2>{kit}</section>

<section><details><summary>Decisions taken</summary><div class="pad"><ul class="plain">{decided}</ul></div></details></section>
</main>
"""


def get_page() -> str:
    """The whole page as HTML. Reads the committed result files and the notes."""
    c = get_json(REPO / "docs/status/case3_rebuild_content.json")
    m = get_json(RES / "counts/topic_metrics.json")
    by_quarter, by_year = get_charts(m)
    counts, parts, head, env = get_counts(m), get_map_parts(), get_head_parts(), get_env_parts()
    head_points = "".join(f'<dt>{e(f["label"])}</dt><dd>{e(f["text"])}</dd>' for f in c["head_points"])
    running = get_table(["What", "Where it runs", "Paid service?"], [[e(r["what"]), e(r["where"]), e(r["paid"])] for r in c["running"]], text_columns=3)
    decisions = "".join(
        f'<article class="decision"><header><h3>{e(d["title"])}</h3><span class="chip st-{e(d["status"].replace(" ", "-"))}">{e(d["status"])}</span></header>'
        f'<p>{e(d["what"])}</p><p class="rec"><b>Recommendation.</b> {e(d["recommendation"])}</p>'
        + (f'<p class="mini">Where: {e(d["where"])}</p>' if d.get("where") else "") + "</article>" for d in c["open"])
    findings = "".join(f'<dt>{e(f["label"])}</dt><dd>{e(f["text"])}</dd>' for f in c["findings"])
    steps = "".join(f'<li class="step"><span class="chip st-{e(x["status"])}">{e(x["status"])}</span><div><b>{e(x["name"])}</b>'
                    f'<div class="mini">{e(x["note"])}</div></div></li>' for x in c["steps"])
    kit = get_table(["For the chapter", "File, under results/corporate_presidential/case3_rebuild/"], [[e(x["item"]), e(x["file"])] for x in c["kit"]],
                    text_columns=2)
    decided = "".join(f'<li>{e(d["what"])} <span class="mini">({e(d["ref"])})</span></li>' for d in c["decided"])

    def more(title: str, *blocks: str) -> str:
        return f'<details><summary>{e(title)}</summary><div class="pad">{"".join(blocks)}</div></details>'

    return PAGE.format(
        env_intro=e(c["env_intro"]), env_sample=env["sample"], env_term_env=env["term_env"], env_year_env=env["year_env"],
        env_term_climate=env["term_climate"], env_year_climate=env["year_climate"],
        env_more="".join([more("Energy statements, by term and by year", env["term_energy"], env["year_energy"]),
                          more("How often each label occurs, by source and term", "<p>Share of all passages carrying each label. A passage can carry several subtopics.</p>", env["subtopics"]),
                          more("Stance of environmental statements", "<p>Share of all passages, by the stance of their environmental statement.</p>", env["stance"]),
                          more("How far the readers agree", "<p>A second reader coded a check sample of the first tranche blind.</p>", env["agreement"])]),
        env_maps_intro=e(c["env_maps_intro"]), env_maps="".join(get_env_map_section(k, v) for k, v in ENV_MAPS),
        updated=e(c["updated"]), lede=e(c["lede"]), running=running, decisions=decisions, findings=findings, by_quarter=by_quarter,
        map_summary=parts["summary"], map_note=e(c["map_note"]), clusters=parts["clusters"], finer=parts["finer"],
        fine_presidents=parts["fine_presidents"], placement=parts["placement"], controls=parts["controls"], by_source=counts["by_source"],
        more_counts="".join([
            more("By year, calls split into their three parts", by_year),
            more("Who brings climate up on a call", counts["who"]),
            more("The same companies over time", "<p>The companies with a call in each of the four terms, so the comparison does not depend on "
                 "which companies are covered when.</p>", counts["panel"], counts["changes"]),
            more("By company sector: calls with a climate statement", counts["sectors"]),
            more("Passing mentions, commitments and other environmental talk, by source and term", counts["detail"]),
            more("Marker phrases: share of documents that use them", "<p>Counted in the text itself, with no label involved.</p>", counts["phrases"]),
        ]),
        head_intro=e(c["head_intro"]), head_check=head["check"], head_points=head_points, head_shown=e(HEAD_NAMES[HEAD_SHOWN]),
        head_more=more("Agreement of the head with the neighbour rule, by source", head["by_source"])
        + more("The clusters the findings rest on, by term, under both rules", head["by_term"]),
        data=get_data_table(), data_note=e(c["data_note"]), steps=steps, kit=kit, decided=decided)


def main() -> None:
    """Write the page. Side effect: writes docs/status/case3_rebuild_status.html."""
    OUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT.with_name(OUT.name + ".tmp")
    tmp.write_text(get_page())
    tmp.replace(OUT)
    print(OUT, f"{OUT.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
