"""Deeper interpretive readings of case-3 clusters, with sources shown. EXPLORATORY.

Plan: docs/2026-11-20-deep-reading-plan.md. A cluster packet holds every
passage that formed a cluster and a sample of the passages assigned to it
afterward, each tagged with its source (PW presidential written, PS
presidential speech, CR company report, CM call management turn, CQ analyst
question), administration, date, document type and title or company, and
call role. Readers (independent ``gpt-6.2-sol`` passes, and Claude inline)
get no earlier cluster label and no cap on their interpretation.

Exports: ``TERM_NAMES``, ``PacketRecord``, ``PrepFacts``, ``SYSTEM``,
``CLUSTER_TASK``, ``MapDirections``, ``get_meta_line``, ``get_counts_table``,
``get_cluster_packet``, ``get_map_directions``.
"""

from __future__ import annotations

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from source_combinations import open_reading as orr

TERM_NAMES = {"before_window": "Obama, first term", "obama": "Obama, second term", "trump_1": "Trump, first term",
              "biden": "Biden", "trump_2": "Trump, second term"}
TERM_ORDER = {t: i for i, t in enumerate(TERM_NAMES)}
SOURCE_NAMES = {"pres_written": "presidential written", "pres_speech": "presidential speech",
                "reports": "company report", "calls_management": "call, management",
                "calls_questions": "call, analyst question"}
ROLE_NAMES = {"management_prepared": "prepared remarks", "management_answer": "answer to a question",
              "analyst_question": "question"}
ASSIGNED_N = 30

SYSTEM = (
    "You are an independent, careful reader and interpreter of political and corporate texts on climate and "
    "energy. Reason for yourself, at length, and say what you actually see, including when it is mixed or "
    "unclear. Write plain markdown. Never use em dashes or emoji."
)

CLUSTER_TASK = """The passages below come from a collection of US presidential and corporate texts on climate and energy, 2013 to 2026. A clustering method sorted the written texts (presidential written acts and company sustainability reports) into groups. Speech was then assigned to those groups: presidential speech, earnings-call management turns and analyst questions each went to the group of their nearest written passages.

You see ONE group: every passage that formed it, then a sample of the passages assigned to it afterward. Every passage carries its source. Ids start with PW (presidential written), CR (company report), PS (presidential speech), CM (call management turn) or CQ (analyst question). The counts table shows how many passages of each source and administration the whole group holds.

Interpret this group as fully as you can. There is no length limit and no fixed format. The angles below are prompts for your thinking, not boxes to fill: skip what the passages do not support, and add anything else you find worth saying. Describe the passages that formed the group first, then what the assigned passages add.

1. **Labels.** One or more full interpretive labels: what the group is about, how it treats the subject, and with what stance and tone. For example, a label could read "high level approaches to climate risk that tend to gloss over specific details and have a net negative sentiment towards government regulation". Give competing readings where there are several.
2. **What holds the group together:** subject, argument, what the texts do, kind of document, or a shared template.
3. **Framing:** what is a problem or an opportunity, who should act, who benefits and who pays, and which reasons are given (jobs, prices, security, reliability, science, law, returns, risk, fairness).
4. **Stance and tone,** each with its target: toward climate action, fossil fuels, government regulation, markets and industry, and political opponents.
5. **What the texts do:** authorize, announce, persuade, reassure, disclose, measure, forecast, ask, credit or blame.
6. **Specificity:** concrete, dated, quantified commitments against general aspirations; what gets glossed over; where the texts hedge.
7. **Subthemes:** the strands inside the group and which sources carry each.
8. **Sources compared, where present:** presidential written against presidential speech; company reports against management turns; management against analysts; presidents against companies. Where they are similar, where they differ, and why.
9. **Time:** differences across administrations, and words that appear, vanish or stand in for others (for example "resilience" for "climate change").
10. **What is missing:** framings, actors or subjects you would expect here but do not find.
11. **The assigned passages:** do they fit by meaning, by form or only by wording? Do they take on the group's frame or bring their own? What does the group become with them?
12. **Anything else** a researcher studying presidential and corporate climate and energy language should notice.
13. **Where your reading rests on what you already know** rather than on the passages.

Cite passage ids for your claims. You may quote presidential text freely. Quote company report and call text at most eight words at a time."""


class PacketRecord(BaseModel):
    """What one cluster packet holds, by id (the text is never stored here)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(..., description="Packet name, e.g. cluster_b_2_r1.")
    arm: str = Field(..., description="Arm id of the map.")
    cluster: int = Field(..., description="Cluster index in the set-A map at the main final seed.")
    replicate: int = Field(..., description="Replicate number, from 1 (sets the draw of assigned passages).")
    n_formed: int = Field(..., description="Formed passages in the packet (all of the cluster's, less exclusions).")
    n_assigned: int = Field(..., description="Assigned passages sampled into the packet.")
    key: dict[str, str] = Field(..., description="Packet id shown (e.g. PW-03) -> passage id.")


class PrepFacts(BaseModel):
    """Counts that describe how the prepared case-3 data is composed. EXPLORATORY."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = Field(..., description="Version of this schema.")
    arm: str = Field(..., description="Arm whose clusters the per-cluster counts use.")
    reference_relevance: dict[str, dict[str, int]] = Field(..., description="Reference passages by source and relevance label.")
    probe_relevance: dict[str, dict[str, int]] = Field(..., description="Assigned passages by probe set and relevance label.")
    call_relevance_by_cluster: dict[int, dict[str, int]] = Field(..., description="Call passages (management and questions) by cluster and relevance label.")
    reference_topics: dict[str, dict[str, int]] = Field(..., description="Reference passages by codebook_v0 main topic and source.")
    reference_words_mean: dict[str, float] = Field(..., description="Mean words per reference passage, by source.")
    probe_words_mean: dict[str, float] = Field(..., description="Mean words per assigned passage, by probe set.")
    cluster_documents: dict[int, dict[str, int]] = Field(..., description="Per cluster: formed passages, distinct documents, distinct owners.")
    near_duplicates: dict[str, dict[str, int]] = Field(..., description="Per reference source: passages, and how many have a same-source neighbour at e5 cosine >= 0.95 and >= 0.98.")
    nearest_is_other_source: dict[str, int] = Field(..., description="Per reference source: passages whose nearest reference neighbour in e5 is from the other source.")
    presidential_written_genres: dict[str, int] = Field(..., description="Presidential written reference passages by document type.")
    built_at_utc: str = Field(..., description="When the file was built.")
    code_commit: str = Field(..., description="Commit of the code that built it.")


def get_meta_line(group: str, info: dict[str, str]) -> str:
    """Source line shown beside a passage id. Pure.

    ``info`` holds owner, date, year, term, genre, title and role for the passage.
    """
    parts: list[str] = [SOURCE_NAMES[group]]
    if group in ("pres_written", "pres_speech"):
        parts.append(info["genre"].replace("_", " "))
    else:
        parts.append(f"company {info['owner']}")
        if group != "reports":
            parts.append(ROLE_NAMES.get(info["role"], info["role"]))
    parts.append(TERM_NAMES.get(info["term"]) or info["term"])
    parts.append(info["date"] or (f"report year {info['year']}" if group == "reports" else info["year"]))
    if info["title"]:
        parts.append(f'"{info["title"][:120]}"')
    return "; ".join(p for p in parts if p)


def get_counts_table(members: pd.DataFrame, term_of: dict[str, str]) -> str:
    """Markdown table of a cluster's passages by source and administration. Pure.

    ``members`` has id and group for every passage of the cluster.
    """
    m = members.assign(term=members["id"].map(lambda i: term_of[i]))
    terms = sorted({str(t) for t in m["term"]}, key=lambda t: TERM_ORDER.get(t, 99))
    lines = ["| source | " + " | ".join(TERM_NAMES.get(t) or t for t in terms) + " | total |",
             "|---" * (len(terms) + 2) + "|"]
    for g in SOURCE_NAMES:
        sub = m.loc[m["group"] == g]
        if sub.empty:
            continue
        role = "formed the group" if g in orr.IN_GROUPS else "assigned afterward"
        lines.append(f"| {orr.GROUP_TAGS[g]} {SOURCE_NAMES[g]} ({role}) | "
                     + " | ".join(str(int((sub["term"] == t).sum())) for t in terms) + f" | {len(sub)} |")
    return "\n".join(lines)


def get_cluster_packet(
    members: pd.DataFrame, info: dict[str, dict[str, str]], arm: str, cluster: int, replicate: int, salt: str,
    excluded: set[str], n_assigned: int = ASSIGNED_N,
) -> tuple[str, PacketRecord]:
    """Markdown packet of one cluster (text included) and its id record. Pure.

    Formed passages are all shown, ordered by source, administration and date.
    Assigned passages are drawn in salted-hash order, one per document or call
    first, round-robin over speech, prepared remarks, answers and questions.
    ``members`` has id, cluster and group for the whole map; ``excluded`` ids
    never enter the packet.
    """
    m = pd.DataFrame(members.loc[members["cluster"] == cluster])
    term_of = {i: info[i]["term"] for i in m["id"]}
    ok = pd.DataFrame(m.loc[~m["id"].isin(sorted(excluded))])
    formed = pd.DataFrame(ok.loc[ok["group"].isin(list(orr.IN_GROUPS))])
    formed = formed.assign(o=formed["group"].map(lambda g: list(orr.IN_GROUPS).index(g)),
                           t=formed["id"].map(lambda i: TERM_ORDER.get(info[i]["term"], 99)),
                           d=formed["id"].map(lambda i: info[i]["date"] or info[i]["year"]))
    formed = formed.sort_values(by=["o", "t", "d", "id"])
    pool = pd.DataFrame(ok.loc[ok["group"].isin(list(orr.OUT_GROUPS))])
    pool = pool.assign(source_group=pool["group"],
                       group=[info[i]["role"] if g == "calls_management" else g for i, g in zip(pool["id"], pool["group"])])
    drawn = orr.get_spread(pool, salt, n_assigned)
    order = {"pres_speech": 0, "management_prepared": 1, "management_answer": 2, "calls_questions": 3}
    if not drawn.empty:
        drawn = drawn.assign(o=drawn["group"].map(lambda g: order.get(g, 9)),
                             t=drawn["id"].map(lambda i: TERM_ORDER.get(info[i]["term"], 99)),
                             d=drawn["id"].map(lambda i: info[i]["date"] or info[i]["year"]))
        drawn = drawn.sort_values(by=["o", "t", "d", "id"])
    key: dict[str, str] = {}
    counter: dict[str, int] = {}

    def block(pid: str, group: str) -> list[str]:
        tag = orr.GROUP_TAGS[group]
        counter[tag] = counter.get(tag, 0) + 1
        shown = f"{tag}-{counter[tag]:02d}"
        key[shown] = pid
        return [f"**{shown}** ({get_meta_line(group, info[pid])})", info[pid]["text"], ""]

    lines = ["# One group", "", "## Counts for the whole group", "", get_counts_table(m, term_of), "",
             f"## Passages that formed the group ({len(formed)})", ""]
    for r in formed.to_dict(orient="records"):
        lines += block(str(r["id"]), str(r["group"]))
    if not drawn.empty:
        lines += [f"## Passages assigned afterward (a sample of {len(drawn)})", ""]
        for r in drawn.to_dict(orient="records"):
            lines += block(str(r["id"]), str(r["source_group"]))
    rec = PacketRecord(name=f"cluster_{arm}_{cluster}_r{replicate}", arm=arm, cluster=cluster, replicate=replicate,
                       n_formed=len(formed), n_assigned=len(drawn), key=key)
    return "\n".join(lines), rec


class MapDirections(BaseModel):
    """Main directions of a map's consensus coordinates (reference passages only). EXPLORATORY."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    arm: str = Field(..., description="Arm id of the map.")
    n_passages: int = Field(..., description="Reference passages used.")
    variance_share: list[float] = Field(..., description="Share of total variance on each of the first directions.")
    cluster_means: list[dict[int, float]] = Field(..., description="Per direction: mean score of each cluster.")
    source_means: list[dict[str, float]] = Field(..., description="Per direction: mean score of each source group.")
    between_source_share: list[float] = Field(..., description="Per direction: share of its variance that lies between the two sources' means.")


def get_map_directions(coords, clusters: list[int], groups: list[str], arm: str, n: int = 3) -> MapDirections:
    """First ``n`` principal directions of centred consensus coordinates, with cluster and source means. Pure.

    ``coords`` is an (passages x dimensions) array; ``clusters`` and ``groups`` align with its rows.
    The directions of a UMAP-based space carry no guaranteed meaning; this is a description only.
    """
    import numpy as np

    x = np.asarray(coords, dtype=float)
    xc = x - x.mean(axis=0)
    _, s, vt = np.linalg.svd(xc, full_matrices=False)
    var = (s**2) / float((s**2).sum())
    scores = xc @ vt.T
    cl, gr = np.asarray(clusters), np.asarray(groups)
    cmeans, smeans, between = [], [], []
    for k in range(n):
        col = scores[:, k]
        cmeans.append({int(c): round(float(col[cl == c].mean()), 2) for c in sorted(set(clusters))})
        sm = {g: float(col[gr == g].mean()) for g in sorted(set(groups))}
        smeans.append({g: round(v, 2) for g, v in sm.items()})
        weights = np.array([float((gr == g).mean()) for g in sm])
        between.append(round(float((weights * np.array(list(sm.values())) ** 2).sum() / col.var()), 3))
    return MapDirections(arm=arm, n_passages=len(x), variance_share=[round(float(v), 3) for v in var[:n]],
                         cluster_means=cmeans, source_means=smeans, between_source_share=between)
