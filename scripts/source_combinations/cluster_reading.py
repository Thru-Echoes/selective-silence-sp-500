"""Independent GPT readings of REAP clusters where presidential and corporate language meet. EXPLORATORY.

For each selected (arm, cluster), a fixed random sample of passages per source
group (presidential written and report passages from the map; presidential
speech and call management turns placed into the cluster by the projection
head) is shown to independent ``gpt-6.2-sol`` passes. Cluster passes report a
label, themes, what is the same and what differs within and across groups,
and whether the cluster holds together by meaning or by register.
Cross-cluster passes compare the four groupings. A critic checks every claim
against the passage ids. Passes never see each other's output, except the
critic.

Exports: ``SampledPassage``, ``ClusterSample``, ``CLUSTER_TASK``, ``CROSS_TASK``,
``CRITIC_TASK``, ``get_cluster_sample``, ``get_sample_markdown``.
"""

from __future__ import annotations

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from source_combinations.probes import get_group, get_hash

GROUP_NAMES = {"pres_written": "presidential written", "pres_speech": "presidential speech",
               "reports": "company reports", "calls": "earnings calls (management)"}
PER_GROUP = 12
MAX_WORDS = 180


class SampledPassage(BaseModel):
    """One passage shown to the passes."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    sample_id: str = Field(..., description="Id shown to the passes, e.g. B1-PS-03.")
    passage_id: str = Field(..., description="Passage id in the source tables.")
    group: str = Field(..., description="Source group key.")
    term: str = Field(..., description="Presidential term or report year.")
    owner: str = Field(..., description="'president' or a company unit.")


class ClusterSample(BaseModel):
    """The sample for one cluster."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    cluster_key: str = Field(..., description="Arm and cluster, e.g. 'B-1'.")
    arm: str = Field(..., description="Arm id.")
    cluster: int = Field(..., description="Cluster index in that arm's set-A map at the main final seed.")
    counts: dict[str, int] = Field(..., description="Passages of each group in the cluster.")
    passages: list[SampledPassage] = Field(..., description="Sampled passages, by group.")


CLUSTER_TASK = """You receive passages that a topic-mapping method (REAP) placed in ONE cluster of a map of US presidential and corporate climate and energy language. The map was built from written texts: presidential written acts (executive orders, proclamations, statements, memoranda) and company sustainability reports. Spoken passages (presidential remarks and interviews; earnings-call management turns) were then placed into the map's clusters. Passages are grouped by source. Ids look like B1-PW-03 (PW presidential written, PS presidential speech, CR company reports, CM call management).

1. **Label**: a cluster label of at most 8 words, and one sentence on what the cluster is about.
2. **Themes**: 3 to 6 themes, each with the passage ids that carry it.
3. **Within each group**: what the passages of that group share, and how they vary.
4. **Across groups**: what is the same and what differs (a) presidential vs corporate, (b) written vs spoken. Be concrete: subjects, claims, purposes, audiences, vocabulary, stance, time frame.
5. **Meaning or register**: is this cluster held together mainly by shared meaning (subjects, claims, policy objects) or by register and form (genre, formality, vocabulary, rhetorical stance)? Give a verdict (meaning / register / both) and the evidence, citing ids. Name passages that look misplaced.

Cite passage ids for every claim. Quote at most eight words from any passage. Do not use em dashes."""

CROSS_TASK = """You receive four clusters from topic maps (REAP) of US presidential and corporate climate and energy language, each with passages grouped by source (PW presidential written, PS presidential speech, CR company reports, CM earnings-call management turns). In every case the cluster is mainly presidential written text into which corporate call passages were placed.

1. For each cluster: a label of at most 8 words.
2. What the four clusters share, and how they differ.
3. Across all four: what corporate call passages have in common with the presidential passages they sit beside, and what separates them. Is the corporate-presidential overlap about the same subjects, the same claims, the same economic objects, or only similar wording or register?
4. Which clusters, if any, show real semantic overlap between presidents and companies, and which are register artifacts? Give evidence with ids.
5. What this implies for using such maps to compare presidential and corporate language.

Cite passage ids. Quote at most eight words from any passage. Do not use em dashes."""

CRITIC_TASK = """You receive the passage samples and fourteen independent readings: three per cluster and two cross-cluster comparisons. Check them.

1. For each cluster: the label you would keep (choose or merge from the readings), and where the readings agree and disagree.
2. Every claim that the cited passage ids do not support: list the reading, the claim and why.
3. The meaning-or-register verdict per cluster, consolidated, with the strongest evidence.
4. A short table: cluster, label, main shared subject between presidents and companies (or 'none'), main difference, verdict.

Quote at most eight words from any passage. Do not use em dashes."""


def get_cluster_sample(members: pd.DataFrame, cluster_key: str, arm: str, cluster: int, salt: str) -> ClusterSample:
    """Up to PER_GROUP passages per group, one per document first, in salted-hash order. Pure.

    ``members`` has id, group, term and owner for every passage in the cluster.
    """
    m = members.assign(h=members["id"].map(lambda s: get_hash(salt, s)), doc=members["id"].map(get_group))
    picked = []
    code = {"pres_written": "PW", "pres_speech": "PS", "reports": "CR", "calls": "CM"}
    for g in GROUP_NAMES:
        sub = pd.DataFrame(m.loc[m["group"] == g]).sort_values(by="h")
        sub = sub.assign(rk=sub.groupby("doc").cumcount()).sort_values(by=["rk", "h"]).head(PER_GROUP)
        for i, r in enumerate(sub.to_dict(orient="records"), 1):
            picked.append(SampledPassage(sample_id=f"{cluster_key.replace('-', '')}-{code[g]}-{i:02d}", passage_id=str(r["id"]),
                                         group=g, term=str(r["term"]), owner=str(r["owner"])))
    counts = {g: int((members["group"] == g).sum()) for g in GROUP_NAMES}
    return ClusterSample(cluster_key=cluster_key, arm=arm, cluster=cluster, counts=counts, passages=picked)


def get_sample_markdown(sample: ClusterSample, texts: dict[str, str]) -> str:
    """Markdown block of one cluster's sample (text included). Pure."""
    lines = [f"## Cluster {sample.cluster_key}", "",
             "Passages in the cluster: " + ", ".join(f"{GROUP_NAMES[g]} {n}" for g, n in sample.counts.items()), ""]
    for g in GROUP_NAMES:
        ps = [p for p in sample.passages if p.group == g]
        if not ps:
            continue
        lines += [f"### {GROUP_NAMES[g]}", ""]
        for p in ps:
            words = texts[p.passage_id].split()
            text = " ".join(words[:MAX_WORDS]) + (" [...]" if len(words) > MAX_WORDS else "")
            who = "" if p.owner == "president" else f"; company {p.owner}"
            lines += [f"**{p.sample_id}** ({p.term}{who})", "", text, ""]
    return "\n".join(lines)


MAP_PER_GROUP = 3
MAP_MAX_WORDS = 120

MAP_TASK = """You receive EVERY cluster of one topic map (REAP) of US presidential and corporate climate and energy language. The map was built from written texts (presidential written acts and company sustainability reports); spoken passages (presidential remarks; earnings-call management turns) were placed into its clusters. For each cluster you see its passage counts by source and a few sampled passages per source (PW presidential written, PS presidential speech, CR company reports, CM call management).

1. For every cluster: a label of at most 8 words; the source make-up in a few words; whether it is held together mainly by meaning (shared subjects, claims, policy or economic objects) or by register (genre, formality, vocabulary, speaker role), with one line of evidence citing ids.
2. Subjects split by source: pairs or groups of clusters that share a subject but are separated by who speaks or writes (presidents vs companies) or by mode (written vs spoken). Cite cluster numbers and ids.
3. Overall: does this map organise the language mainly by meaning or mainly by source and register? What share of clusters would you call semantic? What would a reader learn about presidential vs corporate climate and energy language from this map, and what would they wrongly conclude?

Cite ids. Quote at most eight words from any passage. Do not use em dashes."""


def get_map_sample_markdown(
    arm: str, members_by_cluster: dict[int, pd.DataFrame], texts: dict[str, str], salt: str
) -> tuple[str, list[SampledPassage]]:
    """Markdown of a whole map: counts per cluster and up to MAP_PER_GROUP passages per group. Pure."""
    code = {"pres_written": "PW", "pres_speech": "PS", "reports": "CR", "calls": "CM"}
    lines, picked = [f"# Map {arm}: every cluster", ""], []
    for c in sorted(members_by_cluster):
        m = members_by_cluster[c]
        m = m.assign(h=m["id"].map(lambda s: get_hash(salt, s)), doc=m["id"].map(get_group))
        counts = {g: int((m["group"] == g).sum()) for g in GROUP_NAMES}
        lines += [f"## Cluster {c}", "", "Counts: " + ", ".join(f"{code[g]} {n}" for g, n in counts.items()), ""]
        for g in GROUP_NAMES:
            sub = pd.DataFrame(m.loc[m["group"] == g]).sort_values(by="h")
            sub = sub.assign(rk=sub.groupby("doc").cumcount()).sort_values(by=["rk", "h"]).head(MAP_PER_GROUP)
            for i, r in enumerate(sub.to_dict(orient="records"), 1):
                sid = f"{arm}c{c}-{code[g]}-{i}"
                picked.append(SampledPassage(sample_id=sid, passage_id=str(r["id"]), group=g, term=str(r["term"]),
                                             owner=str(r["owner"])))
                words = texts[str(r["id"])].split()
                lines += [f"**{sid}** ({code[g]}, {r['term']})", " ".join(words[:MAP_MAX_WORDS]) + (" [...]" if len(words) > MAP_MAX_WORDS else ""), ""]
    return "\n".join(lines), picked


class MapReading(BaseModel):
    """One whole-map pass's verdicts, with passage shares computed from the map's cluster counts."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    pass_name: str = Field(..., description="Pass output name under cluster_reading/passes/.")
    pass_sha256: str = Field(..., description="SHA-256 of the pass's markdown output.")
    arm: str = Field(..., description="Arm id of the map read.")
    n_clusters: int = Field(..., description="Clusters in the map.")
    register_clusters: list[int] = Field(..., description="Clusters the pass called register-led (transcribed from its output).")
    register_share_all: float = Field(..., description="Share of all placed and reference passages in register-led clusters.")
    register_share_written: float = Field(..., description="Share of the written map (reference passages) in register-led clusters.")
    register_share_by_group: dict[str, float] = Field(..., description="Share of each source group in register-led clusters.")


class ReadingSummary(BaseModel):
    """Summary of the independent GPT cluster readings. EXPLORATORY."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = Field(..., description="Version of this summary schema.")
    model: str = Field(..., description="OpenAI model of every pass.")
    cluster_counts: dict[str, dict[int, dict[str, int]]] = Field(..., description="Per arm, per cluster, passages by group.")
    maps: list[MapReading] = Field(..., description="Whole-map pass verdicts.")
    mixed_cluster_verdicts: dict[str, str] = Field(..., description="Critic's consolidated verdict per mixed cluster (transcribed).")
    mixed_cluster_labels: dict[str, str] = Field(..., description="Critic's kept label per mixed cluster (transcribed).")
    caveats: list[str] = Field(..., description="Limits stated by the critic and the passes.")
    built_at_utc: str = Field(..., description="When the summary was built.")
    code_commit: str = Field(..., description="Commit of the code that built it.")


def get_register_shares(counts: dict[int, dict[str, int]], register: set[int]) -> tuple[float, float, dict[str, float]]:
    """(share of all passages, share of written-map passages, share per group) in ``register`` clusters. Pure."""
    groups = list(GROUP_NAMES)
    tot = sum(sum(d.values()) for d in counts.values())
    written = sum(d["pres_written"] + d["reports"] for d in counts.values())
    n = sum(sum(counts[c].values()) for c in register)
    nw = sum(counts[c]["pres_written"] + counts[c]["reports"] for c in register)
    by = {g: sum(counts[c][g] for c in register) / sum(d[g] for d in counts.values()) for g in groups}
    return n / tot, nw / written, by
