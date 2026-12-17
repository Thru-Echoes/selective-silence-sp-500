"""Open GPT readings of case-3 clusters, without and with their assigned out-of-sample passages. EXPLORATORY.

Plan: docs/2026-11-20-open-cluster-reading-plan.md. Each pass is one
independent ``gpt-6.2-sol`` call that does its own reasoning in markdown:

- cluster WITHOUT: up to ``IN_N`` passages the cluster was formed from;
- cluster WITH: the same passages plus up to ``OUT_N`` out-of-sample passages
  assigned to the cluster afterward, shown as a separate section;
- map WITHOUT and WITH: every cluster of the map with a few passages each,
  asking how the clusters separate and where assigned passages go.

Readers see only passage text under neutral ids (no source tags, cluster
numbers, labels or method names). A replicate draws its own sample from its
own salt; the WITHOUT and WITH passes of one replicate share their in-map
passages, so a difference between them comes from the assigned passages.

Exports: ``ReadPassage``, ``ClusterDraw``, ``PromptRecord``, task constants,
``get_excluded``, ``get_spread``, ``get_cluster_draw``, ``get_neutral_ids``,
``get_cluster_prompt``, ``get_map_prompt``, ``get_forbidden_hits``, ``get_annotated``,
``get_topic_mix``, ``get_report_markdown``.
"""

from __future__ import annotations

import hashlib
import random
import re
from typing import Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from source_combinations.probes import get_group, get_hash

IN_GROUPS = ("pres_written", "reports")
OUT_GROUPS = ("pres_speech", "calls_management", "calls_questions")
IN_N = 15
OUT_N = 15
MIN_ASSIGNED = 6
MAP_IN_N = 4
MAP_OUT_N = 3
MAX_WORDS = 150
MAP_MAX_WORDS = 90

SYSTEM = (
    "You are an independent, careful reader of short texts. Reason for yourself and say what you "
    "actually see, including when it is mixed or unclear. Write plain markdown. Never use em dashes "
    "or emoji."
)

CONTEXT = (
    "The passages come from a collection of US presidential and corporate texts on climate and "
    "energy. A clustering method sorted the collection into groups."
)

CLUSTER_WITHOUT = """{context} Below are {n} passages from ONE of those groups. Read all of them.

1. **What the group is about.** A label of at most 8 words, then a paragraph on your reading.
2. **What holds it together.** Whatever you think matters: what the passages are about, what they argue or do, what kind of text they are, anything else. How strongly do they hang together?
3. **Inside the group.** The main strands or sub-themes, with passage ids.
4. **Least fitting passages.** Which, and why.
5. **Anything else** a researcher studying this group should notice.

Cite passage ids for your claims. Quote at most eight words from any passage."""

CLUSTER_WITH = """{context} Below are passages from ONE of those groups, in two sections.

- **Section A** ({n_in} passages): passages the group was formed from.
- **Section B** ({n_out} passages): other passages that were assigned to this group afterward, because the method judged them closest to it. They did not help form the group.

Read all of them.

1. **Section A alone.** What is the group about? A label of at most 8 words and a paragraph.
2. **Section B alone.** What are these passages about, read on their own?
3. **Fit.** Which section B passages fit the group and which do not? When they fit, on what basis (shared subject, similar argument, similar kind of text or speaker, something else)? Cite ids.
4. **The group with both sections.** What does it represent now? A label of at most 8 words and a paragraph. How, if at all, did your reading change?
5. **Anything else** a researcher should notice.

Cite passage ids for your claims. Quote at most eight words from any passage."""

MAP_WITHOUT = """{context} Below is every group ({k} groups, codes G-..), each with its size and a few of the passages it was formed from.

1. **Each group.** A label of at most 8 words and one line on what it holds.
2. **Separation.** How do the groups separate from each other? What distinguishes them: subject, argument, kind of text or speaker, time, anything else? Which groups sit close or overlap, and which stand apart? Cite group codes and passage ids.
3. **The grouping as a whole.** What organises this collection? What would a reader learn about these texts from the groups, and what might they wrongly conclude?

Quote at most eight words from any passage."""

MAP_WITH = """{context} Below is every group ({k} groups, codes G-..). For each you see how many passages it was formed from and how many other passages were assigned to it afterward (because the method judged them closest), then a few passages of each kind, marked "formed" or "assigned". Assigned passages did not help form any group.

1. **Each group.** A label of at most 8 words and one line on what it holds once the assigned passages are included.
2. **Where the assigned passages go.** Which groups take most of them? Do they go where their subject belongs, or does something else decide where they land? Cite group codes and passage ids.
3. **Separation with the assigned passages.** How do the groups separate from each other now? What distinguishes them, which sit close or overlap, and does including the assigned passages sharpen, blur or change the picture?
4. **The grouping as a whole.** What organises this collection? What would a reader learn, and what might they wrongly conclude?

Quote at most eight words from any passage."""


class ReadPassage(BaseModel):
    """One sampled passage of a cluster draw (ids only; text is never stored here)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    passage_id: str = Field(..., description="Passage id in the source tables.")
    group: str = Field(..., description="Source group: pres_written, reports, pres_speech, calls_management or calls_questions.")
    role: Literal["in_map", "assigned"] = Field(..., description="Formed the cluster, or assigned to it afterward.")


class ClusterDraw(BaseModel):
    """The passages sampled from one cluster for one replicate."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    arm: str = Field(..., description="Arm id of the map, e.g. 'b' or 'c_k11'.")
    cluster: int = Field(..., description="Cluster index in the set-A map at the main final seed.")
    replicate: int = Field(..., description="Replicate number, from 1.")
    salt: str = Field(..., description="Sampling salt of this replicate.")
    counts: dict[str, int] = Field(..., description="Passages of each source group in the cluster.")
    in_map: list[ReadPassage] = Field(..., description="Sampled in-map passages.")
    assigned: list[ReadPassage] = Field(..., description="Sampled assigned out-of-sample passages.")


class PromptRecord(BaseModel):
    """What one pass was shown, by id. The neutral-id key is never sent to the model."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(..., description="Pass name; its output is passes/<name>.md.")
    arm: str = Field(..., description="Arm id of the map.")
    kind: Literal["cluster", "map"] = Field(..., description="One cluster, or the whole map.")
    condition: Literal["without", "with"] = Field(..., description="Without or with assigned passages.")
    replicate: int = Field(..., description="Replicate number, from 1.")
    cluster: int | None = Field(..., description="Cluster index for a cluster pass; None for a map pass.")
    prompt_sha256: str = Field(..., description="SHA-256 of the system prompt, a newline and the user prompt.")
    passage_key: dict[str, str] = Field(..., description="Neutral id shown -> passage id.")
    group_key: dict[str, int] = Field(..., description="Group code shown -> cluster index (map passes; empty otherwise).")


def get_excluded(sets: pd.DataFrame, texts: dict[str, str]) -> set[str]:
    """Passage ids to keep out of every sample because they are in the call-pilot label sets. Pure.

    ``sets`` is the call-pilot ``sets.csv`` (columns passage_id, source,
    author_reference, text_sha256). A passage is excluded when its text's
    SHA-256 matches any row, or when it is a call passage from the same call
    event as an ``author_reference`` call row. (Presidential rows there use a
    different id scheme, so only the text match applies to them.)
    """
    shas = set(sets["text_sha256"].astype(str))
    ref = sets.loc[sets["author_reference"].astype(str) == "True"]
    ref_docs = {get_group(str(p)) for p, s in zip(ref["passage_id"], ref["source"]) if s == "call"}
    out = set()
    for pid, text in texts.items():
        if hashlib.sha256(text.encode()).hexdigest() in shas:
            out.add(pid)
        elif pid.startswith("sp500_call_turns|") and get_group(pid.split("|", 1)[1]) in ref_docs:
            out.add(pid)
    return out


def get_spread(df: pd.DataFrame, salt: str, n: int) -> pd.DataFrame:
    """Up to ``n`` rows, round-robin over ``group``, one per document first, in salted-hash order. Pure.

    ``df`` has columns id and group.
    """
    if df.empty:
        return df
    d = df.assign(h=df["id"].map(lambda s: get_hash(salt, s)), doc=df["id"].map(get_group))
    d = d.sort_values(by="h")
    d = d.assign(doc_rank=d.groupby("doc").cumcount()).sort_values(by=["doc_rank", "h"])
    d = d.assign(pos=d.groupby("group").cumcount(), gh=d["group"].map(lambda g: get_hash(salt, g)))
    return d.sort_values(by=["pos", "gh"]).head(n)


def get_cluster_draw(
    members: pd.DataFrame, arm: str, cluster: int, replicate: int, salt: str, excluded: set[str],
    in_n: int = IN_N, out_n: int = OUT_N,
) -> ClusterDraw:
    """Sample of one cluster for one replicate. Pure.

    ``members`` has id, cluster and group for every passage of the map;
    ``excluded`` ids never enter the sample.
    """
    m = pd.DataFrame(members.loc[(members["cluster"] == cluster) & ~members["id"].isin(sorted(excluded))])
    counts = {g: int((members.loc[members["cluster"] == cluster, "group"] == g).sum()) for g in IN_GROUPS + OUT_GROUPS}
    inm = get_spread(pd.DataFrame(m.loc[m["group"].isin(list(IN_GROUPS))]), salt, in_n)
    out = get_spread(pd.DataFrame(m.loc[m["group"].isin(list(OUT_GROUPS))]), salt, out_n)
    return ClusterDraw(
        arm=arm, cluster=cluster, replicate=replicate, salt=salt, counts=counts,
        in_map=[ReadPassage(passage_id=str(r["id"]), group=str(r["group"]), role="in_map") for r in inm.to_dict(orient="records")],
        assigned=[ReadPassage(passage_id=str(r["id"]), group=str(r["group"]), role="assigned") for r in out.to_dict(orient="records")],
    )


def get_neutral_ids(passage_ids: list[str], seed: int) -> dict[str, str]:
    """Neutral id (e.g. P-4k7q) for each passage id, distinct and drawn from ``seed``. Pure."""
    rng = random.Random(seed)
    alphabet = "abcdefghjkmnpqrstuvwxyz23456789"
    out: dict[str, str] = {}
    used: set[str] = set()
    for pid in passage_ids:
        code = ""
        while not code or code in used:
            code = "P-" + "".join(rng.choice(alphabet) for _ in range(4))
        used.add(code)
        out[pid] = code
    return out


def _get_trimmed(text: str, max_words: int) -> str:
    """Text cut to ``max_words`` words. Pure."""
    w = text.split()
    return " ".join(w[:max_words]) + (" [...]" if len(w) > max_words else "")


def get_cluster_prompt(
    draw: ClusterDraw, texts: dict[str, str], condition: Literal["without", "with"], seed: int,
) -> tuple[str, dict[str, str]]:
    """User prompt for one cluster pass and its neutral-id key (neutral id -> passage id). Pure.

    Passages are shuffled within each section with ``seed``; neutral ids are
    drawn from the same seed, so a replicate's WITHOUT and WITH prompts show the
    in-map passages under the same ids.
    """
    rng = random.Random(seed)
    inm = [p.passage_id for p in draw.in_map]
    out = [p.passage_id for p in draw.assigned] if condition == "with" else []
    ids = get_neutral_ids(inm + [p.passage_id for p in draw.assigned], seed)
    rng.shuffle(inm)
    rng.shuffle(out)

    def block(pids: list[str]) -> list[str]:
        return [line for p in pids for line in (f"**{ids[p]}**", _get_trimmed(texts[p], MAX_WORDS), "")]

    if condition == "without":
        head = CLUSTER_WITHOUT.format(context=CONTEXT, n=len(inm))
        body = block(inm)
    else:
        head = CLUSTER_WITH.format(context=CONTEXT, n_in=len(inm), n_out=len(out))
        body = ["## Section A", ""] + block(inm) + ["## Section B", ""] + block(out)
    shown = set(inm) | set(out)
    return head + "\n\n---\n\n" + "\n".join(body), {v: k for k, v in ids.items() if k in shown}


def get_map_prompt(
    draws: dict[int, ClusterDraw], texts: dict[str, str], condition: Literal["without", "with"], seed: int,
) -> tuple[str, dict[str, str], dict[str, int]]:
    """User prompt for one whole-map pass, its neutral-id key and its group-code key. Pure.

    ``draws`` maps every cluster of the map to a draw sampled with
    ``MAP_IN_N`` / ``MAP_OUT_N``. Group order and codes are shuffled with
    ``seed``; in the WITH condition formed and assigned passages are mixed.
    """
    rng = random.Random(seed)
    clusters = sorted(draws)
    rng.shuffle(clusters)
    codes = {c: f"G-{i + 1:02d}" for i, c in enumerate(clusters)}
    all_ids = [p.passage_id for c in clusters for p in draws[c].in_map + draws[c].assigned]
    ids = get_neutral_ids(all_ids, seed)
    shown: set[str] = set()
    lines: list[str] = []
    for c in clusters:
        d = draws[c]
        n_in = sum(d.counts[g] for g in IN_GROUPS)
        n_out = sum(d.counts[g] for g in OUT_GROUPS)
        ps = [(p.passage_id, "formed") for p in d.in_map]
        if condition == "with":
            ps += [(p.passage_id, "assigned") for p in d.assigned]
            lines += [f"## {codes[c]}", "", f"Formed from {n_in} passages; {n_out} assigned afterward.", ""]
        else:
            lines += [f"## {codes[c]}", "", f"Formed from {n_in} passages.", ""]
        rng.shuffle(ps)
        for pid, role in ps:
            shown.add(pid)
            tag = f" ({role})" if condition == "with" else ""
            lines += [f"**{ids[pid]}**{tag}", _get_trimmed(texts[pid], MAP_MAX_WORDS), ""]
    task = MAP_WITHOUT if condition == "without" else MAP_WITH
    head = task.format(context=CONTEXT, k=len(clusters))
    return (head + "\n\n---\n\n" + "\n".join(lines), {v: k for k, v in ids.items() if k in shown},
            {v: k for k, v in codes.items()})


FORBIDDEN = ("REAP", "UMAP", "arm B", "arm C", "probe", "out-of-sample", "PW-", "PS-", "CR-", "CM-", "CQ-",
             "sp500_call_turns", "dcpd-", "knn", "codebook")


def get_forbidden_hits(prompt: str, shown_texts: list[str], passage_ids: list[str],
                       extra: tuple[str, ...] = ()) -> list[str]:
    """Strings that must never reach a reader and appear in ``prompt``. Pure.

    Checks method and group tags, raw passage ids, "cluster <n>" and any
    ``extra`` strings (for example earlier labels). A string that occurs in
    the passage text itself (``shown_texts``) is not counted, since the text
    is what the reader is meant to see.
    """
    body = "\n".join(shown_texts)
    hits = [s for s in FORBIDDEN + extra if s and s in prompt and s not in body]
    hits += [p for p in passage_ids if p in prompt]
    hits += [h for h in re.findall(r"\bcluster \d+\b", prompt, flags=re.IGNORECASE) if h not in body]
    return hits


GROUP_TAGS = {"pres_written": "PW", "reports": "CR", "pres_speech": "PS", "calls_management": "CM",
              "calls_questions": "CQ"}
GROUP_LEGEND = ("PW presidential written (formed the map), CR company report (formed the map), PS presidential "
                "speech, CM earnings-call management turn, CQ analyst question (PS, CM and CQ were assigned "
                "afterward)")


def get_annotated(text: str, passage_key: dict[str, str], group_of: dict[str, str], group_key: dict[str, int]) -> str:
    """Pass output with each neutral id tagged by source group and each group code by cluster. Pure.

    ``P-4k7q`` becomes ``P-4k7q [CM]``; ``G-03`` becomes ``G-03 [c2]``.
    Headings inside the output are demoted below the report's own headings.
    """
    def pid(m: re.Match[str]) -> str:
        code = m.group(0)
        return f"{code} [{GROUP_TAGS[group_of[passage_key[code]]]}]" if code in passage_key else code

    def gid(m: re.Match[str]) -> str:
        code = m.group(0)
        return f"{code} [c{group_key[code]}]" if code in group_key else code

    out = re.sub(r"\bP-[a-z2-9]{4}\b", pid, text)
    out = re.sub(r"\bG-\d{2}\b", gid, out)
    return re.sub(r"^(#{1,4}) ", lambda m: "#" * (len(m.group(1)) + 3) + " ", out, flags=re.MULTILINE)


def get_topic_mix(ids: list[str], topic_of: dict[str, str], names: dict[str, str], top: int = 2) -> str:
    """Top codebook_v0 main topics of ``ids`` with their shares, as one line. Pure.

    Raises KeyError when an id has no topic label (every reference passage has one).
    """
    s = pd.Series([topic_of[i] for i in ids]).value_counts()
    return "; ".join(f"{t} {names.get(str(t), str(t))} {n / len(ids):.0%}" for t, n in s.head(top).items())


def get_report_markdown(
    arm_titles: dict[str, str], records: list[PromptRecord], outputs: dict[str, str], group_of: dict[str, str],
    counts: dict[str, dict[int, dict[str, int]]], topic_lines: dict[str, dict[int, str]],
    earlier: dict[str, dict[int, str]], prompts_dir: str,
) -> str:
    """Un-blinded report of every pass, by map and cluster, with ids and tags only (no passage text). Pure.

    ``outputs`` maps pass name to its markdown; a missing output is reported
    as missing, never skipped silently.
    """
    lines = ["# Open readings of case-3 clusters, without and with assigned passages", "",
             "**EXPLORATORY. Not citable.** Each reading is one independent gpt-6.2-sol pass that saw only passage "
             "text under neutral ids. Below, ids are tagged with what the reader did not see: " + GROUP_LEGEND +
             ". Group codes in whole-map readings are tagged with the cluster number, e.g. `G-03 [c2]`.", "",
             f"Prompts with full passage text stay on this machine: `{prompts_dir}`.", ""]
    for arm, title in arm_titles.items():
        recs = [r for r in records if r.arm == arm]
        lines += [f"## {title}", "", "### Whole-map readings", ""]
        for r in sorted((r for r in recs if r.kind == "map"), key=lambda r: (r.replicate, r.condition != "without")):
            body = outputs.get(r.name)
            lines += [f"#### Replicate {r.replicate}, {r.condition} assigned passages (`{r.name}`)", "",
                      get_annotated(body, r.passage_key, group_of, r.group_key) if body else "**Output missing.**", ""]
        for c in sorted({r.cluster for r in recs if r.kind == "cluster" and r.cluster is not None}):
            n = counts[arm][c]
            lines += [f"### Cluster {c}", "",
                      "Passages: " + ", ".join(f"{GROUP_TAGS[g]} {n[g]}" for g in GROUP_TAGS) + ".", "",
                      f"Codebook_v0 main topics of its formed passages: {topic_lines[arm][c]}.", ""]
            if c in earlier.get(arm, {}):
                lines += [f"Earlier label (critic of the 19 readings, which saw source tags): {earlier[arm][c]}.", ""]
            for r in sorted((r for r in recs if r.kind == "cluster" and r.cluster == c),
                            key=lambda r: (r.replicate, r.condition != "without")):
                body = outputs.get(r.name)
                lines += [f"#### Replicate {r.replicate}, {r.condition} assigned passages (`{r.name}`)", "",
                          get_annotated(body, r.passage_key, group_of, {}) if body else "**Output missing.**", ""]
    return "\n".join(lines)
