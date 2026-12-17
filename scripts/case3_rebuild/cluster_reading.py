"""Structured record of a reading of one case-3 reference map at one cluster cut.

A reading has two parts:
- **interpretation**, written by the reader: what each cluster's presidential passages are about,
  what the company passages placed there are about, how well they fit, and map-level findings. It
  is kept in a committed YAML file under ``reading/interpretations/`` and holds no passage text
  (quotes of at most 8 words).
- **metrics**, read here from the committed result files of the same map: the map's setting, the
  cut's seed agreement and unassigned share, placement pass rates, the held-out check, the echo
  contrasts, and per-cluster make-up and placed counts.

``get_map_reading`` joins the two and fails closed: a missing file, field or cluster raises an
error, and the interpretation must cover exactly the clusters it claims to cover.

All readings are EXPLORATORY: one reader's judgment, not a validation.

Exports: ``CutName``, ``FitGrade``, ``FitBasis``, ``ClusterInterpretation``, ``Finding``,
``ReadingDraw``, ``ReadingInterpretation``, ``MapSetting``, ``CutMetrics``, ``PassRate``,
``HeldoutMethod``, ``EchoContrast``, ``ClusterMetrics``, ``ClusterReading``, ``FitShares``,
``MapReading``, ``get_interpretation``, ``get_cut_metrics``, ``get_pass_rates``, ``get_heldout``,
``get_echo_contrasts``, ``get_cluster_metrics``, ``get_fit_shares``, ``get_map_reading``,
``set_map_reading``, ``get_long_quotes``.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Annotated, Literal

import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict, Field

SCHEMA_VERSION = "1.0"
MAX_QUOTE_WORDS = 8  # committed text may quote at most 8 words of a passage

CutName = Literal["two_level", "islands", "islands_smaller", "rule_now"]
FitGrade = Literal["topic", "partial", "poor", "not_graded"]
FitBasis = Literal["subject", "subject_broad", "register", "document_form", "none_visible", "mixed"]
CALL_SOURCES = ("calls_prepared", "calls_answers", "calls_questions")
COMPANY_SOURCES = (*CALL_SOURCES, "reports")
CUT_DESCRIPTIONS: dict[str, str] = {
    "two_level": "two-level k-means: REAP's silhouette K at the first level, then each first-level cluster split again by the same rule",
    "islands": "HDBSCAN with the smallest cluster at 2% of map passages; some passages stay unassigned",
    "islands_smaller": "HDBSCAN with the smallest cluster at 1% of map passages; some passages stay unassigned",
    "rule_now": "single k-means at REAP's silhouette K",
}

Share = Annotated[float, Field(ge=0.0, le=1.0)]
Count = Annotated[int, Field(ge=0)]


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


# ---------- interpretation (written by the reader) ----------


class ClusterInterpretation(_Frozen):
    cluster: int = Field(..., description="Cluster id at this cut, as in clusters_by_rule.csv")
    presidential_content: str = Field(..., description="What the cluster's presidential map passages are about, in the reader's words")
    stance_note: str | None = Field(None, description="Whether opposite positions share the cluster, and which")
    company_content: str = Field(..., description="What the placed company passages read are about; 'none read' if none were drawn")
    fit: FitGrade = Field(..., description="topic: company passages share the subject; partial: some do, others share none a reader can see; poor: most share neither")
    fit_basis: FitBasis = Field(..., description="What the company passages share with the cluster, as far as a reader can see")
    fit_note: str | None = Field(None, description="Qualifier on the grade")
    untested_hypotheses: list[str] = Field(default_factory=list, description="Guesses about why passages sit here; none has been tested")


class Finding(_Frozen):
    kind: Literal["observation", "hypothesis", "limitation", "open_decision"] = Field(..., description="observation: seen in the reading; hypothesis: untested explanation; limitation: what the reading cannot show; open_decision: a choice for the researcher")
    statement: str = Field(..., description="The finding in plain words")
    clusters: list[int] = Field(default_factory=list, description="Clusters it rests on, if any")


class ReadingDraw(_Frozen):
    presidential_per_cluster: Count = Field(..., description="Most presidential map passages read per cluster")
    presidential_rule: str = Field(..., description="How presidential passages were drawn")
    company_per_source: dict[str, Count] = Field(..., description="Most placed company passages read per cluster, by source")
    trim_words_presidential: Count = Field(..., description="Passages were trimmed to this many words for reading")
    trim_words_company: Count = Field(..., description="The same for company passages")
    seed: int | None = Field(None, description="Seed of the random company draw, when one was used")
    draw_salt: str | None = Field(None, description="Salt of the SHA-256 order the committed pack script draws by, when that script was used")
    drawn_ids: str | None = Field(None, description="Committed file of the drawn passage ids, relative to the case3_rebuild results tree")
    passages_read_approx: Count = Field(..., description="About how many passages were read in all")
    text_read: str = Field(..., description="Which text was read (for example, the unit text the map was built from)")
    pack_kept_local: bool = Field(..., description="True when the reading pack holds passage text and is not committed")
    regenerable_from_committed_code: bool = Field(..., description="Whether the pack can be rebuilt from committed code")


class ReadingInterpretation(_Frozen):
    map: str = Field(..., description="Map name, as in speech_map/")
    cut: CutName = Field(..., description="Cluster cut read")
    reader: str = Field(..., description="Who read the clusters")
    read_on: str = Field(..., description="Date of the reading, YYYY-MM-DD")
    coverage: Literal["all_clusters", "some_clusters"] = Field(..., description="Whether every cluster of the cut was read")
    coverage_note: str | None = Field(None, description="Why only some clusters were read")
    draw: ReadingDraw
    clusters: list[ClusterInterpretation]
    findings: list[Finding]


# ---------- metrics (read from committed result files) ----------


class MapSetting(_Frozen):
    n_components: int
    n_neighbors: int
    min_dist: float
    rule: str = Field(..., description="How the setting was chosen in the parameter search")


class CutMetrics(_Frozen):
    clusters: Count
    seed_agreement: Share = Field(..., description="Agreement of the cut across seed maps, each refitted in full (cluster_rules.json)")
    seed_agreement_first_level_fixed: Share | None = Field(
        None, description="Two-level cuts only: agreement with the first-level cut held fixed; not comparable with other cuts")
    unassigned: Share = Field(..., description="Share of map passages left out of every cluster")
    mixed_clusters: Count = Field(..., description="Clusters that hold both presidential and company passages in force")
    presidential_passages_in_mixed: Share
    call_passages_in_mixed: Share
    passages_in_one_kind_clusters: Share
    k: int | None = Field(None, description="REAP's silhouette K for the single k-means cut")
    first_level_clusters: int | None = Field(None, description="First-level clusters of the two-level cut")


class PassRate(_Frozen):
    set: str = Field(..., description="out_of_sample, validation, control_near_miss or control_unrelated")
    source: str
    passages: Count
    passed: Count = Field(..., description="Passed the background comparison")
    placed: Count
    pass_share: Share


class HeldoutMethod(_Frozen):
    method: str = Field(..., description="neighbour (the rule placement uses) or a projection-head setting")
    in_own_cluster: Share
    adjusted_rand: float
    in_own_cluster_fine_cut: Share
    neighbour_recall: Share
    trustworthiness: Share


class EchoContrast(_Frozen):
    set: str
    source: str
    measure: str = Field(..., description="lean (closeness, cut-free) or cluster_lean (uses the two-level cut)")
    trump_minus_other: float
    lo95: float
    hi95: float
    passages: Count


class ClusterMetrics(_Frozen):
    map_passages: Count
    map_by_group: dict[str, Count]
    presidential_by_term: dict[str, Count]
    by_subject: dict[str, Count]
    words: list[str] = Field(..., description="Descriptive words computed after clustering; not used in placement")
    placed_by_source: dict[str, Count] = Field(..., description="Placed out-of-sample company passages by source")
    companies: Count
    share_of_placed_calls: Share
    share_of_placed_reports: Share
    heldout_in_own_cluster: Share | None = Field(None, description="Neighbour rule, held-out share back in this cluster; two-level cut only")


class ClusterReading(_Frozen):
    cluster: int
    metrics: ClusterMetrics
    interpretation: ClusterInterpretation | None = Field(None, description="None when the cluster was not read")


class FitShares(_Frozen):
    source: str = Field(..., description="calls or reports")
    placed_in_read_clusters: Count
    by_grade: dict[str, Share] = Field(..., description="Share of placed passages in clusters of each grade; weights, not a measured fit rate")
    by_grade_counts: dict[str, Count]


class MapReading(_Frozen):
    schema_version: str
    status: Literal["EXPLORATORY"]
    map: str
    cut: CutName
    cut_description: str
    reader: str
    read_on: str
    coverage: str
    coverage_note: str | None
    draw: ReadingDraw
    placement_rule: str
    map_passages: Count
    setting: MapSetting
    cut_metrics: CutMetrics
    pass_rates: list[PassRate]
    heldout: list[HeldoutMethod] = Field(..., description="Held-out check by document; computed on the two-level cut, so empty for other cuts")
    echo: list[EchoContrast]
    fit_shares: list[FitShares]
    clusters: list[ClusterReading]
    findings: list[Finding]
    sources: dict[str, str] = Field(..., description="Committed files each part was read from, relative to the case3_rebuild results tree")


# ---------- loaders ----------


def _get_json(path: Path) -> dict:
    """Read one JSON file; raises FileNotFoundError when missing. No side effects."""
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text())


def get_interpretation(path: Path) -> ReadingInterpretation:
    """Read and validate a reader's interpretation file (YAML). Raises on a missing file, an unknown
    field, or a quote longer than ``MAX_QUOTE_WORDS``. No side effects."""
    if not path.is_file():
        raise FileNotFoundError(path)
    interp = ReadingInterpretation.model_validate(yaml.safe_load(path.read_text()))
    long = get_long_quotes("\n".join(_get_strings(interp.model_dump())))
    if long:
        raise ValueError(f"quotes over {MAX_QUOTE_WORDS} words in {path}: {long}")
    ids = [c.cluster for c in interp.clusters]
    if len(ids) != len(set(ids)):
        raise ValueError(f"a cluster is interpreted twice in {path}")
    return interp


def _get_strings(value: object) -> list[str]:
    """Every string inside nested dicts and lists. Pure."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [s for v in value.values() for s in _get_strings(v)]
    if isinstance(value, list):
        return [s for v in value for s in _get_strings(v)]
    return []


def get_long_quotes(text: str) -> list[str]:
    """Quoted spans (straight or curly double quotes) longer than ``MAX_QUOTE_WORDS`` words. Pure."""
    spans = re.findall(r'"(.*?)"|“(.*?)”', text)
    found = [a or b for a, b in spans]
    return [s for s in found if len(s.split()) > MAX_QUOTE_WORDS]


def get_cut_metrics(root: Path, map_name: str, cut: CutName) -> tuple[CutMetrics, MapSetting]:
    """Seed agreement and related measures of one cut, and the map's chosen setting, from
    speech_map/<map>/cluster_rules.json and map_summary.json. Pure apart from reading files."""
    rules = _get_json(root / "speech_map" / map_name / "cluster_rules.json")["maps"][map_name]
    if cut not in rules:
        raise KeyError(f"cut {cut} not in cluster_rules.json of {map_name}")
    r = rules[cut]
    s = rules["setting"]
    k = None
    if cut == "rule_now":
        k = int(_get_json(root / "speech_map" / map_name / "map_summary.json")["k"])
    metrics = CutMetrics(
        clusters=r["clusters"], seed_agreement=r["seed_agreement"], unassigned=r["unassigned"],
        mixed_clusters=r["mixed_clusters"], presidential_passages_in_mixed=r["presidential_passages_in_mixed"],
        call_passages_in_mixed=r["call_passages_in_mixed"], passages_in_one_kind_clusters=r["passages_in_one_kind_clusters"],
        k=k, first_level_clusters=r.get("first_level_clusters"), seed_agreement_first_level_fixed=r.get("seed_agreement_first_level_fixed"),
    )
    setting = MapSetting(n_components=s["n_components"], n_neighbors=s["n_neighbors"], min_dist=s["min_dist"], rule=s["rule"])
    return metrics, setting


def get_pass_rates(root: Path, map_name: str, cut: CutName) -> tuple[list[PassRate], str]:
    """Background-comparison pass rates by set and source, and the placement rule, from
    placement/<map>/placement_summary.json. Raises when the cut was not placed. Pure apart from reading."""
    p = _get_json(root / "placement" / map_name / "placement_summary.json")
    if cut not in p["versions"]:
        raise KeyError(f"cut {cut} has no placement for {map_name}")
    rows = []
    for key, v in p["versions"][cut]["by_kind_and_source"].items():
        set_name, source = key.split("|")
        n = int(v["passages"])
        rows.append(PassRate(set=set_name, source=source, passages=n, passed=v["pass_the_background_comparison"],
                             placed=v["placed"], pass_share=round(v["pass_the_background_comparison"] / n, 4)))
    return rows, p["rule"]


def get_heldout(root: Path, map_name: str, cut: CutName) -> list[HeldoutMethod]:
    """Held-out check for the neighbour rule and the best projection head, from
    head/<map>/heldout.json. The check is computed on the two-level cut; other cuts return [].
    Pure apart from reading files."""
    if cut != "two_level":
        return []
    h = _get_json(root / "head" / map_name / "heldout.json")
    out = []
    for method in ("neighbour", h["best_head"]):
        m = h["methods"][method]
        out.append(HeldoutMethod(method=method, in_own_cluster=m["in_own_cluster"], adjusted_rand=m["adjusted_rand"],
                                 in_own_cluster_fine_cut=m["in_own_cluster_fine_cut"],
                                 neighbour_recall=m["neighbour_recall"], trustworthiness=m["trustworthiness"]))
    return out


def get_echo_contrasts(root: Path, map_name: str) -> list[EchoContrast]:
    """Every row of echo/<map>/contrasts.csv. Pure apart from reading."""
    path = root / "echo" / map_name / "contrasts.csv"
    if not path.is_file():
        raise FileNotFoundError(path)
    d = pd.read_csv(path)
    return [EchoContrast.model_validate(r) for r in d.to_dict(orient="records")]


def get_cluster_metrics(root: Path, map_name: str, cut: CutName, totals: dict[str, int]) -> dict[int, ClusterMetrics]:
    """Per-cluster make-up from speech_map/<map>/cluster_profile.json and placed company counts from
    placement/<map>/clusters_<cut>.csv. ``totals`` are the placed out-of-sample counts by source;
    the per-cluster counts must add up to them. Pure apart from reading files."""
    profile = _get_json(root / "speech_map" / map_name / "cluster_profile.json")["rules"]
    if cut not in profile:
        raise KeyError(f"cut {cut} not in cluster_profile.json of {map_name}")
    path = root / "placement" / map_name / f"clusters_{cut}.csv"
    if not path.is_file():
        raise FileNotFoundError(path)
    placed = pd.read_csv(path).set_index("cluster")
    for s in COMPANY_SOURCES:
        added = int(placed[s].to_numpy().sum())
        if added != totals[s]:
            raise ValueError(f"placed {s} in {path.name} add to {added}, not {totals[s]}")
    calls_total = sum(totals[s] for s in CALL_SOURCES)
    heldout: dict[str, float] = {}
    if cut == "two_level":
        heldout = _get_json(root / "head" / map_name / "heldout.json")["methods"]["neighbour"]["in_own_cluster_by_cluster"]
    out = {}
    for cid, c in profile[cut]["clusters"].items():
        i = int(cid)
        if i not in placed.index:
            raise KeyError(f"cluster {i} missing from {path.name}")
        row = placed.loc[i]
        by_source = {s: int(row[s]) for s in COMPANY_SOURCES}
        out[i] = ClusterMetrics(
            map_passages=c["map_passages"], map_by_group=c["map_by_group"], presidential_by_term=c["presidential_by_term"],
            by_subject=c["by_subject"], words=c["words"], placed_by_source=by_source, companies=int(row["companies"]),
            share_of_placed_calls=round(sum(by_source[s] for s in CALL_SOURCES) / calls_total, 4),
            share_of_placed_reports=round(by_source["reports"] / totals["reports"], 4),
            heldout_in_own_cluster=heldout.get(cid),
        )
    return out


def get_fit_shares(clusters: list[ClusterReading]) -> list[FitShares]:
    """Share of placed calls and reports in clusters of each fit grade, over the clusters read.
    These weight grades by placed counts; they are not a measured fit rate. Pure."""
    out = []
    for source, keys in (("calls", CALL_SOURCES), ("reports", ("reports",))):
        counts: dict[str, int] = {}
        for c in clusters:
            if c.interpretation is None:
                continue
            n = sum(c.metrics.placed_by_source[k] for k in keys)
            counts[c.interpretation.fit] = counts.get(c.interpretation.fit, 0) + n
        total = sum(counts.values())
        out.append(FitShares(source=source, placed_in_read_clusters=total, by_grade_counts=counts,
                             by_grade={g: round(n / total, 4) if total else 0.0 for g, n in counts.items()}))
    return out


def get_map_reading(root: Path, interpretation_path: Path) -> MapReading:
    """Join a reader's interpretation with the committed metrics of its map and cut. ``root`` is the
    case3_rebuild results tree. Raises when an interpreted cluster does not exist, or when coverage
    says all clusters but some are missing. Pure apart from reading files."""
    interp = get_interpretation(interpretation_path)
    m, cut = interp.map, interp.cut
    cut_metrics, setting = get_cut_metrics(root, m, cut)
    pass_rates, rule = get_pass_rates(root, m, cut)
    totals = {r.source: r.placed for r in pass_rates if r.set == "out_of_sample"}
    metrics = get_cluster_metrics(root, m, cut, totals)
    by_id = {c.cluster: c for c in interp.clusters}
    unknown = set(by_id) - set(metrics)
    if unknown:
        raise KeyError(f"interpreted clusters not in the cut: {sorted(unknown)}")
    if interp.coverage == "all_clusters" and set(by_id) != set(metrics):
        raise ValueError(f"coverage is all_clusters but clusters {sorted(set(metrics) - set(by_id))} are not interpreted")
    clusters = [ClusterReading(cluster=i, metrics=metrics[i], interpretation=by_id.get(i)) for i in sorted(metrics)]
    return MapReading(
        schema_version=SCHEMA_VERSION, status="EXPLORATORY", map=m, cut=cut, cut_description=CUT_DESCRIPTIONS[cut],
        reader=interp.reader, read_on=interp.read_on, coverage=interp.coverage, coverage_note=interp.coverage_note,
        draw=interp.draw, placement_rule=rule, map_passages=sum(c.map_passages for c in metrics.values()),
        setting=setting, cut_metrics=cut_metrics, pass_rates=pass_rates, heldout=get_heldout(root, m, cut),
        echo=get_echo_contrasts(root, m), fit_shares=get_fit_shares(clusters), clusters=clusters,
        findings=interp.findings,
        sources={
            "interpretation": str(interpretation_path.relative_to(root)) if interpretation_path.is_relative_to(root) else interpretation_path.name,
            "cut_metrics": f"speech_map/{m}/cluster_rules.json",
            "cluster_make_up": f"speech_map/{m}/cluster_profile.json",
            "placed_counts": f"placement/{m}/clusters_{cut}.csv",
            "pass_rates": f"placement/{m}/placement_summary.json",
            "heldout": f"head/{m}/heldout.json",
            "echo": f"echo/{m}/contrasts.csv",
        },
    )


def set_map_reading(reading: MapReading, path: Path) -> Path:
    """Write the reading as JSON, atomically (temporary file, then rename). Side effect: writes
    ``path``. Returns the path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(reading.model_dump_json(indent=1) + "\n")
    tmp.replace(path)
    return path
