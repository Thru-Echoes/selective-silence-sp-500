"""The exploration section of the Chapter 2 overview page, computed from committed artifacts.

Reads the label-exploration results (E0 to E6) and reduces them to the
figures the page draws. Every number comes from a committed file listed in
the returned ``inputs``; a missing file raises instead of being skipped.

Exports: ``NEURAL``, ``ReserveRow``, ``PurityRow``, ``AgreementCell``,
``DirectionRow``, ``PlacementRow``, ``EdgeKindRow``, ``RelevanceRow``,
``EncoderRow``, ``FindingView``, ``ExplorationView``, ``get_exploration_view``.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

from label_discovery.records import FileDigest, get_file_digest
from pydantic import BaseModel, ConfigDict, Field

EXPLORATION = Path("results") / "corporate_presidential" / "label_exploration"
NEURAL = ("minilm_l6", "minilm_multi", "mpnet", "e5_large", "openai_te3l")
ENCODER_NAMES = {
    "minilm_l6": "MiniLM-L6",
    "minilm_multi": "Multilingual MiniLM",
    "mpnet": "MPNet",
    "e5_large": "E5-large",
    "openai_te3l": "OpenAI 3-large",
    "tfidf": "Word counts (TF-IDF)",
}
STRATA = ("obama", "trump_1", "biden", "trump_2", "corporate")
PURITY_SYSTEM = "claude_holistic_direction/claude_c1"
PURITY_DIMS = ("register", "function", "subject", "climate_posture", "justification", "ref:stratum")
LENS_ORDER = ("sol_taxonomy", "sol_minimal", "sol_topic_direction", "sol_edge_cases")
D4_PLACEMENT = ("G04", "G07", "G10")


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class ReserveRow(_Frozen):
    """Explore and reserve counts for one stratum."""

    stratum: str = Field(..., description="Administration or 'corporate'.")
    explore_kept: int = Field(..., ge=0, description="Keyword-kept passages on the explore side.")
    reserve_kept: int = Field(..., ge=0, description="Keyword-kept passages in the reserve.")
    explore_documents: int = Field(..., ge=0, description="Documents on the explore side.")
    reserve_documents: int = Field(..., ge=0, description="Documents in the reserve.")


class PurityRow(_Frozen):
    """Excess neighbour purity for one dimension within one source (neural encoders)."""

    scope: str = Field(..., description="'presidential' or 'corporate'.")
    dimension: str = Field(..., description="Dimension of the first Claude pass, or 'ref:stratum'.")
    mean: float = Field(..., description="Mean excess purity over neural encoders.")
    low: float = Field(..., description="Lowest encoder.")
    high: float = Field(..., description="Highest encoder.")
    n: int = Field(..., ge=1, description="Passages in scope.")


class AgreementCell(_Frozen):
    """Concept-level ARI between two schemes on one half."""

    half: str = Field(..., description="'A' or 'B'.")
    a: str = Field(..., description="Scheme (lens id or 'D4').")
    b: str = Field(..., description="Scheme (lens id or 'D4').")
    ari: float = Field(..., description="Adjusted Rand index on shared concepts.")


class DirectionRow(_Frozen):
    """Where one signed dimension's poles fall, and whether embeddings separate them."""

    system: str = Field(..., description="Category system id.")
    dimension: str = Field(..., description="Signed dimension.")
    presidential_plus: int = Field(..., ge=0, description="+ labels on presidential passages.")
    presidential_minus: int = Field(..., ge=0, description="- labels on presidential passages.")
    trump_minus: int = Field(..., ge=0, description="- labels in the two Trump terms.")
    corporate_plus: int = Field(..., ge=0, description="+ labels on corporate passages.")
    corporate_minus: int = Field(..., ge=0, description="- labels on corporate passages.")
    auc_low: float | None = Field(..., description="Lowest presidential-only axis AUC.")
    auc_high: float | None = Field(..., description="Highest presidential-only axis AUC.")
    n_significant: int = Field(..., ge=0, description="Neural encoders with axis p below 0.05.")
    n_encoders: int = Field(..., ge=0, description="Neural encoders tested.")


class PlacementRow(_Frozen):
    """Same-label share among nearest other-source passages, against chance."""

    source: str = Field(..., description="'D4' or the topic-and-direction half.")
    label: str = Field(..., description="Concept or group name.")
    from_side: str = Field(..., description="Source of the profiled passages.")
    n: int = Field(..., ge=1, description="Passages profiled.")
    same: float = Field(..., description="Mean same-label share over neural encoders.")
    chance: float = Field(..., description="Share expected by chance.")


class EdgeKindRow(_Frozen):
    """How one kind of embedding-selected edge case fared in the blind reading."""

    kind: str = Field(..., description="Edge kind id.")
    n: int = Field(..., ge=1, description="Passages.")
    out_of_scope: int = Field(..., ge=0, description="Judged not about climate or energy.")


class RelevanceRow(_Frozen):
    """Leave-one-out embedding relevance within one source against the majority baseline."""

    side: str = Field(..., description="'presidential' or 'corporate'.")
    low: float = Field(..., description="Lowest neural-encoder accuracy.")
    high: float = Field(..., description="Highest neural-encoder accuracy.")
    baseline: float = Field(..., description="Accuracy of always guessing the larger class.")


class EncoderRow(_Frozen):
    """One encoder's profile."""

    encoder: str = Field(..., description="Display name.")
    truncated_share: float = Field(..., description="Discovery passages cut by the token limit.")
    seed_ari: float = Field(..., description="Agreement between k-means seeds at K = 10.")
    cross_ari: float = Field(..., description="Mean agreement with the other encoders at K = 10.")
    source_auc: float = Field(..., description="Presidential against corporate axis AUC.")


class FindingView(_Frozen):
    """One finding as the page shows it."""

    finding_id: str = Field(..., description="Id.")
    verdict: str = Field(..., description="Verdict.")
    area: str = Field(..., description="Area.")
    title: str = Field(..., description="Title.")
    found: str = Field(..., description="What was found.")
    means: str = Field(..., description="What it means for the chapter.")


class ExplorationView(_Frozen):
    """Everything the page's exploration section draws."""

    reserve: list[ReserveRow] = Field(..., description="Reserve split by stratum.")
    purity: list[PurityRow] = Field(..., description="What embedding neighbours follow.")
    agreement: list[AgreementCell] = Field(..., description="Scheme agreement per half.")
    direction: list[DirectionRow] = Field(..., description="Signed dimensions.")
    placement: list[PlacementRow] = Field(..., description="Placement in miniature.")
    edge_kinds: list[EdgeKindRow] = Field(..., description="Edge-case selection check.")
    relevance: list[RelevanceRow] = Field(..., description="Embedding relevance gate.")
    encoders: list[EncoderRow] = Field(..., description="Encoder profiles.")
    findings: list[FindingView] = Field(..., description="The findings.")
    findings_caveat: str = Field(..., description="Shared caveat.")
    n_systems: int = Field(..., ge=1, description="Category systems compared.")
    n_concepts: int = Field(..., ge=1, description="Shared concepts in the alignment.")
    n_facets: int = Field(..., ge=1, description="Facet types in the alignment.")


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def get_exploration_view(research_root: Path) -> tuple[ExplorationView, list[FileDigest]]:
    """Reduce the committed exploration artifacts to the page's figures.

    Side effects: reads files. Raises ``FileNotFoundError`` when an artifact is missing.
    """
    root = research_root / EXPLORATION
    paths = {
        "reserve": root / "e0_reserve" / "split.json",
        "purity": root / "e5_compare" / "purity.csv",
        "agreement": root / "e5_compare" / "agreement.csv",
        "signed": root / "e5_compare" / "signed_counts.csv",
        "direction": root / "e5_compare" / "direction_separability.csv",
        "placement": root / "e5_compare" / "cross_source.csv",
        "placement_d4": root / "e2_structure" / "cross_source.csv",
        "edge_kinds": root / "e5_compare" / "edge_kinds.csv",
        "relevance": root / "e2_structure" / "relevance.csv",
        "seeds": root / "e2_structure" / "seed_stability.csv",
        "cross_encoder": root / "e2_structure" / "cross_encoder.csv",
        "separability": root / "e2_structure" / "separability.csv",
        "alignment": root / "e5_alignment" / "alignment.json",
        "findings": root / "e6_findings" / "findings.json",
        "systems": root / "e5_compare" / "systems.csv",
    }
    refs = sorted((root / "e2_embeddings" / "discovery").glob("*/ref.json"))
    for path in [*paths.values(), *refs]:
        if not path.is_file():
            raise FileNotFoundError(path)
    inputs = [
        get_file_digest(f"exploration:{k}", p, p.relative_to(research_root).as_posix())
        for k, p in paths.items()
    ] + [
        get_file_digest("exploration:embedding_ref", p, p.relative_to(research_root).as_posix())
        for p in refs
    ]

    counts = json.loads(paths["reserve"].read_text(encoding="utf-8"))["counts"]
    reserve = [
        ReserveRow(
            stratum=s,
            explore_kept=counts[s]["explore_kept_passages"],
            reserve_kept=counts[s]["reserve_kept_passages"],
            explore_documents=counts[s]["explore_documents"],
            reserve_documents=counts[s]["reserve_documents"],
        )
        for s in STRATA
    ]

    pur: dict[tuple[str, str], list[tuple[float, int]]] = defaultdict(list)
    for r in _rows(paths["purity"]):
        if (
            r["system"] == PURITY_SYSTEM
            and r["encoder"] in NEURAL
            and r["excess"]
            and r["scope"] != "all"
        ):
            pur[(r["scope"], r["dimension"])].append((float(r["excess"]), int(r["n"])))
    purity = [
        PurityRow(
            scope=scope,
            dimension=dim,
            mean=round(mean(v for v, _ in pur[(scope, dim)]), 4),
            low=min(v for v, _ in pur[(scope, dim)]),
            high=max(v for v, _ in pur[(scope, dim)]),
            n=pur[(scope, dim)][0][1],
        )
        for scope in ("presidential", "corporate")
        for dim in PURITY_DIMS
        if (scope, dim) in pur
    ]

    def lens_of(pid: str) -> tuple[str, str]:
        if pid.startswith("ref/d4"):
            return "D4", ""
        system, half = pid.split("/")[0], pid.split("/")[1]
        return system, half

    agreement = []
    for r in _rows(paths["agreement"]):
        if r["kind"] not in ("system_concepts", "d4_concepts"):
            continue
        (a, half), (b, _) = lens_of(r["a"]), lens_of(r["b"])
        agreement.append(AgreementCell(half=half, a=a, b=b, ari=float(r["ari"])))

    signed: dict[tuple[str, str], dict[str, dict[str, int]]] = defaultdict(dict)
    for r in _rows(paths["signed"]):
        signed[(r["system"], r["dimension"])][r["stratum"]] = {
            k: int(r[k]) for k in ("+", "0", "-")
        }
    sep: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for r in _rows(paths["direction"]):
        if r["scope"] == "presidential" and r["encoder_id"] in NEURAL:
            sep[(r["system"], r["dimension"])].append(r)
    direction = []
    for (system, dim), by in sorted(signed.items()):
        pres = [s for s in by if s != "corporate"]
        tests = sep.get((system, dim), [])
        aucs = [float(t["axis_auc"]) for t in tests]
        direction.append(
            DirectionRow(
                system=system,
                dimension=dim,
                presidential_plus=sum(by[s]["+"] for s in pres),
                presidential_minus=sum(by[s]["-"] for s in pres),
                trump_minus=sum(by[s]["-"] for s in pres if s.startswith("trump")),
                corporate_plus=by.get("corporate", {}).get("+", 0),
                corporate_minus=by.get("corporate", {}).get("-", 0),
                auc_low=min(aucs) if aucs else None,
                auc_high=max(aucs) if aucs else None,
                n_significant=sum(float(t["axis_p_value"]) < 0.05 for t in tests),
                n_encoders=len(tests),
            )
        )

    alignment = json.loads(paths["alignment"].read_text(encoding="utf-8"))
    names = {c["concept_id"]: c["name"] for c in alignment["concepts"]}
    place: dict[tuple[str, str, str], list[tuple[float, float, int]]] = defaultdict(list)
    for r in _rows(paths["placement"]):
        system = r["partition_id"].split("/")[0]
        if system == "sol_topic_direction" and r["encoder_id"] in NEURAL and r["label"] != "OUT":
            half = r["partition_id"].split("/")[1]
            place[(f"topic-and-direction {half}", names[r["label"]], r["from_side"])].append(
                (float(r["same_label"]), float(r["chance"]), int(r["n"]))
            )
    for r in _rows(paths["placement_d4"]):
        if r["label"] in D4_PLACEMENT and r["encoder_id"] in NEURAL:
            place[("D4", r["label"], r["from_side"])].append(
                (float(r["same_label"]), float(r["chance"]), int(r["n"]))
            )
    placement = [
        PlacementRow(
            source=src,
            label=label,
            from_side=side,
            n=v[0][2],
            same=round(mean(x[0] for x in v), 4),
            chance=v[0][1],
        )
        for (src, label, side), v in sorted(place.items())
        if v[0][2] >= 5
    ]

    edge_kinds = [
        EdgeKindRow(kind=r["kind"], n=int(r["n"]), out_of_scope=int(r["n_out_of_scope"]))
        for r in _rows(paths["edge_kinds"])
        if r["system"].startswith("claude_edge_cases")
    ]

    rel: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in _rows(paths["relevance"]):
        if r["set"] == "discovery" and r["encoder"] in NEURAL:
            rel[r["stratum"]].append(r)
    relevance = []
    for side in ("presidential", "corporate"):
        rows = rel[side]
        n, pos = int(rows[0]["n"]), int(rows[0]["labeled_relevant"])
        accs = [float(r["loo_accuracy"]) for r in rows]
        relevance.append(
            RelevanceRow(
                side=side, low=min(accs), high=max(accs), baseline=round(max(pos, n - pos) / n, 4)
            )
        )

    seeds = {
        r["encoder"]: float(r["mean_ari_between_seeds"])
        for r in _rows(paths["seeds"])
        if r["k"] == "10"
    }
    cross: dict[str, list[float]] = defaultdict(list)
    for r in _rows(paths["cross_encoder"]):
        if r["k"] == "10":
            cross[r["encoder_a"]].append(float(r["mean_ari"]))
            cross[r["encoder_b"]].append(float(r["mean_ari"]))
    source_auc = {
        r["encoder_id"]: float(r["axis_auc"])
        for r in _rows(paths["separability"])
        if r["comparison"] == "source_among_relevant"
    }
    truncated: dict[str, float] = {}
    for ref in refs:
        data: dict[str, Any] = json.loads(ref.read_text(encoding="utf-8"))
        truncated[data["encoder_id"]] = round(data["n_truncated"] / data["n_passages"], 4)
    encoders = [
        EncoderRow(
            encoder=ENCODER_NAMES[e],
            truncated_share=truncated[e],
            seed_ari=seeds[e],
            cross_ari=round(mean(cross[e]), 4),
            source_auc=source_auc[e],
        )
        for e in (*NEURAL, "tfidf")
    ]

    fdata = json.loads(paths["findings"].read_text(encoding="utf-8"))
    findings = [
        FindingView(**{k: f[k] for k in FindingView.model_fields}) for f in fdata["findings"]
    ]
    n_systems = len(_rows(paths["systems"]))
    view = ExplorationView(
        reserve=reserve,
        purity=purity,
        agreement=agreement,
        direction=direction,
        placement=placement,
        edge_kinds=edge_kinds,
        relevance=relevance,
        encoders=encoders,
        findings=findings,
        findings_caveat=fdata["caveat"],
        n_systems=n_systems,
        n_concepts=len(alignment["concepts"]),
        n_facets=len(alignment["facet_types"]),
    )
    return view, inputs


# --- cross-source section (E7 to E11) ------------------------------------------


class MethodRow(_Frozen):
    """One transformation or rewrite condition, summarised over the three encoders."""

    group: str = Field(..., description="'embedding' or 'rewrite'.")
    method: str = Field(..., description="Method or condition id.")
    probe_low: float = Field(..., description="Lowest probe AUC.")
    probe_high: float = Field(..., description="Highest probe AUC.")
    null_low: float = Field(..., description="Lowest probe null mean.")
    null_high: float = Field(..., description="Highest probe null mean.")
    n_at_null: int = Field(..., ge=0, description="Encoders whose probe does not beat its null.")
    cross_low: float = Field(..., description="Lowest same-concept share across sources.")
    cross_high: float = Field(..., description="Highest same-concept share across sources.")
    chance: float = Field(..., description="Chance same-concept share.")
    purity_low: float = Field(..., description="Lowest within-source topic purity.")
    purity_high: float = Field(..., description="Highest within-source topic purity.")


class AxisPoint(_Frozen):
    """Mean projection of one source's passages in one year on the presidential axis."""

    side: str = Field(..., description="Source.")
    year: int = Field(..., description="Calendar year (presidential) or report year (corporate).")
    mean: float = Field(..., description="Mean projection.")
    se: float = Field(..., description="Standard error.")
    n: int = Field(..., ge=1, description="Passages.")


class ComovementRow(_Frozen):
    """Year-to-year co-movement at one lag, over encoders."""

    lag: int = Field(..., description="-1: presidents a year ahead; +1: companies a year ahead.")
    cos_low: float = Field(..., description="Lowest mean cosine.")
    cos_high: float = Field(..., description="Highest mean cosine.")
    n_significant: int = Field(..., ge=0, description="Runs with p below 0.05.")
    n_runs: int = Field(..., ge=1, description="Encoder and filter runs.")


class VerdictView(_Frozen):
    """One independent GPT analyst verdict."""

    lens: str = Field(..., description="'correspondence' or 'change'.")
    sample: str = Field(..., description="Sample folder.")
    supported: str = Field(..., description="'yes', 'partly' or 'no'.")
    why: str = Field(..., description="The pass's reason.")


class AdviceItem(_Frozen):
    """One consensus recommendation."""

    action: str = Field(..., description="Action.")
    why: str = Field(..., description="Reason.")
    supported_by: str = Field(..., description="'claude', 'gpt' or 'both'.")


class Disagreement(_Frozen):
    """One disagreement and how the consensus pass resolved it."""

    issue: str = Field(..., description="Issue.")
    claude: str = Field(..., description="Claude's position.")
    gpt: str = Field(..., description="GPT's position.")
    resolution: str = Field(..., description="Resolution.")


class AdvisorView(_Frozen):
    """One independent GPT advisor's view of the two ideas."""

    name: str = Field(..., description="Advisor lens.")
    on_transformation: str = Field(..., description="On a transformation between sources.")
    on_change: str = Field(..., description="On comparing change within each source.")
    biggest_risk: str = Field(..., description="The advisor's biggest risk.")


class CrossSourceView(_Frozen):
    """Everything the page's cross-source section draws."""

    ceremonial: list[dict[str, Any]] = Field(..., description="Ceremonial rule summary rows.")
    methods: list[MethodRow] = Field(..., description="Transformations and rewrites.")
    axis: list[AxisPoint] = Field(..., description="Presidential-axis means by year.")
    comovement: list[ComovementRow] = Field(..., description="Co-movement by lag.")
    period_cosines: dict[str, list[float]] = Field(..., description="Transition to cosines.")
    verdicts: list[VerdictView] = Field(..., description="Independent analyst verdicts.")
    advisors: list[AdvisorView] = Field(..., description="Independent advisors.")
    final_do: list[AdviceItem] = Field(..., description="Consensus: do.")
    final_dont: list[AdviceItem] = Field(..., description="Consensus: do not.")
    disagreements: list[Disagreement] = Field(..., description="Resolved disagreements.")
    consensus_verdict: str = Field(..., description="The consensus pass's overall verdict.")
    n_objections: int = Field(..., ge=0, description="Objections raised by the adversarial passes.")


def _method_rows(rows: list[dict[str, str]], group: str, method_key: str) -> list[MethodRow]:
    by: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in rows:
        by[r[method_key]].append(r)
    out = []
    for method, rs in by.items():
        f = lambda k: [float(r[k]) for r in rs]  # noqa: E731
        out.append(
            MethodRow(
                group=group,
                method=method,
                probe_low=min(f("source_auc")),
                probe_high=max(f("source_auc")),
                null_low=min(f("probe_null")),
                null_high=max(f("probe_null")),
                n_at_null=sum(float(r["probe_p"]) >= 0.05 for r in rs),
                cross_low=min(f("cross_same")),
                cross_high=max(f("cross_same")),
                chance=float(rs[0]["cross_chance"]),
                purity_low=min(f("purity_excess")),
                purity_high=max(f("purity_excess")),
            )
        )
    return out


def get_cross_source_view(research_root: Path) -> tuple[CrossSourceView, list[FileDigest]]:
    """Reduce the committed E7 to E11 artifacts to the page's cross-source figures.

    Side effects: reads files. Raises ``FileNotFoundError`` when an artifact is missing.
    """
    root = research_root / EXPLORATION
    paths = {
        "ceremonial": root / "e7_ceremonial" / "summary.csv",
        "bridge": root / "e8_bridge" / "scores.csv",
        "rewrite": root / "e10_rewrite" / "scores" / "scores.csv",
        "axis": root / "e9_temporal" / "axis_by_year.csv",
        "comovement": root / "e9_temporal" / "comovement.csv",
        "periods": root / "e9_temporal" / "period_changes.csv",
        "consensus": root / "e11_advice" / "consensus" / "consensus" / "output.json",
    }
    analyses = sorted((root / "e11_analysts").glob("*/*/analysis.json"))
    advisors = sorted((root / "e11_advice" / "advisors").glob("*/output.json"))
    adversaries = sorted((root / "e11_advice" / "adversaries").glob("*/output.json"))
    for path in [*paths.values(), *analyses, *advisors, *adversaries]:
        if not path.is_file():
            raise FileNotFoundError(path)
    if not analyses or not advisors or not adversaries:
        raise FileNotFoundError("E11 analyst, advisor or adversary outputs are missing")
    every = [*paths.values(), *analyses, *advisors, *adversaries]
    inputs = [
        get_file_digest("cross_source", p, p.relative_to(research_root).as_posix()) for p in every
    ]
    ceremonial = [dict(r) for r in _rows(paths["ceremonial"]) if r["rule"] == "cp-ceremonial-v1"]
    bridge = [
        r
        for r in _rows(paths["bridge"])
        if r["scope"] == "all" and r["labels"] == "d4" and r["encoder_id"] in NEURAL
    ]
    rewrite = [r for r in _rows(paths["rewrite"]) if r["encoder_id"] in NEURAL]
    methods = _method_rows(bridge, "embedding", "method") + _method_rows(
        rewrite, "rewrite", "method"
    )
    axis = [
        AxisPoint(
            side=r["side"],
            year=int(r["year"]),
            mean=float(r["mean"]),
            se=float(r["se"]),
            n=int(r["n"]),
        )
        for r in _rows(paths["axis"])
        if r["encoder"] == "openai_te3l" and r["filter"] == "kept_two_ids"
    ]
    co: dict[int, list[dict[str, str]]] = defaultdict(list)
    for r in _rows(paths["comovement"]):
        co[int(r["lag"])].append(r)
    comovement = [
        ComovementRow(
            lag=lag,
            cos_low=min(float(r["mean_cosine"]) for r in rs),
            cos_high=max(float(r["mean_cosine"]) for r in rs),
            n_significant=sum(float(r["p_value"]) < 0.05 for r in rs),
            n_runs=len(rs),
        )
        for lag, rs in sorted(co.items())
    ]
    periods: dict[str, list[float]] = defaultdict(list)
    for r in _rows(paths["periods"]):
        if r["side"] == "cosine":
            periods[r["change"]].append(float(r["vector_norm"]))
    verdicts = []
    for p in analyses:
        d = json.loads(p.read_text(encoding="utf-8"))
        verdicts.append(
            VerdictView(
                lens=p.parent.parent.name,
                sample=p.parent.name,
                supported=d["verdict"]["supported"],
                why=d["verdict"]["why"],
            )
        )
    advisor_views = []
    for p in advisors:
        d = json.loads(p.read_text(encoding="utf-8"))
        advisor_views.append(
            AdvisorView(
                name=p.parent.name,
                on_transformation=d["on_transformation_idea"],
                on_change=d["on_change_over_time_idea"],
                biggest_risk=d["biggest_risk"],
            )
        )
    consensus = json.loads(paths["consensus"].read_text(encoding="utf-8"))
    n_objections = sum(
        len(json.loads(p.read_text(encoding="utf-8"))["objections"]) for p in adversaries
    )
    view = CrossSourceView(
        ceremonial=ceremonial,
        methods=methods,
        axis=axis,
        comovement=comovement,
        period_cosines=dict(periods),
        verdicts=verdicts,
        advisors=advisor_views,
        final_do=[AdviceItem(**a) for a in consensus["final_do"]],
        final_dont=[AdviceItem(**a) for a in consensus["final_dont"]],
        disagreements=[Disagreement(**x) for x in consensus["disagreements"]],
        consensus_verdict=consensus["verdict"],
        n_objections=n_objections,
    )
    return view, inputs
