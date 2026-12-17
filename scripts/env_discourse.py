"""Codebook ``env-discourse-v1.1``: passage-level coding of how companies talk about the environment.

Case 3 projects company environmental passages (earnings-call prepared remarks, answers, analysts'
questions, and sustainability reports) onto presidential reference maps. This codebook codes each
company passage on angles meant to catch subtle shifts and cheap talk, not only its subject:

- how central the environment is, how specific and verifiable the claim is, and its time frame;
- how it is framed (opportunity, cost, risk, compliance, demand, stewardship, reliability);
- hedging, agency, vocabulary (explicit climate words, technical carbon terms, euphemism), and
  whether the ESG or sustainability label is used;
- references to policy or the administration and the stance taken toward them;
- how fossil fuels are framed, cues of promotional or unverifiable claims, acknowledged trade-offs,
  and environment recast as efficiency, reliability or cost.

A second, blind task (``SubjectFit``) asks whether a company passage shares the subject of the
presidential passages of the cluster it was placed in. The coder sees sample presidential
passages of that cluster and the company passage only: no cluster label, no reader's grade, no
president names.

Codes are categorical; ``evidence`` (a phrase of at most 8 words) stays local with the passage text.

Exports: ``CODEBOOK``, ``CODEBOOK_V12``, ``DEFINITIONS``, ``PassageCode``, ``SubjectFit``, ``Reply``, ``FitReply``, ``get_prompt``,
``get_fit_prompt``, ``get_reply``, ``get_fit_reply``.
"""

from __future__ import annotations

import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

CODEBOOK = "env-discourse-v1.1"  # v1.1 adds no-content, descriptive and partner options flagged in the v1 pilot


CODEBOOK_V12 = "env-discourse-v1.2"  # v1.2 keeps every v1.1 category and adds definitions and decision tests (DEFINITIONS); used for the re-code and the second coder
# Coder guide of v1.2, approved by Oliver on 2026-11-24. Field "_field" is the field's rule; other keys define values.
DEFINITIONS: dict[str, dict[str, str]] = {
    "env_role": {
        "_field": "How central the environment is to the passage. Environmental content: emissions, climate, pollution, water, waste, "
                  "nature, resource use, and renewable or clean energy. Decide in order: is there any environmental content; is it "
                  "the main subject; does it get a clause of its own with specific content; or is it only a word or a stock phrase.",
        "central": "The environment is the main subject: most of the passage is about it, or the passage exists to make an environmental point.",
        "one_value_among_several": "One of two or more real topics. It has a clause of its own with specific content (an action, number, "
                                   "product or reason), but it is not the main point. Test: delete the environmental sentences; a substantive passage is left.",
        "passing": "Only a word or phrase inside talk about something else (a list item, an adjective, 'including our sustainability "
                   "work'), with no specific content of its own.",
        "boilerplate": "Stock wording that could appear unchanged in any company's text: safe-harbour disclaimers, generic mission lines, "
                       "index or navigation text.",
        "no_environmental_content": "Nothing environmental in the passage.",
    },
    "specificity": {
        "_field": "The most specific environmental content. Take the highest level present, in this order.",
        "quantified": "A number, percentage or date attached to environmental content.",
        "named_action": "A named project, product, programme or practice the company carries out.",
        "general_commitment": "The company commits, plans or aims without naming what it will do.",
        "value_statement": "The company only says it values or cares about the environment.",
        "description_only": "Describes markets, policy, weather or others' actions, with no claim about the company's own environmental action. "
                            "If the company is the subject of an environmental action, this is not description_only.",
        "none": "No environmental content.",
    },
    "verifiability": {
        "_field": "The strongest anchor the passage offers for its environmental claim.",
        "external_standard_or_rating": "A named external standard, framework or rating (for example GRI, SASB, TCFD, CDP, SBTi).",
        "assured_or_audited": "Third-party assurance or audit of the figures.",
        "own_metric": "A company metric or figure without outside assurance.",
        "none": "No anchor.",
    },
    "agency": {
        "_field": "Who drives the environmental action in the passage. Analysts' questions: none.",
        "company_acts": "The company is the subject of the environmental action.",
        "company_enables_others": "The company's product or service lets customers, suppliers, farmers or other partners act.",
        "external_forces_drive": "Policy, markets, customers or weather drive the change, with no company action described.",
        "mixed": "Two of the above, with similar weight.",
        "none": "No environmental action is described.",
    },
    "climate_vocabulary": {
        "_field": "The most explicit climate wording used.",
        "explicit_climate": "Climate change, climate crisis, global warming, climate risk.",
        "technical_carbon": "Emissions, greenhouse gas, Scope 1, 2 or 3, carbon intensity, net zero, without climate words.",
        "euphemistic": "Energy transition, lower-carbon, sustainable future, clean energy, without naming climate or emissions.",
        "none": "None of these.",
    },
    "label": {
        "_field": "Whether the passage uses the ESG label, the sustainability label (including the adjective 'sustainable'), both or neither.",
        "esg": "ESG only.", "sustainability": "Sustainability or sustainable only.", "both": "Both.", "neither": "Neither.",
    },
    "policy_reference": {
        "_field": "The most specific policy reference. Take the first that applies, in this order.",
        "named_law_or_rule": "A named law, rule or programme: for example the Inflation Reduction Act, the Clean Air Act, a named EPA rule, a state renewable standard by name.",
        "administration_or_president": "The administration, a president or a named agency's leadership.",
        "international_agreement": "The Paris Agreement or another international accord.",
        "generic_regulation": "Regulation, policy, incentives or tax credits without a name.",
        "none": "No policy reference.",
    },
    "tone": {
        "_field": "The overall tone toward the environmental content.",
        "promotional": "Sells the company's record or plans.", "informational": "Reports or explains without selling.",
        "defensive": "Answers criticism or justifies.", "critical": "Criticises a policy, practice or actor.",
    },
    "claim_cues": {
        "_field": "Cues of promotional or hard-to-check claims attached to environmental content. Several allowed, separated by ';'. Use none when absent.",
        "superlative_or_leadership_claim": "Leading, first, best-in-class, industry-leading.",
        "award_or_ranking": "A named award, index or rating won or held.",
        "vague_unverifiable_claim": "Green, eco-friendly, responsible or sustainable claims about the company with no measure.",
        "offsets_or_credits": "Carbon offsets, credits or renewable energy certificates.",
        "none": "None.",
    },
    "recast_as_efficiency": {
        "_field": "True only when an environmental subject is presented as cost, efficiency, reliability or affordability, with no "
                  "environmental claim of its own. Sales or revenue framing alone is not recast.",
        "True": "Recast.", "False": "Not recast.",
    },
}


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


Framing = Literal["growth_opportunity", "cost_or_savings", "risk", "regulation_compliance", "customer_demand",
                  "investor_demand", "stewardship_moral", "community", "reliability_affordability", "energy_security", "none"]
Cue = Literal["superlative_or_leadership_claim", "award_or_ranking", "vague_unverifiable_claim", "offsets_or_credits", "none"]


class PassageCode(_Frozen):
    n: int = Field(..., description="Passage number in the request")
    env_role: Literal["central", "one_value_among_several", "passing", "boilerplate", "no_environmental_content"] = Field(..., description="How central the environment is to the passage")
    specificity: Literal["quantified", "named_action", "general_commitment", "value_statement", "description_only", "none"] = Field(..., description="Most specific environmental content: a number or target; a named project, product or practice; a general commitment; a statement of values only; a description or observation with no claim about the company; none")
    time_frame: Literal["past_result", "current_action", "future_target", "aspiration_undated", "none"]
    target_year: int | None = Field(None, description="Year of a stated environmental target, if any")
    verifiability: Literal["external_standard_or_rating", "assured_or_audited", "own_metric", "none"] = Field(..., description="Strongest anchor offered: a named external standard, rating or framework; third-party assurance; a company metric; none")
    framing: list[Framing] = Field(..., description="Every framing present, most prominent first")
    hedging: Literal["none", "some", "heavy"] = Field(..., description="Qualifiers such as aim, strive, may, seek, subject to")
    agency: Literal["company_acts", "company_enables_others", "external_forces_drive", "mixed", "none"] = Field(..., description="company_enables_others covers customers, suppliers, farmers and other partners")
    climate_vocabulary: Literal["explicit_climate", "technical_carbon", "euphemistic", "none"] = Field(..., description="explicit_climate: climate change, climate crisis, global warming; technical_carbon: emissions, GHG, Scope 1, carbon intensity without climate words; euphemistic: energy transition, lower-carbon, sustainable future without naming climate or emissions")
    label: Literal["esg", "sustainability", "both", "neither"] = Field(..., description="Whether the passage uses the ESG label, the sustainability label, both or neither")
    policy_reference: Literal["named_law_or_rule", "administration_or_president", "generic_regulation", "international_agreement", "none"]
    policy_stance: Literal["supportive", "neutral", "critical", "adaptive", "none"] = Field(..., description="Stance toward referenced policy; adaptive means adjusting to or complying with it without judging it")
    fossil_framing: Literal["transition_away", "bridge_or_cleaner_fossil", "continued_reliance", "none"]
    claim_cues: list[Cue] = Field(..., description="Cues of promotional or hard-to-verify claims")
    tone: Literal["promotional", "informational", "defensive", "critical"]
    tradeoff_acknowledged: bool = Field(..., description="True when the passage names a cost, conflict or trade-off of environmental action")
    recast_as_efficiency: bool = Field(..., description="True when an environmental subject is presented as efficiency, reliability, cost or affordability with no environmental claim of its own")
    analyst_move: Literal["challenge", "clarify", "opportunity", "not_a_question"] = Field(..., description="For analysts' questions: pressing on risk or cost, asking for detail, or inviting the growth story")
    evidence: str = Field(..., description="The phrase that most supports env_role and specificity, at most 8 words")


class SubjectFit(_Frozen):
    n: int
    shared: Literal["subject", "broad_subject", "register_or_form_only", "neither"] = Field(..., description="What the company passage shares with the reference passages: their specific subject; only a broad area (for example climate in general); only the kind of language or document form; neither")
    subject_of_reference: str = Field(..., description="The reference passages' common subject, in at most 8 words")
    evidence: str = Field(..., description="The phrase in the company passage that decides the code, at most 8 words")


class Reply(_Frozen):
    codes: list[PassageCode]
    codebook_problems: str = Field(..., description="Any passage the codebook did not fit, and why; empty if none")


class FitReply(_Frozen):
    codes: list[SubjectFit]
    codebook_problems: str


GUIDE = """You code passages from US company earnings calls and sustainability reports for how they talk about the environment.
Code what the passage says, not what the company does elsewhere. Judge each passage on its own.
Return JSON only, matching this schema:
{schema}
Rules:
- One code object per passage, with the passage number n.
- framing and claim_cues are lists; use ["none"] when nothing applies.
- evidence is copied from the passage and is at most 8 words.
- analyst_move is not_a_question unless the passage is an analyst's question.
"""

FIT_GUIDE = """Each item gives sample reference passages from one group and one company passage placed in that group.
Say what the company passage shares with the reference passages. Do not guess who wrote the reference passages.
Return JSON only, matching this schema:
{schema}
Codes:
- subject: the company passage is about the same specific subject as the reference passages.
- broad_subject: only the same broad area (for example climate or water in general).
- register_or_form_only: no shared subject, but similar kind of language or document form (procedural lists, values talk, governance language).
- neither.
"""


def get_prompt(rows: list[dict[str, str]]) -> str:
    """Prompt for one request: the guide and numbered passages with their source. ``rows`` carry
    ``source`` and ``text``. Pure."""
    head = GUIDE.format(schema=json.dumps(Reply.model_json_schema()))
    body = "\n\n".join(f"[{i}] ({r['source']}) {r['text']}" for i, r in enumerate(rows, 1))
    return f"{head}\nPassages:\n\n{body}"


def get_fit_prompt(items: list[dict[str, object]]) -> str:
    """Prompt for the blind subject-fit task. Each item carries ``reference`` (list of passage
    texts) and ``text`` (the company passage). Pure."""
    head = FIT_GUIDE.format(schema=json.dumps(FitReply.model_json_schema()))
    parts = []
    for i, it in enumerate(items, 1):
        refs = "\n".join(f"  - {t}" for t in it["reference"])  # type: ignore[union-attr]
        parts.append(f"[{i}]\nReference passages:\n{refs}\nCompany passage: {it['text']}")
    return f"{head}\nItems:\n\n" + "\n\n".join(parts)


def get_reply(content: str, n: int) -> Reply:
    """Validate a reply for ``n`` passages: parses, validates, and checks every number appears
    once. Raises ValueError otherwise. Pure."""
    r = Reply.model_validate_json(content)
    if sorted(c.n for c in r.codes) != list(range(1, n + 1)):
        raise ValueError("reply does not code each passage once")
    for c in r.codes:
        if len(c.evidence.split()) > 8:
            raise ValueError(f"evidence over 8 words for passage {c.n}")
    return r


def get_fit_reply(content: str, n: int) -> FitReply:
    """Validate a subject-fit reply for ``n`` items, as ``get_reply``. Pure."""
    r = FitReply.model_validate_json(content)
    if sorted(c.n for c in r.codes) != list(range(1, n + 1)):
        raise ValueError("reply does not code each item once")
    return r
