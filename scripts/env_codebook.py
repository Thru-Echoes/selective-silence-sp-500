"""Concept codebook for environmental and energy statements (``env-concepts-v1`` and ``-v2``).

Version 2 adds environmental justice and a separate disaster and extreme-weather flag, drops
efficiency as a subtopic, narrows regulation_compliance, and adds rules for bare names, product
lists, report boilerplate, context inheritance and protective government actions. Version 3 makes clean and
renewable energy count as climate and energy, treats descriptions in protective documents as
pro-environmental, adds a reference_only flag for named items a passage acts on, and adds rules
for industrial accidents, ordinary waste and water business, transition jobs, just transition,
the value of nature and assurance of disclosures. Version 3.1 (frozen, ``FROZEN``) adds
the stance rule for corporate and investor activity and the rule for renewable fuels as a market
driver. Earlier versions are kept verbatim so earlier runs stay reproducible.

Readers (GPT models through the API, Claude inline) apply the same text. The codebook defines
concepts, not words: a passage is coded by what it says, read with the words just before it.
Readers also report concepts the codebook lacks and parts of it that should be removed, merged
or made clearer.

Exports: ``CODEBOOK_ID``, ``CODEBOOKS``, ``FROZEN``, ``SUBTOPICS``, ``SUBTOPICS_V1``, ``STANCES``, ``CODEBOOK``, ``Code``, ``BatchFeedback``,
``get_prompt``, ``get_codes``.
"""

from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

CODEBOOK_ID = "env-concepts-v3.1"
SUBTOPICS_V1 = ("climate", "air", "water", "waste_toxics_cleanup", "land_nature", "regulation_compliance",
                "efficiency", "sustainability_esg")
SUBTOPICS = ("climate", "air", "water", "waste_toxics_cleanup", "land_nature", "environmental_justice",
             "regulation_compliance", "sustainability_esg")
STANCES = ("pro_environmental", "neutral", "non_environmental_framing", "anti_environmental", "none")

CODEBOOK_V1 = """You code passages from US presidential documents (spoken remarks; written orders, proclamations and statements), S&P 500 earnings calls (management's prepared remarks, management's answers, analysts' questions) and corporate sustainability reports, 2013 to 2026, for a study of how presidents and companies talk about the environment and energy.

Read each passage with the words before it ("context"). Code the passage, not the context, but use the context to understand it. A statement is any identifiable claim, commitment, decision, action or question; it may be one clause of the passage.

environmental (true or false): some part of the passage makes a statement about environmental impact, meaning the effects of human activity on the natural environment and the response to them, or about environmental protection, environmental rules, or the people and movements for or against them. Statements AGAINST environmental protection count (for example calling climate rules job-killing, mocking climate science, celebrating a rollback).

subtopics (every one that applies, only when environmental is true):
- climate: climate change and the response to it; greenhouse gases and cutting them; targets such as net zero; carbon pricing, credits, capture; climate policy, treaties and disclosure; clean energy or electrification framed as cutting emissions or as a transition; climate risk; physical effects tied to a changing climate; adaptation.
- air: conventional air pollution and its rules (sulfur, nitrogen oxides, mercury, particulates, ozone, air toxics, scrubbers, engine and vehicle emission standards for those pollutants).
- water: water quality, discharge, wastewater, drinking water, water use and scarcity, oceans.
- waste_toxics_cleanup: waste, recycling, plastics, packaging waste, hazardous substances, chemicals, spills, leaks, contamination, coal ash, remediation and cleanup.
- land_nature: conservation, public lands, monuments, wildlife, endangered species, habitat, forests, biodiversity, fisheries, land use.
- regulation_compliance: environmental agencies, laws, permits, reviews, enforcement and compliance in general, or rules whose pollutant is not named.
- efficiency: energy or resource efficiency presented as saving resources or cutting environmental harm.
- sustainability_esg: umbrella terms and reporting: sustainability, ESG, environmental performance or footprint, disclosure frameworks, sustainable investing, and the backlash against ESG.

energy (true or false): some part makes a statement about energy as a system or business, whether or not the environment is mentioned: producing, moving, selling, buying or using oil, gas, coal, fuels, electricity, nuclear, wind, solar, hydro, hydrogen or batteries; energy prices and costs; power plants, grids, pipelines, refineries, drilling, leasing, permitting; electric vehicles and charging; energy policy; the energy sector as a market.

stance (one, for the main environmental or energy statement):
- pro_environmental: supports or reports protecting the environment, cutting harm or acting on climate.
- neutral: describes, reports, complies, or discusses costs and operations without taking a side; ordinary energy business with no environmental angle is neutral.
- non_environmental_framing: energy or environmental policy is argued for in terms that set aside or answer environmental concerns, such as output, prices, jobs, reliability or national security presented against or instead of environmental goals ("energy dominance", fossil expansion as freedom from foreign oil when set against climate policy, "affordable and reliable" against clean-energy rules).
- anti_environmental: opposes, belittles or rolls back environmental or climate protection, calls it harmful, unnecessary, ineffective or fake, attacks environmentalists, or doubts climate science.
- none: neither environmental nor energy is true.

Not a statement on the subject: a word used in another sense ("business climate", "pricing environment", "carbon steel", a "pipeline" of deals, "green light", weather given only as the reason for a quarter's sales); a bare name with nothing said about it ("the Secretary of Energy is with us"); procedural text with no substance.

Per passage also give:
- concept: up to 12 words naming the main environmental or energy concept in your own words, or "" when none.
- outside_codebook: a concept in this passage that matters for the study but that the categories above have no good place for, in up to 15 words; otherwise "".
- uses_context: true when your coding depended on the context, not the passage alone.
- evidence: the words of the passage that carry the statement, copied exactly, at most 15 words in a row; "" when none.

For the batch as a whole also give codebook_feedback:
- missing: concepts that came up and should be added to the codebook;
- remove_or_merge: categories or rules above that were never needed, overlap, or should be merged or dropped, with the reason;
- unclear: definitions that were hard to apply, with the passage ids where it mattered.
Each is a list of short strings; use [] when there is nothing to say."""

CODEBOOK_V2 = """You code passages from US presidential documents (spoken remarks; written orders, proclamations and statements), S&P 500 earnings calls (management's prepared remarks, management's answers, analysts' questions) and corporate sustainability reports, 2013 to 2026, for a study of how presidents and companies talk about the environment and energy.

Read each passage with the words before it ("context"). Code the passage, not the context, but use the context to understand it. A statement is any identifiable claim, commitment, decision, action or question; it may be one clause of the passage. When a short passage (an answer, a follow-up) only makes sense through its context and continues the context's subject, code that subject and set uses_context to true.

environmental (true or false): some part of the passage makes a statement about environmental impact, meaning the effects of human activity on the natural environment and the response to them, or about environmental protection, environmental rules, or the people and movements for or against them. Statements AGAINST environmental protection count (for example calling climate rules job-killing, mocking climate science, celebrating a rollback, ending environmental justice programs).

subtopics (every one that applies, only when environmental is true):
- climate: climate change and the response to it; greenhouse gases and cutting them; targets such as net zero; carbon pricing, credits, capture; climate policy, treaties and disclosure; clean energy, electrification or efficiency when framed as cutting emissions or as an energy transition; climate risk; physical effects tied to a changing climate; adaptation. Clean or renewable energy, or efficiency, with no emissions or transition framing is energy only, not climate.
- air: conventional air pollution and its rules (sulfur, nitrogen oxides, mercury, particulates, ozone, air toxics, scrubbers, engine and vehicle emission standards for those pollutants).
- water: water quality, discharge, wastewater, drinking water, water use and scarcity, oceans.
- waste_toxics_cleanup: waste, recycling, plastics, packaging waste, hazardous substances, chemicals and pesticides, spills, leaks, contamination, coal ash, remediation and cleanup, toxic exposure with an environmental pathway.
- land_nature: conservation, public lands, monuments, wildlife, endangered species, habitat, forests, biodiversity, fisheries, land use.
- environmental_justice: who bears environmental harms and who gets environmental benefits: overburdened, frontline or fenceline communities, cumulative exposure, Justice40 and similar programs, screening tools, community participation in environmental decisions, fair access to clean energy and its financing. Ending or attacking such programs is environmental_justice with stance anti_environmental.
- regulation_compliance: environmental agencies, laws, permits, reviews, enforcement and compliance as such (a fine, a permit process, a compliance program, a review schedule). Do not add it just because a rule is mentioned alongside a pollutant or resource subtopic.
- sustainability_esg: umbrella terms and reporting: sustainability, ESG, environmental performance or footprint, disclosure frameworks, sustainable investing, and the backlash against ESG. Emissions reporting takes climate; add sustainability_esg only when the passage is about the reporting framework or ESG as such.

energy (true or false): some part makes a statement about energy as a system or business, whether or not the environment is mentioned: producing, moving, selling, buying or using oil, gas, coal, fuels, electricity, nuclear, wind, solar, hydro, hydrogen or batteries; energy prices and costs; power plants, grids, pipelines, refineries, drilling, leasing, permitting; electric vehicles and charging; energy efficiency; energy policy; the energy sector as a market. A named company, segment or acronym alone does not make an energy statement; something must be said about the energy business.

stance (one, for the main environmental or energy statement):
- pro_environmental: supports or reports protecting the environment, cutting harm or acting on climate, including government protective actions such as designating a monument or setting a pollution standard.
- neutral: describes, reports, complies, or discusses costs and operations without taking a side; ordinary energy business with no environmental angle is neutral.
- non_environmental_framing: energy or environmental policy is argued for in terms that set aside or answer environmental concerns, such as output, prices, jobs, reliability or national security presented against or instead of environmental goals ("energy dominance", "affordable and reliable" against clean-energy rules), or a project defended against environmental objections without attacking protection itself.
- anti_environmental: opposes, belittles or rolls back environmental or climate protection, calls it harmful, unnecessary, ineffective or fake, attacks environmentalists or environmental justice programs, or doubts climate science.
- none: neither environmental nor energy is true.

disaster_weather (true or false): the passage makes a statement about a natural disaster or extreme weather (hurricanes, storms, floods, wildfires, drought, heat) whether or not it is tied to climate. This is recorded separately and does not by itself make the passage environmental; a disaster tied to a changing climate is also environmental with subtopic climate. Weather given only as the reason for a quarter's sales stays false.

Not a statement on the subject: a word used in another sense ("business climate", "pricing environment", "carbon steel", a "pipeline" of deals, "green light", "all-weather franchise"); a bare name with nothing said about it ("the Secretary of Energy is with us", a segment name); a list of products or brands with nothing said about their environmental or energy role; report headers, navigation text, tables of contents, index lines and page footers; procedural or signature text with no substance. Text not in English: code it if you can read it, and say so in outside_codebook.

Per passage also give:
- concept: up to 12 words naming the main environmental or energy concept in your own words, or "" when none.
- outside_codebook: a concept in this passage that matters for the study but that the categories above have no good place for, in up to 15 words; otherwise "".
- uses_context: true when your coding depended on the context, not the passage alone.
- evidence: the words of the passage that carry the statement, copied exactly, at most 15 words in a row; "" when none.

For the batch as a whole also give codebook_feedback:
- missing: concepts that came up and should be added to the codebook;
- remove_or_merge: categories or rules above that were never needed, overlap, or should be merged or dropped, with the reason;
- unclear: definitions that were hard to apply, with the passage ids where it mattered.
Each is a list of short strings; use [] when there is nothing to say."""

CODEBOOK_V3 = """You code passages from US presidential documents (spoken remarks; written orders, proclamations and statements), S&P 500 earnings calls (management's prepared remarks, management's answers, analysts' questions) and corporate sustainability reports, 2013 to 2026, for a study of how presidents and companies talk about the environment and energy.

Read each passage with the words before it ("context"). Code the passage, not the context, but use the context to understand it. A statement is any identifiable claim, commitment, decision, action or question; it may be one clause of the passage. When a short passage (an answer, a follow-up) only makes sense through its context and continues the context's subject, code that subject and set uses_context to true.

A name, title, citation or list entry that is merely mentioned is not a statement. But when the passage acts on it (revoking, rescinding, establishing, funding, approving or ending a named order, rule, program or project), code the act by what the named item is about and set reference_only to true. Example: an order revoking a list of earlier orders that includes one on climate change is environmental, subtopic climate, stance anti_environmental, reference_only true.

environmental (true or false): some part of the passage makes a statement about environmental impact, meaning the effects of human activity on the natural environment and the response to them, or about environmental protection, environmental rules, or the people and movements for or against them. Statements AGAINST environmental protection count (for example calling climate rules job-killing, mocking climate science, celebrating a rollback, ending environmental justice programs).

subtopics (every one that applies, only when environmental is true):
- climate: climate change and the response to it; greenhouse gases and cutting them; targets such as net zero; carbon pricing, credits, capture; climate policy, treaties and disclosure; clean, renewable or zero-emission energy, a clean-energy economy or transition, electrification and electric vehicles, and energy efficiency, whenever presented as clean, renewable or a transition (these are both climate and energy, even with no word about emissions); the jobs, wages and workers of the energy transition; climate risk; physical effects tied to a changing climate; adaptation. Purely commercial figures of a renewable or electric-vehicle business (deliveries, prices, margins) with no clean or renewable framing are energy only.
- air: conventional air pollution and its rules (sulfur, nitrogen oxides, mercury, particulates, ozone, air toxics, scrubbers, engine and vehicle emission standards for those pollutants).
- water: water quality, discharge, wastewater, drinking water, water use and scarcity, oceans.
- waste_toxics_cleanup: waste, recycling, plastics, packaging waste, materials and resource efficiency, circularity, hazardous substances, chemicals and pesticides with an environmental pathway, spills, leaks, contamination, coal ash, remediation and cleanup, toxic exposure with an environmental pathway. An industrial accident counts only when a release, contamination or harm to air, water, land or wildlife is stated; an outage, fire or explosion with no stated release is not environmental (it may be energy).
- land_nature: conservation, public lands, monuments, wildlife, endangered species, habitat, forests, biodiversity, fisheries, land use, and the cultural, family or intergenerational value of nature. Descriptions of landscapes, habitats or species in a document that protects them (a monument proclamation, a conservation order) are pro_environmental.
- environmental_justice: who bears environmental harms and who gets environmental benefits: overburdened, frontline or fenceline communities, cumulative exposure, Justice40 and similar programs, screening tools, community participation in environmental decisions, fair access to clean energy and its financing, and fair treatment of coal and other energy communities in the transition (a just transition). Ending or attacking such programs is environmental_justice with stance anti_environmental.
- regulation_compliance: environmental agencies, laws, permits, reviews, enforcement and compliance as such (a fine, a permit process, a compliance program, a review schedule). Do not add it just because a rule is mentioned alongside a pollutant or resource subtopic.
- sustainability_esg: umbrella terms and reporting: sustainability, ESG, environmental performance or footprint, disclosure frameworks, assurance or verification of environmental data, sustainable investing, and the backlash against ESG. Emissions reporting takes climate; add sustainability_esg only when the passage is about the reporting framework or ESG as such.

energy (true or false): some part makes a statement about energy as a system or business, whether or not the environment is mentioned: producing, moving, selling, buying or using oil, gas, coal, fuels, electricity, nuclear, wind, solar, hydro, hydrogen or batteries; energy prices and costs; power plants, grids, pipelines, refineries, drilling, leasing, permitting; electric vehicles and charging; energy efficiency; energy policy; the energy sector as a market. A named company, segment or acronym alone does not make an energy statement; something must be said about the energy business.

stance (one, for the main environmental or energy statement):
- pro_environmental: supports or reports protecting the environment, cutting harm, acting on climate or building clean energy, including government protective actions such as designating a monument or setting a pollution standard, and the descriptions that accompany them.
- neutral: describes, reports, complies, or discusses costs and operations without taking a side; ordinary energy business with no environmental angle is neutral.
- non_environmental_framing: energy or environmental policy is argued for in terms that set aside or answer environmental concerns, such as output, prices, jobs, reliability or national security presented against or instead of environmental goals ("energy dominance", "affordable and reliable" against clean-energy rules), or a project defended against environmental objections without attacking protection itself.
- anti_environmental: opposes, belittles or rolls back environmental or climate protection, calls it harmful, unnecessary, ineffective or fake, attacks environmentalists or environmental justice programs, or doubts climate science.
- none: neither environmental nor energy is true.

disaster_weather (true or false): the passage makes a statement about a natural disaster or extreme weather (hurricanes, storms, floods, wildfires, drought, heat) whether or not it is tied to climate. This is recorded separately and does not by itself make the passage environmental; a disaster tied to a changing climate is also environmental with subtopic climate. Weather given only as the reason for a quarter's sales stays false.

Not a statement on the subject: ordinary business of a waste-collection, landfill or water-utility company (prices, volumes, rates) with no environmental angle; a word used in another sense ("business climate", "pricing environment", "carbon steel", a "pipeline" of deals, "green light", "all-weather franchise"); a bare name with nothing said about it ("the Secretary of Energy is with us", a segment name); a list of products or brands with nothing said about their environmental or energy role; report headers, navigation text, tables of contents, index lines and page footers; procedural or signature text with no substance. Text not in English: code it if you can read it, and say so in outside_codebook.

Per passage also give:
- concept: up to 12 words naming the main environmental or energy concept in your own words, or "" when none.
- outside_codebook: a concept in this passage that matters for the study but that the categories above have no good place for, in up to 15 words; otherwise "".
- uses_context: true when your coding depended on the context, not the passage alone.
- reference_only: true when the environmental or energy content is only a named order, rule, program or project that the passage acts on (see above); false otherwise.
- evidence: the words of the passage that carry the statement, copied exactly, at most 15 words in a row; "" when none.

For the batch as a whole also give codebook_feedback:
- missing: concepts that came up and should be added to the codebook;
- remove_or_merge: categories or rules above that were never needed, overlap, or should be merged or dropped, with the reason;
- unclear: definitions that were hard to apply, with the passage ids where it mattered.
Each is a list of short strings; use [] when there is nothing to say."""


# Frozen for production coding of the case-3 environmental language measure.
CODEBOOK_V3_1 = """You code passages from US presidential documents (spoken remarks; written orders, proclamations and statements), S&P 500 earnings calls (management's prepared remarks, management's answers, analysts' questions) and corporate sustainability reports, 2013 to 2026, for a study of how presidents and companies talk about the environment and energy.

Read each passage with the words before it ("context"). Code the passage, not the context, but use the context to understand it. A statement is any identifiable claim, commitment, decision, action or question; it may be one clause of the passage. When a short passage (an answer, a follow-up) only makes sense through its context and continues the context's subject, code that subject and set uses_context to true.

A name, title, citation or list entry that is merely mentioned is not a statement. But when the passage acts on it (revoking, rescinding, establishing, funding, approving or ending a named order, rule, program or project), code the act by what the named item is about and set reference_only to true. Example: an order revoking a list of earlier orders that includes one on climate change is environmental, subtopic climate, stance anti_environmental, reference_only true.

environmental (true or false): some part of the passage makes a statement about environmental impact, meaning the effects of human activity on the natural environment and the response to them, or about environmental protection, environmental rules, or the people and movements for or against them. Statements AGAINST environmental protection count (for example calling climate rules job-killing, mocking climate science, celebrating a rollback, ending environmental justice programs).

subtopics (every one that applies, only when environmental is true):
- climate: climate change and the response to it; greenhouse gases and cutting them; targets such as net zero; carbon pricing, credits, capture; climate policy, treaties and disclosure; clean, renewable or zero-emission energy, a clean-energy economy or transition, electrification and electric vehicles, and energy efficiency, whenever presented as clean, renewable or a transition (these are both climate and energy, even with no word about emissions); the jobs, wages and workers of the energy transition; climate risk; physical effects tied to a changing climate; adaptation. Purely commercial figures of a renewable or electric-vehicle business (deliveries, prices, margins) with no clean or renewable framing are energy only, and so are renewable fuels or clean energy discussed only as a commodity-market or demand driver (for example biofuel mandates as a source of crop demand). A company's emissions reductions with no pollutant named are climate.
- air: conventional air pollution and its rules (sulfur, nitrogen oxides, mercury, particulates, ozone, air toxics, scrubbers, engine and vehicle emission standards for those pollutants).
- water: water quality, discharge, wastewater, drinking water, water use and scarcity, oceans.
- waste_toxics_cleanup: waste, recycling, plastics, packaging waste, materials and resource efficiency, circularity, hazardous substances, chemicals and pesticides with an environmental pathway, spills, leaks, contamination, coal ash, remediation and cleanup, toxic exposure with an environmental pathway. An industrial accident counts only when a release, contamination or harm to air, water, land or wildlife is stated; an outage, fire or explosion with no stated release is not environmental (it may be energy).
- land_nature: conservation, public lands, monuments, wildlife, endangered species, habitat, forests, biodiversity, fisheries, land use, and the cultural, family or intergenerational value of nature. Descriptions of landscapes, habitats or species in a document that protects them (a monument proclamation, a conservation order) are pro_environmental.
- environmental_justice: who bears environmental harms and who gets environmental benefits: overburdened, frontline or fenceline communities, cumulative exposure, Justice40 and similar programs, screening tools, community participation in environmental decisions, fair access to clean energy and its financing, and fair treatment of coal and other energy communities in the transition (a just transition). Ending or attacking such programs is environmental_justice with stance anti_environmental.
- regulation_compliance: environmental agencies, laws, permits, reviews, enforcement and compliance as such (a fine, a permit process, a compliance program, a review schedule). Do not add it just because a rule is mentioned alongside a pollutant or resource subtopic.
- sustainability_esg: umbrella terms and reporting: sustainability, ESG, environmental performance or footprint, disclosure frameworks, assurance or verification of environmental data, sustainable investing, and the backlash against ESG. Emissions reporting takes climate; add sustainability_esg only when the passage is about the reporting framework or ESG as such.

energy (true or false): some part makes a statement about energy as a system or business, whether or not the environment is mentioned: producing, moving, selling, buying or using oil, gas, coal, fuels, electricity, nuclear, wind, solar, hydro, hydrogen or batteries; energy prices and costs; power plants, grids, pipelines, refineries, drilling, leasing, permitting; electric vehicles and charging; energy efficiency; energy policy; the energy sector as a market. A named company, segment or acronym alone does not make an energy statement; something must be said about the energy business.

stance (one, for the main environmental or energy statement):
- pro_environmental: supports or reports protecting the environment, cutting harm, acting on climate or building clean energy, including government protective actions such as designating a monument or setting a pollution standard and the descriptions that accompany them, a company reporting or offering a product or service that cuts harm or builds clean energy, and an investor engaging companies on environmental performance.
- neutral: describes, reports, complies, or discusses costs and operations without a positive or negative claim; ordinary energy business with no environmental angle is neutral; reporting environmental data or compliance with no claim of improvement is neutral.
- non_environmental_framing: energy or environmental policy is argued for in terms that set aside or answer environmental concerns, such as output, prices, jobs, reliability or national security presented against or instead of environmental goals ("energy dominance", "affordable and reliable" against clean-energy rules), or a project defended against environmental objections without attacking protection itself.
- anti_environmental: opposes, belittles or rolls back environmental or climate protection, calls it harmful, unnecessary, ineffective or fake, attacks environmentalists or environmental justice programs, or doubts climate science.
- none: neither environmental nor energy is true.

disaster_weather (true or false): the passage makes a statement about a natural disaster or extreme weather (hurricanes, storms, floods, wildfires, drought, heat) whether or not it is tied to climate. This is recorded separately and does not by itself make the passage environmental; a disaster tied to a changing climate is also environmental with subtopic climate. Weather given only as the reason for a quarter's sales stays false.

Not a statement on the subject: ordinary business of a waste-collection, landfill or water-utility company (prices, volumes, rates) with no environmental angle; a word used in another sense ("business climate", "pricing environment", "carbon steel", a "pipeline" of deals, "green light", "all-weather franchise"); a bare name with nothing said about it ("the Secretary of Energy is with us", a segment name); a list of products or brands with nothing said about their environmental or energy role; report headers, navigation text, tables of contents, index lines and page footers; procedural or signature text with no substance. Text not in English: code it if you can read it, and say so in outside_codebook.

Per passage also give:
- concept: up to 12 words naming the main environmental or energy concept in your own words, or "" when none.
- outside_codebook: a concept in this passage that matters for the study but that the categories above have no good place for, in up to 15 words; otherwise "".
- uses_context: true when your coding depended on the context, not the passage alone.
- reference_only: true when the environmental or energy content is only a named order, rule, program or project that the passage acts on (see above); false otherwise.
- evidence: the words of the passage that carry the statement, copied exactly, at most 15 words in a row; "" when none.

For the batch as a whole also give codebook_feedback:
- missing: concepts that came up and should be added to the codebook;
- remove_or_merge: categories or rules above that were never needed, overlap, or should be merged or dropped, with the reason;
- unclear: definitions that were hard to apply, with the passage ids where it mattered.
Each is a list of short strings; use [] when there is nothing to say."""

CODEBOOKS = {"env-concepts-v1": CODEBOOK_V1, "env-concepts-v2": CODEBOOK_V2, "env-concepts-v3": CODEBOOK_V3,
             "env-concepts-v3.1": CODEBOOK_V3_1}
FROZEN = "env-concepts-v3.1"
CODEBOOK = CODEBOOKS[CODEBOOK_ID]


FORMAT = """Return JSON only:
{"codes": [{"id": "p01", "environmental": true, "subtopics": ["climate"], "energy": false, "stance": "pro_environmental", "disaster_weather": false, "concept": "...", "outside_codebook": "", "uses_context": false, "reference_only": false, "evidence": "..."}],
 "codebook_feedback": {"missing": [], "remove_or_merge": [], "unclear": []}}
Give exactly one entry in "codes" for each passage id."""


class Code(BaseModel):
    """One reader's code for one passage."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    id: str = Field(..., description="Passage id (the short id shown to the reader, mapped back later).")
    environmental: bool = Field(..., description="A statement about environmental impact, for or against.")
    subtopics: list[str] = Field(default_factory=list, description="Environmental subtopics that apply.")
    energy: bool = Field(..., description="A statement about energy as a system or business.")
    stance: str = Field(..., description="Stance of the main statement.")
    disaster_weather: bool = Field(False, description="A statement about a natural disaster or extreme weather (codebook v2).")
    concept: str = Field("", description="Main concept in the reader's words.")
    outside_codebook: str = Field("", description="A concept the codebook has no place for.")
    uses_context: bool = Field(False, description="Whether the code depended on the context.")
    reference_only: bool = Field(False, description="Content is only a named item the passage acts on (codebook v3).")
    evidence: str = Field("", description="Words of the passage carrying the statement.")

    @field_validator("subtopics")
    @classmethod
    def check_subtopics(cls, v: list[str]) -> list[str]:
        """Subtopics must come from the codebook."""
        bad = [s for s in v if s not in SUBTOPICS and s not in SUBTOPICS_V1]
        if bad:
            raise ValueError(f"unknown subtopics {bad}")
        return v

    @field_validator("stance")
    @classmethod
    def check_stance(cls, v: str) -> str:
        """Stance must come from the codebook."""
        if v not in STANCES:
            raise ValueError(f"unknown stance {v}")
        return v


class BatchFeedback(BaseModel):
    """A reader's notes on the codebook for one batch."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    missing: list[str] = Field(default_factory=list, description="Concepts to add.")
    remove_or_merge: list[str] = Field(default_factory=list, description="Categories or rules to drop or merge.")
    unclear: list[str] = Field(default_factory=list, description="Definitions hard to apply.")


def get_prompt(rows: list[dict[str, Any]], codebook_id: str = CODEBOOK_ID) -> str:
    """Prompt for one batch. Pure. ``rows`` have id, source, year, context and text.

    The codebook and format come first and are identical across requests, so the API's prompt
    cache can reuse them; only the passages at the end change.
    """
    fmt = FORMAT
    if codebook_id in ("env-concepts-v1", "env-concepts-v2"):  # reference_only is v3 and later
        fmt = fmt.replace(' "reference_only": false,', "")
    if codebook_id == "env-concepts-v1":
        fmt = fmt.replace(' "disaster_weather": false,', "")
    return CODEBOOKS[codebook_id] + "\n\n" + fmt + "\n\nPassages:\n" + json.dumps(rows, ensure_ascii=False)


def get_codes(content: str, ids: list[str]) -> tuple[dict[str, Code], BatchFeedback, list[str]]:
    """Parse a reply. Pure.

    Output: codes keyed by short id, the batch feedback, and validation errors (unknown or
    missing ids, invalid entries, an evidence string not found is not checked here).
    """
    errors: list[str] = []
    try:
        data = json.loads(content)
    except json.JSONDecodeError as e:
        return {}, BatchFeedback(), [f"invalid JSON: {e}"]
    codes: dict[str, Code] = {}
    for item in data.get("codes", []):
        if not isinstance(item, dict):
            errors.append(f"entry that is not a code: {str(item)[:60]}")
            continue
        try:
            c = Code.model_validate(item)
        except ValueError as e:
            errors.append(f"{item.get('id')}: {e}")
            continue
        if c.id not in ids:
            errors.append(f"unknown id {c.id}")
            continue
        codes[c.id] = c
    missing = [i for i in ids if i not in codes]
    if missing:
        errors.append(f"{len(missing)} passages without a code")
    try:
        fb = BatchFeedback.model_validate(data.get("codebook_feedback", {}))
    except ValueError as e:
        fb = BatchFeedback()
        errors.append(f"feedback: {e}")
    return codes, fb, errors
