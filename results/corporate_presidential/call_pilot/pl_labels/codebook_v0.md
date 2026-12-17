# Passage label sets: cp-call-labels-v0

Status: frozen 19 November 2026 as an exploratory version 0, unreviewed: draft 2 with the third-round fixes, frozen before any blind output existed. Oliver's review notes become version 1.. Generated from the JSON file beside this one by
`scripts/call_pilot/labels.py`; edit the JSON, not this sheet.

Unit: one passage (one to three paragraphs of a presidential spoken document or of one speaker turn in an earnings call).

Rules for every set:

- Label what the passage itself says, not what the speaker might believe elsewhere.
- Use only the text shown; do not guess the speaker, date or source.
- Code the speaker's own stance. A question is coded by the stance it expresses, which is usually neutral. Someone else's view, quoted or reported, is coded only if the speaker endorses or rejects it. A hypothetical is neutral unless the speaker endorses it. Another actor's plans are neutral unless the speaker takes a side.
- When two values fit, choose the one the passage spends most words on; for topic, a second value may be given when a second subject takes at least a third of the passage.
- A passage that only mentions a word in passing (for example 'energy' in 'we have great energy on the team') is not about it.
- Every set has 'cannot tell': use it when the passage is too short, cut off or unclear to decide, not as a way to avoid a hard choice.
- Policy exposure: an analyst's question counts as describing an effect only when the question itself states the effect (for example 'given the tax credit lifts your demand'); a bare question is 'none'.

## Relevance (`relevance`)

Question: Is the passage about climate change, about energy, about both, or about neither?

**climate. About climate.** The passage is mainly about climate change, greenhouse gas emissions, or efforts to reduce emissions or adapt to climate change; energy appears at most in passing.
Include: Emissions targets; climate risk; net zero; carbon pricing; extreme weather discussed as climate change. Exclude: Weather mentioned only as a reason for sales or demand changes, with no link to climate change (that is energy or neither).

**energy. About energy, not climate.** The passage is mainly about energy supply, use, prices, production, infrastructure or policy; climate change or emissions appear at most in passing.
Include: Oil and gas production; electricity demand; fuel and power costs; pipelines; grid investment; energy independence. Exclude: Passages that also discuss climate or emissions in substance (that is both).

**both. About both.** The passage substantively discusses both climate change (or emissions) and energy, whether or not it links them.
Include: Renewable power as a way to cut emissions; emissions from oil and gas operations; a passage covering energy prices and, separately, climate targets. Exclude: A passing mention of one of the two (then choose the other).

**neither. About neither.** The passage is not about climate or energy, even if it uses one of the words in passing.
Include: General business results; other policy areas; ceremonial remarks. Exclude: Any passage whose main subject is climate or energy.

**cannot_tell. Cannot tell.** The passage does not give enough to decide whether it is about climate or energy.
Include: Fragments; passages cut off before the point; unclear references. Exclude: Hard but decidable cases (choose the closest value).

## Topic (`topic`)

Question: What is the passage mainly about? Label only passages whose relevance is climate, energy or both. Topics are direction-free: whether a policy is being expanded or rolled back is coded in the direction facets.

Applies when: `relevance in {climate, energy, both}`.

One main value, and an optional second value.

### Emissions and environmental accounting

**T01. Emissions commitments and delivery.** Targets, pledges or plans to cut emissions, and progress toward them.
Include: Net-zero goals; reduction targets with years; reporting progress against a target. Exclude: Measuring or disclosing emissions without a target (T02).

**T02. Environmental measurement and reporting.** Measuring, estimating, disclosing or verifying emissions and other environmental data.
Include: Scope 1, 2 and 3 accounting; disclosure frameworks; data quality; assurance of figures. Exclude: Targets themselves (T01); board oversight, strategy and ESG ratings (T03). Tie-break: third-party assurance of figures is T02.

**T03. Sustainability strategy, governance and assurance.** How an organization organizes, oversees and integrates sustainability or climate work.
Include: Board committees; sustainability strategy; incentive pay tied to climate goals; ESG ratings. Exclude: Specific targets (T01) or measurement and assurance of figures (T02).

### Clean technology and transition markets

**T04. Low-carbon solutions and transition markets.** Products, services, technologies and markets that serve the move to lower-carbon energy.
Include: Electric vehicles; batteries; renewables, hydrogen or carbon capture as products or markets; demand for efficient equipment. Exclude: An organization cutting its own footprint (T05). Tie-break: a company's own generation or production assets, including its own renewable plants, are T09; products, services or markets sold to others are T04.

**T05. Operational footprint and efficiency.** An organization reducing the energy use, emissions or environmental impact of its own operations.
Include: Energy efficiency in plants and offices; fleet changes; buying renewable power for own use. Exclude: Selling low-carbon products (T04).

**T06. Sustainable and transition finance.** Financing, investment or capital flows directed to sustainability or the energy transition.
Include: Green bonds; sustainable lending; transition investment plans; climate funds. Exclude: Ordinary capital spending on energy production (T09).

### Energy supply, markets and operations

**T07. Energy supply, security and geopolitics.** Whether a country or region has enough reliable energy, and the strategic and international side of energy.
Include: Energy independence; supply disruptions; strategic reserves; energy exports as national strategy; foreign producers. Exclude: A company's own production results (T09); prices and bills (T08). Tie-break: T13 only when diplomacy, conflict or security is the main subject.

**T08. Energy markets, prices and affordability.** Prices, costs and affordability of fuel and power, for households, companies or markets.
Include: Gas prices; electricity bills; fuel and energy as a cost of doing business; commodity price swings. Exclude: Supply security as a national question (T07).

**T09. Energy production, assets and operations.** A producer's or utility's own energy business: output, reserves, plants, grids, projects and capital spending. Added for call language; not in the earlier crosswalk.
Include: Production volumes; drilling programs; power generation fleet; rate cases; pipeline projects; capital plans. Exclude: Low-carbon products, services or markets sold to others (T04); national supply policy (T07). Tie-break: a utility's or producer's own renewable build-out is T09.

### Policy and politics

**T10. Public climate, environmental and energy policy and regulation.** Government laws, regulations, programs, incentives and agreements on climate, environment or energy, including new rules, changes, rollbacks, and opening resources to development. The direction of a change is coded in the direction facets, not here.
Include: Tax credits; emissions rules; clean energy programs; repealing regulations; opening land or waters for drilling; permitting; climate agreements described as policy. Exclude: Foreign relations or security as the main subject (T13); a company's own response to policy with no description of the policy (the topic of that response).

**T13. Diplomacy and national security.** Foreign relations, alliances, conflict and security where energy or climate is part of the subject.
Include: Sanctions on energy exporters; climate diplomacy; military energy needs. Exclude: Energy supply without diplomacy, conflict or security as the main subject (T07).

### Risk and impacts

**T14. Climate and environmental risk management.** Physical climate hazards, environmental pressures and transition uncertainty treated as risks to be assessed or managed.
Include: Climate scenario analysis; risk to assets; resilience planning; insurance and weather exposure framed as climate risk. Exclude: A named or specific event and the response to it (T15).

**T15. Disaster impacts, preparedness and response.** Specific storms, fires, floods, droughts or heat events, their damage and the response, where the passage ties them to climate or to energy systems.
Include: Hurricane damage to a grid and restoration; wildfire costs for a utility; disasters described as climate-driven. Exclude: General risk assessment (T14); a disaster with no climate or energy angle (relevance neither).

### Nature and resources

**T16. Ecosystem and resource stewardship.** Land, water, ecosystems and natural resources protected, restored or managed, where the passage ties this to climate or energy.
Include: Conservation; water management; biodiversity; pollution limits. Exclude: Waste and recycling (T17); conservation with no climate or energy angle (relevance neither).

**T17. Circular materials and waste.** Recycling, reuse, packaging, waste and material sourcing, where the passage ties them to emissions, climate or energy.
Include: Recycled content; packaging reduction; landfill diversion. Exclude: Water and land (T16); recycling with no climate or energy angle (relevance neither).

### Social and economic

**T18. Economic performance and public benefits.** Jobs, growth, investment and economic benefits tied to climate or energy.
Include: Manufacturing jobs from clean energy; economic gains from energy production; investment in communities. Exclude: A company's own financial results with no climate or energy angle (relevance neither).

**T19. Climate equity and transition responsibility.** Fairness and responsibility in climate change and the energy transition: who bears costs and benefits.
Include: Environmental justice; workers and communities in fossil regions; just transition. Exclude: Workplace diversity programs (T20).

**T20. People, workplace and inclusion.** Workforce, safety, health, diversity, equity and inclusion, where the passage ties them to climate or energy (for example energy workers, a transition workforce).
Include: Diversity goals in a sustainability context; worker safety in energy operations. Exclude: Community fairness in the transition (T19); workplace topics with no climate or energy angle (relevance neither).

### Other

**T99. Other climate or energy content.** About climate or energy but fits none of the topics above.
Include: Anything relevant that no topic covers; note what it is. Exclude: Passages that fit a topic, even loosely.

**cannot_tell. Cannot tell.** The passage does not give enough to decide its main subject.
Include: Fragments; passages cut off before the point; unclear references. Exclude: Hard but decidable cases (choose the closest value).

## Direction: climate action (`climate_action`)

Question: What stance does the passage take toward action to reduce emissions or address climate change?

**supports. Supports.** The speaker endorses, commits to, plans or calls for action on climate change or emissions.
Include: Announcing targets; praising clean energy policy for cutting emissions; committing to net zero. Exclude: Describing such action neutrally, without endorsing it (neutral).

**neutral. Neutral or no stance.** Takes no stance, describes without judging, or is not about climate action.
Include: Factual reporting; energy talk with no climate angle. Exclude: Any clear endorsement or opposition.

**opposes. Opposes.** Criticizes, rejects, rolls back or warns against action on climate change or emissions.
Include: Calling climate rules harmful; withdrawing from climate agreements; dismissing targets. Exclude: Raising a cost of a policy while still supporting it (supports or neutral).

**mixed. Mixed.** The speaker both supports and opposes climate action in the passage (for example backs one measure and attacks another).
Include: Welcoming a clean energy credit while calling an emissions rule harmful. Exclude: Support with a cost noted (supports).

**cannot_tell. Cannot tell.** The passage does not give enough to decide the speaker's stance on climate action.
Include: Fragments; passages cut off before the point; unclear references. Exclude: Hard but decidable cases (choose the closest value).

## Direction: fossil fuel supply (`fossil_supply`)

Question: What stance does the passage take toward producing or using more or less oil, gas and coal?

**expand. Expand.** The speaker favors, plans or commits to more fossil fuel production, use or infrastructure.
Include: Plans to increase drilling; new pipelines the speaker backs; praising energy dominance; guidance for higher oil and gas output. Exclude: Reporting past production or growth with no plan or view (neutral).

**neutral. Neutral or no stance.** Takes no stance on fossil supply, or is not about it.
Include: Reported production figures; prices described without a view on supply; passages about other topics. Exclude: Any clear push to grow or shrink fossil supply.

**restrict. Restrict.** The speaker favors, plans or commits to less fossil fuel production or use.
Include: Plans to phase out coal; backing limits on drilling; plans to shift from fossil to clean power. Exclude: Reporting past declines with no plan or view, or efficiency gains with no stance on fossil use (neutral).

**mixed. Mixed.** The speaker favors more of one fossil fuel or use and less of another in the passage.
Include: Growing gas while retiring coal plants, both as plans. Exclude: Only one direction (expand or restrict).

**cannot_tell. Cannot tell.** The passage does not give enough to decide the speaker's stance on fossil fuel supply.
Include: Fragments; passages cut off before the point; unclear references. Exclude: Hard but decidable cases (choose the closest value).

## Political conflict framing (`political_conflict`)

Question: Does the passage frame climate or energy in terms of political conflict: credit, blame, partisan opposition or dispute?

**yes. Yes.** The passage assigns political credit or blame, attacks opponents, or describes a partisan or political dispute over climate or energy.
Include: Attacking a predecessor's energy policy; claiming credit for gas prices; describing a fight in Congress over climate rules. Exclude: Describing a policy without conflict (no).

**no. No.** No political conflict framing.
Include: Policy described factually; business talk. Exclude: Any credit, blame or partisan dispute (yes).

**cannot_tell. Cannot tell.** The passage does not give enough to decide whether the framing is political conflict.
Include: Fragments; passages cut off before the point; unclear references. Exclude: Hard but decidable cases (choose the closest value).

## Policy exposure (trial facet for organizations) (`policy_exposure`)

Question: Does the passage describe how government climate, environmental or energy policy affects the organization it is about (in a company's call, the reporting company): a help, a threat, both, or not described?

**tailwind. Tailwind.** Policy helps the organization the passage is about: incentives, demand, favorable rules.
Include: Tax credits raising demand; regulation creating a market for the company's products. Exclude: Policy described with no effect on the speaker's organization (none).

**threat. Threat.** Policy hurts or puts at risk the organization the passage is about: costs, limits, uncertainty.
Include: Compliance costs; rules limiting operations; uncertainty about rollbacks hurting plans. Exclude: General policy commentary with no effect on the organization (none).

**mixed. Both.** Policy described as both helping and hurting the organization the passage is about.
Include: Incentives welcomed while new rules raise costs. Exclude: Only one direction described.

**none. Not described.** The passage is about an organization but describes no effect of policy on it.
Include: A company discussing results, products or markets with no policy effect described; an analyst asking about policy without stating an effect. Exclude: Government speakers (not applicable).

**not_applicable. Not applicable.** The passage is not about a specific organization's exposure, for example a government official describing policy for the public.
Include: Presidential remarks about policy. Exclude: A company describing policy effects (tailwind, threat, mixed) or not (none).

**cannot_tell. Cannot tell.** The passage does not make clear which organization is meant or whether a policy effect on it is described.
Include: Fragments; passages cut off before the point; unclear references. Exclude: Hard but decidable cases (choose the closest value).

## For the review

For each set and value: keep, rename, merge (with which), split, drop,
or add a value. Topics come from the earlier crosswalk's concept groups;
T09 is new for call language. In draft 2, deregulation (T11) was folded
into T10 and political conflict (T12) became its own set, so that topics
carry no direction or framing.
