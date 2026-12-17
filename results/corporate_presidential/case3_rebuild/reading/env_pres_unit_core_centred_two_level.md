# Reading of the core environmental-unit map, two-level cut

A reading of the clusters by one reader. The human checks of the map are in `../label_review/` and `../subject_fit/`.

The same reading, joined with the map's metrics, is kept as a structured record in
`env_pres_unit_core_centred__two_level.json`. It is built from
`interpretations/env_pres_unit_core_centred__two_level.yaml` by
`scripts/get_case3_cluster_reading.py`.

- **Map:** `env_pres_unit_core_centred`. It holds central and partial
  environmental units only: 2,174 passages, 21 clusters.
- **Placed company passages:** read from `placement/env_pres_unit_core_centred/placed.csv.gz`.

## What was read

For each cluster:
- up to 10 presidential map passages, one per document, spread over the four
  terms;
- placed company passages, drawn at random: 3 prepared remarks, 3 answers,
  2 analysts' questions and 4 report passages, or fewer where fewer were placed.

About 400 passages were read in all, at the unit text the map was built
from. The reading pack stays local. The packs are built by an ad hoc script,
so this reading cannot be regenerated from committed code.

As a comparison, six clusters of the all-units map (`env_pres_unit_centred`)
were read the same way, at a smaller draw. Those six are the ones mostly made
of passing mentions.

## How company passages fit

Each cluster's fit is graded from its sample:
- **topic:** the company passages share the presidential cluster's subject;
- **partial:** some share it, while others share no subject that a reader can see (several share only a register, such as procedural or governance language);
- **poor:** most share neither.

The samples are small, so the grades are rough. The shares below weight
clusters by how many company passages were placed in them. They are not a
measured fit rate.

| Placed company passages | Topic | Partial | Poor |
|---|---|---|---|
| Calls (1,365) | 0.809 | 0.150 | 0.042 |
| Reports (9,853) | 0.711 | 0.252 | 0.037 |

Cluster 8 alone holds 44% of placed call passages and 30% of placed report
passages. It is graded topic, but only at the broad level of "climate and
the energy transition".

## Clusters

| Cluster | Presidential content (reading) | Company passages placed there | Fit |
|---|---|---|---|
| 0 | Clean energy as investment and jobs: climate law, tax credits, biofuels, a recycling plant | Capital plans for clean energy, renewables demand, efficiency retrofits, renewable fuels | topic |
| 1 | Mostly written: grid modernisation, drinking water, offshore drilling, drought, a power-plant rule veto, a river-basin memo | Utility grid and CO2 goals fit; circular-economy and waste passages do not | partial |
| 2 | Vehicles and transport emissions: EV targets and chargers, truck fuel economy, Trump's car standards | Fuel efficiency, EV investment, EV charging, fleet emissions | topic |
| 3 | Climate as a political fight: Biden and Obama on denial, Trump calling it a con, an order against ESG proxy advisers | ESG products and data from asset managers, and ESG questions | partial (regraded from poor: the presidential side includes ESG policy, the order on proxy advisers and a veto message on ESG in retirement plans, so ESG-investing passages share that subject; none matches the denial speech) |
| 4 | Pollution and environmental rules: clean air and water, power-plant carbon limits, NEPA, Clean Water Act rollback | Emissions controls and rule compliance, packaging-waste rules, compliance programmes | topic |
| 5 | Water, drought, forests and wildfire, much of it Trump on California water | Water treatment, water infrastructure, drought effects on hydro, water risk in supply chains | topic |
| 6 | Vehicle mandates and the Paris accord: Trump against, Biden for | EV transition and fleet emissions fit; waste-hauling volumes and copper demand do not | partial |
| 7 | Wind power and the Green New Deal: Trump against windmills and "environmentalists", Biden for offshore wind | Recycling, waste diversion, packaging; nothing on wind | poor |
| 8 | Global climate and the clean-energy transition: diplomacy, Paris, solar and wind growth, jobs (Obama and Biden) | Sustainability strategy, renewables, decarbonisation, climate risk, methane, scenario analysis | topic (broad) |
| 9 | Monument proclamations describing landscapes, species and archaeology | Reports on land and wildlife stewardship fit; a few call passages placed loosely | partial |
| 10 | Conservation of national lands and parks in speech, from all four terms | Site biodiversity and subsistence-area consultation fit; others share no visible subject (for example, a nuclear plant whose name contains a landscape word) | partial |
| 11 | Forests, trees and stewardship: deforestation, the Trillion Trees initiative, Earth Day, food waste | Tree-planting pledges fit closely; circular-economy report passages do not | partial |
| 12 | Written agency task lists ("shall" provisions) on climate, pollinators, wildfire, oceans | Sustainable-finance methods, climate-target and TCFD statements, green bonds: matched on procedural register | partial (register) |
| 13 | Regulatory orders: EPA rules, Clean Water Act section 401, WOTUS, ESA, illegal fishing | Calls on EPA rules, PFAS, FERC and coal-ash recovery fit closely; reports less so | topic |
| 14 | Environmental governance: environmental-justice councils, federal emissions targets, permitting reform, deregulation | Report passages on sustainability governance (committees, policies, task forces); utility regulatory filings | topic (governance, not justice) |
| 15 | Marine monument proclamations; Trump reopening commercial fishing | Few placed: fishery sourcing fits, the rest loose | poor |
| 16 | Monument management provisions ("the Secretary shall manage") | Compliance and permitting with agencies, land stewardship, tailings governance | partial (register) |
| 17 | Drinking water and toxics: lead pipes, Flint, PFAS, toxic chemicals | Lead service lines, PFAS, water treatment and air filtration fit; recycling passages do not | topic |
| 18 | Extreme weather, wildfire, drought and resilience | Utility wildfire safety, storm resilience, TCFD physical-risk passages | topic |
| 19 | Toxic exposure: burn pits, veterans' cancers, chemical-safety law | PFAS and asbestos liability fit; passages about hiring veterans or military-friendly awards do not | partial |
| 20 | Wildlife trade and fisheries conventions (CITES, Pelly certifications); Trump on fisheries rules | Supply-chain sourcing standards (palm oil, restricted chemicals) | poor |

## How placement works, and what the reading can and cannot say

Placement uses no keywords. Each passage is embedded whole by the e5-large-v2
encoder. It joins the cluster that holds most of its five nearest map passages
in that space, once it is closer to the map than to the background. The cluster
words in the table headers are computed after clustering, to describe the
clusters. They play no part in placement.

A "poor" or "partial" grade is a reader's judgment that no shared subject is
visible. Where a passage's only visible overlap with its cluster is a term, the
reading suggests the term may weigh on the encoder. That is a hypothesis, not a
finding: it was not tested.

## Patterns

- **Clusters follow subject, not stance.** Opposite positions share clusters:
  - cluster 3: denial and the rebuttal of denial;
  - cluster 6: for and against vehicle mandates and the Paris accord;
  - cluster 7: for and against wind power.

  A company passage placed in a "Trump" cluster shares a subject he speaks
  about. That says nothing about agreeing with his position.
- **Presidents differ by which subjects they talk about.**
  - Trump's environmental speech centres on clean air and water, California
    water, rules and permits, vehicle mandates and wind.
  - Obama's and Biden's centres on climate, the energy transition, clean-energy
    investment and resilience.
- **Most company passages share a broad subject with their cluster.** A clear
  mismatch appears in three clusters (7, 15, 20), which take about 4% of
  placed company passages.
- **Written clusters partly follow document form.** Agency task lists (12),
  management provisions (16) and landscape descriptions (9, 15) group by the
  shape of the text. Report passages placed there match on procedural or
  governance register rather than subject.
- **Cluster 8 is broad.** It takes the largest share of company passages. A
  finer reading of company language about climate and the transition would
  need this cluster split. Whether to split it is a choice for the researcher.

## Passing mentions, on the all-units map

The passing-mention clusters of `env_pres_unit_centred` (two-level clusters
9, 10, 11, 16, 23 and 27) have no environmental subject of their own. In
them, the environment is one item in a list:
- agenda lists;
- campaign praise of allies;
- calls to vote;
- trade-agreement standards (labour standards alongside environmental ones);
- infrastructure lists (roads, broadband, water).

The company passages placed there share that form. They name sustainability
as one value among several: ESG next to diversity, environmental compliance
next to labour and anti-corruption checks, sustainability as a growth driver.
So these clusters show how environment is mentioned in passing. They say
little about environmental subjects.
