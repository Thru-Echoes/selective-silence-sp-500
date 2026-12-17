# Case 3: what the candidate cuts of the core map show, and where company passages land

This compares cuts of the chapter's presidential map
(`env_pres_unit_core_centred`, 2,174 presidential passages), with company passages placed by
the neighbour rule and by REAP's projection head (setting `reap_1024_256_d0.1`).
This comparison informed the choice of the 12-cluster k-means cut the chapter uses.

Produced by `scripts/get_case3_cut_exploration.py`. Outputs here hold no passage text:
- `summary.json`: measures for every cut and placement rule;
- `map_clusters__<cut>.csv`: the map passages per cluster, by kind of speech, term and subject,
  with the cluster's most distinctive words;
- `company_by_cluster__<cut>__<rule>.csv`: company passages per cluster by source and term,
  with stable hand-code shares among coded passages;
- `placed.csv.gz`: the cluster of every pool passage under each cut and rule.

The reading packs with passage text stay local. The cluster descriptions below come from reading
four presidential and six company passages per cluster of the 12-cluster cut, together with
the word lists.

**Cuts compared:**
- `kmeans_12`: single k-means at K 12, the cut search's result;
- `hdbscan_10_eom` and `hdbscan_5_leaf`: HDBSCAN with a smallest cluster of 1%;
- `two_level_21`: the earlier 21-cluster cut, for reference.

**Placed company passages (company control passages left out):** 11,218 out-of-sample company passages pass the background comparison and are
placed. 1,801 of them carry hand codes.

## Company control passages are left out

The placement pool also holds company control passages. These are near-miss and unrelated
text used to set the placement thresholds, and they are not company environmental language.
An earlier version of these tables counted the 167 of them that pass the background comparison
(110 near-miss, 57 unrelated) as company passages. They are now left out
(`summary.json`, `company_control_passages_left_out`). The hand-coded passages never included
them.

## How unclustered map passages are handled

Only map passages that belong to a cluster vote, as in the case-3 placement
(`run_case3_placement.py`), so HDBSCAN's unclustered map passages are left out of the vote.
`summary.json` also gives `share_among_unclustered_if_they_voted`: the share of company passages
that would sit among unclustered map passages if those voted as their own region.

**A correction to an earlier version of this file.** That version reported a bug in the
committed HDBSCAN placements. It was wrong:
- **Where the fault really was:** the committed placement and the head step drop or refuse
  unclustered map passages before voting. Tests in `tests/test_case3_cut_search.py` show the
  fixed vote functions reproduce the committed core-map neighbour placement exactly (cluster
  labels for all four cuts and the drawn positions, by passage id). They also show calibration
  and placement choose the same cluster on the core map. Head outputs, vote shares and other
  maps' placements were not re-tested this way.
- **What did happen:** this exploration's first run passed −1 labels into the vote functions,
  which wrapped them round to the highest cluster.
- **What was fixed:** those functions (`case3_rebuild/projection.py`, `case3_rebuild/speech_map.py`,
  `run_case3_head.py`) now keep −1 apart, and `tests/test_case3_cut_search.py` guards them.

## The 12-cluster cut: what each cluster is

From `map_clusters__kmeans_12.csv` (map passages) and `company_by_cluster__kmeans_12__*.csv`
(company passages placed in the cluster).

| Cluster | Map passages | What it holds | Who and when | Company passages (neighbour / head) |
|---|---|---|---|---|
| 0 | 351 | Clean-energy investment and jobs: tax credits, electric vehicles, solar, the 2021–22 laws | Biden speeches (320) | 2,539 / 4,587 |
| 1 | 364 | Unscripted talk on the environment: forest management, water, climate as a "hoax", campaign asides | Trump I (144) and Trump II (128) speech, some Biden | 1,892 / 627 |
| 2 | 497 | Climate change as a global problem: Paris, Glasgow, carbon, other countries | Obama (303) and Biden (192) | 3,018 / 3,237 |
| 3 | 123 | Landscape descriptions in monument proclamations: species, canyons, deserts | written, Biden and Obama | 290 / 32 |
| 4 | 173 | Conservation and public lands: parks, forests, tree planting, stewardship | speech and written, all terms | 812 / 322 |
| 5 | 304 | Executive-order and regulatory language: agencies shall, Clean Air Act, Waters of the US | written, all four terms | 1,970 / 137 |
| 6 | 107 | Monument management clauses: who manages, what the proclamation changes | written, all terms | 132 / 16 |
| 7 | 63 | Lead pipes and drinking-water infrastructure | Biden speeches | 182 / 26 |
| 8 | 120 | Climate disasters and extreme weather, with personal stories | Biden speeches (105) | 229 / 2,232 |
| 9 | 27 | Burn pits and toxic exposure of veterans | Biden | 34 / 0 |
| 10 | 26 | International wildlife trade: whaling, CITES, fisheries | written, mostly Obama | 47 / 1 |
| 11 | 19 | The Flint water crisis | Obama speeches | 73 / 1 |

### What the map captures across clusters

Three things line up with the presidential map's clusters, and the measures for the 12-cluster
cut show all three (`summary.json`, map AMI). These three things are entangled: written
documents, presidents and subjects go together, so the AMIs cannot rank them as separate
forces.
- **Kind of document:** AMI 0.2998 with kind of speech. Written orders, proclamations and
  memoranda form their own clusters (3, 5, 6, 10), apart from speech.
- **President and era:** AMI 0.193 with term.
  - Biden's investment and jobs framing (0) is set apart from the Obama and Biden language
    of global climate (2).
  - The Trump terms sit mostly in one cluster of unscripted talk (1).
  - Several small clusters are one president's signature issue: lead pipes (7), burn pits (9)
    and Flint (11).
- **Subject:** AMI 0.1995 with subject. Climate clusters (0, 2, 8) are apart from conservation,
  lands and wildlife (3, 4, 6, 10) and from water and toxics (7, 9, 11).

So the map is a map of presidential environmental rhetoric, in which kind of document,
president and subject all line up with the clusters. Kind of document is the strongest single
association. The chance line for every AMI here is at or below 0.003, from passage-level
shuffles that ignore the grouping of passages by document.

### Company passages under the neighbour rule

- **Spread:** company passages land in all 12 clusters. The largest share is 0.269, in
  cluster 2.
- **By register:** many land by how they are written as well as by subject.
  - Reports full of index codes, due-diligence steps and compliance wording go to the
    regulatory cluster (5).
  - Climate-risk disclosures (physical risk, scenario analysis) go to the climate disaster
    cluster (8).
  - Corporate goals and nature funds go to conservation (4).
  - Water and filtration go to the water clusters (7, 11).
  - Sourcing and fisheries go to wildlife trade (10).
- **Hand codes differ by cluster** (`company_by_cluster__kmeans_12__neighbour.csv`):

  | Cluster | Label share | Promotional share | Climate or carbon words | Anchors | Reading |
  |---|---|---|---|---|---|
  | Conservation (4) | 0.489 | 0.739 | | | company goal talk, the most branded and promotional |
  | Regulatory (5) | | | 0.427 | 0.201 | the most technical and documented |
  | Unscripted (1) | 0.106 | 0.207 | | | plain operational talk |
  | Climate disaster (8) | 0.029 | | 0.371 | | risk disclosure in technical climate terms, with no label |

### Company passages under the projection head

- **Concentration:** the head piles company passages into a few large speech clusters.
  - Cluster 0 takes 0.4089 of all placed company passages.
  - Cluster 8 takes 2,232, against 229 under the neighbour rule.
- **Written clusters:** it almost never places a company passage in the written clusters. Under
  the head these receive 137 (cluster 5) and 17 (cluster 6), against 1,970 and 132 under the
  neighbour rule.
- **Reading:** the company passages the head puts in the climate disaster cluster are mixed in
  subject, for example aluminium demand and a science museum. This fits what the held-out check
  showed: the head pulls positions toward the middle of the map
  (`head/env_pres_unit_core_centred/heldout.json`).
- **Agreement:** the two rules give the same cluster to 0.4088 of company passages (adjusted
  Rand 0.1346).

## Placed against unplaced passages (v1.2 codes, core map)

Coded passages in the term-table strata, split by whether they pass the background comparison
and are placed on the core map (`placed_vs_unplaced_codes.json`):

| Source | Not placed: central / passing | Placed: central / passing |
|---|---|---|
| Prepared remarks | 0.013 / 0.835 (158) | 0.214 / 0.442 (690) |
| Management answers | 0.059 / 0.733 (135) | 0.359 / 0.414 (471) |
| Analysts' questions | 0.164 / 0.782 (55) | 0.487 / 0.449 (156) |
| Reports | 0.346 / 0.547 (159) | 0.794 / 0.112 (393) |

- **The pattern:** passages the map does not place are mostly passing mentions, and placed
  passages are far more often about the environment. This repeats, on the chapter's map and
  with the v1.2 codes, what the all-units map showed (FINDINGS.md, finding 7).
- **Inside placed clusters,** centrality varies less: 0.365 to 0.5 central in the five
  largest clusters under the neighbour rule (`company_by_cluster__kmeans_12__neighbour.csv`).
- **AMI:** between cluster and env_role it is small but above chance: 0.0088 under the neighbour
  rule, 0.0062 under the head (`summary.json`).

## How well each cut and rule separates company language

AMI between cluster and code, among placed company passages (`summary.json`; chance lines
0.0003 to 0.0037).

| Cut, rule | label | climate vocabulary | tone | subject | source |
|---|---|---|---|---|---|
| k-means 12, neighbour | 0.035 | 0.0335 | 0.0469 | 0.0688 | 0.0132 |
| k-means 12, head | 0.0193 | 0.0256 | 0.0216 | 0.0613 | 0.0047 |
| two-level 21, neighbour | 0.0357 | 0.042 | 0.0463 | 0.0684 | 0.0123 |
| HDBSCAN 10/eom, neighbour | 0.0275 | 0.0411 | 0.0413 | 0.0672 | 0.0102 |
| HDBSCAN 10/eom, head | 0.0173 | 0.0218 | 0.0177 | 0.0594 | 0.0029 |
| HDBSCAN 5/leaf, neighbour | 0.022 | 0.0285 | 0.0256 | 0.0571 | 0.0074 |
| HDBSCAN 5/leaf, head | 0.0185 | 0.0237 | 0.0174 | 0.061 | 0.0029 |

**Reading:**
- **Real but small:** every value is far above chance but small. A cluster says something
  about how a company passage talks, but most of the variation in company language lies
  within clusters.
- **Neighbour rule against head:** under every cut the neighbour rule's AMIs for label, climate
  vocabulary and tone are higher than the head's. They are from about a fifth higher to well over twice as high,
  and these AMIs are small. On subject the two rules are close, and at HDBSCAN 5/leaf the
  head's is slightly higher.
- **Twelve clusters against finer cuts:** none of the cuts is clearly ahead. 12 clusters is
  close to 21 on most codes, the 21-cluster and HDBSCAN 10/eom cuts score higher on climate
  vocabulary, and HDBSCAN 10/eom scores higher on verifiability.
- **Population:** the code AMIs come from the 1,801 coded passages, mostly calls. The subject and
  source AMIs come from all 11,218 placed company passages, mostly reports. They describe
  different populations.

**Subject agreement.** This is the share of company passages whose subject (climate or other
environmental) matches the majority subject of their cluster's map passages.
- 12 clusters: 0.6673 under the neighbour rule and 0.6775 under the head.
- The head's small lead comes from piling passages into the two big climate clusters, not
  from finer subject placement.

## HDBSCAN

- **What its clusters are:** at 1%, HDBSCAN splits the map into many small, sharp clusters.
  Many are one president's signature on one theme
  (`map_clusters__hdbscan_10_eom.csv`, `map_clusters__hdbscan_5_leaf.csv`), for example:
  - Trump II on electric-car mandates and Paris;
  - Trump on windmills;
  - Trump I on coal and "clean, beautiful" air;
  - Biden on rail and electric buses;
  - Obama on Arctic climate threat.

  For the presidential side this is the richest description.
- **How company passages fare:**
  - Many company passages sit near unclustered map passages: if those voted as their own
    region, they would take 0.0597 (neighbour) and 0.1293 (head) of company passages at 10/eom,
    and 0.2669 (neighbour) at 5/leaf.
  - Under the head, a 30-passage cluster of Biden's stories about fenceline communities
    receives 1,333 company passages at 10/eom. That is not a subject match.
  - The two rules agree on 0.1034 (10/eom) and 0.0774 (5/leaf) of company passages.
- **Measures:** its company-code AMIs are lower than those of the 12-cluster cut, and its map
  AMIs for kind of speech and subject are lower too. At 5/leaf, 0.1463 of the map is
  unassigned.

## What this suggests (for Oliver's decision)

1. **Primary cut: 12 clusters.**
   - It is the cut search's result: the two-level rule's splits all lowered both repeatability
     and silhouette. HDBSCAN's agreement counts only passages both runs assign, so the two
     repeatability figures cannot be ranked against each other.
   - Its clusters line up with document, era and subject.
   - It separates company language about as well as the finer cuts.
   - It is the method of the first two case studies.
   - It is a working resolution, not a unique one: REAP's K rule picks 11, 12 or 13 depending
     on the k-means seed, so conclusions should be checked at 11 and 13.
2. **HDBSCAN at 10/eom as the side view, not 5/leaf:**
   - 5/leaf won the search on seed agreement by a small margin;
   - it leaves 0.1463 of the map unassigned, and 0.2669 of company passages sit near
     unassigned map passages;
   - 10/eom keeps the presidential signatures with far fewer unassigned.

   This is a reason beyond the pre-stated score, so it is Oliver's call. 30/eom has a similar
   unassigned share on draw 1 but falls on draw 2, which is why it ranks lower.
3. **Neighbour rule as the placement:**
   - it beats the head on held-out map passages: own cluster 0.7847 against 0.6352 at the
     21-cluster cut (`head/env_pres_unit_core_centred/heldout.json`); the check has not yet been
     repeated at 12 clusters;
   - its clusters separate company language more than the head's;
   - it uses the written clusters;
   - it doesn't pile passages into a few clusters.

   The head is reported as REAP's out-of-sample step, tested on this map. In the human placement
   check (`case3_rebuild/subject_fit/README.md`) neither rule places company text better by subject;
   each places it largely by register. The two rules also differ in more than the
   projection (the space they vote in, the vote size and the weighting), so the held-out gap does
   not isolate the head itself.
