"""How a passage becomes a candidate for the relevance label. EXPLORATORY.

In the first build one keyword list (cp-keywords-v1) decided which passages a
model ever saw. Here several routes find candidates, none of them vetoes a
passage, and a random draw of the passages no route found is labelled too, so
what the routes miss is measured instead of assumed.

Routes (columns added by ``get_routes``):

- ``kw``: the passage matches cp-keywords-v1 (climate and energy vocabulary);
- ``wide_ce``: it matches the wider climate and energy list below (fuel,
  utilities, power plants, hurricanes, sustainability, the EPA, ...), words
  the first list left out because they are less specific;
- ``near``: it sits next to a ``kw`` passage in the same turn, document or
  page, or it answers a question that matched, or it is the question whose
  answer matched (a follow-up such as "and how does that change by 2030?"
  carries no keyword of its own);
- ``wide_env``: it matches the other-environment list (water, waste,
  pollution, biodiversity, conservation, disasters), the separately named
  layer next to climate and energy.

``tier`` orders them: 1 ``kw``; 2 ``wide_ce`` only; 3 ``near`` only; 4
``wide_env`` only; 0 no route.

``route`` splits tier 2 by whether an energy pattern of the wider list matched
(``wider_energy``) or only a climate-side one (``wider_other``): the audit
showed the two find in-scope passages at very different rates.

Exports: ``WIDE_LIST_ID``, ``WIDE_PATTERNS``, ``get_wide_matches``, ``get_routes``, ``TIER_NAMES``,
``ROUTES``, ``get_wilson``.
"""

from __future__ import annotations

import re

import pandas as pd

WIDE_LIST_ID = "c3-wide-v1"
TIER_NAMES = {1: "keyword", 2: "wider_list", 3: "next_to_a_match", 4: "other_environment", 0: "no_route"}
ROUTES = ("keyword", "wider_energy", "wider_other", "next_to_a_match", "other_environment", "no_route")

# Prefix c: climate, e: energy, o: other environment. Any match makes a candidate; the label decides.
WIDE_PATTERNS: dict[str, str] = {
    "c:sustainability": r"\bsustainab\w+|\besg\b",
    "c:environmental": r"\benvironmental(?:ly)?\b",
    "c:warming": r"\bwarming\b|\bwarmer\b|\btemperatures?\b",
    "c:green": r"\bgreen (?:economy|jobs?|new deal|bonds?|power|technolog\w+|buildings?|transition|investments?|agenda)\b",
    "c:clean": r"\bclean (?:air|tech\w*|fuels?|cars?|vehicles?|water|jobs?)\b|\bcleaner\b",
    "c:weather": r"\bhurricanes?\b|\bflood(?:s|ing|ed)?\b|\bstorms?\b|\bweather\b|\bdisasters?\b|\btornado\w*|\bwinter\b",
    "c:resilience": r"\bresilien\w+|\badaptation\b",
    "c:policy": (
        r"\bepa\b|\bclean air act\b|\bgreen new deal\b|\bcap[- ]and[- ]trade\b|\binflation reduction act\b"
        r"|\boffsets?\b|\bparis\b|\btax credits?\b|\bcritical minerals?\b|\brare earths?\b"
    ),
    "c:transition": r"\btransition\b|\belectrif\w+|\blow[- ]carbon\b|\bfootprint\b|\bneutral(?:ity)?\b",
    "e:fuel": r"\bfuels?\b|\bdiesel\b|\bpropane\b|\bkerosene\b|\bbarrels?\b|\brefiner\w+|\brefining\b",
    "e:gas": r"\bgas\b|\bpermian\b|\bupstream\b|\bmidstream\b|\bdownstream\b|\brigs?\b|\bdrill\w*|\bwellheads?\b",
    "e:pipeline": r"\bpipelines?\b|\bkeystone\b|\bexport terminals?\b",
    "e:power": (
        r"\butilit(?:y|ies)\b|\bpower (?:plants?|generation|prices?|costs?|demand|markets?|sector|purchase|outages?)\b"
        r"|\bgenerat(?:ion|ing) capacity\b|\bkilowatts?\b|\bmegawatts?\b|\bgigawatts?\b|\bkwh\b|\bmwh\b"
        r"|\bturbines?\b|\bgrid\b|\btransmission lines?\b|\bblackouts?\b|\bnuclear\b|\breactors?\b|\buranium\b"
    ),
    "e:wind": r"\bwind\b",
    "e:electric": r"\belectric\b|\bcharging\b|\bchargers?\b|\bhybrids?\b|\bfuel economy\b|\bmileage\b|\bmpg\b",
    "e:mining": r"\bmining\b|\bmines?\b|\blithium\b",
    "o:water": r"\bwater\b|\bdrinking water\b|\bwastewater\b|\bwatersheds?\b|\brivers?\b|\boceans?\b|\bwetlands?\b",
    "o:waste": r"\bwaste\b|\brecycl\w+|\bplastics?\b|\blandfills?\b|\bcircular\b|\bpackaging\b",
    "o:pollution": r"\bpollut\w+|\bair quality\b|\bcontaminat\w+|\btoxic\w*|\bsuperfund\b|\bspills?\b|\bpfas\b",
    "o:nature": (
        r"\bbiodiversity\b|\bconservation\b|\bwildlife\b|\bforests?\b|\bdeforestation\b|\bendangered\b"
        r"|\bnational (?:parks?|monuments?|forests?)\b|\bhabitats?\b|\becosystems?\b|\bpublic lands?\b|\bland use\b"
        r"|\bfisher(?:y|ies)\b|\bspecies\b"
    ),
}
_COMPILED = {k: re.compile(v, re.IGNORECASE) for k, v in WIDE_PATTERNS.items()}


def get_wide_matches(text: str) -> list[str]:
    """Sorted ids of every wider-list pattern that matches ``text``. Pure."""
    return sorted(k for k, pat in _COMPILED.items() if pat.search(text))


def get_routes(df: pd.DataFrame) -> pd.DataFrame:
    """Route columns for a passage table. Pure (returns a new frame).

    ``df`` needs id, parent, unit, seq, answers_to, keywords, wide. Adds ``kw``, ``wide_ce``,
    ``wide_env``, ``near`` (booleans), ``tier`` and ``route`` (see the module docstring). A passage is
    ``near`` when the passage before or after it in the same unit matches the keyword list, when
    it is an answer whose question matches, or a question one of whose answers matches.
    """
    out = df.sort_values(["parent", "seq"], kind="stable").reset_index(drop=True)
    kw = out["keywords"].astype(str) != ""
    wide = out["wide"].astype(str)
    wide_ce = wide.str.contains(r"(?:^|;)[ce]:", regex=True)
    wide_env = wide.str.contains(r"(?:^|;)o:", regex=True)
    unit = out["unit"].astype(str)
    same_prev = unit.eq(unit.shift(1))
    same_next = unit.eq(unit.shift(-1))
    near = (same_prev & kw.shift(1, fill_value=False)) | (same_next & kw.shift(-1, fill_value=False))
    unit_hit = set(unit[kw])
    answers_to = out["answers_to"].astype(str)
    near = near | answers_to.isin(sorted(unit_hit))
    asked = set(answers_to[kw & (answers_to != "")])
    near = near | unit.isin(sorted(asked))
    out["kw"], out["wide_ce"], out["wide_env"], out["near"] = kw, wide_ce, wide_env, near & ~kw
    tier = pd.Series(0, index=out.index)
    tier[wide_env] = 4
    tier[out["near"]] = 3
    tier[wide_ce] = 2
    tier[kw] = 1
    out["tier"] = tier
    route = tier.map(TIER_NAMES)
    route[(tier == 2) & wide.str.contains(r"(?:^|;)e:", regex=True)] = "wider_energy"
    route[route == "wider_list"] = "wider_other"
    out["route"] = route
    return out


def get_wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson 95% interval for a share of ``k`` in ``n``. Pure."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)
