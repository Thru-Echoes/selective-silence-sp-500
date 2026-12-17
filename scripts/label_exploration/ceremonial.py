"""E7: which presidential documents are ceremonial, by document type and title.

Ceremonial language (commemorative observances and tributes) is dropped from
the presidential side: it is a main source of keyword false positives and
carries no climate or energy content of its own. The rule reads only the
document type and title, so it can be applied before any text is coded.

Rule ``cp-ceremonial-v1``:

- an **observance proclamation** is a proclamation whose title names a
  month, week, day, year, season or anniversary, unless the title marks a
  legal measure (a monument, trade or tariff action, entry suspension,
  emergency or boundary change);
- a **ceremonial statement or remark** has a title naming a death, eulogy or
  memorial service, a religious holiday, a heritage or history month
  reception, a champion team, a birthday or a congratulation.

Variant ``cp-ceremonial-v1-env`` keeps observances whose theme is environment
or energy (Earth Day, energy, oceans, public lands, forests, wildland fire,
conservation, climate), because their content is on-topic even when the form
is ceremonial.

Exports: ``RULE_ID``, ``RULE_ID_ENV``, ``get_ceremonial_reason``.
"""

from __future__ import annotations

import re

RULE_ID = "cp-ceremonial-v1"
RULE_ID_ENV = "cp-ceremonial-v1-env"

_OBSERVANCE = re.compile(r"\b(month|week|day|days|year|season|anniversary)\b", re.IGNORECASE)
_LEGAL_MEASURE = re.compile(
    r"(monument|imports?|tariff|duties|suspension of entry|emergency|boundary|"
    r"modifying|to implement|declaring|trade agreement|sanction)",
    re.IGNORECASE,
)
_CEREMONIAL_TITLE = re.compile(
    r"(death of|passing of|condolence|eulogy|memorial service|funeral|hanukkah|diwali|"
    r"christmas|ramadan|\beid\b|easter|passover|kwanzaa|thanksgiving|rosh hashanah|"
    r"yom kippur|lunar new year|nowruz|heritage month|history month|birthday|champion|"
    r"congratulat|giving ?tuesday|holiday reception)",
    re.IGNORECASE,
)
_ENVIRONMENTAL_THEME = re.compile(
    r"(earth day|energy|ocean|public lands|forest|wildland|conservation|climate|"
    r"environment|great outdoors|pollution|arbor|water|wildfire|hurricane|flood)",
    re.IGNORECASE,
)


def _get_subject(title: str) -> str:
    """The part of a title after its document number, e.g. 'National Adoption Month, 2020'."""
    for separator in ("—", " - ", "--"):
        if separator in title:
            return title.split(separator, 1)[1]
    return title


def get_ceremonial_reason(
    doc_type: str | None, title: str | None, keep_environmental: bool = False
) -> str | None:
    """Why a presidential document counts as ceremonial, or None when it does not. Pure.

    Returns 'observance' or 'ceremonial_title'. With ``keep_environmental``,
    observances with an environment or energy theme are not ceremonial.
    """
    if not title:
        return None
    subject = _get_subject(title)
    if doc_type == "proclamations":
        if _OBSERVANCE.search(subject) and not _LEGAL_MEASURE.search(subject):
            if keep_environmental and _ENVIRONMENTAL_THEME.search(subject):
                return None
            return "observance"
        return None
    if doc_type in ("statements", "spoken_remarks") and _CEREMONIAL_TITLE.search(subject):
        return "ceremonial_title"
    return None
