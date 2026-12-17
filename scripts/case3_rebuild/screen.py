"""Screen of company boilerplate for case-3 out-of-sample passages.

Report and call passages that carry no environmental language of their own are taken out before
projection:
- forward-looking and safe-harbor statements;
- materiality and scope disclaimers;
- assurance and verification statements;
- reporting-index text (a GRI or SASB content index);
- passages not in English;
- data tables.

The patterns were set by reading samples of each flag on the passages of the presidential map
`env_pres_only_centred` (docs/2026-11-23-case3-analysis-on-final-maps.md, "Company boilerplate
screen"). Exports: ``FLAGS``, ``TABLE_DIGIT_SHARE``, ``get_screen_flags``.
"""

from __future__ import annotations

import re

import pandas as pd

TABLE_DIGIT_SHARE = 0.12  # share of characters that are digits; above it every sampled passage was a data table
_SPANISH = frozenset({"de", "la", "los", "las", "para", "del", "que", "una", "por", "según", "esta"})
_ENGLISH = frozenset({"the", "and", "of", "to", "in", "our", "is", "for", "with"})
_PATTERNS = {
    "forward_looking": r"forward[- ]looking (?:statement|information)|cautionary (?:statement|note)|undertakes? no obligation to update|safe harbor",
    "materiality_disclaimer": r"(?:material|materiality)[^.]{0,120}(?:differ|distinct|not (?:meant|intended) to correspond|should not be (?:construed|confused|interpreted)|as defined)[^.]{0,120}(?:SEC|Securities|securities law|financial statements)",
    "assurance": r"limited assurance|reasonable assurance|statement of assurance|assurance (?:team|provider|engagement|opinion|standard)|verification (?:statement|opinion|body)|ISO 14064-3|AA1000AS|ISAE 3000",
    "index": r"content index|(?:\b\d{1,3}-\d{1,2}\b[^.]{0,60}){6,}",
}
FLAGS = (*_PATTERNS, "not_english", "data_table")


def _is_not_english(text: str) -> bool:
    words = re.findall(r"[a-záéíóúñü]+", text.lower())
    return sum(w in _SPANISH for w in words) > sum(w in _ENGLISH for w in words)


def get_screen_flags(texts: list[str]) -> pd.DataFrame:
    """One row per text: a boolean column per flag in ``FLAGS`` and ``screened`` (any flag). Pure."""
    s = pd.Series(texts, dtype=str)
    out = pd.DataFrame({k: s.str.contains(v, case=False, regex=True) for k, v in _PATTERNS.items()})
    out["not_english"] = s.map(_is_not_english)
    out["data_table"] = s.map(lambda t: sum(c.isdigit() for c in t) / max(len(t), 1) > TABLE_DIGIT_SHARE)
    out["screened"] = out[list(FLAGS)].any(axis=1)
    return out
