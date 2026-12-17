"""Check the cp-clean-v3 presidential speaker rule on GovInfo DCPD text. EXPLORATORY.

The rule (``call_pilot.clean.get_president_turns_v3``) was validated on
Presidency Project pages only. This check runs it on explore-side DCPD spoken
documents and reports what a reader needs to judge it there:

1. speaker labels found, by kind (own, other, question, editorial), and the
   rare 'other' labels, where sentence starts misread as labels would hide;
2. long turns (over 800 characters) dropped under a single-use 'other'
   label that is not space-before-period style;
3. label-like line starts left inside kept presidential text;
4. a seeded random sample of dropped turns;
5. DCPD subheadings (short paragraphs with no end punctuation) left inside
   kept text, a GovInfo-specific risk.

Exports: ``get_speaker_check``.
"""

from __future__ import annotations

import collections
import random
import re
from typing import Any

from call_pilot import clean as cl
from label_exploration.passages import RESERVE_SALT, get_reserve_value
from source_combinations.corners import get_term
from source_combinations.presidential import WINDOW_START, get_kind

_END = re.compile(r"[.!?:;\"'”)\]—-]$")


def get_speaker_check(docs: list[dict[str, Any]], sample_seed: int, n_sample: int = 25) -> dict[str, Any]:
    """Run the five checks over explore-side, in-window DCPD spoken documents. Pure."""
    kinds: dict[str, collections.Counter[str]] = {k: collections.Counter() for k in ("own", "other", "question", "editorial")}
    risky, left, headings, dropped = [], [], [], []
    n_docs = kept_chars = body_chars = 0
    for d in docs:
        date = d.get("doc_date") or ""
        kind = get_kind(d.get("category_main"))
        if not date or date < WINDOW_START or kind is None or kind[0] != "spoken":
            continue
        if get_reserve_value(RESERVE_SALT, f"dcpd-{d['package_id']}") < 0.5:
            continue
        n_docs += 1
        term, title = get_term(date), d.get("title") or ""
        text = "\n\n".join(d["paragraphs"])
        body = cl.get_page_body(text)
        marks = cl.get_speaker_marks_v3(body, term, title)
        count = collections.Counter(m[2] for m in marks)
        for (s, e, lab, k), nxt in zip(marks, marks[1:] + [None]):
            kinds[k][lab[:50]] += 1
            seg_end = nxt[0] if nxt else len(body)
            if k in ("other", "question"):
                dropped.append((d["package_id"], lab[:40], body[e : e + 120].replace("\n", " ")))
            if k == "other" and count[lab] == 1 and seg_end - e > 800 and not lab.startswith("[") \
                    and not body[s:e].rstrip().endswith(" ."):
                risky.append((seg_end - e, lab[:40], d["package_id"], body[e : e + 90].replace("\n", " ")))
        kept, _ = cl.get_president_turns_v3(text, term, title)
        kept_chars += sum(map(len, kept))
        body_chars += len(body)
        for t in kept:
            for mm in cl._PERIOD_LABEL_RE.finditer(t):  # noqa: SLF001 - the rule's own label pattern
                lab = mm.group("label").upper()
                if lab.split()[0] not in cl._NOT_LABEL_FIRST:  # noqa: SLF001
                    left.append((d["package_id"], lab[:40], t[mm.end() : mm.end() + 70].replace("\n", " ")))
            for para in t.split("\n\n"):
                p = para.strip()
                if p and len(p.split()) <= 12 and not _END.search(p):
                    headings.append((d["package_id"], p[:80]))
    rng = random.Random(sample_seed)
    sample = rng.sample(dropped, min(n_sample, len(dropped)))
    return {
        "documents": n_docs,
        "share_of_body_kept": round(kept_chars / body_chars, 4) if body_chars else None,
        "labels_by_kind": {k: {"distinct": len(c), "total": sum(c.values()), "top": c.most_common(12)} for k, c in kinds.items()},
        "rare_other_labels": [lab for lab, v in kinds["other"].most_common() if v <= 2],
        "long_single_use_other_turns": sorted(risky, reverse=True),
        "label_like_starts_in_kept_text": left,
        "headings_in_kept_text": {"count": len(headings), "examples": headings[:40]},
        "dropped_turn_sample": sample,
    }
