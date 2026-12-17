"""Reference labels written by a reader blind to the models' labels, and agreement with them.

A sample of blocks is drawn per document: blocks where the labelling models
disagree on climate or energy (up to ``N_DISAGREE``), then random blocks of at
least ``MIN_WORDS`` words, to ``N_PER_DOC`` in all. The reader sees only the
block text, its page, its position and the block before it, never a model
label, and writes one ``ReferenceLabel`` per block. Agreement is then counted
per model on two questions: is the block body text, and is it about climate or
energy.

Exports: ``N_PER_DOC``, ``N_DISAGREE``, ``MIN_WORDS``, ``ReferenceLabel``,
``ReferenceItem``, ``get_reference_sample``, ``get_agreement``.
"""

from __future__ import annotations

import random

from pydantic import BaseModel, ConfigDict, Field

from fast_extraction.schemas import DocumentBlocks, DocumentLabels

N_PER_DOC = 15
N_DISAGREE = 8
MIN_WORDS = 8
CE = {"climate", "energy"}


class ReferenceItem(BaseModel):
    """One block put to the reference reader (no model labels)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    doc_id: str = Field(..., description="Document.")
    block_id: str = Field(..., description="Block.")
    why: str = Field(..., description="'models disagree' or 'random'.")


class ReferenceLabel(BaseModel):
    """The reference reader's label for one block."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    doc_id: str = Field(..., description="Document.")
    block_id: str = Field(..., description="Block.")
    reader: str = Field(..., description="Who labelled, e.g. 'claude-opus-5-5 inline'.")
    kind: str = Field(..., description="Block kind from REPORT_KINDS.")
    topics: list[str] = Field(..., description="Topics from TOPICS.")
    note: str = Field(default="", description="Reason, for unclear cases.")


def _ce(topics: list[str]) -> bool:
    return bool(CE & set(topics))


def get_reference_sample(blocks: DocumentBlocks, by_model: dict[str, DocumentLabels], seed: int) -> list[ReferenceItem]:
    """Blocks to label for one document. Pure."""
    labs = {m: {x.block_id: x for x in d.labels} for m, d in by_model.items()}
    rng = random.Random(f"{seed}:{blocks.doc_id}")
    eligible = [b for b in blocks.blocks if b.words >= MIN_WORDS]
    split = [b for b in eligible if len({_ce(labs[m][b.block_id].topics) for m in labs}) > 1]
    rng.shuffle(split)
    chosen = [ReferenceItem(doc_id=blocks.doc_id, block_id=b.block_id, why="models disagree") for b in split[:N_DISAGREE]]
    taken = {c.block_id for c in chosen}
    rest = [b for b in eligible if b.block_id not in taken]
    rng.shuffle(rest)
    chosen += [ReferenceItem(doc_id=blocks.doc_id, block_id=b.block_id, why="random") for b in rest[: N_PER_DOC - len(chosen)]]
    return chosen


def get_agreement(refs: list[ReferenceLabel], items: list[ReferenceItem], labels: dict[str, DocumentLabels]) -> dict[str, dict[str, int]]:
    """Per model, counts of agreement with the reference on body and on climate-or-energy. Pure.

    ``labels`` maps doc_id to that model's labels. Counts are given for all
    items and for the random items only (the random items estimate accuracy
    on ordinary blocks; disagreement items are chosen to be hard).
    """
    why = {(i.doc_id, i.block_id): i.why for i in items}
    out: dict[str, int] = {k: 0 for k in (
        "n", "body_agree", "ce_agree", "ce_ref_yes", "ce_model_yes", "ce_both_yes",
        "n_random", "body_agree_random", "ce_agree_random", "ce_ref_yes_random", "ce_both_yes_random", "ce_model_yes_random")}
    for r in refs:
        m = next(x for x in labels[r.doc_id].labels if x.block_id == r.block_id)
        rand = why[(r.doc_id, r.block_id)] == "random"
        body_ok = (m.kind == "body") == (r.kind == "body")
        ce_r, ce_m = _ce(r.topics), _ce(m.topics)
        for suffix, on in (("", True), ("_random", rand)):
            if not on:
                continue
            out["n" + suffix] += 1
            out["body_agree" + suffix] += int(body_ok)
            out["ce_agree" + suffix] += int(ce_r == ce_m)
            out["ce_ref_yes" + suffix] += int(ce_r)
            out["ce_model_yes" + suffix] += int(ce_m)
            out["ce_both_yes" + suffix] += int(ce_r and ce_m)
    return {"counts": out}
