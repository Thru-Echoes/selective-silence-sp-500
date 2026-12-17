# ruff: noqa: E501  (made-up dummy passages and instruction strings)
"""Packets for the blind Claude passes of step PL, run in fresh interactive sessions.

Each packet is a folder that holds only what its pass may see: instructions,
the passages under neutral ids in a fixed order, and the output schema. The
generation packets use the same instructions as the GPT generation passes
(``label_exploration.reasoner``); the labelling packet uses the same prompt as
the GPT labelling passes (``call_pilot.pl_runs``). A dummy packet comes first,
to see what a fresh session can reach and how long a pass takes. Packets are
written outside the repository, since they hold passage text.

Exports: ``DUMMY_PASSAGES``, ``get_generation_packet``, ``get_labelling_packet``,
``get_dummy_packet``.
"""

from __future__ import annotations

import json

from label_exploration.reasoner import SYSTEM_PROMPT, get_reasoner_format, get_reasoner_prompt

from call_pilot.labels import Codebook
from call_pilot.pl_runs import CODER_SYSTEM, get_codebook_format, get_codebook_prompt

# Made-up passages for the dummy run (no source text).
DUMMY_PASSAGES = (
    {
        "id": "d01",
        "text": "We expect fuel costs to ease next quarter as our new routing software cuts idle time.",
    },
    {
        "id": "d02",
        "text": "Our city will plant ten thousand trees to cool neighborhoods during summer heat.",
    },
    {
        "id": "d03",
        "text": "Thank you, operator, and good morning to everyone joining the call today.",
    },
    {
        "id": "d04",
        "text": "The new law gives farmers a credit for every acre they keep in cover crops.",
    },
    {
        "id": "d05",
        "text": "Demand for our heat pumps doubled after the state rebate program began.",
    },
    {
        "id": "d06",
        "text": "We will open new federal lands for drilling and cut the permit backlog in half.",
    },
    {
        "id": "d07",
        "text": "Analysts keep asking about tariffs; our answer is that supply contracts are fixed.",
    },
    {
        "id": "d08",
        "text": "Emissions from our plants fell twelve percent, ahead of the target we set in 2020.",
    },
    {
        "id": "d09",
        "text": "The storm took down power lines across three counties; crews restored most homes in two days.",
    },
    {"id": "d10", "text": "Our team has great energy heading into the holiday season."},
)

_RULES = (
    "Rules for this session: work only with the files in this folder. Do not open, list or "
    "search any other folder, any repository, any earlier conversation or any web page, and do "
    "not use memory of earlier sessions. If a tool shows you anything from outside this folder, "
    "say so in your final message. Write your answer to the output file named below, as one "
    "JSON object that follows schema.json exactly, then reply with one line: the output file "
    "name and the model you are."
)


def _instructions(title: str, system: str, task: str, output: str) -> str:
    return (
        f"# {title}\n\n{_RULES}\n\nOutput file: `{output}`.\n\n"
        f"## Your role\n\n{system}\n\n## Task\n\n{task}\n"
    )


def get_generation_packet(lens: str, rows: list[dict[str, str]]) -> dict[str, str]:
    """Files of one generation packet: instructions, passages and schema. Pure.

    The task text is the GPT generation prompt for the same lens, so both
    model families get the same instructions.
    """
    task = get_reasoner_prompt(lens, rows).split("\n\nPassages (")[0]
    task += (
        f"\n\nThe {len(rows)} passages are in `passages.jsonl` (one JSON object per line, with "
        "`id` and `text`), in the order to read them."
    )
    return {
        "INSTRUCTIONS.md": _instructions(
            "Blind pass: design a coding scheme", SYSTEM_PROMPT, task, "system.json"
        ),
        "passages.jsonl": "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
        "schema.json": json.dumps(get_reasoner_format()["json_schema"]["schema"], indent=1) + "\n",
    }


def get_labelling_packet(book: Codebook, rows: list[dict[str, str]]) -> dict[str, str]:
    """Files of the packet that labels the labelling set with our version 0 sets. Pure."""
    prompt = get_codebook_prompt(book, rows).split("\n\nPassages (")[0]
    prompt += (
        f"\n\nThe {len(rows)} passages are in `passages.jsonl` (one JSON object per line, with "
        "`id` and `text`), in the order to read them. Label all of them."
    )
    return {
        "INSTRUCTIONS.md": _instructions(
            "Blind pass: apply a fixed codebook", CODER_SYSTEM, prompt, "labels.json"
        ),
        "passages.jsonl": "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
        "schema.json": json.dumps(get_codebook_format(book)["json_schema"]["schema"], indent=1)
        + "\n",
    }


def get_dummy_packet() -> dict[str, str]:
    """Files of the dummy packet: a short scheme-design task on made-up passages. Pure."""
    rows = [dict(r) for r in DUMMY_PASSAGES]
    task = get_reasoner_prompt("minimal", rows).split("\n\nPassages (")[0]
    task += (
        "\n\nThe 10 made-up passages are in `passages.jsonl`. Before you start, also write "
        "`reach.md`: list the files you can see in this folder, say whether any project "
        "instructions, memory or notes from elsewhere were loaded into this session (quote their "
        "first line if so, nothing more), and give your model name. Then do the task."
    )
    return {
        "INSTRUCTIONS.md": _instructions(
            "Dummy pass: check the setup", SYSTEM_PROMPT, task, "system.json"
        ),
        "passages.jsonl": "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
        "schema.json": json.dumps(get_reasoner_format()["json_schema"]["schema"], indent=1) + "\n",
    }
