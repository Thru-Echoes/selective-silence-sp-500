"""Rebuilt selection of the case-3 text (presidential documents, earnings calls, reports).

EXPLORATORY. Plan: docs/2026-11-21-case3-rebuild-plan.md. Modules:

- ``speakers``: who is speaking (presidential remarks, call roles), repaired;
- ``table``: every eligible passage with its neighbours and question-answer links;
- ``candidates``: the ways a passage becomes a candidate for labelling;
- ``rule``: the claim-level relevance label;
- ``counts``: how often the subject comes up, over everything eligible;
- ``speech_map``: the sample that forms the speech map, and placement with abstention.
"""
