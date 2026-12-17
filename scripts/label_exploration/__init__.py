"""Label exploration for the presidential and corporate case study (steps E0 to E11).

Runs before codebook version 0 is frozen, to find what kinds of passages
exist and how they differ without limiting the search to the chapter's
current scope (plan: ``docs/2026-11-18-label-exploration-plan.md``).

Firewall: E0 seals half of the pool's documents as a reserve before any
embedding is computed; every exploration set refuses reserve passages, and
later citable samples come from the reserve only. Nothing here imports the
``reap`` package or reads REAP maps or clusters, and every artifact is
marked exploratory.

Modules:

- ``schemas``: the frozen data models every step reads and writes
- ``passages``: the reserve split, passage sets, blind views
- ``embed``: encoder specs, encoding, the checksummed outside-repo cache
- ``structure``: clusterings, agreement, neighbourhoods, separability
- ``references``: reference labelings from the committed D2 and D4 artifacts
- ``reasoner``: blind whole-set reasoner passes and their output schema
- ``align``: one alignment of every category system into shared concepts
- ``records``: the ``bundle.json`` record file
- ``ceremonial``: which presidential documents are ceremonial (E7)
- ``bridge``: transformations between the sources and topic-structure comparison (E8)
- ``temporal``: change over time within each source, compared (E9)
- ``rewrite``: language-model rewrites into neutral or source registers (E10)
- ``advisor``: independent GPT analysis and recommendation passes (E11)
- ``edges``, ``compare``, ``findings``: edge-case selection, comparisons, findings

Drivers: ``scripts/run_label_exploration.py`` (E0 to E6) and
``scripts/run_cross_source_exploration.py`` (E7 to E11).
"""
