"""Source-combination exploration for the presidential and corporate case study.

EXPLORATORY: nothing produced by this package is citable. It asks how the
written sources (sustainability reports; executive orders, proclamations,
statements, memoranda) could be combined with the spoken ones (earnings
calls; presidential remarks, news conferences, interviews), merged or as
sibling datasets, to give richer and fuzzier clusters.

Modules:
- ``corners``: builds the four explore-side corner pools (PS presidential
  spoken, PW presidential written, CS calls, CW reports).
- ``probes``: cross-reference counts, the embedding-map probe and the
  centring null check.
- ``gpt_passes``: the shared brief samples and the blind GPT idea passes.
- ``records``: exploratory record files (code commit, inputs, outputs, seeds).

Driver: ``scripts/run_source_combinations.py``.
"""
