# Notes left in the REAP input by cleaning (cp-clean-v1 against cp-clean-v2)

EXPLORATORY. Written by `scripts/run_call_pilot.py marker-check`.

Cleaning rule `cp-clean-v1`, which built the frozen input of 2026-11-20 and
the snapshot both full REAP runs used, missed some editorial and
transcription notes: markers with spaces inside the brackets ("[ Laughter ]"),
"[ph]" and "(sic)" notes, "(overtalk)" and "(indiscernible)" in round
brackets, time stamps inside a line, descriptions of the room, and White
House corrections. Rule `cp-clean-v2` (`scripts/call_pilot/clean.py`) also
removes them. This check applies v2 to the snapshot's 5,000 passages and
measures what the leftover notes do to each encoder's embeddings.

- `summary.json`: passages changed, by source and by kind of note; for each
  encoder, how similar each changed passage's embedding is before and after
  (cosine), with a control that re-embeds the unchanged text to show the
  encoder's own noise; and what happens to the passages' 10 nearest
  neighbours (same-source share, overlap of neighbour sets) when the changed
  passages are re-embedded.
- `changed_passages.csv`: passage id, source, dataset, term and the count of
  each kind of note (no text).

The embeddings of changed passages are cached outside the repository
(`~/.cache/reap/datasets/call_pilot_marker/`).
