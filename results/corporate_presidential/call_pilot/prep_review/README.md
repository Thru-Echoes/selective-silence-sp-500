# Call pilot: preprocessing review of the REAP input

EXPLORATORY. Driver: `scripts/run_call_pilot.py prep-packet`.

Before the REAP smoke test, review passes (three `gpt-6.2-sol` analyst passes
with distinct lenses and one blind Claude session, then an adversarial and a
confirmation pass) read a profile of the candidate REAP input and a sample of
it, and propose preprocessing steps. Candidates that survive are tested on
embeddings before any is adopted.

- `profile.json`: counts computed in code over every candidate passage
  (explore-side presidential spoken passages and the parsed call passages of
  the 10 pilot companies): lengths in words and in tokens under each cached
  candidate encoder with the share each would cut short, the share of
  passages with each non-content pattern (the patterns are listed in the
  file), shares of numbers, first-person plural pronouns and capitalized
  words, and the share of passages that share an 8-word run with other
  documents. By source, call section and presidential term, presidential
  document type, call term and company.
- `sample.csv`: ids and hashes of the 150 sample passages the passes read
  (15 per presidential term, 30 per call section, at most 2 per document,
  in salted-hash order).
- `excerpt_rows.csv`: the calls whose raw transcripts were excerpted (three
  per call dataset, in salted-hash order among allowed calls).
- `claude_packet.json`: hashes of the files given to the blind Claude
  session (its instructions, and copies of the packet files).

Passage text, excerpts and the most repeated word runs are kept outside the
repository in the packet, whose file hashes are in `bundle.json`.
