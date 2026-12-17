# Call pilot: preprocessing review of the REAP input (second round)

EXPLORATORY. Driver: `scripts/run_call_pilot.py prep-packet`.

The second round of the review. The first round (`../prep_review`,
`../prep_runs`) measured only small encoders cached on the machine; this
round adds the encoder setups measured in `../prep_embed`, which the passes
read in full, and an encoder lens. Four `gpt-6.2-sol` analyst passes with
distinct lenses and one blind Claude session read a profile of the candidate
REAP input and a sample of it and propose preprocessing steps; three
adversarial passes attack them from different angles; a confirmation pass
checks the converged list. Candidates that survive are tested on embeddings
before any is adopted.

- `profile.json`: counts computed in code over every candidate passage
  (explore-side presidential spoken passages and the parsed call passages of
  the 10 pilot companies): lengths in words and in tokens under each local
  encoder setup with the share it would cut short, the share of passages
  with each non-content pattern (the patterns are listed in the file),
  shares of numbers, first-person plural pronouns and capitalized words, and
  the share of passages that share an 8-word run with other documents. By
  source, call section and presidential term, presidential document type,
  call term and company.
- `sample.csv`: ids and hashes of the 150 sample passages the passes read
  (15 per presidential term, 30 per call section, at most 2 per document,
  in salted-hash order; the same passages as the first round).
- `excerpt_rows.csv`: the calls whose raw transcripts were excerpted (three
  per call dataset, in salted-hash order among allowed calls).
- `claude_packet.json`: hashes of the files given to the blind Claude
  session (its instructions, and copies of the packet files).

Passage text, excerpts and the most repeated word runs are kept outside the
repository in the packet, whose file hashes are in `bundle.json`.
