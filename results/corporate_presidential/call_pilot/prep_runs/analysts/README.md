# Call pilot: preprocessing review passes

EXPLORATORY. Driver: `scripts/run_call_pilot.py prep-runs --stage <stage>`.

`manifest.json` lists each `gpt-6.2-sol` pass of this stage with the SHA-256
of its reply, which is kept outside the repository because replies quote
passage text. Stages: `analysts` (three lenses: non-content text; signal
other than subject matter that would drive the embedding geometry; changes
that would erase or manufacture what the experiments measure), `adversarial`
(attacks every analyst candidate, including those of the blind Claude
review), and `confirm` (checks the converged candidate list against every
objection). The converged list and the decisions taken from it are in the
pilot plan's preprocessing section.
