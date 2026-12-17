# Call pilot: preprocessing review passes (second round)

EXPLORATORY. Driver: `scripts/run_call_pilot.py prep-runs --stage <stage>`.

`manifest.json` lists each `gpt-6.2-sol` pass of this stage with the SHA-256
of its reply, which is kept outside the repository because replies quote
passage text. Stages: `analysts` (four lenses: non-content text; signal other
than subject matter that would drive the embedding geometry; changes that
would erase or manufacture what the experiments measure; the encoder and its
input format), `adversarial` (three angles of attack on every candidate of
the analysts and of the blind Claude review: over-cleaning and unequal
treatment; what still contaminates the input; the encoder choice and the
tests), and `confirm` (checks the converged candidate list against every
objection).
