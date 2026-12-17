# Call pilot, step PL (version 0): blind GPT runs, sealed

EXPLORATORY. Plan: `docs/2026-11-19-pilot-plan-calls-and-report-measures.md`,
step PL. Driver: `scripts/run_call_pilot.py pl-runs`.

`sealed_manifest.json` lists every blind GPT run with the SHA-256 of its
output file, which is kept outside the repository: four generation passes
(each model's own label system on the generation set, hashed when frozen,
then applied by the same model to the labelling set) and three labelling
passes with version 0 of our label sets. The outputs stay sealed, outside
the repository and away from Oliver, until his 60 author-reference labels and
review notes are saved and hashed; only then are they compared and committed.
