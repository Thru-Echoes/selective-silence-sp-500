# Call pilot, step P1: parsed and checked calls of the 100 companies

EXPLORATORY. Driver: `scripts/run_call_pilot.py p1-parse`.

Every allowed call of the 100-company stage in all three call datasets is
split into speaker turns with a role (management, analyst, operator) and a
section (prepared remarks, questions and answers): the turn-level dataset
states them; `scripts/call_pilot/parsers.py` parses the flat S&P 500
transcripts and both layouts of the Fool transcripts.

- `call_checks.csv.gz`: per call, the code checks (company name in the
  opening, or for Fool records, which often start partway into the call, in
  the record's title; at least 10 speaker turns, at least 80% of characters inside
  turns), turns by role, and whether the call is the chosen version of its
  event.
- `role_agreement_by_call.csv` and `summary.json` (`role_agreement`): for
  call events held in the turn-level dataset and another dataset, how often
  the parsed role of a speaker matches the turn-level dataset's role for the
  same person (matched by first initial and surname). The gate is 90%.
- `summary.json`: counts per dataset, checks failed, the share of calls with
  a questions-and-answers section, and the chosen versions: one per call
  event, the first passing version in the order turn-level, flat S&P 500,
  Fool.
- `aliases.json`: the company names each call's opening is checked for.

The chosen versions' turns are kept outside the repository (hash in
`bundle.json`).
