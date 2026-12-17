# Call pilot, step P1: hand inspection of 30 parsed calls

EXPLORATORY. Written by `scripts/write_p1_inspection.py`.

The first 10 chosen calls of each call dataset in salted-hash order (salt
`p1-inspect-v0`, over `../p1_parse` chosen versions) were read as parse
summaries: speakers and their parsed roles, where questions and answers
start, and the first analyst turn. `inspection.csv` gives each call's
verdict (ok, minor, issue) and the issue in general terms.

Findings: the turn-level dataset's calls are all correct (10 of 10). The
parsed datasets show four kinds of error, all in role or section labels:
analysts labelled management when they speak without an operator
introduction (6 of 20 calls, usually one person); analyst labels of the
form "Name - Firm" not recognized in one flat call, so its analyst questions
are left out; a one-word sentence joined to a speaker name; and one newer
Fool call with no operator turns, so no questions-and-answers section was
found. Management and analyst turns are both eligible for the REAP input,
so these errors change a passage's section label, not whether it is in
the input: 40 of the 9,459 frozen call passages (20 in the 5,000-passage
sample) come from calls with no questions-and-answers section found.
Section-level analyses of the parsed datasets carry this label noise.
