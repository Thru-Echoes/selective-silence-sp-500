"""Record the hand inspection of 30 parsed calls (step P1 gate).

The first 10 chosen calls of each dataset in salted-hash order (salt
``p1-inspect-v0``) were read as parse summaries: every speaker with the role
the parser gave, the turn where questions and answers start, and the first
analyst turn. The verdicts below are the reader's; this script only writes
them with a record file. Issues are described generically, without names.

Side effects: writes ``results/corporate_presidential/call_pilot/p1_inspection``.
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from call_pilot.records import get_start_code_state, set_pilot_record  # noqa: E402
from label_discovery.files import get_file_sha256, set_text  # noqa: E402
from label_discovery.records import FileDigest, ModelUse  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "corporate_presidential" / "call_pilot" / "p1_inspection"

OK = "ok"
# (dataset, company unit, call date, verdict, issue)
VERDICTS = [
    (
        "sp500_transcripts",
        "MGM",
        "2014-10-30",
        "issue",
        "analyst labels with a dash and firm were not recognized, so analyst questions sit inside "
        "operator turns and are left out; a one-word sentence before a label made one operator "
        "turn count as management",
    ),
    ("sp500_transcripts", "PKG", "2016-10-20", OK, ""),
    ("sp500_transcripts", "CPT", "2019-02-01", OK, ""),
    ("sp500_transcripts", "SNPS", "2015-08-19", OK, ""),
    ("sp500_transcripts", "ODFL", "2016-02-05", OK, ""),
    ("sp500_transcripts", "EXR", "2015-10-29", OK, ""),
    (
        "sp500_transcripts",
        "LYB",
        "2014-07-25",
        "issue",
        "analysts' firm names were taken as speaker labels, and some analysts' turns were labelled "
        "management",
    ),
    (
        "sp500_transcripts",
        "PKG",
        "2015-01-27",
        "issue",
        "one analyst who spoke without an operator introduction was labelled management",
    ),
    (
        "sp500_transcripts",
        "AXON",
        "2016-05-04",
        "minor",
        "a one-word sentence joined to a speaker name ('Thanks. <name>'); roles correct",
    ),
    ("sp500_transcripts", "AXON", "2018-08-07", OK, ""),
    (
        "fool_transcripts",
        "PKG",
        "2026-04-23",
        "minor",
        "one speaker labelled 'Unknown Speaker' counted as management",
    ),
    ("fool_transcripts", "FDX", "2025-06-25", "issue", "one analyst labelled management"),
    ("fool_transcripts", "IEX", "2026-02-04", OK, ""),
    (
        "fool_transcripts",
        "NUE",
        "2025-08-04",
        "issue",
        "speakers named by first name only; several analysts labelled management",
    ),
    ("fool_transcripts", "IEX", "2025-10-30", "issue", "one analyst labelled management"),
    ("fool_transcripts", "CMI", "2026-02-05", "issue", "one analyst labelled management"),
    ("fool_transcripts", "ODFL", "2025-07-30", OK, ""),
    ("fool_transcripts", "MGM", "2026-04-29", "minor", "one participant's role unclear"),
    (
        "fool_transcripts",
        "GD",
        "2026-01-28",
        "issue",
        "no operator turns, so no questions-and-answers section was found and every turn, "
        "analysts' questions included, was labelled management prepared remarks",
    ),
    ("fool_transcripts", "FE", "2026-04-29", OK, ""),
    ("sp500_call_turns", "APA", "2024-02-22", OK, ""),
    ("sp500_call_turns", "LH", "2009-04-23", OK, ""),
    ("sp500_call_turns", "PKG", "2024-07-24", OK, ""),
    ("sp500_call_turns", "ROK", "2010-01-27", OK, ""),
    ("sp500_call_turns", "AJG", "2014-01-29", OK, ""),
    ("sp500_call_turns", "FAST", "2021-01-20", OK, ""),
    ("sp500_call_turns", "ARE", "2009-02-09", OK, ""),
    ("sp500_call_turns", "CCL", "2024-09-30", OK, ""),
    ("sp500_call_turns", "FAST", "2022-04-13", OK, ""),
    ("sp500_call_turns", "TMO", "2017-10-25", OK, ""),
]

README = """# Call pilot, step P1: hand inspection of 30 parsed calls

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
"""


def main() -> int:
    """Write the inspection table, README and record. Side effects: writes files."""
    started = datetime.now(timezone.utc)
    code = get_start_code_state(ROOT)
    OUT.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(
        VERDICTS, columns=["dataset", "company_unit", "call_date", "verdict", "issue"]
    )
    table.to_csv(OUT / "inspection.csv", index=False)
    set_text(OUT / "README.md", README)
    checks = ROOT / "results/corporate_presidential/call_pilot/p1_parse/call_checks.csv.gz"
    set_pilot_record(
        repo_root=ROOT,
        step="P1",
        run_id="corporate_presidential/call_pilot/p1_inspection",
        script="scripts/write_p1_inspection.py",
        out_dir=OUT,
        inputs=[
            FileDigest(
                role="p1_call_checks",
                path=str(checks.relative_to(ROOT)),
                sha256=get_file_sha256(checks),
            )
        ],
        outputs=[
            FileDigest(
                role="inspection",
                path=str((OUT / "inspection.csv").relative_to(ROOT)),
                sha256=get_file_sha256(OUT / "inspection.csv"),
                n_rows=len(table),
            ),
            FileDigest(
                role="readme",
                path=str((OUT / "README.md").relative_to(ROOT)),
                sha256=get_file_sha256(OUT / "README.md"),
            ),
        ],
        config={"salt": "p1-inspect-v0", "per_dataset": 10},
        seeds=[],
        models=[
            ModelUse(
                provider="anthropic-inline",
                requested_model="claude-opus-5-5",
                reported_models=["claude-opus-5-5"],
                settings={"task": "read parse summaries and judge roles and sections"},
                n_calls=0,
                prompt_tokens=0,
                completion_tokens=0,
                reasoning_tokens=0,
            )
        ],
        started_at=started,
        code=code,
    )
    print(table["verdict"].value_counts().to_dict())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
