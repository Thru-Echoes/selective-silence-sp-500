"""Reading call text only through the P0 allowlist.

Before any text is opened, the committed P0 outputs are checked against the
SHA-256 values in their record files (so a superseded registry cannot be
used), and every row to be read must be a kept row, on the explore side of
the company split, of a company in the requested pilot stage. Every row read
is written to the access log.

Exports: ``ACCESS_LOG``, ``EMBEDDING_CACHE``, ``FULL_TEXT_COLUMN``, ``get_verified_outputs``,
``get_allowed_calls``, ``read_call_turns``, ``read_call_texts``,
``set_access_entries``.
"""

from __future__ import annotations

import gzip
import io
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from label_discovery.files import get_file_sha256

from call_pilot.records import get_pilot_record

ACCESS_LOG = Path("results/corporate_presidential/call_pilot/access_log.jsonl")
# The embedding cache, outside both repositories; ``reap_cache:`` paths resolve under it.
EMBEDDING_CACHE = Path(
    os.environ.get("REAP_EMBEDDING_CACHE", "~/.cache/reap/datasets")
).expanduser()


def get_verified_outputs(root: Path, folder: str) -> dict[str, Path]:
    """Paths of a pilot step's outputs, after checking each against its record file.

    Inputs: the research root and the step folder (relative to the root).
    Outputs recorded as ``reap_data:<path>`` are resolved under REAP_DATA, and
    ``reap_cache:<path>`` under the embedding cache (``EMBEDDING_CACHE``).
    Output: role -> path. Side effects: reads files and REAP_DATA.

    Raises
    ------
    ValueError : If any output's SHA-256 differs from its record (a superseded
        or edited file) or a recorded output is missing.
    """
    record = get_pilot_record(root / folder / "bundle.json")
    out = {}
    for o in record.outputs:
        if o.path.startswith("reap_data:"):
            data = os.environ.get("REAP_DATA")
            if not data:
                raise ValueError(f"{o.path} lies outside the repository; set REAP_DATA")
            path = Path(data).expanduser() / o.path.removeprefix("reap_data:")
        elif o.path.startswith("reap_cache:"):
            path = EMBEDDING_CACHE / o.path.removeprefix("reap_cache:")
        else:
            path = root / o.path
        if not path.is_file() or get_file_sha256(path) != o.sha256:
            raise ValueError(f"{o.path} does not match its record file; refusing to use it")
        out[o.role] = path
    return out


def get_registry(path: Path) -> pd.DataFrame:
    """Read the P0 registry with every field as text. Side effects: reads ``path``."""
    with gzip.open(path, "rt") as handle:
        return pd.read_csv(handle, dtype=str, keep_default_na=False)


def get_allowed_calls(registry: pd.DataFrame, sample: pd.DataFrame, stage: int) -> pd.DataFrame:
    """Registry rows that may be read for a pilot stage. Pure.

    A row is allowed when it is kept, on the explore side of the company
    split, and its company unit is in the sample at ``stage`` (10, or 50
    which contains the 10).
    """
    units = set(sample.loc[sample["stage"].astype(int) <= stage, "company_unit"])
    ok = (
        (registry["excluded_reason"] == "")
        & (registry["side_company_option"] == "explore")
        & registry["company_unit"].isin(sorted(units))
    )
    return pd.DataFrame(registry.loc[ok])


def set_access_entries(root: Path, step: str, rows: pd.DataFrame) -> None:
    """Append one access-log line per row read. Side effects: appends to the access log."""
    now = datetime.now(timezone.utc).isoformat()
    buf = io.StringIO()
    for _, r in rows.iterrows():
        entry = {
            "step": step,
            "dataset": r["dataset"],
            "native_key": r["native_key"],
            "company_unit": r["company_unit"],
            "side_company_option": r["side_company_option"],
            "read_at": now,
        }
        buf.write(json.dumps(entry, sort_keys=True) + "\n")
    with open(root / ACCESS_LOG, "a", encoding="utf-8") as handle:
        handle.write(buf.getvalue())


def read_call_turns(
    external: Path, rows: pd.DataFrame, allowed: pd.DataFrame
) -> dict[str, tuple[str, list[dict]]]:
    """Full text and speaker turns of turn-level calls, for rows on the allowlist only.

    Inputs: the external-datasets root, the rows to read (turn-level dataset
    only), and the allowed rows (``get_allowed_calls``). Output: native_key ->
    (full transcript text, list of turn dicts with i, speaker, role, section, text).
    Side effects: reads Parquet row groups; nothing outside the requested rows
    is kept.

    Raises
    ------
    ValueError : If a requested row is not on the allowlist or not from the
        turn-level dataset.
    """
    import pyarrow.parquet as pq

    ok = set(zip(allowed["dataset"], allowed["native_key"]))
    bad = [k for d, k in zip(rows["dataset"], rows["native_key"]) if (d, k) not in ok]
    if bad:
        raise ValueError(f"refusing to read rows outside the allowlist: {bad[:3]}")
    if set(rows["dataset"]) - {"sp500_call_turns"}:
        raise ValueError("read_call_turns reads the turn-level dataset only")
    out: dict[str, tuple[str, list[dict]]] = {}
    for source_file, g in rows.groupby("source_file"):
        pf = pq.ParquetFile(external / str(source_file))
        starts, n = [], 0
        for i in range(pf.metadata.num_row_groups):
            starts.append(n)
            n += pf.metadata.row_group(i).num_rows
        wanted = {int(r): k for r, k in zip(g["source_row"], g["native_key"])}
        for i, start in enumerate(starts):
            end = start + pf.metadata.row_group(i).num_rows
            here = [r for r in wanted if start <= r < end]
            if not here:
                continue
            table = pf.read_row_group(i, columns=["content", "turns"])
            for r in here:
                row = table.slice(r - start, 1).to_pylist()[0]
                turns = [
                    {k: t.get(k) for k in ("i", "speaker", "role", "section", "text")}
                    for t in (row["turns"] or [])
                ]
                out[wanted[r]] = (row["content"] or "", turns)
            del table
    return out


# The full-text column of each call dataset.
FULL_TEXT_COLUMN = {
    "sp500_call_turns": "content",
    "sp500_transcripts": "transcript",
    "fool_transcripts": "transcript_clean",
}


def read_call_texts(
    external: Path, rows: pd.DataFrame, allowed: pd.DataFrame, column: str | None = None
) -> dict[str, str]:
    """Full transcript text of calls from any of the three datasets, allowlisted rows only.

    Inputs: the external-datasets root, the rows to read, and the allowed
    rows (``get_allowed_calls``). Output: native_key -> the dataset's full
    text column (``FULL_TEXT_COLUMN``), or ``column`` when given. Side effects: reads Parquet row
    groups; nothing outside the requested rows is kept.

    Raises
    ------
    ValueError : If a requested row is not on the allowlist.
    """
    import pyarrow.parquet as pq

    ok = set(zip(allowed["dataset"], allowed["native_key"]))
    bad = [k for d, k in zip(rows["dataset"], rows["native_key"]) if (d, k) not in ok]
    if bad:
        raise ValueError(f"refusing to read rows outside the allowlist: {bad[:3]}")
    out: dict[str, str] = {}
    for _, g in rows.groupby(["dataset", "source_file"]):
        column_here = column or FULL_TEXT_COLUMN[str(g["dataset"].iloc[0])]
        pf = pq.ParquetFile(external / str(g["source_file"].iloc[0]))
        wanted = {int(r): str(k) for r, k in zip(g["source_row"], g["native_key"])}
        start = 0
        for i in range(pf.metadata.num_row_groups):
            end = start + pf.metadata.row_group(i).num_rows
            here = [r for r in wanted if start <= r < end]
            if here:
                table = pf.read_row_group(i, columns=[column_here])
                for r in here:
                    out[wanted[r]] = table.slice(r - start, 1).to_pylist()[0][column_here] or ""
                del table
            start = end
    return out
