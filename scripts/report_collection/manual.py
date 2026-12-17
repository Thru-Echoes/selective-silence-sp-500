"""Match hand-downloaded PDFs to the manual-download list, and read overrides.

A person saves each PDF under the list's ``save_as`` name. They may add a
publication month and year to the name (``ADI_2019_1_May_2020.pdf`` for the
row ``ADI_2019_1.pdf``); that suffix is read as the stated publication date.
An overrides table can point a file at another row, change its reporting
year, or hold it out of the report corpus (for example a CDP questionnaire
response) or skip it (for example a fragment of a report).

Exports: ``MONTHS``, ``Override``, ``get_list_match``, ``get_overrides``.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

MONTHS = {
    m: i + 1
    for i, names in enumerate(
        [
            ("jan", "january"), ("feb", "february"), ("mar", "march"), ("apr", "april"),
            ("may",), ("jun", "june"), ("jul", "july"), ("aug", "august"),
            ("sep", "sept", "september"), ("oct", "october"), ("nov", "november"),
            ("dec", "december"),
        ]
    )
    for m in names
}
_SUFFIX = re.compile(r"^_([A-Za-z]+)_(\d{4})$")


class Override(BaseModel):
    """One row of the overrides table for a downloaded file."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    file_name: str = Field(..., description="File in the download folder.")
    action: Literal["import", "hold", "skip"] = Field(..., description="What to do with it.")
    list_save_as: str = Field(..., description="List row to use, or '' for the matched row.")
    reporting_year: int | None = Field(..., description="Reporting year to record, or None.")
    document_type: str = Field(..., description="Document type to record.")
    note: str = Field(..., description="Why; kept in the import record.")


def get_list_match(file_name: str, save_as_names: set[str]) -> tuple[str, str | None] | None:
    """The list row a file belongs to, and its stated publication month. Pure.

    Returns (save_as name, 'YYYY-MM' or None), or None when no row matches.
    An exact name wins; otherwise the name must be a row's name plus a
    ``_<Month>_<Year>`` suffix.
    """
    if file_name in save_as_names:
        return file_name, None
    stem = Path(file_name).stem
    for name in save_as_names:
        base = Path(name).stem
        if not stem.startswith(base + "_"):
            continue
        m = _SUFFIX.match(stem[len(base):])
        if m and m.group(1).lower() in MONTHS:
            return name, f"{int(m.group(2)):04d}-{MONTHS[m.group(1).lower()]:02d}"
    return None


def get_overrides(path: Path | None) -> dict[str, Override]:
    """Read the overrides table (CSV) keyed by file name. Side effect: reads a file.

    Columns: file_name, action, list_save_as, reporting_year, document_type,
    note. A missing table means no overrides.
    """
    if path is None:
        return {}
    out: dict[str, Override] = {}
    for r in csv.DictReader(path.open(encoding="utf-8")):
        o = Override.model_validate(
            {**r, "reporting_year": int(r["reporting_year"]) if r["reporting_year"] else None}
        )
        if o.file_name in out:
            raise SystemExit(f"overrides: {o.file_name} listed twice")
        out[o.file_name] = o
    return out
