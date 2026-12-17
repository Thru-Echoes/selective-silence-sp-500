"""Download the Kaggle datasets surveyed for the corporate side of the case study.

Reads the Kaggle access token from this repository's ``.env``
(``KAGGLE_API_KEY``), passes it to the Kaggle command-line tool through the
environment of the child process only, and never prints or stores it. Each
dataset is downloaded and unzipped into ``$REAP_EXTERNAL_DATA/kaggle__<owner>__<name>/``.
The file list with sizes and SHA-256 is written to
``results/corporate_presidential/source_updates/external_datasets/kaggle_manifest.json``.

Usage:
    python scripts/fetch_kaggle_datasets.py

Side effects: network requests to kaggle.com; writes files under the out root
and the manifest.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MANIFEST = (
    REPO
    / "results"
    / "corporate_presidential"
    / "source_updates"
    / "external_datasets"
    / "kaggle_manifest.json"
)
DATASETS: dict[str, str] = {
    "tpotterer/motley-fool-scraped-earnings-call-transcripts": "scraped earnings calls",
    "ashwinm500/earnings-call-transcripts": "NASDAQ earnings calls 2016-2020",
    "ramssvimala/earning-call-transcripts": "earnings calls of 50 large companies",
    "notis23/earnings-call-us-2020-sentiment-analysis-covid19": "US earnings calls 2020",
    "d13maxx/speech-of-ceos-from-earnings-call-transcripts": "chief executives' speech on calls",
    "jaidityachopra/esg-sustainability-reports-of-s-and-p-500-companies": "S&P 500 report text",
    "equintel/dax-esg-media-dataset": "DAX company ESG reports and media",
}


def get_token(env_file: Path) -> str:
    """Kaggle token from a .env file; raise when absent. Side effect: reads the file."""
    for line in env_file.read_text(encoding="utf-8").splitlines():
        m = re.match(r"\s*KAGGLE_API_KEY\s*=\s*(.*)\s*$", line)
        if m:
            return m.group(1).strip().strip('"').strip("'")
    raise SystemExit("KAGGLE_API_KEY is not set in .env")


def main() -> int:
    """Download every dataset and write the manifest. Side effects: network, files."""
    out_env = os.environ.get("REAP_EXTERNAL_DATA")
    if not out_env:
        raise SystemExit("set REAP_EXTERNAL_DATA")
    env = dict(os.environ, KAGGLE_API_TOKEN=get_token(REPO / ".env"))
    manifest: dict[str, object] = {}
    failed = []
    for ref, reason in DATASETS.items():
        target = Path(out_env).expanduser() / ("kaggle__" + ref.replace("/", "__"))
        target.mkdir(parents=True, exist_ok=True)
        r = subprocess.run(
            ["kaggle", "datasets", "download", "-d", ref, "-p", str(target), "--unzip"],
            env=env,
            capture_output=True,
            text=True,
            timeout=3600,
        )
        if r.returncode != 0:
            failed.append(ref)
            print(f"FAILED {ref}: {(r.stderr or r.stdout).strip()[:200]}", flush=True)
            continue
        files = {
            str(p.relative_to(target)): {
                "bytes": p.stat().st_size,
                "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            }
            for p in sorted(target.rglob("*"))
            if p.is_file()
        }
        manifest[ref] = {
            "reason": reason,
            "downloaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "local_folder": target.name,
            "files": files,
        }
        print(f"fetched {ref}: {len(files)} files", flush=True)
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
