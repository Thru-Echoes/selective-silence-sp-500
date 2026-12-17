"""Download the external corporate-language datasets surveyed for the case study.

Each dataset in ``DATASETS`` is downloaded from the Hugging Face Hub at its
current revision into ``$REAP_EXTERNAL_DATA/<owner>__<name>/``, a local folder
outside the repository and outside any synced drive (the text is third-party
material, and every snapshot can be fetched again from its recorded revision). The resolved
revision of every dataset, its file list with sizes and the declared licence
are written to ``results/corporate_presidential/source_updates/external_datasets/
download_manifest.json`` so the exact snapshot can be fetched again.

Usage:
    python scripts/fetch_external_datasets.py            # all datasets
    python scripts/fetch_external_datasets.py --only zcyeee/sp500-earnings-call-turns

Side effects: network requests to huggingface.co; writes files under the out
root and the manifest above.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

REPO = Path(__file__).resolve().parents[1]
MANIFEST = (
    REPO
    / "results"
    / "corporate_presidential"
    / "source_updates"
    / "external_datasets"
    / "download_manifest.json"
)

# Dataset id to the reason it is kept. Datasets left out are listed in the
# survey record with the reason (images only, unlabelled dumps, duplicates).
DATASETS: dict[str, str] = {
    "lechasseurgris/SnP500-annual-and-sustainability-reports": "report chunks by ticker and year",
    "WHATX/ESG_Report": "ESG report PDFs and extracted text",
    "airefinery/esg_cid": "ESG report PDFs with a content index",
    "nopperl/sustainability-report-emissions": "URLs and hashes of 3,233 sustainability reports",
    "nopperl/corporate-emission-reports": "URLs of 100 sustainability reports",
    "climatebert/tcfd_recommendations": "expert-labelled report paragraphs (TCFD categories)",
    "climatebert/netzero_reduction_data": "labelled net-zero and reduction target sentences",
    "ESGBERT/environmental_2k": "labelled environmental sentences",
    "zcyeee/sp500-earnings-call-turns": "S&P 500 calls with speaker turns, roles, CIKs",
    "glopardo/sp500-earnings-transcripts": "S&P 500 calls 2014-2024 with fundamentals",
    "jlh-ibm/earnings_call": "small CC0 earnings-call research set",
    "Rogersurf/earnings-call-transcripts": "calls scraped from public pages",
}


def get_out_root() -> Path:
    """Folder for downloaded datasets; raise when REAP_EXTERNAL_DATA is unset."""
    env = os.environ.get("REAP_EXTERNAL_DATA")
    if not env:
        raise SystemExit("set REAP_EXTERNAL_DATA; third-party data never goes into the repository")
    return Path(env).expanduser()


def main(argv: list[str] | None = None) -> int:
    """Download datasets and write the manifest. Side effects: network, files."""
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--only", nargs="*", default=None, help="Dataset ids to fetch (default: all).")
    args = ap.parse_args(argv)
    out = get_out_root()
    api = HfApi()
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8")) if MANIFEST.is_file() else {}
    failed: list[str] = []
    for repo_id in args.only or list(DATASETS):
        if repo_id not in DATASETS:
            raise SystemExit(f"{repo_id} is not in DATASETS")
        info = api.dataset_info(repo_id, files_metadata=True)
        if not info.sha:
            raise SystemExit(f"{repo_id}: the Hub returned no revision")
        revision = info.sha
        target = out / repo_id.replace("/", "__")
        try:
            snapshot_download(
                repo_id=repo_id,
                repo_type="dataset",
                revision=revision,
                local_dir=target,
                max_workers=4,
            )
        except Exception as exc:  # noqa: BLE001 - one failed dataset must not stop the rest
            failed.append(repo_id)
            print(f"FAILED {repo_id}: {type(exc).__name__}: {str(exc)[:200]}", flush=True)
            continue
        card = info.card_data.to_dict() if info.card_data else {}
        manifest[repo_id] = {
            "reason": DATASETS[repo_id],
            "revision": revision,
            "license": card.get("license"),
            "downloaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "files": {s.rfilename: s.size for s in (info.siblings or [])},
            "local_folder": repo_id.replace("/", "__"),
        }
        MANIFEST.parent.mkdir(parents=True, exist_ok=True)
        tmp = MANIFEST.with_name(MANIFEST.name + ".tmp")
        tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        tmp.replace(MANIFEST)
        print(f"fetched {repo_id} at {revision[:10]}", flush=True)
    if failed:
        print(f"failed: {failed}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
