"""Download the third-party source files that are not redistributed in this repository.

Restores, inside this package directory:
  * 144 NSO (Vietnam National Statistics Office) report pages listed in
    work_v47/repo/vn-rtnowcast-main/results/nso_archive_index.csv
    -> work_v47/repo/vn-rtnowcast-main/external/nso/reports/<sha256(url)[:20]>.html
  * four Philadelphia Fed Real-Time Data Set workbooks
    -> work_v47/repo/vn-rtnowcast-main/external/philly/
  * the market series (VN-Index, USD/VND, VIX) via scripts/01_download_market_data.py
    -> work_v47/repo/vn-rtnowcast-main/data/monthly_market.csv

These files belong to their publishers and are subject to their terms of use. The paper used
copies retrieved on 26-30 Nov 2026; their SHA-256 values are listed in INPUT_SHA256.txt.
run_clean.py reports any re-downloaded file whose bytes differ as a new source version and
then lets the numerical checks decide. Existing files are kept (use --force to re-download).

Usage: python fetch_sources.py [--force] [--skip-market]
"""
from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
REPO = ROOT/"work_v47/repo/vn-rtnowcast-main"
NSO_DIR = REPO/"external/nso/reports"
PHILLY_DIR = REPO/"external/philly"
PHILLY_BASE = ("https://www.philadelphiafed.org/-/media/FRBP/Assets/Surveys-And-Data/"
               "real-time-data/data-files/xlsx/")
PHILLY_FILES = ["routputMvQd.xlsx", "routput_first_second_third.xlsx", "iptMvMd.xlsx", "pcpiMvMd.xlsx"]
HEADERS = {"User-Agent": "Mozilla/5.0 (research reproducibility; publication-date audit)"}


def get(url: str, min_bytes: int = 2000) -> bytes:
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = resp.read()
            if len(data) < min_bytes:
                raise ValueError(f"short response ({len(data)} bytes)")
            return data
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2 * (attempt + 1))
    raise RuntimeError("unreachable")


def fetch(url: str, path: Path, force: bool) -> str:
    if path.exists() and path.stat().st_size > 2000 and not force:
        return "kept"
    path.write_bytes(get(url))
    return "downloaded"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="re-download files that already exist")
    ap.add_argument("--skip-market", action="store_true", help="do not rebuild monthly_market.csv")
    args = ap.parse_args()

    NSO_DIR.mkdir(parents=True, exist_ok=True)
    PHILLY_DIR.mkdir(parents=True, exist_ok=True)
    index = pd.read_csv(REPO/"results/nso_archive_index.csv")
    jobs = {NSO_DIR/(hashlib.sha256(u.encode()).hexdigest()[:20] + ".html"): u for u in index.url}
    jobs.update({PHILLY_DIR/f: PHILLY_BASE + f for f in PHILLY_FILES})

    failures = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(fetch, url, path, args.force): (path, url) for path, url in jobs.items()}
        for i, fut in enumerate(as_completed(futures), 1):
            path, url = futures[fut]
            try:
                fut.result()
            except Exception as exc:  # report and continue
                failures.append((url, repr(exc)))
            if i % 20 == 0 or i == len(futures):
                print(f"checked {i}/{len(futures)} source files", flush=True)

    if not args.skip_market:
        print("building data/monthly_market.csv ...", flush=True)
        res = subprocess.run([sys.executable, str(REPO/"scripts/01_download_market_data.py")], cwd=REPO)
        if res.returncode:
            failures.append(("scripts/01_download_market_data.py", f"exit {res.returncode}"))

    if failures:
        print(f"{len(failures)} download(s) failed:")
        for url, err in failures:
            print("  ", url, err)
        sys.exit(1)
    print("All sources present. Next: python run_clean.py")


if __name__ == "__main__":
    main()
