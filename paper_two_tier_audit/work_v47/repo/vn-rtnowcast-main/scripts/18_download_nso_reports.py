"""Cache original NSO report HTML for reproducible numeric extraction.

The publisher HTML is local working material, never redistributed in the
supplement. `nso_archive_index.csv` supplies each provenance URL and date.
"""
import hashlib
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INDEX = pd.read_csv(ROOT / "results/nso_archive_index.csv")
CACHE = ROOT / "external/nso/reports"
CACHE.mkdir(parents=True, exist_ok=True)


def grab(url):
    name = hashlib.sha256(url.encode()).hexdigest()[:20] + ".html"
    path = CACHE / name
    if path.exists() and path.stat().st_size > 2000:
        return name, path.stat().st_size
    for k, candidate in enumerate((url, url, url, url + "?output=1")):
        req = urllib.request.Request(candidate, headers={"User-Agent": "Mozilla/5.0 (research provenance audit)"})
        try:
            with urllib.request.urlopen(req, timeout=45) as response:
                data = response.read()
            if len(data) < 2000:
                raise ValueError("Short response")
            path.write_bytes(data)
            return name, len(data)
        except Exception:
            if k == 3:
                raise
            time.sleep(2 * (k + 1))


rows = []
with ThreadPoolExecutor(max_workers=5) as pool:
    pending = {pool.submit(grab, url): url for url in INDEX.url}
    for j, future in enumerate(as_completed(pending), 1):
        url = pending[future]
        try:
            name, size = future.result()
            rows.append({"url": url, "cached_html": name, "bytes": size, "error": ""})
        except Exception as e:
            rows.append({"url": url, "cached_html": "", "bytes": 0, "error": repr(e)})
        if j % 10 == 0 or j == len(pending):
            print("Downloaded/checked", j, "/", len(pending), flush=True)
pd.DataFrame(rows).to_csv(ROOT / "results/nso_html_fetch_audit.csv", index=False)
print("Failures:", sum(bool(row["error"]) for row in rows))
