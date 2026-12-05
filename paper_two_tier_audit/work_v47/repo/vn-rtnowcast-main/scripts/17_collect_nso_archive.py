"""Index original NSO monthly reports and cache publicly accessible HTML.

This creates a source inventory. It does not infer a value when a monthly
statistic is absent or the publication is ambiguous. Run before extraction.
"""
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from lxml import html
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "external/nso"
(CACHE / "archive").mkdir(parents=True, exist_ok=True)
(CACHE / "reports").mkdir(parents=True, exist_ok=True)
INDEX = ROOT / "results/nso_archive_index.csv"


def fetch(url, path):
    if path.exists() and path.stat().st_size > 2000:
        return path.read_bytes()
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (research provenance audit)"})
    for n in range(3):
        try:
            with urllib.request.urlopen(req, timeout=45) as response:
                raw = response.read()
            if len(raw) < 2000:
                raise ValueError("Short response")
            path.write_bytes(raw)
            return raw
        except Exception:
            if n == 2:
                raise
            time.sleep(2 * (n + 1))


def page(n):
    url = f"https://www.nso.gov.vn/bao-cao-tinh-hinh-kinh-te-xa-hoi-hang-thang/?paged={n}"
    raw = fetch(url, CACHE / "archive" / f"page_{n:02}.html")
    doc = html.fromstring(raw)
    rows = []
    for item in doc.xpath('//section[contains(@class,"item")]'):
        title = " ".join(item.xpath('string(./h3)').split())
        dates = re.findall(r"\d{2}/\d{2}/\d{4}", item.xpath('string(.)'))
        link = item.xpath('preceding::a[1]/@href')
        if not link or not dates:
            continue
        date = pd.to_datetime(dates[0], dayfirst=True, errors="coerce")
        if pd.isna(date):
            continue
        rows.append({"title": title, "issue_date": str(date.date()), "url": link[0], "archive_page": n})
    return rows


rows = []
with ThreadPoolExecutor(max_workers=4) as pool:
    future = {pool.submit(page, n): n for n in range(1, 21)}
    for f in as_completed(future):
        try:
            result = f.result()
            print("archive page", future[f], len(result), flush=True)
            rows += result
        except Exception as e:
            print("ERROR", future[f], repr(e), flush=True)
out = pd.DataFrame(rows).drop_duplicates("url").sort_values("issue_date")
out = out[out.issue_date.between("2014-12-01", "2026-11-28")]
out.to_csv(INDEX, index=False)
print("saved", INDEX, len(out), "reports")
