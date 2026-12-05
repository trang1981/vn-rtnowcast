"""Check GDP first values and dates against the original quarterly NSO reports.

The 2014 prehistory is outside the 2015-26 source archive and is flagged.
An automated match is supporting evidence, not independent manual review.
"""
import hashlib
import re
import unicodedata
import urllib.request
from pathlib import Path
from lxml import html
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
index = pd.read_csv(ROOT / "results/nso_archive_index.csv")
q = pd.read_csv(ROOT / "data/gdp_quarterly.csv").dropna(subset=["gdp_yoy_first"])
ROMAN = {1: "i", 2: "ii", 3: "iii", 4: "iv"}
PREHISTORY_SOURCES = {
    "2014Q1": "https://www.nso.gov.vn/du-lieu-va-so-lieu-thong-ke/2019/07/bao-cao-tinh-hinh-kinh-te-xa-hoi-quy-i-nam-2014/",
    "2014Q2": "https://www.nso.gov.vn/du-lieu-va-so-lieu-thong-ke/2019/07/7173/",
    "2014Q3": "https://www.nso.gov.vn/du-lieu-va-so-lieu-thong-ke/2019/07/tinh-hinh-kinh-te-xa-hoi-9-thang-nam-2014/",
    "2014Q4": "https://www.nso.gov.vn/du-lieu-va-so-lieu-thong-ke/2019/07/thong-cao-bao-chi-ve-tinh-hinh-kinh-te-xa-hoi-nam-2014/",
}
# Checked against the opening GDP paragraph of each cited NSO report.
MANUAL = {"2016Q3", "2017Q1", "2021Q3", "2022Q3", "2024Q2",
          "2024Q3", "2025Q2", "2026Q2"}

def norm(value):
    value = unicodedata.normalize("NFD", value.lower())
    return "".join(c for c in value if unicodedata.category(c) != "Mn").replace("đ", "d")

rows = []
for r in q.itertuples(index=False):
    year = int(r.quarter[:4]); quarter = int(r.quarter[-1]); issue = str(r.first_release_date)
    hit = index[index.issue_date == issue]
    if year == 2014:
        url = PREHISTORY_SOURCES[r.quarter]
    else:
        assert len(hit) == 1, (r.quarter, issue, len(hit))
        url = hit.iloc[0].url
    path = ROOT / "external/nso/reports" / (hashlib.sha256(url.encode()).hexdigest()[:20] + ".html")
    if year == 2014 and not path.exists():
        request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (research provenance audit)"})
        with urllib.request.urlopen(request, timeout=30) as response:
            path.write_bytes(response.read())
    text = []
    date_matches = year != 2014
    if path.exists():
        document = html.fromstring(path.read_bytes())
        text = [norm(" ".join(p.xpath('string(.)').split()))
                for p in document.xpath('//div[contains(@class,"post-content")]//p')]
        if year == 2014:
            body = norm(" ".join(document.xpath('string(.)').split()))
            posted = re.search(r"ngay dang:\s*(\d{2})/(\d{2})/(\d{4})", body)
            date_matches = bool(posted and issue == f"{posted.group(3)}-{posted.group(2)}-{posted.group(1)}")
            assert date_matches, (r.quarter, issue, posted.group(0) if posted else None)
    # The headline GDP paragraph can state cumulative growth first and
    # individual quarters afterwards. An exact value is matched only in
    # a paragraph with the explicit current quarter and GDP subject.
    val = str(round(float(r.gdp_yoy_first), 2)).replace(".", r"[,.]")
    rgx = re.compile(r"(?:quy\s+(?:" + ROMAN[quarter] + "|" + str(quarter) + r")\b[^.]{0,100}?tang\s+(?:cao\s+)?" + val + r"\s*%)")
    matched = any(("tong san pham trong nuoc" in p or "gdp" in p) and rgx.search(p) for p in text)
    if not matched and (r.quarter in MANUAL or year == 2014):
        opening = next((p for p in text if "tong san pham trong nuoc" in p and "gdp" in p), "")
        literal = f"{abs(float(r.gdp_yoy_first)):.2f}".replace(".", ",")
        assert literal in opening and re.search(r"quy\s+(?:" + ROMAN[quarter] + "|" + str(quarter) + r")\b", opening)
    rows.append({"quarter": r.quarter, "gdp_first": r.gdp_yoy_first, "release_date": issue,
                 "source_report": url, "report_matches_date": date_matches, "value_in_gdp_paragraph": matched,
                 "status": "matched_original_report" if matched else
                 ("manually_read_gdp_paragraph" if r.quarter in MANUAL or year == 2014 else "needs_manual_value_check")})

out = pd.DataFrame(rows)
out.to_csv(ROOT / "results/vn_gdp_first_original_report_audit.csv", index=False)
print(out.status.value_counts().to_string())
print(out[out.status == "needs_manual_value_check"][['quarter','gdp_first','source_report']].to_string(index=False))
