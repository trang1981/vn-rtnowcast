"""Conservative numeric extraction of monthly NSO first-release YoY rates.

Requires scripts 17 and 18. A rate is accepted only when one report paragraph
names the *current reference month*, the aggregate indicator, and an explicit
comparison with the same month a year earlier. Ambiguities are left missing.
Automated extraction is a candidate vintage, NOT a fully manually audited
vintage; original URL and publication date are saved for every cell.
"""
import hashlib
import re
import unicodedata
from pathlib import Path
from lxml import html
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
archive = pd.read_csv(ROOT / "results/nso_archive_index.csv")
aud = pd.read_csv(ROOT / "results/nso_html_fetch_audit.csv")
archive = archive.merge(aud[["url", "cached_html", "error"]], on="url", how="left")

WORDS = {1: "mot", 2: "hai", 3: "ba", 4: "tu", 5: "nam", 6: "sau", 7: "bay",
         8: "tam", 9: "chin", 10: "muoi", 11: "muoi mot", 12: "muoi hai"}


def norm(t):
    t = unicodedata.normalize("NFD", t.lower())
    t = "".join(c for c in t if unicodedata.category(c) != "Mn")
    t = t.replace("đ", "d")
    return " ".join(t.split())


archive = archive[archive.title.map(lambda s: norm(s).startswith("bao cao"))].copy()
archive["issue"] = pd.to_datetime(archive.issue_date)
archive["reference_month"] = [str(d.to_period("M") - int(d.day <= 10)) for d in archive.issue]
assert archive.reference_month.is_unique


def month_pattern(m):
    word = WORDS[m]
    return re.compile(r"\bthang\s*(?:0?" + str(m) + r"\b|" + word + r"\b)")


SIGN = r"(?P<sign>tang|giam)\s*(?:(?:cao\s+)?o\s+muc\s+|khoang\s+|uoc\s+|hon\s+|gan\s+)?(?P<num>\d+(?:[,.]\d+)?)\s*%"
P_BEFORE = re.compile(SIGN + r"\s*so voi cung ky")
P_AFTER = re.compile(r"so voi cung ky[^.]{0,140}?" + SIGN)
ANCHORS = {
    "iip_yoy_first": re.compile(r"^(?:chi so san xuat(?: toan nganh)? cong nghiep|iip|san xuat cong nghiep)\b"),
    "retail_yoy_first": re.compile(r"^(?:tong muc (?:hang hoa )?ban le|tong muc ban le|tong muc hang hoa ban le)\b"),
    "exports_yoy_first": re.compile(r"^(?:kim ngach (?:hang hoa )?xuat khau|xuat khau hang hoa)\b"),
    "imports_yoy_first": re.compile(r"^(?:kim ngach (?:hang hoa )?nhap khau|nhap khau hang hoa)\b"),
    "cpi_yoy_first": re.compile(r"^(?:chi so gia tieu dung|cpi)\b"),
}
SUBJECT_NEAR = {
    "iip_yoy_first": re.compile(r"(?:chi so san xuat(?: toan nganh)? cong nghiep|\biip\b)"),
    "retail_yoy_first": re.compile(r"(?:tong muc ban le|doanh thu dich vu tieu dung)"),
    "exports_yoy_first": re.compile(r"xuat khau"),
    "imports_yoy_first": re.compile(r"nhap khau"),
    "cpi_yoy_first": re.compile(r"(?:\bcpi\b|chi so gia tieu dung)"),
}


def extract(paragraphs, month):
    marker = month_pattern(month)
    found = {name: [] for name in ANCHORS}
    for raw in paragraphs:
        s = re.sub(r"^[^\w]+", "", norm(raw))
        if len(s) < 30 or len(s) > 3000:
            continue
        # Sentence-by-sentence searches would split decimal points; work on
        # the paragraph and require an aggregate subject at its beginning.
        for name, anchor in ANCHORS.items():
            match = anchor.search(s[:95])
            if not match:
                continue
            mentions = list(marker.finditer(s[:500]))
            for j, mm in enumerate(mentions):
                if j and not SUBJECT_NEAR[name].search(s[max(0, mm.start() - 65):mm.start()]):
                    continue
                # A second explicit current-month mention can follow a
                # cumulative aside (e.g. CPI in May 2019).
                end = min(mm.start() + 350, mentions[j + 1].start() if j + 1 < len(mentions) else len(s))
                tail = s[mm.start():end]
                # Cumulative January-to-date YoY is not monthly YoY.
                cumulative = re.search(r"\b(?:tinh chung|luy ke|cong don|binh quan|quy\s+(?:i|ii|iii|iv|[1-4])\b)\b", tail)
                if cumulative:
                    tail = tail[:cumulative.start()]
                # In trade reports the aggregate YoY often reads "So với
                # cùng kỳ ..., xuất khẩu tháng Tám tăng 7%". Prefer this
                # immediate comparison to any later commodity detail.
                prev = re.split(r"[.;]", s[max(0, mm.start() - 120):mm.start()])[-1]
                after = re.search(r"^thang\s+.{1,35}?\b" + SIGN, tail)
                if re.search(r"so voi cung ky", prev) and after is not None:
                    chosen = after
                else:
                    direct = P_BEFORE.search(tail)
                    reverse = P_AFTER.search(tail)
                    options = [p for p in (direct, reverse) if p]
                    if not options:
                        continue
                    # The first comparison after the month mention belongs
                    # to the aggregate; later ones can be sector breakdowns.
                    chosen = min(options, key=lambda p: p.start())
                value = float(chosen.group("num").replace(",", "."))
                if chosen.group("sign") == "giam":
                    value = -value
                if abs(value) <= 150:
                    found[name].append((value, hashlib.sha256(raw.encode()).hexdigest()[:12]))
    return found


raw_monthly = pd.read_csv(ROOT / "data/monthly_official.csv").set_index("month")
rows = []
for _, report in archive.iterrows():
    mm = report.reference_month
    if not "2015-01" <= mm <= "2026-10":
        continue
    path = ROOT / "external/nso/reports" / report.cached_html if isinstance(report.cached_html, str) else None
    if path is None or not path.exists():
        candidates = {name: [] for name in ANCHORS}
    else:
        document = html.fromstring(path.read_bytes())
        content = document.xpath('//div[contains(@class,"post-content")]')
        if not content:
            content = document.xpath('//div[contains(@class,"entry-content")]')
        paragraphs = [" ".join(p.xpath('string(.)').split()) for p in content[0].xpath('.//p')] if content else []
        candidates = extract(paragraphs, int(mm[-2:]))
    for col, options in candidates.items():
        unique = sorted({value for value, _ in options})
        status = "unique_explicit" if len(unique) == 1 else ("ambiguous" if unique else "not_extracted")
        original_col = {"iip_yoy_first": "iip_yoy_nso_first",
                        "retail_yoy_first": "retail_yoy_nso_first",
                        "exports_yoy_first": "exports_yoy",
                        "imports_yoy_first": "imports_yoy",
                        "cpi_yoy_first": "cpi_yoy"}[col]
        rows.append({"reference_month": mm, "issue_date": report.issue_date,
                     "series": col, "first_value_candidate": unique[0] if len(unique) == 1 else float("nan"),
                     "status": status, "n_distinct_candidates": len(unique),
                     "original_model_value": raw_monthly.loc[mm, original_col],
                     "report_url": report.url,
                     "evidence_paragraph_hash": options[0][1] if len(unique) == 1 else None})

out = pd.DataFrame(rows).sort_values(["reference_month", "series"])
assert len(out) == 5 * len(archive[archive.reference_month.between("2015-01", "2026-10")])
out.to_csv(ROOT / "data/nso_first_release_candidates_2015_2026.csv", index=False)
print(out.groupby(["series", "status"]).size().unstack(fill_value=0).to_string())
for month in ("2015-08", "2019-05", "2026-10"):
    print(month, out[out.reference_month == month][["series", "first_value_candidate", "status", "original_model_value"]].to_string(index=False))
