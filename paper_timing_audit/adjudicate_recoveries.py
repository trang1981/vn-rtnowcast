"""Recheck 18 monthly NSO rates against the preserved source paragraphs.

The paragraph positions and short evidence phrases were selected after reading
the 14 public reports, not generated from the model's proposed numeric values.
This validates the current public source text and displayed publication date;
it cannot establish that a migrated web page was identical on that past date.
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pandas as pd
from lxml import html


BASE = Path(__file__).resolve().parent
RESULTS = BASE / "results"
REPORTS = BASE / "core/benchmark/external/nso/reports"

# (month, indicator): (paragraph index, short exact source phrase, competing
# comparison to exclude). The chosen phrases are intentionally short so the
# audit does not reproduce entire copyrighted source paragraphs.
READINGS = {
    ("2015-03", "exports_yoy_first"): (96, "xuất khẩu tháng Ba năm nay tăng 4,2%", "quý I +6,9%; MoM +33,5%"),
    ("2015-03", "imports_yoy_first"): (104, "nhập khẩu tháng Ba tăng 7,4%", "quý I +16,3%; MoM +26,9%"),
    ("2015-09", "imports_yoy_first"): (133, "nhập khẩu tháng Chín tăng 9,9%", "9 tháng +15,9%; MoM +1,2%"),
    ("2016-01", "exports_yoy_first"): (46, "xuất khẩu tháng 01/2016 tăng 2,2%", "chỉ tiêu theo mặt hàng không dùng"),
    ("2016-02", "exports_yoy_first"): (49, "xuất khẩu tháng Hai tăng 8,4%", "MoM −22,9%"),
    ("2016-03", "exports_yoy_first"): (103, "xuất khẩu tháng Ba năm nay tăng 6,1%", "quý I +4,1%; MoM +40,6%"),
    ("2016-03", "imports_yoy_first"): (110, "nhập khẩu tháng Ba giảm 3,3%", "quý I −4,8%; MoM +37,0%"),
    ("2016-08", "exports_yoy_first"): (60, "xuất khẩu tháng Tám tăng 5,6%", "MoM +2,0%"),
    ("2016-10", "exports_yoy_first"): (57, "xuất khẩu tháng Mười tăng 8,3%", "10 tháng +7,2%; MoM +0,5%"),
    ("2016-12", "exports_yoy_first"): (116, "kim ngạch xuất khẩu tăng 16,9%", "năm 2016 và MoM −0,8%"),
    ("2016-12", "cpi_yoy_first"): (135, "CPI tháng 12/2016 tăng 4,74% so với tháng 12/2015", "năm bình quân +2,66%; MoM +0,23%"),
    ("2017-01", "iip_yoy_first"): (8, "tháng 01/2017 ước tính tăng thấp ở mức 0,7%", "ngành chế biến +4,7%"),
    ("2020-01", "exports_yoy_first"): (46, "xuất khẩu tháng 1/2020 giảm 14,3%", "tổng xuất nhập khẩu −12,9%"),
    ("2020-01", "imports_yoy_first"): (51, "nhập khẩu tháng 1/2020 ước tính giảm 11,3%", "MoM −14,4%"),
    ("2020-07", "exports_yoy_first"): (53, "xuất khẩu tháng 7/2020 tăng nhẹ 0,3%", "MoM +1,9%; 7 tháng không dùng"),
    ("2024-08", "iip_yoy_first"): (12, "tăng 9,5% so với cùng kỳ năm trước", "MoM +2,0%; 8 tháng +8,6%"),
    ("2024-10", "iip_yoy_first"): (12, "tăng 7,0% so với cùng kỳ năm trước", "MoM +4,0%; 10 tháng +8,3%"),
    ("2024-11", "iip_yoy_first"): (12, "tăng 8,9% so với cùng kỳ năm trước", "MoM +2,3%; 11 tháng +8,4%"),
}


def source_content(path: Path) -> tuple[str, list[str]]:
    doc = html.fromstring(path.read_bytes())
    issue = doc.xpath('string(//div[contains(@class,"date-of-issue")])').strip()
    nodes = doc.xpath('//div[contains(@class,"post-content")]')
    if not nodes:
        nodes = doc.xpath('//div[contains(@class,"entry-content")]')
    assert len(nodes) == 1, path
    paragraphs = [" ".join(p.xpath("string(.)").split()) for p in nodes[0].xpath('.//p')]
    return issue, paragraphs


def main() -> None:
    proposed = pd.read_csv(RESULTS / "source_recovery_candidates.csv")
    clear = proposed[proposed.review_category.eq("clear")]
    manifest = pd.read_csv(RESULTS / "NSO_142_source_manifest_20261130.csv")
    old = pd.read_csv(BASE / "core/benchmark/results/vn_source_first_710_cell_ledger.csv")
    amended = pd.read_csv(RESULTS / "recovered_ledger_ledger.csv")
    assert len(clear) == len(READINGS) == 18
    assert clear[["reference_month", "series"]].duplicated().sum() == 0

    records = []
    changed_pages = set()
    for c in clear.itertuples(index=False):
        key = (c.reference_month, c.series)
        pos, phrase, excluded = READINGS[key]
        matching = manifest[manifest.reference_month.eq(c.reference_month)]
        assert len(matching) == 1, key
        m = matching.iloc[0]
        assert c.report_url == m.report_url and c.publisher_issue_date == m.release_date, key
        path = REPORTS / m.cached_html
        retrieved_sha = hashlib.sha256(path.read_bytes()).hexdigest()
        if retrieved_sha != m.html_sha256:
            # A re-downloaded page whose bytes differ from the 30 Nov 2026 capture is a new
            # source version: record it and let the strict content checks below decide.
            changed_pages.add(path.relative_to(BASE).as_posix())
        issue, paras = source_content(path)
        assert issue == m.publisher_display_date, key
        match = re.fullmatch(r"Ngày đăng: (\d{2})/(\d{2})/(\d{4})", issue)
        assert match and c.publisher_issue_date == f"{match[3]}-{match[2]}-{match[1]}", key
        para = paras[pos]
        assert phrase.casefold() in para.casefold(), (key, para)
        assert re.search(r"(?:cùng kỳ|so với tháng 12/2015)", para, re.I), key
        numbers = re.findall(r"(\d+(?:,\d+)?)%", phrase)
        assert len(numbers) == 1, key
        signed_reading = float(numbers[0].replace(",", ".")) * (-1 if "giảm" in phrase else 1)
        assert abs(signed_reading - c.proposed_monthly_yoy) < 1e-12, key
        if key == ("2016-12", "exports_yoy_first"):
            assert "tháng 12/2016" in para and "so với tháng 12/2015" in para.casefold(), key
        oldrow = old[old.reference_month.eq(c.reference_month) & old.series.eq(c.series)]
        newrow = amended[amended.reference_month.eq(c.reference_month) & amended.series.eq(c.series)]
        assert len(oldrow) == len(newrow) == 1, key
        assert pd.isna(oldrow.value_first.iloc[0]) and oldrow.status.iloc[0] == "not_extracted", key
        assert abs(float(newrow.value_first.iloc[0])-c.proposed_monthly_yoy) < 1e-12, key
        assert newrow.status.iloc[0] == "source_text_reviewed_provisional", key
        records.append({
            "reference_month": c.reference_month,
            "indicator": c.series,
            "confirmed_monthly_yoy_percent": c.proposed_monthly_yoy,
            "publisher_displayed_date": c.publisher_issue_date,
            "source_title": m.title,
            "source_url": c.report_url,
            "source_paragraph_index_zero_based": pos,
            "short_evidence_phrase": phrase,
            "other_measure_excluded": excluded,
            "source_paragraph_sha256": hashlib.sha256(para.encode()).hexdigest(),
            "cached_html_sha256": m.html_sha256,
            "retrieved_html_sha256": retrieved_sha,
            "current_public_text_check": "confirmed_on_retrieved_nso_page",
            "historical_page_snapshot": "unavailable",
        })

    if changed_pages:
        listed = BASE / "changed_sources.txt"
        known = set(listed.read_text().split()) if listed.exists() else set()
        listed.write_text("\n".join(sorted(known | changed_pages)) + "\n")
        print(f"WARNING: {len(changed_pages)} of the 14 source pages differ in bytes from the "
              "30 Nov 2026 capture (listed in changed_sources.txt); display date, paragraph, "
              "number, sign and URL were checked on the retrieved pages.")
    audit = pd.DataFrame(records)
    assert audit.source_url.nunique() == 14
    audit.to_csv(RESULTS / "recovered_18_confirmed_current_source.csv", index=False)
    print(f"Confirmed {len(audit)} monthly YoY values in {audit.source_url.nunique()} present-day NSO pages.")
    print("Historical contemporaneous page content remains unverified.")


if __name__ == "__main__":
    main()
