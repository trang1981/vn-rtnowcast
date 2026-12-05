"""Second-pass NSO source check, deliberately separate from the original extractor.

This reads newly fetched public report pages, checks archived paragraph hashes,
and proposes month-specific year-on-year rates from proximity to the phrase
"same period".  It does not alter the V4.7 ledger.  A match from another
automated rule is not a human second-reader verification, and pages fetched
today cannot establish what their contents were on their historical issue day.

Run after the source archive's scripts/18_download_nso_reports.py has finished.
"""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from lxml import html

ROOT = Path("work_v47/repo/vn-rtnowcast-main")
OUT = Path("p1_p5_results")
LEDGER = pd.read_csv(ROOT / "results/vn_source_first_710_cell_ledger.csv")
ORIGINAL = pd.read_csv(ROOT / "data/nso_first_release_candidates_2015_2026.csv")
FETCH = pd.read_csv(ROOT / "results/nso_html_fetch_audit.csv")

MONTH_WORD = ["", "mot", "hai", "ba", "tu", "nam", "sau", "bay", "tam", "chin", "muoi", "muoi mot", "muoi hai"]
SUBJECTS = {
    "iip_yoy_first": r"(?:chi so san xuat(?: toan nganh)? cong nghiep|\biip\b|san xuat cong nghiep)",
    "retail_yoy_first": r"(?:tong muc (?:hang hoa )?ban le|tong muc ban le|doanh thu dich vu tieu dung)",
    "exports_yoy_first": r"(?:kim ngach (?:hang hoa )?xuat khau|xuat khau hang hoa)",
    "imports_yoy_first": r"(?:kim ngach (?:hang hoa )?nhap khau|nhap khau hang hoa)",
    "cpi_yoy_first": r"(?:chi so gia tieu dung|\bcpi\b)",
}
RATE = re.compile(r"\b(?P<direction>tang|giam)\b[^.;]{0,45}?(?P<rate>\d{1,3}(?:[,.]\d{1,2})?)\s*%")
YEAR_ON_YEAR = re.compile(r"\bso\s+(?:voi\s+)?cung\s+ky\b")
BLOCKER = re.compile(r"\b(?:tinh chung|luy ke|cong don|binh quan|quy)\b")


def clean(s: str) -> str:
    s = unicodedata.normalize("NFD", s.lower())
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")
    return " ".join(s.replace("đ", "d").split())


def parse_report(path: Path) -> list[str]:
    document = html.fromstring(path.read_bytes())
    nodes = document.xpath('//div[contains(@class,"post-content")]')
    if not nodes:
        nodes = document.xpath('//div[contains(@class,"entry-content")]')
    return [" ".join(p.xpath("string(.)").split()) for p in nodes[0].xpath('.//p')] if nodes else []


def visible_issue_date(path: Path) -> str | None:
    """Read the publisher's displayed date, rather than the migrated URL path."""
    document = html.fromstring(path.read_bytes())
    s = document.xpath('string(//div[contains(@class,"date-of-issue")])')
    m = re.search(r"(\d{2})/(\d{2})/(\d{4})", s)
    return f"{m.group(3)}-{m.group(2)}-{m.group(1)}" if m else None


def second_candidates(paragraphs: list[str], series: str, month: int) -> list[float]:
    """Candidate values, extracted without using any existing ledger value."""
    month_re = re.compile(r"\bthang\s*(?:0?%d\b|%s\b)" % (month, MONTH_WORD[month]))
    subject_re = re.compile(SUBJECTS[series])
    candidates = []
    for raw in paragraphs:
        s = clean(raw)
        if re.match(r"^\[\d+\]", s) or re.match(r"^tong kim ngach xuat,? nhap khau", s):
            continue
        if not subject_re.search(s[:110]):
            continue
        month_hits = list(month_re.finditer(s[:650]))
        if not month_hits:
            continue
        for yy in YEAR_ON_YEAR.finditer(s[:850]):
            prior_months = [m for m in month_hits if m.start() < yy.start()
                            and yy.start()-m.start() <= 340]
            later_months = [m for m in month_hits if m.start() >= yy.end()
                            and m.start()-yy.end() <= 120
                            and not re.search(r"(?<!\d)\.(?!\d)|;", s[yy.end():m.start()])]
            if prior_months:
                nearest_month = prior_months[-1]
            elif later_months:
                nearest_month = later_months[0]
            else:
                continue
            leading_context = s[max(0, nearest_month.start()-65):nearest_month.start()]
            if BLOCKER.search(leading_context):
                continue
            between = s[min(nearest_month.end(), yy.start()):max(nearest_month.end(), yy.start())]
            if BLOCKER.search(between):
                continue
            offset = max(0, yy.start()-120)
            rates = [m for m in RATE.finditer(s[offset:yy.end()+140])]
            if not rates:
                continue
            # A percentage immediately *attached* to "same period" is a
            # direct comparison: "rose 2.8% compared with the same period".
            # A prior percentage separated by a comma, another comparison,
            # or a sentence boundary is about a different quantity; in
            # "Compared with the same period, exports fell 15.5%" take the
            # first signed percentage after the comparison phrase.
            before = [m for m in rates if offset+m.end() <= yy.start()]
            after = [m for m in rates if offset+m.start() >= yy.end()]
            attached = [m for m in before if not s[offset+m.end():yy.start()].strip()]
            if attached:
                chosen = attached[-1]
            elif after:
                chosen = after[0]
            else:
                continue
            if min(abs(offset+chosen.start()-yy.start()),
                   abs(offset+chosen.end()-yy.start())) > 125:
                continue
            value = float(chosen.group("rate").replace(",", "."))
            candidates.append(-value if chosen.group("direction") == "giam" else value)
            break  # one aggregate candidate per source paragraph
    return sorted(set(candidates))


def main() -> None:
    joined = LEDGER.merge(ORIGINAL[["reference_month", "series", "evidence_paragraph_hash"]],
                          on=["reference_month", "series"], validate="one_to_one")
    joined = joined.merge(FETCH[["url", "cached_html", "bytes", "error"]],
                          left_on="report_url", right_on="url", validate="many_to_one")
    rows, by_url, dates = [], {}, {}
    for r in joined.itertuples(index=False):
        path = ROOT / "external/nso/reports" / str(r.cached_html)
        if r.report_url not in by_url:
            by_url[r.report_url] = parse_report(path) if path.exists() else []
            dates[r.report_url] = visible_issue_date(path) if path.exists() else None
        paras = by_url[r.report_url]
        hashes = {hashlib.sha256(p.encode()).hexdigest()[:12] for p in paras}
        candidates = second_candidates(paras, r.series, int(r.reference_month[-2:]))
        v = float(r.value_first) if pd.notna(r.value_first) else np.nan
        rows.append({
            "reference_month": r.reference_month, "series": r.series,
            "ledger_status": r.status, "ledger_value": v,
            "source_available": bool(paras), "source_bytes": r.bytes,
            "visible_issue_date": dates[r.report_url],
            "ledger_issue_date": r.release_date,
            "archived_evidence_hash_present":
                bool(r.evidence_paragraph_hash in hashes) if pd.notna(r.evidence_paragraph_hash) else None,
            "second_candidates": ";".join(map(str, candidates)),
            "second_unique_value": candidates[0] if len(candidates) == 1 else np.nan,
            "second_candidate_count": len(candidates),
            "ledger_value_in_second_candidates":
                any(abs(v-x) <= .05 for x in candidates) if pd.notna(v) else None,
            "report_url": r.report_url,
        })
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "p5_public_source_second_pass.csv", index=False)
    hash_rows = frame[frame.archived_evidence_hash_present.notna()]
    value_rows = frame[frame.ledger_value.notna()]
    unique = value_rows[value_rows.second_candidate_count.eq(1)]
    agreements = unique[(unique.ledger_value-unique.second_unique_value).abs().le(.05)]
    missing = frame[frame.ledger_value.isna()]
    result = {
        "public_pages_retrieved": int(frame.loc[frame.source_available, "report_url"].nunique()),
        "public_pages_in_ledger": int(frame.report_url.nunique()),
        "archived_evidence_hash_rows": len(hash_rows),
        "archived_evidence_hash_present": int(hash_rows.archived_evidence_hash_present.sum()),
        "publisher_dates_present": int(frame.loc[frame.visible_issue_date.notna(), "report_url"].nunique()),
        "publisher_dates_disagree_with_ledger": int(frame.loc[
            frame.visible_issue_date.notna() & frame.visible_issue_date.ne(frame.ledger_issue_date),
            "report_url"].nunique()),
        "ledger_nonmissing": len(value_rows),
        "second_unique": len(unique),
        "second_unique_agree": len(agreements),
        "second_candidates_include_ledger": int(value_rows.ledger_value_in_second_candidates.sum()),
        "missing_ledger_cells": len(missing),
        "missing_with_unique_second_candidate": int(missing.second_candidate_count.eq(1).sum()),
        "disagreement_or_second_extraction_unavailable": int(len(value_rows)-len(agreements)),
        "note": "Automated independent-rule candidates, not adjudicated manual verification or historical page snapshots."
    }
    (OUT / "p5_public_source_second_pass_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
