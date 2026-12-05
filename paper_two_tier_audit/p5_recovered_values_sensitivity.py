"""Prospective re-fit sensitivity for newly readable NSO source cells.

Never overwrites V4.7 inputs.  The fixed curation list below records a direct
review of public report text.  'clear' values have an explicit monthly YoY
statement, 'wording_issue' values have an evident typo in that statement, and
'derived_index' converts a price-index ratio of 100% to zero growth.  The last
category is excluded from the main sensitivity.  Human author adjudication and
historical snapshot provenance remain necessary for publication.
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("work_v47/repo/vn-rtnowcast-main").resolve()
OUT = Path("p1_p5_results")
sys.path.insert(0, str(ROOT))

from vnrt.data import load_monthly, load_gdp, make_calendar  # noqa: E402
from vnrt.models import design, elastic_net  # noqa: E402

SERIES_COL = {
    "iip_yoy_first": "iip_yoy_nso_first",
    "retail_yoy_first": "retail_yoy_nso_first",
    "exports_yoy_first": "exports_yoy",
    "imports_yoy_first": "imports_yoy",
    "cpi_yoy_first": "cpi_yoy",
}
FEATURES = ["y_lag1", "h", "off_iip", "off_retail", "off_exports", "off_imports", "off_cpi"]

# Values were transcribed from the monthly aggregate, not a YTD, sector, MoM,
# or quarterly rate.  These are proposed corrections, not a changed ledger.
READINGS = [
    ("2015-03", "exports_yoy_first", 4.2, "clear"),
    ("2015-03", "imports_yoy_first", 7.4, "clear"),
    ("2015-09", "imports_yoy_first", 9.9, "clear"),
    ("2015-10", "cpi_yoy_first", 0.0, "derived_index"),
    ("2016-01", "exports_yoy_first", 2.2, "clear"),
    ("2016-02", "exports_yoy_first", 8.4, "clear"),
    ("2016-03", "exports_yoy_first", 6.1, "clear"),
    ("2016-03", "imports_yoy_first", -3.3, "clear"),
    ("2016-08", "exports_yoy_first", 5.6, "clear"),
    ("2016-10", "exports_yoy_first", 8.3, "clear"),
    ("2016-12", "exports_yoy_first", 16.9, "clear"),
    ("2016-12", "cpi_yoy_first", 4.74, "clear"),
    ("2017-01", "iip_yoy_first", 0.7, "clear"),
    ("2020-01", "exports_yoy_first", -14.3, "clear"),
    ("2020-01", "imports_yoy_first", -11.3, "clear"),
    ("2020-07", "exports_yoy_first", 0.3, "clear"),
    ("2024-08", "iip_yoy_first", 9.5, "clear"),
    ("2024-10", "iip_yoy_first", 7.0, "clear"),
    ("2024-11", "iip_yoy_first", 8.9, "clear"),
    ("2025-07", "cpi_yoy_first", 3.19, "wording_issue"),
    ("2026-09", "imports_yoy_first", 45.8, "wording_issue"),
]


def original_inputs():
    m = load_monthly(market=False)
    source = pd.read_csv(ROOT / "data/monthly_official_source_first_candidate.csv")
    source["month"] = pd.PeriodIndex(source.month, freq="M")
    source = source.set_index("month")
    for col in SERIES_COL.values():
        m[col] = np.nan
        m.loc[source.index, col] = source[col]
    m.loc[source.index, "nso_report_release_date"] = source.nso_report_release_date
    gdp = load_gdp()
    y = gdp.gdp_yoy_first.dropna()
    gr = pd.to_datetime(gdp.first_release_date).dropna().to_dict()
    return m, y, gr


def predictions(m, y, gr, label):
    rel = make_calendar(m)
    rows = []
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Mean of empty slice")
        for qq in pd.period_range("2019Q1", "2026Q3", freq="Q"):
            _X, train, test = design(qq, m, y, rel, gr)
            model = elastic_net().fit(train[FEATURES], train.y)
            for h in (1, 2, 3):
                row = test[test.h.eq(h)]
                rows.append({"quarter": str(qq), "h": h, label: float(model.predict(row[FEATURES])[0])})
    return pd.DataFrame(rows)


def main():
    ledger = pd.read_csv(ROOT / "results/vn_source_first_710_cell_ledger.csv")
    source_rows = []
    assert len(READINGS) == len({(a,b) for a,b,_,_ in READINGS}) == 21
    for month, series, value, grade in READINGS:
        r = ledger[(ledger.reference_month.eq(month)) & ledger.series.eq(series)].iloc[0]
        assert pd.isna(r.value_first), (month, series)
        source_rows.append({"reference_month": month, "series": series,
                            "proposed_monthly_yoy": value, "review_category": grade,
                            "publisher_issue_date": r.release_date, "report_url": r.report_url,
                            "original_missing": True})
    pd.DataFrame(source_rows).to_csv(OUT / "p5_source_recovery_candidates.csv", index=False)
    m, y, gr = original_inputs()
    original = predictions(m, y, gr, "original_replay")
    frozen = pd.read_csv("sources/V4.7_matched_forecasts.csv")
    replay = pd.read_csv("work_v47/analysis_release_audit/results/vn_replayed_forecasts.csv")
    original = original.merge(frozen[["quarter", "h", "release_aware", "y_first"]],
                              on=["quarter", "h"], validate="one_to_one")
    original = original.merge(replay[["quarter", "h", "rerun_timesfm_first_history"]],
                              on=["quarter", "h"], validate="one_to_one")
    assert len(original) == 93
    assert np.allclose(original.original_replay, original.release_aware, atol=1e-8, rtol=0)
    result = {"baseline_max_absolute_replay_difference": float((original.original_replay-original.release_aware).abs().max())}
    for label, grades in [("clear_18", {"clear"}),
                          ("clear_plus_wording_20", {"clear", "wording_issue"}),
                          ("all_21", {"clear", "wording_issue", "derived_index"})]:
        amended = m.copy()
        affected = 0
        for month, series, value, grade in READINGS:
            if grade not in grades:
                continue
            key = pd.Period(month, freq="M")
            col = SERIES_COL[series]
            assert pd.isna(amended.loc[key, col]), (month, series)
            amended.loc[key, col] = value
            affected += 1
        fit = predictions(amended, y, gr, label)
        original = original.merge(fit, on=["quarter", "h"], validate="one_to_one")
        delta = original[label]-original.release_aware
        e = original.y_first
        mean = (original[label]+original.rerun_timesfm_first_history)/2
        result[label] = {"cells_recovered": affected,
                         "n_changed_forecasts": int((delta.abs()>1e-8).sum()),
                         "median_abs_forecast_shift_pp": float(delta.abs().median()),
                         "max_abs_forecast_shift_pp": float(delta.abs().max()),
                         "elastic_net_rmse": float(np.sqrt(np.mean((original[label]-e)**2))),
                         "equal_mean_replay_rmse": float(np.sqrt(np.mean((mean-e)**2)))}
    original.to_csv(OUT / "p5_recovery_refit_93_forecasts.csv", index=False)
    (OUT / "p5_recovery_refit_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
