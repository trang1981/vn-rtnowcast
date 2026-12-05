"""Audit existing Vietnamese 'as-of' feature construction and vintage gaps.

One row per official series and requested current-quarter month at each
nowcast. A carried-forward month is explicitly identified. This verifies
timing but cannot turn latest/reconstructed values into original vintages.
Writes a small, manually transcribed NSO October 2026 check with a direct
source URL, including two observed discrepancies with the model input.
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from vnrt.data import load_gdp, load_monthly, make_calendar, monthly_features, nowcast_date, last_month_available

R = ROOT / "results"
R.mkdir(exist_ok=True)
m = load_monthly(market=False)
q = load_gdp()
X = monthly_features(m)
rel = make_calendar(m)
qrel = pd.to_datetime(q.first_release_date).dropna().to_dict()
official = [c for c in X.columns if c.startswith("off_")]

SOURCE = ("https://www.nso.gov.vn/en/data-and-statistics/2026/11/"
          "report-socio-economic-performance-in-october-and-10-months-of-2026/")
first_oct = {"off_iip": 15.0, "off_retail": 14.7, "off_exports": 51.4,
             "off_imports": 43.1, "off_cpi": 5.09}
verified = pd.DataFrame([{"reference_month": "2026-10", "series": series,
                          "release_date": "2026-11-03", "first_release_value": value,
                          "model_input_value": float(X.loc[pd.Period("2026-10", "M"), series]),
                          "model_minus_first_pp": float(X.loc[pd.Period("2026-10", "M"), series] - value),
                          "source_url": SOURCE, "review_status": "manually checked against original NSO report"}
                         for series, value in first_oct.items()])
assert abs(verified.set_index("series").loc["off_exports", "model_minus_first_pp"]) > 2
assert abs(verified.set_index("series").loc["off_imports", "model_minus_first_pp"]) > 2
verified.to_csv(R / "vn_primary_release_oct2026_check.csv", index=False)

MAY_SOURCE = ("https://www.nso.gov.vn/du-lieu-va-so-lieu-thong-ke/2019/10/"
              "bao-cao-tinh-hinh-kinh-te-xa%CC%83-ho%CC%A3i-thang-5-va-5-thang-nam-2019/")
corrections = pd.DataFrame([
    {"reference_month": "2019-05", "column": "iip_yoy_nso_first", "value": 10.0,
     "release_date": "2019-05-27", "source_url": MAY_SOURCE},
    {"reference_month": "2019-05", "column": "retail_yoy_nso_first", "value": 11.4,
     "release_date": "2019-05-27", "source_url": MAY_SOURCE},
    {"reference_month": "2019-05", "column": "cpi_yoy", "value": 2.88,
     "release_date": "2019-05-27", "source_url": MAY_SOURCE},
    {"reference_month": "2026-10", "column": "exports_yoy", "value": 51.4,
     "release_date": "2026-11-03", "source_url": SOURCE},
    {"reference_month": "2026-10", "column": "imports_yoy", "value": 43.1,
     "release_date": "2026-11-03", "source_url": SOURCE},
])
corrections.to_csv(ROOT / "data" / "vn_primary_release_verified_corrections.csv", index=False)

out = []
for qq in pd.period_range("2015Q1", "2026Q3", freq="Q"):
    months = pd.period_range(qq.asfreq("M", "start"), periods=3, freq="M")
    for h in (1, 2, 3):
        nd = nowcast_date(qq, h, qrel)
        assert nd < qrel[qq], (qq, h, nd)
        last_avail = last_month_available("off", nd, rel)
        for col in official:
            known = X[col].loc[:last_avail].dropna()
            if known.empty:
                continue
            for slot, mm in enumerate(months, start=1):
                eligible = known.loc[:min(mm, last_avail)]
                if eligible.empty:
                    # Matches the original imputation path, where the
                    # pre-history of this series cannot fill the slot.
                    val, reference = np.nan, None
                else:
                    reference = eligible.index[-1]
                    val = float(eligible.iloc[-1])
                date = rel[reference] if reference is not None else pd.NaT
                original_date = m.loc[reference, "nso_report_release_date"] if reference is not None else np.nan
                if col == "off_iip" and reference is not None:
                    vintage = "inferred_from_report" if m.loc[reference, "iip_yoy_imputed_flag"] else "first_release_claimed"
                elif col == "off_retail":
                    vintage = "first_release_claimed"
                elif col == "off_cpi" and reference is not None and m.loc[reference, "cpi_yoy_source"] == "NSO press release":
                    vintage = "nso_press_release_claimed"
                else:
                    vintage = "mixed_or_later_vintage"
                out.append({"quarter": str(qq), "h": h, "nowcast_date": nd,
                            "series": col, "slot": slot, "requested_month": str(mm),
                            "value_reference_month": str(reference) if reference else None,
                            "feature_slot_value": val, "recorded_report_date": date,
                            "release_date_source": "recorded" if pd.notna(original_date) else "imputed",
                            "value_vintage_status": vintage,
                            "carried_forward": reference != mm if reference is not None else True,
                            "source_url_verified": SOURCE if reference == pd.Period("2026-10", "M") else None,
                            "verified_first_release_value": first_oct.get(col) if reference == pd.Period("2026-10", "M") else np.nan})

ledger = pd.DataFrame(out)
assert (pd.to_datetime(ledger.recorded_report_date.dropna()) <=
        pd.to_datetime(ledger.loc[ledger.recorded_report_date.notna(), "nowcast_date"])).all()

# Verify all aggregates used by the public official-only design matrix.
panel = pd.read_csv(ROOT / "data/realtime_panel_official.csv").set_index(["quarter", "h"])
for (qq, h, col), g in ledger.groupby(["quarter", "h", "series"]):
    aggregate = float(np.nanmean(g.sort_values("slot").feature_slot_value))
    reference = panel.loc[(qq, h), col]
    assert np.isclose(aggregate, reference, equal_nan=True, atol=1e-8), (qq, h, col, aggregate, reference)

ledger.to_csv(R / "vn_asof_official_release_ledger.csv", index=False)
summ = ledger[ledger.quarter >= "2019Q1"].groupby("value_vintage_status").agg(
    feature_slots=("feature_slot_value", "size"),
    carried_slots=("carried_forward", "sum"),
    imputed_date_slots=("release_date_source", lambda s: int((s == "imputed").sum()))).reset_index()
summ.to_csv(R / "vn_asof_release_ledger_status.csv", index=False)
print("Verified all", len(panel) * 5, "official feature aggregates; ledger rows", len(ledger))
print(summ.to_string(index=False))
print(verified[["series", "first_release_value", "model_input_value", "model_minus_first_pp"]].to_string(index=False))
