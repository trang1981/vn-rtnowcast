"""Source-first Vietnam panel and expanding-window indicator expert rerun.

Input is a conservative automatic extraction from each original NSO report,
plus five manually checked cells. Blank monthly rates are not silently filled
from revised data. Existing as-of carry-forward and model specifications are
used. Financial-market inputs are historical snapshots without independent
vintage verification: the full-set run is explicitly a sensitivity analysis.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vnrt.data import load_monthly, load_gdp, make_calendar, nowcast_date
from vnrt.models import design, elastic_net, ols

DATA = ROOT / "data"
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)
source = pd.read_csv(DATA / "nso_first_release_candidates_2015_2026.csv")
verified = pd.read_csv(DATA / "vn_primary_release_verified_corrections.csv")
HAS_MARKET_PROXY = (DATA / "monthly_market.csv").exists()
monthly = load_monthly(market=HAS_MARKET_PROXY)
cols = {"iip_yoy_first": "iip_yoy_nso_first", "retail_yoy_first": "retail_yoy_nso_first",
        "exports_yoy_first": "exports_yoy", "imports_yoy_first": "imports_yoy", "cpi_yoy_first": "cpi_yoy"}

# A rate is available from its source report date. The 2013-14 monthly
# prehistory was not audited and is not supplied to the indicator models.
for col in cols.values():
    monthly[col] = np.nan
monthly["nso_report_release_date"] = pd.NaT
ledger = []
for row in source.itertuples(index=False):
    mm = pd.Period(row.reference_month, "M")
    col = cols[row.series]
    status = "auto_explicit" if row.status == "unique_explicit" else row.status
    value = float(row.first_value_candidate) if status == "auto_explicit" else np.nan
    manual = verified[(verified.reference_month == str(mm)) & (verified.column == col)]
    if len(manual):
        assert len(manual) == 1 and manual.iloc[0].release_date == row.issue_date
        value = float(manual.iloc[0].value)
        status = "manually_verified"
    monthly.loc[mm, col] = value
    monthly.loc[mm, "nso_report_release_date"] = row.issue_date
    ledger.append({"reference_month": str(mm), "series": row.series, "value_first": value,
                   "release_date": row.issue_date, "status": status, "report_url": row.report_url,
                   "original_model_value": row.original_model_value})
ledger = pd.DataFrame(ledger)
assert len(ledger) == 710
assert ledger.groupby("reference_month").release_date.nunique().eq(1).all()
assert monthly.loc[pd.Period("2019-05", "M"), "iip_yoy_nso_first"] == 10
assert monthly.loc[pd.Period("2026-10", "M"), "imports_yoy"] == 43.1
ledger.to_csv(RESULTS / "vn_source_first_710_cell_ledger.csv", index=False)
monthly.loc["2015-01":"2026-10", ["nso_report_release_date", *cols.values()]].reset_index().to_csv(
    DATA / "monthly_official_source_first_candidate.csv", index=False)

q = load_gdp()
y = q.gdp_yoy_first.dropna()
qrel = pd.to_datetime(q.first_release_date).dropna().to_dict()
rel = make_calendar(monthly)
assert len(qrel) == len(y)
assert all(pd.Timestamp(ledger[ledger.reference_month == str(qq.asfreq("M", "end"))].release_date.iloc[0]) == qrel[qq]
           for qq in y.index if qq >= pd.Period("2015Q1", "Q"))

pred = []
for qq in [p for p in y.index if p >= pd.Period("2019Q1", "Q")]:
    XM, tr, te = design(qq, monthly, y, rel, qrel)
    off = ["y_lag1", "h"] + [c for c in XM if c.startswith("off_")]
    full = ["y_lag1", "h"] + [c for c in XM if c.startswith(("off_", "fin_"))]
    models = [("AR(1)", "official", ["y_lag1"], ols()),
              ("ElasticNet", "official", off, elastic_net())]
    if HAS_MARKET_PROXY:
        models.append(("ElasticNet", "off+market_proxy", full, elastic_net()))
    for name, info, features, model in models:
        # All training labels must have been released at each prediction date.
        for h in (1, 2, 3):
            nd = nowcast_date(qq, h, qrel)
            assert nd < qrel[qq]
            assert all(qrel[p] <= nd for p in y.index if pd.Period("2015Q1", "Q") <= p < qq)
        model.fit(tr[features], tr.y)
        for h in (1, 2, 3):
            nd = nowcast_date(qq, h, qrel)
            x = te[te.h == h][features]
            pred.append({"quarter": str(qq), "h": h, "nowcast_date": nd.date().isoformat(),
                         "gdp_first_release_date": qrel[qq].date().isoformat(),
                         "model": name, "info": info, "y_first": float(y[qq]),
                         "pred": float(model.predict(x)[0]), "n_train_quarters": tr.quarter.nunique(),
                         "official_cell_coverage": float(ledger[ledger.reference_month <= str(qq.asfreq('M','end'))].value_first.notna().mean())})
    print(qq, flush=True)

out = pd.DataFrame(pred)
assert len(out) == 31 * 3 * (2 + int(HAS_MARKET_PROXY))
out.to_csv(RESULTS / "vn_source_first_expert_predictions.csv", index=False)
print("First-release source ledger:", ledger.status.value_counts().to_dict())
print(out.groupby(["model", "info"]).apply(lambda d: np.sqrt(np.mean((d.pred - d.y_first)**2)),
                                            include_groups=False).rename("RMSE").to_string())
