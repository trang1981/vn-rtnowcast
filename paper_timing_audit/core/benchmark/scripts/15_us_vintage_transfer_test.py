"""Out-of-country, prequential transfer check of script 14's *news rule*.

Uses Philadelphia Fed end-of-month vintages of US industrial production, CPI
and real GDP, and GDP first-release growth. The Vietnam rule (median-three
expectation, eight-quarter burn-in, high-news subset of at least four, 50%
ridge shrinkage, and [0.25, 0.75] weight bound) is unchanged. The competing
expert here is a fitted AR regression because the Vietnam TimesFM checkpoint
is unavailable; this checks the gating mechanism, NOT full disagreement gate transfer.

Predeclared training history: 2010Q1 onward. External evaluation: 2019Q1-
2024Q4. At each test date, training targets and lagged GDP must have first
appeared in an earlier/equal monthly GDP vintage. Inputs come from the monthly
vintage that existed at that month-end, never from the latest column.

Official source: https://www.philadelphiafed.org/surveys-and-data/
real-time-data-research/{ipt,pcpi,routput}. Source XLSX files are downloaded
only when absent. This file does not redistribute the source data.
"""
import re
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from vnrt.models import elastic_net, ols
from vnrt.stats import block_bootstrap

DATA = ROOT / "external" / "philly"
R = ROOT / "results"
DATA.mkdir(parents=True, exist_ok=True)
R.mkdir(parents=True, exist_ok=True)
BASE = "https://www.philadelphiafed.org/-/media/FRBP/Assets/Surveys-And-Data/real-time-data/data-files/xlsx/"
FILES = ["routputMvQd.xlsx", "routput_first_second_third.xlsx", "iptMvMd.xlsx", "pcpiMvMd.xlsx"]
for filename in FILES:
    path = DATA / filename
    if not path.exists():
        req = urllib.request.Request(BASE + filename, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=90) as response:
            path.write_bytes(response.read())


def vintage_month(column):
    match = re.search(r"(\d{2})M(\d{1,2})$", column, flags=re.I)
    assert match is not None, column
    yy, mm = map(int, match.groups())
    return pd.Period(f"{2000 + yy if yy <= 40 else 1900 + yy}-{mm:02d}", "M")


def read_monthly(filename):
    frame = pd.read_excel(DATA / filename).set_index("DATE")
    frame.index = pd.PeriodIndex([s.replace(":", "-") for s in frame.index], freq="M")
    frame.columns = pd.PeriodIndex([vintage_month(c) for c in frame.columns], freq="M")
    assert frame.columns.is_monotonic_increasing and frame.columns.is_unique
    return frame.apply(pd.to_numeric, errors="coerce")


IP = read_monthly("iptMvMd.xlsx")
CPI = read_monthly("pcpiMvMd.xlsx")
gdplevel = pd.read_excel(DATA / "routputMvQd.xlsx").set_index("DATE")
gdplevel.index = pd.PeriodIndex([s.replace(":", "") for s in gdplevel.index], freq="Q")
gdplevel.columns = pd.PeriodIndex([vintage_month(c) for c in gdplevel.columns], freq="M")
assert gdplevel.columns.is_monotonic_increasing
first = pd.read_excel(DATA / "routput_first_second_third.xlsx", sheet_name="DATA", header=4)
first["quarter"] = pd.PeriodIndex(first.Date.str.replace(":", ""), freq="Q")
first = first.set_index("quarter")["First"].dropna()

gdp_first_month = {quarter: gdplevel.loc[quarter].first_valid_index() for quarter in first.index}
for qq in pd.period_range("2010Q1", "2024Q4", freq="Q"):
    v = gdp_first_month[qq]
    inferred = 100 * ((gdplevel.loc[qq, v] / gdplevel.loc[qq - 1, v])**4 - 1)
    assert abs(inferred - first[qq]) < 0.0001, (qq, inferred, first[qq])


def yoy_asof(frame, now_month):
    vint = frame.columns[frame.columns <= now_month]
    assert len(vint) > 0
    v = vint[-1]
    s = frame[v].dropna()
    return 100 * (s / s.shift(12) - 1), v


def aggregate(series, months):
    known = series.dropna()
    last = known.iloc[-1]
    vals = [series.get(mm, np.nan) if mm in known.index else last for mm in months]
    return float(np.mean(vals)), known.index[-1]


def row(quarter, h):
    now_month = quarter.asfreq("M", "start") + h - 1
    known_gdp = [p for p in first.index if p < quarter and gdp_first_month[p] <= now_month]
    lag_q = max(known_gdp)
    months = pd.period_range(quarter.asfreq("M", "start"), periods=3, freq="M")
    vals = {"quarter": str(quarter), "h": h, "now_month": now_month,
            "y_lag1": first[lag_q], "lag_quarter": str(lag_q), "y": first[quarter]}
    for name, frame in (("off_ip", IP), ("off_cpi", CPI)):
        series, vintage = yoy_asof(frame, now_month)
        vals[name], lastref = aggregate(series, months)
        vals[name + "_vintage"] = vintage
        vals[name + "_last_reference"] = lastref
    return vals


def predicted_release_features(quarter, h1, h2):
    months = pd.period_range(quarter.asfreq("M", "start"), periods=3, freq="M")
    expected = h2.copy()
    new = 0
    for name, frame in (("off_ip", IP), ("off_cpi", CPI)):
        before, _ = yoy_asof(frame, h1.now_month)
        after, _ = yoy_asof(frame, h2.now_month)
        known_before = before.dropna()
        known_after = after.dropna()
        expectation = float(known_before.tail(3).median())
        vals = []
        for mm in months:
            if mm in known_before.index:
                val = float(known_before.loc[mm])
            elif mm in known_after.index:
                val = expectation
                new += 1
            else:
                val = vals[-1] if vals else expectation
            vals.append(val)
        expected[name] = float(np.mean(vals))
    assert expected.h == h2.h and expected.y_lag1 == h2.y_lag1
    return expected, new


history = pd.period_range("2010Q1", "2024Q4", freq="Q")
rows = pd.DataFrame([row(qq, h) for qq in history for h in (1, 2, 3)])
assert rows[["y_lag1", "off_ip", "off_cpi", "y"]].notna().all().all()
out = []
for qq in pd.period_range("2019Q1", "2024Q4", freq="Q"):
    test = rows[rows.quarter == str(qq)].sort_values("h")
    first_row, second_row = test.iloc[0], test.iloc[1]
    train = rows[(rows.quarter < str(qq)) &
                 (rows.quarter.map(lambda s: gdp_first_month[pd.Period(s, "Q")]) <= second_row.now_month)]
    # For the h=1 and h=2 models we fix the same training sample: quarters
    # already released by h=2. Its feature rows were observed in their own time.
    assert len(train) >= 100
    counter, new = predicted_release_features(qq, first_row, second_row)
    A = elastic_net().fit(train[["y_lag1", "h", "off_ip", "off_cpi"]], train.y)
    B = ols().fit(train[["y_lag1", "h"]], train.y)
    a = float(A.predict(pd.DataFrame([second_row])[["y_lag1", "h", "off_ip", "off_cpi"]])[0])
    a_expected = float(A.predict(pd.DataFrame([counter])[["y_lag1", "h", "off_ip", "off_cpi"]])[0])
    b = float(B.predict(pd.DataFrame([second_row])[["y_lag1", "h"]])[0])
    out.append({"quarter": str(qq), "now_month": second_row.now_month,
                "gdp_first_vintage_month": gdp_first_month[qq], "y_first": first[qq],
                "a": a, "a_expected": a_expected, "b_ar": b,
                "news": a - a_expected, "new_series_month_count": new,
                "off_ip_vintage": second_row.off_ip_vintage,
                "off_cpi_vintage": second_row.off_cpi_vintage,
                "lag_quarter": second_row.lag_quarter, "training_rows": len(train)})
out = pd.DataFrame(out)
out["equal_mean"] = (out.a + out.b_ar) / 2
out["weight_news"] = .5
out["history_n"] = 0
out["similar_n"] = 0
out["news_trigger"] = False
for i, cur in out.iterrows():
    past = out.iloc[:i]
    past = past[past.gdp_first_vintage_month <= cur.now_month]
    out.loc[i, "history_n"] = len(past)
    if len(past) < 8 or cur.new_series_month_count == 0:
        continue
    threshold = float(past.news.abs().median())
    if abs(cur.news) <= threshold:
        continue
    out.loc[i, "news_trigger"] = True
    similar = past[past.news.abs() > threshold]
    out.loc[i, "similar_n"] = len(similar)
    if len(similar) < 4:
        continue
    d = similar.a.to_numpy() - similar.b_ar.to_numpy()
    denom = float(np.dot(d, d))
    if denom <= 1e-12:
        continue
    numerator = float(np.dot(d, similar.y_first.to_numpy() - similar.b_ar.to_numpy()))
    out.loc[i, "weight_news"] = float(np.clip((numerator + .5 * denom) / (2 * denom), .25, .75))
out["pred_news_gate"] = out.weight_news * out.a + (1 - out.weight_news) * out.b_ar
assert (out.now_month < out.gdp_first_vintage_month).all()
assert (out.loc[out.new_series_month_count == 0, "weight_news"] == .5).all()
assert out.now_month.max() == pd.Period("2024-11", "M")
out.to_csv(R / "us_vintage_news_gate_external_detail.csv", index=False)

summary = []
for model in ("a", "a_expected", "b_ar", "equal_mean", "pred_news_gate"):
    err = out[model] - out.y_first
    ref = out.equal_mean - out.y_first
    ratio, lo, hi, pge = block_bootstrap(err, ref, B=5000, block=3, seed=21)
    summary.append({"country": "US", "experiment": "news-rule transfer; AR proxy for TimesFM",
                    "sample": "2019Q1-2024Q4", "n": len(out), "model": model,
                    "rmse": float(np.sqrt(np.mean(err**2))), "ratio_vs_equal": ratio,
                    "ci90_low": lo, "ci90_high": hi, "bootstrap_pr_ratio_ge_1": pge,
                    "news_triggers": int(out.news_trigger.sum()),
                    "weights_changed": int((out.weight_news != .5).sum())})
pd.DataFrame(summary).to_csv(R / "us_vintage_news_gate_external_summary.csv", index=False)
print(pd.DataFrame(summary).round(3).to_string(index=False))
print("Monthly-vintage GDP first releases verified (<0.0001 pp) for 2010Q1-2024Q4.")
