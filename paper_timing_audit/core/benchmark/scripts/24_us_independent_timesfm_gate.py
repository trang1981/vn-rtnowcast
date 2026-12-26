"""Untuned external check of the original disagreement-gate formula on US vintage data.

At each second-month nowcast, use the independently archived US indicator
expert from script 15 and rerun TimesFM 2.5 on GDP first-release history
available at that calendar month. This tests formula transfer, with US GDP
annualized quarterly growth (a different target from Vietnam GDP YoY).
"""
import re
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import timesfm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vnrt.gates import dgate

DATA = ROOT / "external/philly"
R = ROOT / "results"
orig = pd.read_csv(R / "us_vintage_news_gate_external_detail.csv").sort_values("quarter")
first = pd.read_excel(DATA / "routput_first_second_third.xlsx", sheet_name="DATA", header=4)
first["quarter"] = pd.PeriodIndex(first.Date.str.replace(":", ""), freq="Q")
y = first.set_index("quarter").First.dropna().loc["2010Q1":"2024Q4"]
level = pd.read_excel(DATA / "routputMvQd.xlsx").set_index("DATE")
level.index = pd.PeriodIndex([s.replace(":", "") for s in level.index], freq="Q")

def vintage(s):
    yy, mm = map(int, re.search(r"(\d{2})M(\d{1,2})$", s).groups())
    return pd.Period(f"{2000 + yy if yy <= 40 else 1900 + yy}-{mm:02d}", freq="M")

level.columns = pd.PeriodIndex([vintage(c) for c in level.columns], freq="M")
release = {qq: level.loc[qq].first_valid_index() for qq in y.index}
T = []
for rr in orig.itertuples(index=False):
    qq = pd.Period(rr.quarter, "Q")
    nd = pd.Period(rr.now_month, "M")
    assert nd < release[qq]
    known = [p for p in y.index if p < qq and release[p] <= nd]
    last = max(known)
    assert last == qq - 1 and np.isclose(rr.y_first, y[qq])
    T.append({"quarter": rr.quarter, "now_month": nd, "hist": y.loc[:last].values.astype(float),
              "last": last, "y_first": float(y[qq])})

REVISION = "1d952420fba87f3c6dee4f240de0f1a0fbc790e3"
mdl = timesfm.TimesFM_2p5_200M_torch.from_pretrained("google/timesfm-2.5-200m-pytorch", revision=REVISION)
mdl.compile(timesfm.ForecastConfig(max_context=512, max_horizon=8, normalize_inputs=True,
                                   use_continuous_quantile_head=True, force_flip_invariance=True,
                                   infer_is_positive=False, fix_quantile_crossing=True))
point, _ = mdl.forecast(horizon=1, inputs=[t["hist"] for t in T])
orig["b_timesfm"] = point[:, 0]
orig["last_gdp_history_quarter"] = [str(t["last"]) for t in T]
months = [pd.Period(s, "M") for s in orig.now_month]
quarters = [pd.Period(s, "Q") for s in orig.quarter]
avail = np.array([sum(release[quarters[j]] <= months[i] for j in range(i)) for i in range(len(orig))])
orig["dgate"], orig["dgate_weight"] = dgate(orig.a, orig.b_timesfm, orig.y_first, avail, "orig")
orig["equal_mean_timesfm"] = (orig.a + orig.b_timesfm) / 2
orig["n_released_evaluation_quarters"] = avail
orig.to_csv(R / "us_vintage_original_gate_timesfm_detail.csv", index=False)

def rmse(e): return float(np.sqrt(np.mean(np.asarray(e, float)**2)))

rng = np.random.default_rng(21)
rows = []
eref = (orig.equal_mean_timesfm - orig.y_first).values
for name in ("a", "b_timesfm", "equal_mean_timesfm", "dgate"):
    e = (orig[name] - orig.y_first).values
    rs = []
    for _ in range(5000):
        ix = []
        while len(ix) < len(e):
            start = rng.integers(len(e))
            ix.extend((start + np.arange(rng.geometric(1 / 3))) % len(e))
        ix = np.asarray(ix[:len(e)])
        rs.append(rmse(e[ix])/rmse(eref[ix]))
    rows.append({"model": name, "n_quarters": len(e), "rmse": rmse(e),
                 "ratio_vs_50_50": rmse(e)/rmse(eref),
                 "ci90_low": float(np.quantile(rs, .05)), "ci90_high": float(np.quantile(rs, .95)),
                 "bootstrap_pr_ratio_ge_1": float(np.mean(np.asarray(rs) >= 1)),
                 "gate_weights_over_half": int((orig.dgate_weight > .5).sum())})
summary = pd.DataFrame(rows)
summary.to_csv(R / "us_vintage_original_gate_timesfm_summary.csv", index=False)
print(summary.round(3).to_string(index=False), flush=True)
