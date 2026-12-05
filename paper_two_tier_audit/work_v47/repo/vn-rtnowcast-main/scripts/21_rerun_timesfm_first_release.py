"""Rerun the article's TimesFM 2.5 anchor on *first-release* GDP history.

Run with timesfm==3.0.2 and the google/timesfm-2.5-200m-pytorch checkpoint.
No revised GDP target, future quarter, or current target enters a forecast.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import timesfm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vnrt.data import nowcast_date

q = pd.read_csv(ROOT / "data/gdp_quarterly.csv")
q["quarter"] = pd.PeriodIndex(q.quarter, freq="Q")
q = q.set_index("quarter")
y = q.gdp_yoy_first.dropna()
release = pd.to_datetime(q.first_release_date).dropna().to_dict()
T = []
for qq in [p for p in y.index if p >= pd.Period("2019Q1", "Q")]:
    for h in (1, 2, 3):
        date = nowcast_date(qq, h, release)
        hist_q = [p for p in y.index if p < qq and release[p] <= date]
        last = max(hist_q)
        assert date < release[qq] and last >= qq - 2
        hist = y.loc[:last].values.astype(float)
        T.append({"quarter": str(qq), "h": h, "date": date,
                  "last_hist_q": str(last), "hist": hist, "k": int((qq - last).n),
                  "y_first": float(y[qq])})

REVISION = "1d952420fba87f3c6dee4f240de0f1a0fbc790e3"
mdl = timesfm.TimesFM_2p5_200M_torch.from_pretrained("google/timesfm-2.5-200m-pytorch", revision=REVISION)
mdl.compile(timesfm.ForecastConfig(max_context=512, max_horizon=8, normalize_inputs=True,
                                   use_continuous_quantile_head=True, force_flip_invariance=True,
                                   infer_is_positive=False, fix_quantile_crossing=True))
point, _ = mdl.forecast(horizon=max(t["k"] for t in T), inputs=[t["hist"] for t in T])
out = pd.DataFrame([{"quarter": t["quarter"], "h": t["h"],
                     "nowcast_date": t["date"].date().isoformat(),
                     "last_released_gdp_quarter": t["last_hist_q"],
                     "n_history_quarters": len(t["hist"]),
                     "model": "TimesFM-2.5", "y_first": t["y_first"],
                     "pred": float(point[i, t["k"] - 1])} for i, t in enumerate(T)])
assert len(out) == 31 * 3
out.to_csv(ROOT / "results/vn_timesfm_gdp_first_reestimated.csv", index=False)
print("TimesFM first-vintage history rerun: n=", len(out), flush=True)
print("RMSE=", np.sqrt(np.mean((out.pred - out.y_first)**2)), flush=True)
