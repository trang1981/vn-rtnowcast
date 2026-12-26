"""Seal the 2026Q4 first-month forecast before Q4 GDP is released.

October 31 itself is retrospectively reconstructed on November 28: this is a
pre-outcome freeze, NOT a claim that this code existed on October 31.
No November/December releases enter the official-only forecast.
"""
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
import timesfm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vnrt.data import load_monthly, load_gdp, make_calendar, nowcast_date
from vnrt.models import design, elastic_net
from vnrt.gates import dgate

quarter = pd.Period("2026Q4", "Q")
q = load_gdp()
assert quarter not in q.index, "Stop: target GDP is already in the input file"
y = q.gdp_yoy_first.dropna()
qrel = pd.to_datetime(q.first_release_date).dropna().to_dict()
date = nowcast_date(quarter, 1, qrel)
assert date == pd.Timestamp("2026-10-31")
m = load_monthly(market=False)
source = pd.read_csv(ROOT / "data/monthly_official_source_first_candidate.csv")
source["month"] = pd.PeriodIndex(source.month, freq="M")
source = source.set_index("month")
official = ["iip_yoy_nso_first", "retail_yoy_nso_first", "exports_yoy", "imports_yoy", "cpi_yoy"]
m.loc[source.index, official] = source[official]
m.loc[source.index, "nso_report_release_date"] = source.nso_report_release_date
for col in official: m.loc[:"2014-12", col] = np.nan
rel = make_calendar(m)
assert max(rel[rel <= date].index) == pd.Period("2026-09", "M")
XM, tr, te = design(quarter, m, y, rel, qrel)
cols = ["y_lag1", "h"] + [c for c in XM if c.startswith("off_")]
model = elastic_net().fit(tr[cols], tr.y)
a = float(model.predict(te[te.h == 1][cols])[0])

REVISION = "1d952420fba87f3c6dee4f240de0f1a0fbc790e3"
mdl = timesfm.TimesFM_2p5_200M_torch.from_pretrained("google/timesfm-2.5-200m-pytorch", revision=REVISION)
mdl.compile(timesfm.ForecastConfig(max_context=512, max_horizon=8, normalize_inputs=True,
                                   use_continuous_quantile_head=True, force_flip_invariance=True,
                                   infer_is_positive=False, fix_quantile_crossing=True))
b = float(mdl.forecast(horizon=1, inputs=[y.values.astype(float)])[0][0, 0])

old = pd.read_csv(ROOT / "results/vn_source_first_gate_93_by_info.csv")
old = old[(old["info"] == "official") & (old.h == 1)].sort_values("quarter")
assert len(old) == 31 and old.quarter.iloc[-1] == "2026Q3"
assert (pd.to_datetime(old.gdp_first_release_date) <= date).all()
blend, weights = dgate(np.append(old.pred_a.values, a), np.append(old.pred_b.values, b),
                     np.append(old.y_first.values, np.nan), np.append(np.arange(31), 31), "orig")
w = float(weights[-1])
assert np.isfinite(blend[-1])

def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
fingerprints = {p: sha(ROOT / p) for p in (
    "data/monthly_official_source_first_candidate.csv", "data/gdp_quarterly.csv",
    "scripts/19_extract_nso_first_releases.py", "scripts/20_rerun_vn_source_first_experts.py",
    "scripts/21_rerun_timesfm_first_release.py", "scripts/23_compare_vn_source_first_gate.py",
    "vnrt/data.py", "vnrt/models.py", "vnrt/gates.py")}
freeze = {"target_quarter": str(quarter), "target": "GDP year-over-year, first release",
          "target_value": None, "prediction_date_reconstructed": date.date().isoformat(),
          "frozen_utc": datetime.now(timezone.utc).isoformat(),
          "status": "pre-outcome, October date reconstructed in November; not ex-ante October execution",
          "last_official_reference_month_at_prediction": "2026-09",
          "last_released_gdp_quarter": "2026Q3", "last_released_gdp_first": float(y.iloc[-1]),
          "model_checkpoint": "google/timesfm-2.5-200m-pytorch",
          "model_revision": REVISION,
          "elasticnet_official": a, "timesfm_first_history": b,
          "equal_50_50": (a + b)/2, "dgate_original": float(blend[-1]),
          "dgate_weight_on_elasticnet": w, "dgate_alert_weight_gt_half": bool(w > .5),
          "simple_change_score_pp": abs(a - y.iloc[-1]),
          "simple_alert_change_at_least_2pp": bool(abs(a - y.iloc[-1]) >= 2),
          "file_sha256": fingerprints}
out = ROOT / "results/vn_2026Q4_h1_preoutcome_freeze.json"
out.write_text(json.dumps(freeze, ensure_ascii=False, indent=2) + "\n")
print(json.dumps({k: v for k, v in freeze.items() if k != "file_sha256"}, ensure_ascii=False, indent=2))
