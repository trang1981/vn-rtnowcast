"""Locked disagreement gate against 50:50 and an ordinary 2 pp change alert.

All three horizons use the same prediction dates and first-release GDP target.
The primary indicator expert uses official NSO rates only; a market-enhanced
expert is reported separately as a sensitivity analysis because financial
historical vintages are not independently verified.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vnrt.gates import dgate

R = ROOT / "results"
E = pd.read_csv(R / "vn_source_first_expert_predictions.csv")
T = pd.read_csv(R / "vn_timesfm_gdp_first_reestimated.csv")
GDP = pd.read_csv(ROOT / "data/gdp_quarterly.csv").set_index("quarter")
E = E[(E.model == "ElasticNet") & E["info"].isin(("official", "off+market_proxy"))]
infos = [s for s in ("official", "off+market_proxy") if s in set(E["info"])]
assert "official" in infos
P = E.merge(T[["quarter", "h", "nowcast_date", "pred"]], on=["quarter", "h"],
            suffixes=("_a", "_b"), validate="many_to_one")
assert len(P) == len(infos) * 31 * 3
assert (P.nowcast_date_a == P.nowcast_date_b).all()
P["gdp_lag_first"] = P.quarter.map(lambda s: GDP.loc[str(pd.Period(s, "Q") - 1), "gdp_yoy_first"])
P["equal_mean"] = (P.pred_a + P.pred_b) / 2
P["dgate"] = np.nan
P["dgate_w"] = np.nan
P["n_released_oos_outcomes"] = 0

for info in infos:
    for h in (1, 2, 3):
        S = P[(P["info"] == info) & (P.h == h)].sort_values("quarter")
        nd = pd.to_datetime(S.nowcast_date_a)
        release = pd.to_datetime(S.gdp_first_release_date)
        avail = np.array([int((release.iloc[:t] <= nd.iloc[t]).sum()) for t in range(len(S))])
        assert (np.diff(avail) >= 0).all()
        prediction, weight = dgate(S.pred_a, S.pred_b, S.y_first, avail, "orig")
        P.loc[S.index, "dgate"] = prediction
        P.loc[S.index, "dgate_w"] = weight
        P.loc[S.index, "n_released_oos_outcomes"] = avail

P["simple_score_pp"] = (P.pred_a - P.gdp_lag_first).abs()
P["shock"] = (P.y_first - P.gdp_lag_first).abs() >= 2
P.to_csv(R / "vn_source_first_gate_93_by_info.csv", index=False)

def rmse(error):
    return float(np.sqrt(np.mean(np.asarray(error, float)**2)))

def ratio_ci_by_quarter(cur, ref, blocks=3, n=5000, seed=21):
    """Resample adjacent quarters; keep the three horizons as one unit."""
    cur = np.asarray(cur, float).reshape(-1, 3)
    ref = np.asarray(ref, float).reshape(-1, 3)
    rng = np.random.default_rng(seed)
    t = len(cur)
    ratios = []
    for _ in range(n):
        ix = []
        while len(ix) < t:
            start = rng.integers(t)
            ix.extend((start + np.arange(rng.geometric(1 / blocks))) % t)
        ix = np.asarray(ix[:t])
        ratios.append(np.sqrt(np.mean(cur[ix]**2) / np.mean(ref[ix]**2)))
    return rmse(cur) / rmse(ref), float(np.quantile(ratios, .05)), float(np.quantile(ratios, .95)), float(np.mean(np.array(ratios) >= 1))

rows = []
for info in infos:
    d = P[P["info"] == info].sort_values(["quarter", "h"]).reset_index(drop=True)
    for sample, g in (("2019Q1-2026Q3", d), ("exclude_2020Q2", d[d.quarter != "2020Q2"]),
                      ("exclude_2020-22", d[~d.quarter.str[:4].isin(("2020", "2021", "2022"))])):
        for name, pred in (("ElasticNet", g.pred_a), ("TimesFM", g.pred_b),
                           ("50:50", g.equal_mean), ("disagreement gate", g.dgate)):
            e = np.asarray(pred - g.y_first)
            er = np.asarray(g.equal_mean - g.y_first)
            ratio, lo, hi, pge = ratio_ci_by_quarter(e, er)
            rows.append({"information_set": info, "sample": sample,
                         "n_quarters": g.quarter.nunique(), "n_predictions": len(g),
                         "model": name, "rmse": rmse(e), "ratio_vs_50_50": ratio,
                         "ci90_low": lo, "ci90_high": hi, "bootstrap_pr_ratio_ge_1": pge,
                         "mean_abs_error": float(np.mean(np.abs(e)))})
summary = pd.DataFrame(rows)
summary.to_csv(R / "vn_source_first_gate_summary.csv", index=False)

alarm = []
alarm_quarters = []
for info in infos:
    d = P[P["info"] == info]
    by_q = d.groupby("quarter", sort=True).agg(dgate_score=("dgate_w", "max"),
                simple_score_pp=("simple_score_pp", "max"), shock=("shock", "first"))
    # Gate has a prespecified four-quarter calibration burn-in.
    by_q = by_q.iloc[4:]
    by_q["dgate_alert"] = by_q.dgate_score > .5
    by_q["simple_alert"] = by_q.simple_score_pp >= 2
    by_q["information_set"] = info
    for label, alert in (("disagreement gate disagreement", by_q.dgate_alert),
                         ("ElasticNet change >=2 pp", by_q.simple_alert)):
        true = by_q.shock
        tp, fp = int((alert & true).sum()), int((alert & ~true).sum())
        alarm.append({"information_set": info, "rule": label,
                      "n_quarters": len(by_q), "n_shocks": int(true.sum()),
                      "alerts": int(alert.sum()), "hits": tp, "false_alerts": fp,
                      "recall": tp/int(true.sum()),
                      "precision": tp/int(alert.sum()) if alert.sum() else np.nan,
                      "false_alert_rate": fp/int((~true).sum())})
    # Same alert budget is a retrospective ranking diagnostic. It cannot
    # serve as a deployable cutoff because the top-K threshold uses the full
    # evaluation period. Both fixed cutoffs above were specified ex ante.
    budget = int(by_q.dgate_alert.sum())
    topk = set(by_q.nlargest(budget, "simple_score_pp").index)
    by_q["simple_topk_diagnostic"] = by_q.index.isin(topk)
    tp = int((by_q.simple_topk_diagnostic & by_q.shock).sum())
    alarm.append({"information_set": info, "rule": "simple top-K matched budget (diagnostic)",
                  "n_quarters": len(by_q), "n_shocks": int(by_q.shock.sum()),
                  "alerts": budget, "hits": tp, "false_alerts": budget - tp,
                  "recall": tp/int(by_q.shock.sum()), "precision": tp/budget,
                  "false_alert_rate": (budget - tp)/int((~by_q.shock).sum())})
    for label, score in (("disagreement gate disagreement", "dgate_score"),
                         ("ElasticNet change", "simple_score_pp")):
        alarm.append({"information_set": info, "rule": label + " ranking",
                      "n_quarters": len(by_q), "n_shocks": int(by_q.shock.sum()),
                      "roc_auc": roc_auc_score(by_q.shock, by_q[score]),
                      "average_precision": average_precision_score(by_q.shock, by_q[score])})
    alarm_quarters.append(by_q.reset_index())
pd.concat(alarm_quarters).to_csv(R / "vn_source_first_alert_quarters.csv", index=False)
pd.DataFrame(alarm).to_csv(R / "vn_source_first_alert_summary.csv", index=False)
print(summary[summary["sample"] == "2019Q1-2026Q3"].round(3).to_string(index=False))
print(pd.DataFrame(alarm).round(3).to_string(index=False))
