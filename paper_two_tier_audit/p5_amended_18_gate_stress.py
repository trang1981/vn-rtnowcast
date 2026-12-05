"""Recompute the V4.7 FAB and CP stress test after 18 source-text recoveries.

This is provisional until authors adjudicate the source readings.  The script
first reproduces the archived V4.7 gate weights and forecasts byte-nearly,
then changes only the expanding-window indicator expert's 93 predictions.
"""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

ROOT = Path("work_v47/repo/vn-rtnowcast-main").resolve()
OUT = Path("p1_p5_results")
sys.path.insert(0, str(ROOT))
from vnrt.gates import fab, cp_gate  # noqa: E402


def rmse(x, y):
    return float(np.sqrt(np.mean((np.asarray(x, float)-np.asarray(y, float))**2)))


def ci_ratio(a, b, y, seed=21, n=5000):
    a = (np.asarray(a,float)-np.asarray(y,float)).reshape(-1,3)
    b = (np.asarray(b,float)-np.asarray(y,float)).reshape(-1,3)
    rng = np.random.default_rng(seed)
    ratios = []
    t = len(a)
    for _ in range(n):
        ix = []
        while len(ix)<t:
            start=int(rng.integers(t))
            ix.extend((start+np.arange(rng.geometric(1/3))).tolist())
        ix = np.asarray(ix[:t])%t
        ratios.append(float(np.sqrt(np.mean(a[ix]**2)/np.mean(b[ix]**2))))
    return list(map(float,np.quantile(ratios,[.05,.95])))


def evaluate(P, a_column, name):
    d=P.copy()
    d["pred_a"] = d[a_column]
    d["pred_b"] = d.timesfm_2_5_replay
    d["equal_mean"] = (d.pred_a+d.pred_b)/2
    d["fab"] = np.nan
    d["fab_w"] = np.nan
    for h in (1,2,3):
        S=d[d.h.eq(h)].sort_values("quarter")
        v,w=fab(S.pred_a.to_numpy(),S.pred_b.to_numpy(),S.y_first.to_numpy(),
                S.n_released_oos_outcomes.to_numpy(dtype=int),"orig")
        d.loc[S.index,"fab"]=v
        d.loc[S.index,"fab_w"]=w
    for alpha in (.02,.10,.20):
        w,p=cp_gate((d.pred_a-d.pred_b).to_numpy(),d.quarter.to_numpy(),alpha)
        key=f"cp_{alpha:.2f}"
        d[key]=d.pred_b+w*(d.pred_a-d.pred_b)
        d[key+"_w"]=w
        d[key+"_p"]=p
    d["scenario"]=name
    S={"n":len(d),"quarters":d.quarter.nunique(),
       "rmse":{k:rmse(d[k],d.y_first) for k in
               ["pred_a","pred_b","equal_mean","fab","cp_0.10","cp_0.02"]},
       "fab_over_mean_ci90":ci_ratio(d.fab,d.equal_mean,d.y_first),
       "cp_0.10_over_mean_ci90":ci_ratio(d["cp_0.10"],d.equal_mean,d.y_first),
       "cp_0.10_switches":int((d["cp_0.10_w"]==1).sum()),
       "cp_0.10_warmup":int((d["cp_0.10_w"]==.5).sum()),
       "cp_0.02_switches":int((d["cp_0.02_w"]==1).sum()),
       "cp_0.02_warmup":int((d["cp_0.02_w"]==.5).sum()),
       "quarter_2020q2":d[d.quarter.eq("2020Q2")][["quarter","h","y_first","pred_a","pred_b","fab","cp_0.10","cp_0.10_w"]].to_dict("records"),
       "quarter_2021q4":d[d.quarter.eq("2021Q4")][["quarter","h","y_first","pred_a","pred_b","fab","equal_mean","cp_0.10","fab_w"]].to_dict("records")}
    def ratio_omit(q, col):
        g=d[d.quarter.ne(q)]
        return rmse(g[col],g.y_first)/rmse(g.equal_mean,g.y_first)
    S["leave_out_2021q4_fab_over_mean"]=ratio_omit("2021Q4","fab")
    S["leave_out_2021q4_cp_over_mean"]=ratio_omit("2021Q4","cp_0.10")
    S["fab_over_mean"]=S["rmse"]["fab"]/S["rmse"]["equal_mean"]
    S["cp_0.10_over_mean"]=S["rmse"]["cp_0.10"]/S["rmse"]["equal_mean"]
    return d,S


def main():
    archived=pd.read_csv(ROOT/"results/vn_source_first_fab_93_by_info.csv")
    archived=archived[archived["info"].eq("official")].sort_values(["quarter","h"]).reset_index(drop=True)
    F=pd.read_csv(OUT/"p5_amended_18_protocol_forecasts.csv").sort_values(["quarter","h"]).reset_index(drop=True)
    assert len(F)==len(archived)==93
    assert (archived.quarter.eq(F.quarter)&archived.h.eq(F.h)).all()
    assert np.allclose(archived.y_first,F.y_first,atol=0)
    assert np.allclose(archived.pred_b,F.timesfm_2_5_replay,atol=1e-8)
    assert np.allclose(archived.pred_a,pd.read_csv(OUT/"p5_recovery_refit_93_forecasts.csv")
                       .sort_values(["quarter","h"]).original_replay,atol=1e-8)
    M=F.copy()
    M["original_a"]=archived.pred_a
    M["n_released_oos_outcomes"]=archived.n_released_oos_outcomes
    before,baseline=evaluate(M,"original_a","archived_source_ledger")
    assert np.allclose(before.fab,archived.fab,atol=1e-8)
    assert np.allclose(before.fab_w,archived.fab_w,atol=1e-8)
    after,amended=evaluate(M,"release_aware","18_source_text_recoveries_provisional")
    after.to_csv(OUT/"p5_amended_18_gate_forecasts.csv",index=False)
    summary={"archived_reproduction":baseline,"amended":amended}
    (OUT/"p5_amended_18_gate_summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(json.dumps(summary,indent=2))

if __name__=="__main__":main()
