"""Recompute Vietnam P2--P4 after 18 direct source-text recoveries.

The original V4.7 results remain untouched.  Source text review is provisional
until the manuscript authors verify these readings and issue-date provenance.
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest

ROOT = Path("work_v47/repo/vn-rtnowcast-main").resolve()
AUDIT = Path("work_v47/analysis_release_audit").resolve()
OUT = Path("p1_p5_results")
sys.path[:0] = [str(ROOT), str(AUDIT)]

from p5_recovered_values_sensitivity import READINGS, SERIES_COL, original_inputs  # noqa: E402
from release_audit import VN_FEATURES, VN_SERIES, vn_asof_row  # noqa: E402
from vnrt.data import make_calendar, nowcast_date  # noqa: E402
from vnrt.models import design, elastic_net  # noqa: E402


def rmse(p, y):
    return float(np.sqrt(np.mean((np.asarray(p,float)-np.asarray(y,float))**2)))


def ci(frame, model, baseline="release_aware", B=5000):
    x = frame.sort_values(["quarter", "h"])
    a = (x[model]-x.y_first).to_numpy().reshape(-1,3)
    b = (x[baseline]-x.y_first).to_numpy().reshape(-1,3)
    rng = np.random.default_rng(35)
    samples = []
    for _ in range(B):
        ix = []
        while len(ix)<len(a):
            start = int(rng.integers(len(a)))
            length = int(rng.geometric(1/3))
            ix.extend((start+j)%len(a) for j in range(min(length,len(a)-len(ix))))
        samples.append(np.sqrt(np.mean(a[ix]**2)/np.mean(b[ix]**2)))
    return [float(v) for v in np.quantile(samples,[.05,.95])]


def amend():
    monthly,y,gdp_dates = original_inputs()
    ledger = pd.read_csv(ROOT/"results/vn_source_first_710_cell_ledger.csv")
    for month,series,value,grade in READINGS:
        if grade!="clear": continue
        idx = pd.Period(month,"M")
        assert pd.isna(monthly.loc[idx,SERIES_COL[series]])
        monthly.loc[idx,SERIES_COL[series]] = value
        mask = ledger.reference_month.eq(month)&ledger.series.eq(series)
        assert mask.sum()==1 and ledger.loc[mask,"value_first"].isna().all()
        ledger.loc[mask,"value_first"] = value
        ledger.loc[mask,"status"] = "source_text_reviewed_provisional"
    # Materialize exactly the two amended inputs used by the analysis.  They
    # are also consumed by the separate source-paragraph adjudication check.
    OUT.mkdir(exist_ok=True)
    ledger.to_csv(OUT/"p5_amended_18_ledger.csv",index=False)
    monthly.rename_axis("reference_month").reset_index().to_csv(
        OUT/"p5_amended_18_monthly.csv",index=False)
    return monthly,y,gdp_dates,ledger


def trailing_median_scenario(monthly, release, ledger):
    out = monthly.copy()
    for series,(_feature,col) in VN_SERIES.items():
        for raw in ledger.loc[ledger.series.eq(series)&ledger.value_first.isna(),"reference_month"]:
            month = pd.Period(raw,"M")
            past = monthly.loc[monthly.index<month,col].dropna()
            past = past.loc[[m for m in past.index if release.get(m,pd.NaT)<=release[month]]]
            if len(past):
                assert pd.isna(out.loc[month,col])
                out.loc[month,col] = float(past.tail(3).median())
    return out


def summary_shortcut(frame, label, late):
    d = (frame[label]-frame.release_aware).to_numpy(float)
    e = (frame.y_first-frame.release_aware).to_numpy(float)
    mask = np.abs(d)>1e-10
    base = rmse(frame.release_aware,frame.y_first)
    pi = float(np.mean(mask))
    rho = float(np.sqrt(np.mean(d[mask]**2))/base)
    kappa = float(np.sqrt(np.mean(e[mask]**2))/base)
    delta = float(rmse(frame[label],frame.y_first)**2/base**2-1)
    cross = float(-2*pi*np.mean(e[mask]*d[mask])/base**2)
    assert np.isclose(delta,pi*rho*rho+cross,atol=1e-10)
    return {"late_slots":int((late.rule==label).sum()),
            "forecasts_with_late_slots":int(late.loc[late.rule.eq(label),["quarter","h"]].drop_duplicates().shape[0]),
            "changed_forecasts":int(mask.sum()),
            "median_abs_change_pp":float(np.median(abs(d[mask]))),
            "max_abs_change_pp":float(np.max(abs(d))),
            "rmse":rmse(frame[label],frame.y_first),
            "ratio_ci90_descriptive":ci(frame,label),
            "relative_mse_change":delta,"pi_rho_squared":pi*rho*rho,"cross_term":cross,
            "pi":pi,"rho":rho,"kappa":kappa}


def run():
    monthly,y,gr,ledger = amend()
    real = make_calendar(monthly)
    prior=real.loc[pd.period_range("2015-01","2018-12",freq="M")]
    lag=int(np.median((pd.DatetimeIndex(prior)-pd.DatetimeIndex(
        [m.to_timestamp(how="end").normalize() for m in prior.index])).days))
    calendars = {"first_vintage_reference_end":pd.Series({m:m.to_timestamp(how="end").normalize() for m in monthly.index}),
                 "frozen_fixed_lag":pd.Series({m:m.to_timestamp(how="end").normalize()+pd.Timedelta(days=lag) for m in monthly.index})}
    trailing = trailing_median_scenario(monthly,real,ledger)
    prior_refit=pd.read_csv(OUT/"p5_recovery_refit_93_forecasts.csv").set_index(["quarter","h"])
    rows=[];events=[];late=[]
    feature_drop=["y_lag1","h","off_cpi","off_retail"]
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore",message="Mean of empty slice")
        for q in pd.period_range("2019Q1","2026Q3",freq="Q"):
            X,train,test=design(q,monthly,y,real,gr)
            model=elastic_net().fit(train[VN_FEATURES],train.y)
            drop_model=elastic_net().fit(train[feature_drop],train.y)
            _,tr_median,te_median=design(q,trailing,y,real,gr)
            median_model=elastic_net().fit(tr_median[VN_FEATURES],tr_median.y)
            for h in (1,2,3):
                day=nowcast_date(q,h,gr)
                r,cells=vn_asof_row(q,h,day,X,y,real,gr,trace=True)
                valid=float(model.predict(pd.DataFrame([r])[VN_FEATURES])[0])
                assert abs(valid-prior_refit.loc[(str(q),h),"clear_18"])<1e-8
                out={"quarter":str(q),"h":h,"cutoff_date":day.date().isoformat(),
                     "y_first":float(y[q]),"release_aware":valid,
                     "at_risk_remaining_missing":any(c["candidate_missing_in_report"] for c in cells),
                     "exclude_sparse_series":float(drop_model.predict(test.loc[test.h.eq(h),feature_drop])[0]),
                     "trailing_three_observed_median":float(median_model.predict(te_median.loc[te_median.h.eq(h),VN_FEATURES])[0]),
                     "timesfm_2_5_replay":float(prior_refit.loc[(str(q),h),"rerun_timesfm_first_history"])}
                out["equal_mean_replay"]=(valid+out["timesfm_2_5_replay"])/2
                for label,pseudo in calendars.items():
                    other,trace=vn_asof_row(q,h,day,X,y,pseudo,gr,trace=True)
                    out[label]=float(model.predict(pd.DataFrame([other])[VN_FEATURES])[0])
                    for cell in trace:
                        ref=cell["source_reference_month"]
                        if ref and real[pd.Period(ref,"M")]>day:
                            late.append({"rule":label,"quarter":str(q),"h":h,"feature":cell["feature"],
                                         "slot":cell["quarter_month_slot"],"source_reference_month":ref})
                rows.append(out)
            for h,month in enumerate(pd.period_range(q.asfreq("M","start"),periods=3,freq="M"),1):
                report_day=pd.Timestamp(real[month])
                if report_day>=gr[q]: continue
                before,_=vn_asof_row(q,h,report_day-pd.Timedelta(days=1),X,y,real,gr)
                after,_=vn_asof_row(q,h,report_day,X,y,real,gr)
                assert before["y_lag1"]==after["y_lag1"] and before["h"]==after["h"], \
                    "Report-day comparison changed GDP history or horizon"
                pb=float(model.predict(pd.DataFrame([before])[VN_FEATURES])[0])
                pa=float(model.predict(pd.DataFrame([after])[VN_FEATURES])[0])
                events.append({"quarter":str(q),"report_reference_month":str(month),
                               "report_date":report_day.date().isoformat(),"delta_forecast":pa-pb,
                               "delta_se":(pa-y[q])**2-(pb-y[q])**2})
    F=pd.DataFrame(rows); E=pd.DataFrame(events); L=pd.DataFrame(late)
    assert len(F)==93 and len(E)==62
    F.to_csv(OUT/"p5_amended_18_protocol_forecasts.csv",index=False)
    E.to_csv(OUT/"p5_amended_18_vn_publication_events.csv",index=False)
    L.to_csv(OUT/"p5_amended_18_late_slots.csv",index=False)
    changed=E[E.delta_forecast.abs()>1e-10]
    lower=int((changed.delta_se<0).sum());higher=int((changed.delta_se>0).sum())
    qsum=E.groupby("quarter").delta_se.sum()
    qlower=int((qsum<-1e-10).sum());qhigher=int((qsum>1e-10).sum())
    p2={"n_events":len(E),"changed":len(changed),"lower":lower,"higher":higher,
        "event_p_naive":float(binomtest(lower,lower+higher).pvalue),
        "quarters":len(qsum),"quarter_lower":qlower,"quarter_higher":qhigher,
        "quarter_ties":len(qsum)-qlower-qhigher,
        "quarter_p_descriptive":float(binomtest(qlower,qlower+qhigher).pvalue)}
    short={name:summary_shortcut(F,name,L) for name in calendars}
    contrasts=[]
    labels=["first_vintage_reference_end","frozen_fixed_lag","exclude_sparse_series",
            "trailing_three_observed_median","timesfm_2_5_replay","equal_mean_replay"]
    base=rmse(F.release_aware,F.y_first)
    for key in labels:
        low,high=ci(F,key)
        contrasts.append({"contrast":key,"rmse":rmse(F[key],F.y_first),
                          "ratio":rmse(F[key],F.y_first)/base,"ci90_low":low,"ci90_high":high})
    table=pd.DataFrame(contrasts)
    table.to_csv(OUT/"p5_amended_18_sensitivity_map.csv",index=False)
    fig,ax=plt.subplots(figsize=(8,4))
    loc=np.arange(len(table));xx=table.ratio.to_numpy()
    ax.errorbar(xx,loc,xerr=np.vstack([xx-table.ci90_low,table.ci90_high-xx]),fmt="o",capsize=3,color="#19324f")
    ax.axvline(1,color="#777",ls="--")
    ax.set_yticks(loc,table.contrast.str.replace("_"," "));ax.invert_yaxis()
    ax.set_xlabel("RMSE ratio to amended release-aware EN (90% quarter-block interval)")
    ax.set_title("Non-additive contrasts after 18 provisional source recoveries")
    ax.grid(axis="x",alpha=.15);fig.tight_layout()
    fig.savefig(OUT/"p5_amended_18_sensitivity_map.png",dpi=220);plt.close(fig)
    result={"clear_source_recoveries":18,"remaining_missing":int(ledger.value_first.isna().sum()),
            "fixed_lag_days":lag,"P2_Vietnam":p2,"P3_shortcuts":short,
            "P4_baseline_rmse":base,"P4_contrasts":contrasts,
            "note":"Provisional source-text adjudication; full rerun on author-validated ledger still required."}
    (OUT/"p5_amended_18_protocol_summary.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2)[:14000])


if __name__=="__main__":run()
