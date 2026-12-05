"""Two missing checks: date-blind ablation and independent US day-level replay.

Run collect_us_daily.py first, then this script. The held-fixed forecast
counterfactual changes only source availability, not fitted weights. A separate
refit sensitivity represents a fully date-blind workflow.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from release_audit import VN_FEATURES, VN_SERIES, load_vn, vn_asof_row


US_FEATURES=["y_lag1","h","off_ip","off_cpi"]


def rmse(pred,truth):
    return float(np.sqrt(np.mean((np.asarray(pred,float)-np.asarray(truth,float))**2)))


def input_sha(paths):
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def paired_quarter_bootstrap(frame,model,baseline="release_aware",seed=21,B=5000):
    """Adjacent-quarter circular blocks; all within-quarter horizons move together."""
    grouped=[group.sort_values("h") if "h" in group else group
             for _q,group in frame.groupby("quarter",sort=True)]
    err=np.array([g[model].to_numpy(float)-g.y_first.to_numpy(float) for g in grouped])
    ref=np.array([g[baseline].to_numpy(float)-g.y_first.to_numpy(float) for g in grouped])
    n=len(grouped);rng=np.random.default_rng(seed);ratios=[]
    for _ in range(B):
        ix=[]
        while len(ix)<n:
            start=rng.integers(n)
            ix.extend((start+np.arange(rng.geometric(1/3)))%n)
        ix=np.asarray(ix[:n])
        ratios.append(float(np.sqrt(np.mean(err[ix]**2)/np.mean(ref[ix]**2))))
    return {"ratio":rmse(frame[model],frame.y_first)/rmse(frame[baseline],frame.y_first),
            "ci90_low":float(np.quantile(ratios,.05)),"ci90_high":float(np.quantile(ratios,.95)),
            "bootstrap_pr_ratio_below_one":float(np.mean(np.asarray(ratios)<1))}


def vietnam(repo,out):
    from vnrt.data import nowcast_date, quarter_rows
    from vnrt.models import design, elastic_net
    monthly,_source,y,gdp_dates,real,ledger=load_vn(repo)
    fake=pd.Series({m:m.to_timestamp(how="end").normalize() for m in monthly.index})
    forecasts=[];late_slots=[];train_late=set()
    for qq in pd.period_range("2019Q1","2026Q3",freq="Q"):
        X,train,original=design(qq,monthly,y,real,gdp_dates)
        blind_train=quarter_rows(X,y,train.quarter.unique(),fake,gdp_dates)
        blind_test=quarter_rows(X,y,[qq],fake,gdp_dates)
        baseline=elastic_net().fit(train[VN_FEATURES],train.y)
        refit=elastic_net().fit(blind_train[VN_FEATURES],blind_train.y)
        for h in (1,2,3):
            day=nowcast_date(qq,h,gdp_dates)
            real_x=original.loc[original.h==h,VN_FEATURES]
            blind_x=blind_test.loc[blind_test.h==h,VN_FEATURES]
            first=float(baseline.predict(real_x)[0])
            frozen=float(baseline.predict(blind_x)[0])
            fully_blind=float(refit.predict(blind_x)[0])
            fake_row,trace=vn_asof_row(qq,h,day,X,y,fake,gdp_dates,trace=True)
            for f in VN_FEATURES:
                if not np.isclose(fake_row[f],blind_x.iloc[0][f],equal_nan=True,atol=1e-11):
                    raise AssertionError(f"VN blind feature mismatch {qq} h{h} {f}")
            for cell in trace:
                ref=cell["source_reference_month"]
                if not ref:
                    continue
                actual=real[pd.Period(ref,"M")]
                if actual>day:
                    late_slots.append({"quarter":str(qq),"h":h,"cutoff_date":day.date().isoformat(),
                        "feature":cell["feature"],"quarter_month_slot":cell["quarter_month_slot"],
                        "used_source_reference_month":ref,"true_source_release_date":actual.date().isoformat(),
                        "pseudo_availability_date":fake[pd.Period(ref,"M")].date().isoformat()})
            forecasts.append({"country":"VN","quarter":str(qq),"h":h,"cutoff_date":day.date().isoformat(),
                "y_first":float(y[qq]),"release_aware":first,"blind_fixed_model":frozen,
                "blind_refit":fully_blind,"delta_forecast_fixed_model":frozen-first,
                "delta_se_fixed_model":(frozen-y[qq])**2-(first-y[qq])**2})
        print("VN ablation",qq,flush=True)
    # The date-blind refit also contaminates historical input rows. Count
    # distinct training covariate slots once, rather than over every refit.
    for rr in blind_train.itertuples(index=False):
        day=nowcast_date(rr.quarter,rr.h,gdp_dates)
        _,cells=vn_asof_row(rr.quarter,rr.h,day,X,y,fake,gdp_dates,trace=True)
        for cell in cells:
            ref=cell["source_reference_month"]
            if ref and real[pd.Period(ref,"M")]>day:
                train_late.add((str(rr.quarter),rr.h,cell["feature"],cell["quarter_month_slot"],ref))
    F=pd.DataFrame(forecasts);L=pd.DataFrame(late_slots)
    assert len(F)==93
    F.to_csv(out/"vn_timing_blind_forecasts.csv",index=False)
    L.to_csv(out/"vn_timing_blind_late_slots.csv",index=False)
    return {"forecasts":len(F),"test_late_input_slots":len(L),
        "test_forecasts_with_any_late_source":int(F.set_index(["quarter","h"]).index.isin(L.set_index(["quarter","h"]).index).sum()),
        "training_late_slots_unique":len(train_late),
        "rmse_aware":rmse(F.release_aware,F.y_first),
        "rmse_blind_fixed_model":rmse(F.blind_fixed_model,F.y_first),
        "rmse_blind_refit":rmse(F.blind_refit,F.y_first),
        "blind_fixed_vs_aware_bootstrap":paired_quarter_bootstrap(F,"blind_fixed_model"),
        "blind_refit_vs_aware_bootstrap":paired_quarter_bootstrap(F,"blind_refit"),
        "blind_fixed_better":int((F.delta_se_fixed_model< -1e-10).sum()),
        "blind_fixed_worse":int((F.delta_se_fixed_model>1e-10).sum()),
        "by_era":F.assign(era=np.where(F.quarter<"2024Q3","2019Q1-2024Q2","2024Q3-2026Q3")).groupby("era").apply(
            lambda d:{"n":len(d),"aware_rmse":rmse(d.release_aware,d.y_first),
                      "blind_fixed_rmse":rmse(d.blind_fixed_model,d.y_first),
                      "blind_refit_rmse":rmse(d.blind_refit,d.y_first)},include_groups=False).to_dict()}


class RealTimeSeries:
    def __init__(self,path,series):
        table=pd.read_csv(path,dtype={"realtime_start_date":str,"realtime_end_date":str})
        table["period_start_date"]=pd.PeriodIndex(table.period_start_date,freq="Q" if series=="GDPC1" else "M")
        table[series]=pd.to_numeric(table[series],errors="raise")
        self.table=table;self.name=series;self.frequency="Q" if series=="GDPC1" else "M"
        self.cache={}

    def asof(self,day):
        day=pd.Timestamp(day).date().isoformat()
        if day not in self.cache:
            a=self.table
            state=a[(a.realtime_start_date<=day)&((a.realtime_end_date>=day)|(a.realtime_end_date=="."))]
            if state.period_start_date.duplicated().any():
                raise AssertionError(f"Overlapping ALFRED periods {self.name} {day}")
            levels=state.set_index("period_start_date")[self.name].sort_index()
            assert not levels.empty
            self.cache[day]=(levels,state.set_index("period_start_date").realtime_start_date)
        return self.cache[day]


def us_aggregate(series,quarter):
    months=pd.period_range(quarter.asfreq("M","start"),periods=3,freq="M")
    known=series.dropna()
    if known.empty:
        raise AssertionError("No US indicator data")
    vals=[float(series.loc[m]) if m in known.index else float(known.iloc[-1]) for m in months]
    return float(np.mean(vals))


def us_yoy(levels):
    return 100*(levels/levels.shift(12)-1)


def usa(repo,source,out):
    from vnrt.models import elastic_net
    ip=RealTimeSeries(source/"INDPRO_periods.csv","INDPRO")
    cpi=RealTimeSeries(source/"CPIAUCSL_periods.csv","CPIAUCSL")
    gdp=RealTimeSeries(source/"GDPC1_periods.csv","GDPC1")
    first_gdp=pd.read_csv(source/"GDPC1_first.csv")
    first_gdp["quarter"]=pd.PeriodIndex(first_gdp.period_start_date,freq="Q")
    gdp_date=dict(zip(first_gdp.quarter,pd.to_datetime(first_gdp.realtime_start_date)))
    y_first={}
    for q,day in gdp_date.items():
        if q<=pd.Period("2007Q1","Q"):
            continue
        levels,_=gdp.asof(day)
        if q in levels.index and q-1 in levels.index:
            y_first[q]=100*((levels[q]/levels[q-1])**4-1)
    philly=pd.read_excel(repo/"external/philly/routput_first_second_third.xlsx",sheet_name="DATA",header=4)
    philly["quarter"]=pd.PeriodIndex(philly.Date.str.replace(":",""),freq="Q")
    check=[{"quarter":str(q),"alfred_first":y_first[q],"philadelphia_first":float(philly.set_index("quarter").loc[q,"First"]),
            "abs_difference":abs(y_first[q]-float(philly.set_index("quarter").loc[q,"First"]))}
           for q in pd.period_range("2019Q1","2024Q4",freq="Q")]
    pd.DataFrame(check).to_csv(out/"us_daily_gdp_first_crosscheck.csv",index=False)
    if max(r["abs_difference"] for r in check)>0.005:
        raise AssertionError("ALFRED and Philadelphia first GDP targets differ materially")
    first_ip=pd.read_csv(source/"INDPRO_first.csv")
    first_cpi=pd.read_csv(source/"CPIAUCSL_first.csv")
    initial={"off_ip":first_ip,"off_cpi":first_cpi}
    lookup={}
    for feature,frame in initial.items():
        frame["reference_month"]=pd.PeriodIndex(frame.period_start_date,freq="M")
        lookup[feature]=frame.set_index("reference_month")

    def lag(q,date):
        available=[p for p in y_first if p<q and gdp_date[p]<=date]
        if not available:
            raise AssertionError(f"No first-released GDP lag {q} {date}")
        selected=max(available)
        if gdp_date[selected]>date:
            raise AssertionError("Future GDP used")
        return selected

    def features(q,h,date,lag_quarter=None,blind=False,trace=False):
        date=pd.Timestamp(date)
        lq=lag_quarter if lag_quarter is not None else lag(q,date)
        if gdp_date[lq]>date:
            raise AssertionError("Future GDP history")
        row={"y_lag1":y_first[lq],"h":h}
        origins=[]
        for feature,series in (("off_ip",ip),("off_cpi",cpi)):
            level,starts=series.asof(date)
            if level.index.max()>date.to_period("M"):
                raise AssertionError("Future reference month in US vintage")
            if blind:
                current=date.to_period("M")
                first=lookup[feature]
                if current not in first.index:
                    raise ValueError(f"No first-print available for {feature} {current}")
                first_day=pd.Timestamp(first.loc[current,"realtime_start_date"])
                if first_day<=date:
                    raise AssertionError("Timing-blind injection was not future")
                if current in level.index:
                    raise AssertionError("Target observation was already published")
                level=level.copy();level.loc[current]=float(first.loc[current,series.name])
            yoy=us_yoy(level.sort_index())
            row[feature]=us_aggregate(yoy,q)
            if trace:
                months=pd.period_range(q.asfreq("M","start"),periods=3,freq="M")
                known=yoy.dropna()
                for mm in months:
                    ref=mm if mm in known.index else known.index[-1]
                    if not blind:
                        for src in (ref,ref-12):
                            if starts[src]>date.date().isoformat():
                                raise AssertionError("US day-level indicator leakage")
                    origins.append({"feature":feature,"quarter_month":str(mm),
                                    "used_reference_month":str(ref),
                                    "numerator_available_date":starts.get(ref,"injected_future"),
                                    "denominator_available_date":starts.get(ref-12,"injected_future"),
                                    "forecast_cutoff":date.date().isoformat()})
        return row,origins,lq

    # An independent ALFRED historical matrix: every covariate is an actual
    # day-as-of value at that historical quarter/month-end. Labels are admitted
    # to each expanding training set only on their first GDP publication day.
    all_rows=[]
    for q in pd.period_range("2010Q1","2024Q4",freq="Q"):
        for h in (1,2,3):
            month=q.asfreq("M","start")+h-1
            day=month.to_timestamp(how="end").normalize()
            row,_trace,lq=features(q,h,day)
            naive,_t,_q=features(q,h,day,blind=True)
            all_rows.append({"quarter":str(q),"h":h,"cutoff_date":day.date().isoformat(),
                "first_gdp_release_date":gdp_date[q].date().isoformat(),"lag_quarter":str(lq),
                "y":y_first[q],**row,"blind_off_ip":naive["off_ip"],"blind_off_cpi":naive["off_cpi"]})
    rows=pd.DataFrame(all_rows)
    if not (rows.first_gdp_release_date>rows.cutoff_date).all():
        raise AssertionError("US historical training row uses its own target")
    rows.to_csv(out/"us_daily_historical_training_rows.csv",index=False)

    # Compare a strictly held-fixed model and a fully date-blind refit at the
    # same h=2 calendar date. Thus any apparent gain from lookahead is visible.
    timing=[]
    for q in pd.period_range("2019Q1","2024Q4",freq="Q"):
        month=q.asfreq("M","start")+1
        day=month.to_timestamp(how="end").normalize()
        train=rows[(rows.quarter<str(q))&(rows.first_gdp_release_date<=day.date().isoformat())]
        if len(train)<100:
            raise AssertionError("Insufficient US released training labels")
        aware,_orig,lq=features(q,2,day)
        blind,_orig2,_=features(q,2,day,blind=True)
        fixed=elastic_net().fit(train[US_FEATURES],train.y)
        all_blind=train[US_FEATURES].copy()
        all_blind["off_ip"]=train.blind_off_ip.to_numpy()
        all_blind["off_cpi"]=train.blind_off_cpi.to_numpy()
        refit=elastic_net().fit(all_blind,train.y)
        def pred(m,x):return float(m.predict(pd.DataFrame([x])[US_FEATURES])[0])
        a,b,c=pred(fixed,aware),pred(fixed,blind),pred(refit,blind)
        timing.append({"country":"US","quarter":str(q),"cutoff_date":day.date().isoformat(),
            "target_first_release_date":gdp_date[q].date().isoformat(),"y_first":y_first[q],
            "lag_quarter":str(lq),"n_training_rows":len(train),"release_aware":a,
            "blind_fixed_model":b,"blind_refit":c,"new_month_values_injected":2,
            "delta_forecast_fixed_model":b-a,"delta_se_fixed_model":(b-y_first[q])**2-(a-y_first[q])**2})
    T=pd.DataFrame(timing);T.to_csv(out/"us_daily_timing_blind_forecasts.csv",index=False)

    # Real publication days, not monthly-vintage end dates. Two simultaneous
    # series updates are one date event with separate additive components.
    candidates=[]
    for name,table in initial.items():
        for rr in table.itertuples(index=False):
            date=pd.Timestamp(rr.realtime_start_date)
            if pd.Timestamp("2019-01-01")<=date<=pd.Timestamp("2024-12-31"):
                q=date.to_period("Q")
                if q in gdp_date and date<gdp_date[q]:
                    candidates.append((q,date,name,str(rr.reference_month)))
    candidate_df=pd.DataFrame(candidates,columns=["quarter","release_date","series","reference_month"])
    candidate_df.to_csv(out/"us_daily_publication_candidates.csv",index=False)
    events=[];impacts=[];trace=[];excluded=[]
    for (q,date),block in candidate_df.groupby(["quarter","release_date"],sort=True):
        if date in set(gdp_date.values()):
            excluded.append({"quarter":str(q),"date":date.date().isoformat(),"reason":"same_day_as_a_gdp_first_release"})
            continue
        before_date=date-pd.Timedelta(days=1)
        lq=lag(q,before_date)
        if lag(q,date)!=lq:
            excluded.append({"quarter":str(q),"date":date.date().isoformat(),"reason":"gdp_history_changed_within_event"})
            continue
        h=(date.to_period("M")-q.asfreq("M","start")).n+1
        train=rows[(rows.quarter<str(q))&(rows.first_gdp_release_date<=before_date.date().isoformat())]
        model=elastic_net().fit(train[US_FEATURES],train.y)
        prev,prev_trace,_=features(q,h,before_date,lag_quarter=lq,trace=True)
        after,after_trace,_=features(q,h,date,lag_quarter=lq,trace=True)
        for t,side in ((prev_trace,"before"),(after_trace,"after")):
            trace.extend([{"quarter":str(q),"release_date":date.date().isoformat(),"side":side,**r} for r in t])
        def pred(x):return float(model.predict(pd.DataFrame([x])[US_FEATURES])[0])
        pb,pa=pred(prev),pred(after)
        effects=[]
        for feature in ("off_ip","off_cpi"):
            mixed=prev.copy();mixed[feature]=after[feature]
            effect=pred(mixed)-pb
            effects.append(effect)
            impacts.append({"country":"US","quarter":str(q),"release_date":date.date().isoformat(),
                "feature":feature,"first_release_of_series_today":bool((block.series==feature).any()),
                "feature_before":prev[feature],"feature_after":after[feature],
                "delta_forecast":effect})
        residual=abs((pa-pb)-sum(effects))
        if residual>1e-8:
            raise AssertionError(f"Daily attribution failed {q} {date}")
        events.append({"country":"US","quarter":str(q),"release_date":date.date().isoformat(),
            "h_held_fixed":h,"lag_gdp_quarter":str(lq),"n_training_rows":len(train),
            "new_series_today":','.join(sorted(block.series.unique())),"n_first_releases_today":len(block),
            "target_gdp_first_release_date":gdp_date[q].date().isoformat(),"y_first":y_first[q],
            "pred_before":pb,"pred_after":pa,"delta_forecast":pa-pb,
            "delta_se":(pa-y_first[q])**2-(pb-y_first[q])**2,
            "series_decomposition_abs_error":residual})
        print("US daily",q,date.date().isoformat(),flush=True)
    E=pd.DataFrame(events);I=pd.DataFrame(impacts);R=pd.DataFrame(trace)
    E.to_csv(out/"us_daily_publication_events.csv",index=False)
    I.to_csv(out/"us_daily_series_impacts.csv",index=False)
    R.to_csv(out/"us_daily_information_set_trace.csv",index=False)
    pd.DataFrame(excluded,columns=["quarter","date","reason"]).to_csv(out/"us_daily_excluded_events.csv",index=False)
    if len(E)+len(excluded)!=candidate_df.groupby(["quarter","release_date"]).ngroups:
        raise AssertionError("A US date event was lost")
    return {"forecast_count":len(T),"daily_candidate_publications":len(candidate_df),
        "daily_distinct_event_days":candidate_df.groupby(["quarter","release_date"]).ngroups,
        "daily_events_analyzed":len(E),"excluded_same_day_gdp":len(excluded),
        "daily_events_changing_forecast":int((E.delta_forecast.abs()>1e-10).sum()),
        "daily_events_lower_se":int((E.delta_se< -1e-10).sum()),
        "daily_events_higher_se":int((E.delta_se>1e-10).sum()),
        "max_abs_component_residual":float(E.series_decomposition_abs_error.max()),
        "max_abs_first_gdp_difference_from_philadelphia":max(x["abs_difference"] for x in check),
        "timing_blind_observations_inserted":int(T.new_month_values_injected.sum()),
        "rmse_aware":rmse(T.release_aware,T.y_first),
        "rmse_blind_fixed_model":rmse(T.blind_fixed_model,T.y_first),
        "rmse_blind_refit":rmse(T.blind_refit,T.y_first),
        "blind_fixed_vs_aware_bootstrap":paired_quarter_bootstrap(T,"blind_fixed_model"),
        "blind_refit_vs_aware_bootstrap":paired_quarter_bootstrap(T,"blind_refit"),
        "exclude_2020_2021":{name:rmse(d[name],d.y_first) for name in
                             ("release_aware","blind_fixed_model","blind_refit")
                             for d in [T[~T.quarter.str[:4].isin(("2020","2021"))]]},
        "blind_fixed_better":int((T.delta_se_fixed_model< -1e-10).sum()),
        "blind_fixed_worse":int((T.delta_se_fixed_model>1e-10).sum())}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo",type=Path,default=Path("repo/vn-rtnowcast-main"))
    parser.add_argument("--sources",type=Path,default=Path("analysis_release_audit/external/us_daily"))
    parser.add_argument("--out",type=Path,default=Path("analysis_release_audit/extension_results"))
    args=parser.parse_args();repo=args.repo.resolve();src=args.sources.resolve();out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=True);sys.path.insert(0,str(repo))
    warnings.filterwarnings("ignore",category=RuntimeWarning)
    vn=vietnam(repo,out)
    us=usa(repo,src,out)
    provenance=json.loads((src/"source_provenance.json").read_text())
    summary={"protocol":"Timing-blind ablation plus ALFRED day-stamped validation v2",
        "Vietnam":vn,"United_States":us,"official_day_crosscheck":provenance["date_crosscheck"],
        "source_hashes":input_sha([src/f"{sid}_{kind}.csv" for sid in ("INDPRO","CPIAUCSL","GDPC1") for kind in ("periods","first")]),
        "script_hash":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "sklearn_version":__import__("sklearn").__version__}
    (out/"extension_summary.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding="utf-8")
    print(json.dumps(summary,indent=2,ensure_ascii=False))


if __name__=="__main__":
    main()
