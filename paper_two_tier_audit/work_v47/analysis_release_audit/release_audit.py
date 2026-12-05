"""Audit a publication-time information set and replay fixed-model news effects.

Run: python analysis_release_audit/release_audit.py --repo repo/vn-rtnowcast-main

Vietnam uses NSO report dates and first-publication values. The US check uses
Philadelphia Fed month-end vintages: it cannot resolve within-month release days.
No scoring rule is tuned on the evaluation outcomes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import urllib.request
import warnings
from pathlib import Path

import numpy as np
import pandas as pd


VN_SERIES = {
    "iip_yoy_first": ("off_iip", "iip_yoy_nso_first"),
    "retail_yoy_first": ("off_retail", "retail_yoy_nso_first"),
    "exports_yoy_first": ("off_exports", "exports_yoy"),
    "imports_yoy_first": ("off_imports", "imports_yoy"),
    "cpi_yoy_first": ("off_cpi", "cpi_yoy"),
}
VN_FEATURES = ["y_lag1", "h"] + [v[0] for v in VN_SERIES.values()]
US_FEATURES = ["y_lag1", "h", "off_ip", "off_cpi"]
US_FILES = ("iptMvMd.xlsx", "pcpiMvMd.xlsx", "routputMvQd.xlsx", "routput_first_second_third.xlsx")
US_SOURCE_BASE = ("https://www.philadelphiafed.org/-/media/FRBP/Assets/Surveys-And-Data/"
                  "real-time-data/data-files/xlsx/")


def digest(path: Path) -> str:
    block_hash = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1048576), b""):
            block_hash.update(block)
    return block_hash.hexdigest()


def check_not_late(available_at, cutoff, *, context: str) -> None:
    """Hard failure for a value used before its source was available."""
    if pd.isna(available_at) or pd.isna(cutoff) or available_at > cutoff:
        raise ValueError(f"Late/undated source at {context}: {available_at} > {cutoff}")


def detector_self_test() -> bool:
    try:
        check_not_late(pd.Timestamp("2024-10-06"), pd.Timestamp("2024-09-30"), context="injected future report")
    except ValueError:
        return True
    raise AssertionError("Late-value detector did not reject the injected report")


def vn_asof_row(qq, h, date, X, y, release, gdp_release, *, trace=False):
    """Mirror vnrt.data.quarter_rows at an arbitrary cutoff, with cell provenance."""
    date = pd.Timestamp(date)
    check_not_late(date, gdp_release[qq] - pd.Timedelta(days=1), context=f"VN target {qq}")
    months = pd.period_range(qq.asfreq("M", "start"), periods=3, freq="M")
    lagq = qq - 1 if gdp_release.get(qq - 1, date) <= date else qq - 2
    check_not_late(gdp_release[lagq], date, context=f"VN GDP lag {lagq}")
    row = {"y_lag1": float(y[lagq]), "h": h}
    traces = []
    latest_report = release[release <= date].index.max()
    for name, (feature, _col) in VN_SERIES.items():
        known = X[feature].loc[:latest_report]
        filled = known.ffill()
        last = filled.iloc[-1] if len(filled) else np.nan
        values = []
        for slot, ref in enumerate(months, 1):
            value = filled.get(ref, np.nan) if ref <= latest_report else last
            values.append(value)
            if not trace:
                continue
            eligible = known.loc[:min(ref, latest_report)].dropna() if latest_report is not pd.NaT else known.iloc[:0]
            used_ref = eligible.index[-1] if len(eligible) and pd.notna(value) else None
            used_date = release[used_ref] if used_ref is not None else pd.NaT
            if used_ref is not None:
                check_not_late(used_date, date, context=f"VN {qq} h{h} {feature} m{slot}")
                if used_ref > ref:
                    raise AssertionError("A future reference month was used")
            candidate_date = release.get(ref, pd.NaT)
            candidate = X[feature].get(ref, np.nan)
            traces.append({
                "country": "VN", "quarter": str(qq), "h": h,
                "cutoff_date": date.date().isoformat(), "feature": feature,
                "quarter_month_slot": slot, "reference_month": str(ref),
                "value_used": value, "source_reference_month": str(used_ref) if used_ref is not None else "",
                "source_release_date": used_date.date().isoformat() if pd.notna(used_date) else "",
                "candidate_value": candidate,
                "candidate_release_date": candidate_date.date().isoformat() if pd.notna(candidate_date) else "",
                "candidate_arrives_after_cutoff": bool(pd.notna(candidate) and pd.notna(candidate_date) and candidate_date > date),
                "candidate_missing_in_report": bool(pd.isna(candidate) and pd.notna(candidate_date) and candidate_date <= date),
                "carried_forward": bool(used_ref is not None and used_ref != ref),
            })
        row[feature] = float(np.nanmean(values)) if np.isfinite(values).any() else np.nan
    return row, traces


def load_vn(repo):
    from vnrt.data import load_monthly, load_gdp, make_calendar
    m = load_monthly(market=False)
    source = pd.read_csv(repo / "data/monthly_official_source_first_candidate.csv")
    source["month"] = pd.PeriodIndex(source.month, freq="M")
    source = source.set_index("month")
    for _name, (_feature, col) in VN_SERIES.items():
        m[col] = np.nan
        m.loc[source.index, col] = source[col]
    m.loc[source.index, "nso_report_release_date"] = source.nso_report_release_date
    q = load_gdp()
    y = q.gdp_yoy_first.dropna()
    gr = pd.to_datetime(q.first_release_date).dropna().to_dict()
    release = make_calendar(m)
    ledger = pd.read_csv(repo / "results/vn_source_first_710_cell_ledger.csv")
    ledger["release_date"] = pd.to_datetime(ledger.release_date)
    return m, source, y, gr, release, ledger


def run_vn(repo, out):
    from vnrt.data import nowcast_date
    from vnrt.models import design, elastic_net
    m, source, y, gr, release, ledger = load_vn(repo)
    reference = pd.read_csv(repo / "results/vn_source_first_fab_93_by_info.csv")
    reference = reference[reference["info"] == "official"].set_index(["quarter", "h"])
    anchor_history = pd.read_csv(repo / "results/vn_timesfm_gdp_first_reestimated.csv").set_index(["quarter", "h"])
    forecasts, trace, publications, impacts = [], [], [], []
    max_replay_error = 0.0
    max_decomposition_error = 0.0
    evaluated = pd.period_range("2019Q1", "2026Q3", freq="Q")
    for qq in evaluated:
        X, train, test = design(qq, m, y, release, gr)
        earliest_cutoff = nowcast_date(qq, 1, gr)
        for prior in train.quarter.unique():
            check_not_late(gr[prior], earliest_cutoff, context=f"VN training label {prior} at {qq}")
        model = elastic_net().fit(train[VN_FEATURES], train.y)
        for h in (1, 2, 3):
            date = nowcast_date(qq, h, gr)
            replay_row, cells = vn_asof_row(qq, h, date, X, y, release, gr, trace=True)
            expected = test.loc[test.h == h, VN_FEATURES].iloc[0]
            for f in VN_FEATURES:
                if not np.isclose(replay_row[f], expected[f], equal_nan=True, atol=1e-11):
                    raise AssertionError(f"VN feature mismatch {qq} h{h} {f}")
            prediction = float(model.predict(pd.DataFrame([replay_row])[VN_FEATURES])[0])
            anchor = float(reference.loc[(str(qq), h), "pred_a"])
            b = float(anchor_history.loc[(str(qq), h), "pred"])
            b_ref = float(reference.loc[(str(qq), h), "pred_b"])
            if abs(b-b_ref) > 1e-8:
                raise AssertionError(f"VN TimesFM archive mismatch {qq} h{h}")
            if str(anchor_history.loc[(str(qq),h), "nowcast_date"]) != date.date().isoformat():
                raise AssertionError(f"VN TimesFM cutoff mismatch {qq} h{h}")
            visible_history = [p for p in y.index if p < qq and gr[p] <= date]
            last_history = max(visible_history)
            if str(last_history) != anchor_history.loc[(str(qq),h),"last_released_gdp_quarter"]:
                raise AssertionError(f"VN TimesFM historical GDP mismatch {qq} h{h}")
            max_replay_error = max(max_replay_error, abs(prediction - anchor))
            if not np.isclose(prediction, anchor, atol=1e-8, rtol=0):
                raise AssertionError(f"VN archived forecast mismatch {qq} h{h}: {prediction} vs {anchor}")
            forecasts.append({
                "country": "VN", "quarter": str(qq), "h": h,
                "cutoff_date": date.date().isoformat(), "gdp_first_release_date": gr[qq].date().isoformat(),
                "y_first": float(y[qq]), "replayed_elastic_net": prediction,
                "archived_elastic_net": anchor, "absolute_replay_error": abs(prediction-anchor),
                "rerun_timesfm_first_history":b,"last_released_gdp_quarter":str(last_history),
                "replayed_equal_mean":(prediction+b)/2,
                "n_training_rows": len(train),
            })
            for cell in cells:
                entry = ledger[(ledger.reference_month == cell["reference_month"]) & (ledger.series == next(k for k,v in VN_SERIES.items() if v[0] == cell["feature"]))]
                cell["candidate_status"] = entry.iloc[0].status if len(entry) else "outside_ledger"
                cell["candidate_report_url"] = entry.iloc[0].report_url if len(entry) else ""
                used_entry = ledger[(ledger.reference_month == cell["source_reference_month"]) &
                                    (ledger.series == next(k for k,v in VN_SERIES.items() if v[0] == cell["feature"]))]
                cell["used_source_report_url"] = used_entry.iloc[0].report_url if len(used_entry) else ""
            trace.extend(cells)

        for h, month in enumerate(pd.period_range(qq.asfreq("M", "start"), periods=3, freq="M"), 1):
            report_date = pd.Timestamp(release[month])
            eligible = report_date < gr[qq]
            event = {
                "country": "VN", "quarter": str(qq), "report_reference_month": str(month),
                "report_date": report_date.date().isoformat(), "h_held_fixed": h,
                "gdp_first_release_date": gr[qq].date().isoformat(),
                "eligible_before_target_release": eligible,
                "exclusion_reason": "" if eligible else ("same_day_as_gdp_order_unknown" if report_date == gr[qq] else "after_gdp_release"),
            }
            if not eligible:
                publications.append(event)
                continue
            before, _ = vn_asof_row(qq, h, report_date - pd.Timedelta(days=1), X, y, release, gr)
            after, _ = vn_asof_row(qq, h, report_date, X, y, release, gr)
            # These must be the only changed inputs. GDP lag and horizon stay fixed.
            if before["y_lag1"] != after["y_lag1"] or before["h"] != after["h"]:
                raise AssertionError(f"VN event changes non-indicator context {qq} {month}")
            pb = float(model.predict(pd.DataFrame([before])[VN_FEATURES])[0])
            pa = float(model.predict(pd.DataFrame([after])[VN_FEATURES])[0])
            event_history_before=max(p for p in y.index if p < qq and gr[p] <= report_date-pd.Timedelta(days=1))
            event_history_after=max(p for p in y.index if p < qq and gr[p] <= report_date)
            if event_history_before != event_history_after or event_history_after != max(p for p in y.index if p < qq and gr[p] <= nowcast_date(qq,h,gr)):
                raise AssertionError(f"VN anchor history changed across report {qq} {month}")
            fixed_b=float(anchor_history.loc[(str(qq),h),"pred"])
            component_sum = 0.0
            sub = ledger[(ledger.reference_month == str(month))]
            for series, (feature, _col) in VN_SERIES.items():
                hybrid = before.copy()
                hybrid[feature] = after[feature]
                alternative = float(model.predict(pd.DataFrame([hybrid])[VN_FEATURES])[0])
                effect = alternative - pb
                component_sum += effect
                meta = sub[sub.series == series].iloc[0]
                impacts.append({**{k:event[k] for k in ("country", "quarter", "report_reference_month", "report_date", "h_held_fixed")},
                    "series": series, "feature": feature, "source_status": meta.status,
                    "source_value": meta.value_first, "source_url": meta.report_url,
                    "feature_before": before[feature], "feature_after": after[feature],
                    "delta_feature": after[feature] - before[feature],
                    "delta_forecast_fixed_model": effect,
                })
            residual = abs((pa - pb) - component_sum)
            max_decomposition_error = max(max_decomposition_error, residual)
            if residual > 1e-8:
                raise AssertionError(f"VN effect decomposition failed {qq} {month}: {residual}")
            event.update({"y_first": float(y[qq]), "pred_before": pb, "pred_after": pa,
                "delta_forecast": pa-pb, "delta_se": (pa-y[qq])**2 - (pb-y[qq])**2,
                "fixed_timesfm_anchor":fixed_b,
                "mean_before":(pb+fixed_b)/2,"mean_after":(pa+fixed_b)/2,
                "delta_se_equal_mean":((pa+fixed_b)/2-y[qq])**2 - ((pb+fixed_b)/2-y[qq])**2,
                "sum_series_delta_forecast": component_sum, "decomposition_abs_error": residual,
                "n_extracted_cells": int(sub.value_first.notna().sum()),
            })
            publications.append(event)
        print(f"VN {qq}", flush=True)
    # Historical training covariates must also have been observable at their
    # own cutoff, although the label becomes usable only at a later training date.
    historical_trace = []
    for historical in train.itertuples(index=False):
        prior_q, prior_h = historical.quarter, historical.h
        cutoff = nowcast_date(prior_q, prior_h, gr)
        replicated, cells = vn_asof_row(prior_q, prior_h, cutoff, X, y, release, gr, trace=True)
        for feature in VN_FEATURES:
            if not np.isclose(replicated[feature], getattr(historical, feature), atol=1e-11, equal_nan=True):
                raise AssertionError(f"VN historical training feature mismatch {prior_q} h{prior_h} {feature}")
        historical_trace.extend(cells)
    pd.DataFrame(historical_trace).to_csv(out / "vn_training_information_set_trace.csv", index=False)
    F = pd.DataFrame(forecasts)
    T = pd.DataFrame(trace)
    E = pd.DataFrame(publications)
    I = pd.DataFrame(impacts)
    assert len(F) == 93 and len(T) == 1395 and len(E) == 93 and E.eligible_before_target_release.sum() == 62
    assert len(historical_trace) == len(train) * 15
    assert len(I) == 310
    if not np.allclose(F.replayed_equal_mean.to_numpy(),
                       [reference.loc[(r.quarter,r.h),"equal_mean"] for r in F.itertuples(index=False)], atol=1e-8, rtol=0):
        raise AssertionError("VN equal-mean replay differs from archive")
    F.to_csv(out / "vn_replayed_forecasts.csv", index=False)
    T.to_csv(out / "vn_information_set_trace.csv", index=False)
    E.to_csv(out / "vn_publication_events.csv", index=False)
    I.to_csv(out / "vn_series_impacts.csv", index=False)
    eligible = E[E.eligible_before_target_release]
    summary = {
        "forecast_count": len(F), "quarter_count": 31, "trace_cells": len(T),
        "unique_training_rows_audited": len(train), "training_trace_cells": len(historical_trace),
        "used_late_values": 0, "withheld_candidate_cells": int(T.candidate_arrives_after_cutoff.sum()),
        "report_events_total": len(E), "eligible_report_events": len(eligible),
        "excluded_same_day_or_after_gdp": len(E)-len(eligible),
        "events_with_any_observed_series": int((eligible.n_extracted_cells > 0).sum()),
        "events_changing_forecast": int((eligible.delta_forecast.abs() > 1e-10).sum()),
        "events_reducing_squared_error": int((eligible.delta_se < -1e-10).sum()),
        "events_increasing_squared_error": int((eligible.delta_se > 1e-10).sum()),
        "equal_mean_events_reducing_squared_error":int((eligible.delta_se_equal_mean < -1e-10).sum()),
        "equal_mean_events_increasing_squared_error":int((eligible.delta_se_equal_mean > 1e-10).sum()),
        "max_abs_replay_error": max_replay_error,
        "max_abs_series_decomposition_error": max_decomposition_error,
        "rmse_replayed_93": float(np.sqrt(np.mean((F.replayed_elastic_net-F.y_first)**2))),
        "mean_event_delta_se": float(eligible.delta_se.mean()),
        "mean_abs_event_delta_forecast": float(eligible.delta_forecast.abs().mean()),
        "series": I.groupby("series").agg(nonzero_effects=("delta_forecast_fixed_model", lambda x: int((x.abs()>1e-10).sum())),
            mean_abs_effect=("delta_forecast_fixed_model",lambda x: float(x.abs().mean())),
            sum_abs_effect=("delta_forecast_fixed_model",lambda x: float(x.abs().sum()))).reset_index().to_dict("records"),
    }
    return summary


def vintage_month(column):
    match = re.search(r"(\d{2})M(\d{1,2})$", str(column), flags=re.I)
    if match is None:
        raise ValueError(f"Unexpected US vintage {column}")
    yy, mm = map(int, match.groups())
    return pd.Period(f"{2000+yy if yy<=40 else 1900+yy}-{mm:02d}", "M")


def read_us_monthly(path):
    frame = pd.read_excel(path).set_index("DATE")
    frame.index = pd.PeriodIndex([s.replace(":", "-") for s in frame.index], freq="M")
    frame.columns = pd.PeriodIndex([vintage_month(c) for c in frame.columns], freq="M")
    if not frame.columns.is_monotonic_increasing or not frame.columns.is_unique:
        raise AssertionError("US vintage columns are not unique/in order")
    return frame.apply(pd.to_numeric, errors="coerce")


def download_us_if_missing(repo):
    location = repo / "external/philly"
    location.mkdir(parents=True, exist_ok=True)
    for name in US_FILES:
        target = location / name
        if target.exists():
            continue
        request = urllib.request.Request(US_SOURCE_BASE + name, headers={"User-Agent":"Mozilla/5.0"})
        with urllib.request.urlopen(request, timeout=90) as response:
            data = response.read()
        if not data.startswith(b"PK\x03\x04"):
            raise ValueError(f"US source download was not an XLSX file: {name}")
        target.write_bytes(data)


def us_yoy_asof(frame, cutoff):
    vintages = frame.columns[frame.columns <= cutoff]
    if not len(vintages):
        raise ValueError(f"No US vintage on or before {cutoff}")
    selected = vintages[-1]
    check_not_late(selected, cutoff, context="US monthly vintage")
    level = frame[selected].dropna()
    if level.index[-1] > cutoff:
        raise ValueError("US vintage includes future reference month")
    return 100*(level/level.shift(12)-1), selected


def us_aggregate(series, months):
    known = series.dropna()
    last = known.iloc[-1]
    values = [series.get(mm, np.nan) if mm in known.index else last for mm in months]
    return float(np.mean(values)), known.index[-1]


def conservative_month_end(month):
    """Latest possible date for a month-labelled vintage, never an asserted issue day."""
    return month.to_timestamp(how="end").normalize().date().isoformat()


def run_us(repo, out):
    from vnrt.models import elastic_net
    base = repo / "external/philly"
    IP = read_us_monthly(base / "iptMvMd.xlsx")
    CPI = read_us_monthly(base / "pcpiMvMd.xlsx")
    gdp_level = pd.read_excel(base / "routputMvQd.xlsx").set_index("DATE")
    gdp_level.index = pd.PeriodIndex([s.replace(":", "") for s in gdp_level.index], freq="Q")
    gdp_level.columns = pd.PeriodIndex([vintage_month(c) for c in gdp_level.columns], freq="M")
    first_file = pd.read_excel(base / "routput_first_second_third.xlsx", sheet_name="DATA", header=4)
    first_file["quarter"] = pd.PeriodIndex(first_file.Date.str.replace(":", ""), freq="Q")
    first = first_file.set_index("quarter")["First"].dropna()
    first_month = {qq:gdp_level.loc[qq].first_valid_index() for qq in first.index}
    for qq in pd.period_range("2010Q1", "2024Q4", freq="Q"):
        vv = first_month[qq]
        inferred = 100*((gdp_level.loc[qq,vv]/gdp_level.loc[qq-1,vv])**4-1)
        if abs(inferred - first[qq]) > 1e-4:
            raise AssertionError(f"US first GDP mismatch {qq}")

    def row(quarter, h):
        cutoff = quarter.asfreq("M", "start") + h-1
        known = [p for p in first.index if p < quarter and first_month[p] <= cutoff]
        lag = max(known)
        check_not_late(first_month[lag], cutoff, context=f"US GDP lag {lag}")
        months = pd.period_range(quarter.asfreq("M","start"),periods=3,freq="M")
        r={"quarter":str(quarter), "h":h, "cutoff":cutoff,
           "y_lag1":first[lag], "lag_quarter":str(lag), "y":first[quarter]}
        for name,frame in (("off_ip",IP),("off_cpi",CPI)):
            series,vintage=us_yoy_asof(frame,cutoff)
            r[name],ref=us_aggregate(series,months)
            r[name+"_vintage"]=vintage
            r[name+"_last_reference"]=ref
            check_not_late(ref, cutoff, context=f"US {quarter} {name} reference month")
        return r

    history=pd.period_range("2010Q1","2024Q4",freq="Q")
    rows=pd.DataFrame([row(qq,h) for qq in history for h in (1,2,3)])
    if not rows[["y_lag1","off_ip","off_cpi","y"]].notna().all().all():
        raise AssertionError("US model matrix has missing values")
    original=pd.read_csv(repo/"results/us_vintage_original_fab_timesfm_detail.csv").set_index("quarter")
    forecasts,events,impact,trace=[],[],[],[]
    max_error=max_residual=0.0
    for qq in pd.period_range("2019Q1","2024Q4",freq="Q"):
        subset=rows[rows.quarter==str(qq)].sort_values("h")
        first_row, second=subset.iloc[0],subset.iloc[1]
        cutoff=second.cutoff
        check_not_late(cutoff+1,first_month[qq],context=f"US GDP first release {qq}")
        train=rows[(rows.quarter<str(qq)) & (rows.quarter.map(lambda s:first_month[pd.Period(s,"Q")])<=cutoff)]
        if not (train.quarter.map(lambda s:first_month[pd.Period(s,"Q")])<=cutoff).all():
            raise AssertionError(f"US training labels not published at {cutoff}")
        model=elastic_net().fit(train[US_FEATURES],train.y)
        after={f:second[f] for f in US_FEATURES}
        pa=float(model.predict(pd.DataFrame([after])[US_FEATURES])[0])
        anchor=float(original.loc[str(qq),"a"])
        b=float(original.loc[str(qq),"b_timesfm"])
        last_gdp=max(p for p in first.index if p < qq and first_month[p] <= cutoff)
        if str(last_gdp) != original.loc[str(qq),"last_gdp_history_quarter"]:
            raise AssertionError(f"US TimesFM historical GDP mismatch {qq}")
        if abs((pa+b)/2-float(original.loc[str(qq),"equal_mean_timesfm"]))>2e-7:
            raise AssertionError(f"US equal-mean archive mismatch {qq}")
        max_error=max(max_error,abs(pa-anchor))
        if abs(pa-anchor)>1e-8:
            raise AssertionError(f"US archived forecast mismatch {qq}: {pa} vs {anchor}")
        forecasts.append({"country":"US","quarter":str(qq),"cutoff_month":str(cutoff),
            "cutoff_date_conservative":conservative_month_end(cutoff),
            "target_first_vintage_month":str(first_month[qq]),"y_first":float(first[qq]),
            "replayed_elastic_net":pa,"archived_elastic_net":anchor,"absolute_replay_error":abs(pa-anchor),
            "rerun_timesfm_first_history":b,"replayed_equal_mean":(pa+b)/2,
            "n_training_rows":len(train),"lag_quarter":second.lag_quarter})
        before=after.copy()
        hybrids={}
        for name,frame in (("off_ip",IP),("off_cpi",CPI)):
            old,old_vintage=us_yoy_asof(frame,first_row.cutoff)
            new,new_vintage=us_yoy_asof(frame,cutoff)
            old_known=old.dropna()
            new_known=new.dropna()
            # Add newly observed reference months, retaining all old known estimates.
            newly_seen=new_known.index.difference(old_known.index)
            hybrid=old.reindex(old.index.union(newly_seen)).sort_index()
            hybrid.loc[newly_seen]=new_known.loc[newly_seen]
            months=pd.period_range(qq.asfreq("M","start"),periods=3,freq="M")
            before[name],oldref=us_aggregate(old,months)
            hybrids[name],hybridref=us_aggregate(hybrid,months)
            updated,newref=us_aggregate(new,months)
            if abs(updated-after[name])>1e-10:
                raise AssertionError("US replay of updated feature differs")
            check_not_late(old_vintage,cutoff,context="US prior vintage")
            check_not_late(new_vintage,cutoff,context="US current vintage")
            trace.append({"country":"US","quarter":str(qq),"feature":name,
                "counterfactual_prior_vintage_month":str(old_vintage),"updated_vintage_month":str(new_vintage),
                "updated_availability_date_upper_bound":conservative_month_end(new_vintage),
                "cutoff_month":str(cutoff),"prior_last_reference_month":str(oldref),
                "hybrid_last_reference_month":str(hybridref),"updated_last_reference_month":str(newref),
                "new_reference_month_count":len(newly_seen),"prior_feature":before[name],
                "new_observation_only_feature":hybrids[name],"updated_feature":after[name],
            })
        # The counterfactual freezes h, training labels, model, GDP lag and cutoff.
        pb=float(model.predict(pd.DataFrame([before])[US_FEATURES])[0])
        component_sum=0.0
        for name in ("off_ip","off_cpi"):
            mixed=before.copy();mixed[name]=after[name]
            full_effect=float(model.predict(pd.DataFrame([mixed])[US_FEATURES])[0])-pb
            fresh=before.copy();fresh[name]=hybrids[name]
            new_effect=float(model.predict(pd.DataFrame([fresh])[US_FEATURES])[0])-pb
            revision_effect=full_effect-new_effect
            component_sum+=full_effect
            impact.append({"country":"US","quarter":str(qq),"feature":name,
                "prior_vintage_month":str(first_row.cutoff),"updated_vintage_month":str(cutoff),
                "delta_forecast_new_observations":new_effect,
                "delta_forecast_revisions":revision_effect,
                "delta_forecast_total":full_effect})
        residual=abs((pa-pb)-component_sum)
        max_residual=max(max_residual,residual)
        if residual>1e-8:
            raise AssertionError(f"US component decomposition failed {qq}")
        events.append({"country":"US","quarter":str(qq),"prior_vintage_month":str(first_row.cutoff),
            "updated_vintage_month":str(cutoff),"target_first_vintage_month":str(first_month[qq]),
            "updated_availability_date_upper_bound":conservative_month_end(cutoff),
            "y_first":float(first[qq]),"pred_before_fixed_model":pb,"pred_after_fixed_model":pa,
            "delta_forecast":pa-pb,"delta_se":(pa-first[qq])**2-(pb-first[qq])**2,
            "fixed_timesfm_anchor":b,
            "mean_before_fixed_model":(pb+b)/2,"mean_after_fixed_model":(pa+b)/2,
            "delta_se_equal_mean":((pa+b)/2-first[qq])**2-((pb+b)/2-first[qq])**2,
            "sum_feature_impacts":component_sum,"decomposition_abs_error":residual,
        })
        print(f"US {qq}",flush=True)
    F=pd.DataFrame(forecasts);E=pd.DataFrame(events);I=pd.DataFrame(impact);T=pd.DataFrame(trace)
    assert len(F)==24 and len(E)==24 and len(I)==48 and len(T)==48
    rows.assign(cutoff_month=rows.cutoff.astype(str),
                off_ip_vintage=rows.off_ip_vintage.astype(str),
                off_cpi_vintage=rows.off_cpi_vintage.astype(str),
                off_ip_last_reference=rows.off_ip_last_reference.astype(str),
                off_cpi_last_reference=rows.off_cpi_last_reference.astype(str)).drop(
                    columns=["cutoff","off_ip_last_reference","off_cpi_last_reference"], errors="ignore"
                ).to_csv(out/"us_historical_information_set_rows.csv",index=False)
    F.to_csv(out/"us_replayed_forecasts.csv",index=False)
    E.to_csv(out/"us_monthly_vintage_events.csv",index=False)
    I.to_csv(out/"us_series_impacts.csv",index=False)
    T.to_csv(out/"us_vintage_trace.csv",index=False)
    return {"forecast_count":len(F),"quarter_count":24,"monthly_vintage_events":len(E),
        "time_precision":"month-end upper bound, not actual release day",
        "historical_rows_audited":len(rows),
        "used_late_values":0,"events_changing_forecast":int((E.delta_forecast.abs()>1e-10).sum()),
        "events_reducing_squared_error":int((E.delta_se< -1e-10).sum()),
        "events_increasing_squared_error":int((E.delta_se>1e-10).sum()),
        "equal_mean_events_reducing_squared_error":int((E.delta_se_equal_mean< -1e-10).sum()),
        "equal_mean_events_increasing_squared_error":int((E.delta_se_equal_mean>1e-10).sum()),
        "max_abs_replay_error":max_error,"max_abs_series_decomposition_error":max_residual,
        "rmse_replayed_24":float(np.sqrt(np.mean((F.replayed_elastic_net-F.y_first)**2))),
        "mean_event_delta_se":float(E.delta_se.mean()),
        "mean_abs_event_delta_forecast":float(E.delta_forecast.abs().mean()),
        "series":I.groupby("feature").agg(nonzero_effects=("delta_forecast_total",lambda x:int((x.abs()>1e-10).sum())),
            sum_abs_effect=("delta_forecast_total",lambda x:float(x.abs().sum())),
            sum_abs_new=("delta_forecast_new_observations",lambda x:float(x.abs().sum())),
            sum_abs_revisions=("delta_forecast_revisions",lambda x:float(x.abs().sum()))).reset_index().to_dict("records")}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo",type=Path,default=Path("repo/vn-rtnowcast-main"))
    parser.add_argument("--out",type=Path,default=Path("analysis_release_audit/results"))
    parser.add_argument("--download-us",action="store_true",help="Download missing Philadelphia Fed XLSX vintages")
    parser.add_argument("--rerun-timesfm",action="store_true",help="Rerun pinned TimesFM first-GDP-history anchors before audit")
    args=parser.parse_args()
    repo=args.repo.resolve();out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(repo))
    warnings.filterwarnings("ignore",category=RuntimeWarning)
    if args.download_us:
        download_us_if_missing(repo)
    if args.rerun_timesfm:
        for script in ("21_rerun_timesfm_first_release.py","24_us_independent_timesfm_fab.py"):
            subprocess.run([sys.executable,str(repo/"scripts"/script)],check=True)
    injection=detector_self_test()
    v=run_vn(repo,out)
    u=run_us(repo,out)
    inputs=["data/monthly_official.csv","data/monthly_official_source_first_candidate.csv",
            "data/gdp_quarterly.csv","results/vn_source_first_710_cell_ledger.csv",
            "results/vn_source_first_fab_93_by_info.csv",
            "results/us_vintage_original_fab_timesfm_detail.csv",
            "results/vn_timesfm_gdp_first_reestimated.csv",
            "external/philly/iptMvMd.xlsx","external/philly/pcpiMvMd.xlsx",
            "external/philly/routputMvQd.xlsx","external/philly/routput_first_second_third.xlsx",
            "vnrt/data.py","vnrt/models.py","vnrt/gates.py",
            "scripts/21_rerun_timesfm_first_release.py","scripts/24_us_independent_timesfm_fab.py"]
    import sklearn
    meta={"protocol":"Release-date information-set audit, version 1",
          "late_source_injection_rejected":injection,"Vietnam":v,"United_States":u,
          "timesfm_checkpoint_revision":"1d952420fba87f3c6dee4f240de0f1a0fbc790e3",
          "timesfm_rerun_in_this_command":args.rerun_timesfm,
          "inputs_sha256":{s:digest(repo/s) for s in inputs},
          "pipeline_sha256":digest(Path(__file__)),
          "environment":{"python":sys.version.split()[0],"pandas":pd.__version__,
                         "numpy":np.__version__,"scikit_learn":sklearn.__version__}}
    (out/"audit_summary.json").write_text(json.dumps(meta,indent=2,ensure_ascii=False),encoding="utf-8")
    print(json.dumps({"VN":v,"US":u},indent=2,ensure_ascii=False))


if __name__=="__main__":
    main()
