"""Compare publication-time audit with two common timing shortcuts.

Run from the archive root::

    python analysis_release_audit/protocol_comparators_missingness.py \
        --repo repo/vn-rtnowcast-main

The output is a *diagnostic* experiment, not a newly optimized GDP model.
Every timing comparison keeps the correctly trained Elastic Net fixed.  The
``first_vintage_reference_end`` shortcut has the correct first-published value
but incorrectly assumes it was known at the end of its reference month.  The
``frozen_fixed_lag`` shortcut dates all reports using the median release lag
from 2015--2018, before the 2019--2026 evaluation period.  The independent
source ledger supplies the actual dates for auditing both shortcuts.

Missingness experiments change only the documented treatment of unresolved
Vietnamese indicator cells and refit on the same expanding GDP history.  They
are sensitivity scenarios; synthesized values are never described as NSO data.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from release_audit import VN_FEATURES, VN_SERIES, load_vn, vn_asof_row
from complete_missing_checks import paired_quarter_bootstrap, rmse


def presample_lag_days(release: pd.Series) -> int:
    """Freeze a calendar rule using 2015--2018 only, with no test outcomes."""
    prior = release.loc[pd.period_range("2015-01", "2018-12", freq="M")]
    if len(prior) != 48 or prior.isna().any():
        raise AssertionError("Incomplete presample dates for the fixed-lag rule")
    month_ends = pd.DatetimeIndex(
        [p.to_timestamp(how="end").normalize() for p in prior.index]
    )
    lag = (pd.DatetimeIndex(prior) - month_ends).days
    return int(np.median(lag))


def pseudo_calendar(months: pd.PeriodIndex, days: int) -> pd.Series:
    return pd.Series(
        {m: m.to_timestamp(how="end").normalize() + pd.Timedelta(days=days)
         for m in months}
    )


def make_trailing_median_scenario(monthly: pd.DataFrame, release: pd.Series,
                                  ledger: pd.DataFrame):
    """Replace unresolved cells using up to three *already published* observations.

    This is an explicitly hypothetical alternative to the primary carry-forward
    policy.  The imputed cell first enters the feature matrix on its report date;
    it is never represented as a newly observed NSO number in the source ledger.
    """
    variant = monthly.copy()
    changed = []
    unresolved = ledger[ledger.value_first.isna()]
    for series, (feature, column) in VN_SERIES.items():
        observed = monthly[column]
        for month_str in unresolved.loc[unresolved.series == series, "reference_month"]:
            month = pd.Period(month_str, "M")
            if pd.notna(observed.loc[month]):
                raise AssertionError("Unresolved ledger cell is observed in source matrix")
            history = observed.loc[observed.index < month].dropna()
            history = history.loc[[m for m in history.index if release.get(m, pd.NaT) <= release[month]]]
            if not history.empty:
                variant.loc[month, column] = float(history.tail(3).median())
                changed.append({"reference_month": str(month), "series": series,
                                "hypothetical_value": float(variant.loc[month, column]),
                                "information_cutoff": release[month].date().isoformat()})
    return variant, pd.DataFrame(changed)


def run(repo: Path, out: Path) -> dict:
    from vnrt.data import nowcast_date, quarter_rows
    from vnrt.models import design, elastic_net

    out.mkdir(parents=True, exist_ok=True)
    monthly, _source, y, gdp_release, real_dates, ledger = load_vn(repo)
    lag_days = presample_lag_days(real_dates)
    shortcuts = {
        "first_vintage_reference_end": pseudo_calendar(monthly.index, 0),
        "frozen_fixed_lag": pseudo_calendar(monthly.index, lag_days),
    }
    trailing, synthetic = make_trailing_median_scenario(monthly, real_dates, ledger)
    synthetic.to_csv(out / "vn_hypothetical_missing_cells.csv", index=False)
    reference = pd.read_csv(out.parent / "extension_results/vn_timing_blind_forecasts.csv")
    reference = reference.set_index(["quarter", "h"])
    audit_trace = pd.read_csv(out.parent / "results/vn_information_set_trace.csv")
    at_risk = set(map(tuple, audit_trace.loc[
        audit_trace.candidate_missing_in_report, ["quarter", "h"]
    ].drop_duplicates().to_numpy()))

    forecast_rows, late_rows, missing_rows, training_late = [], [], [], []
    feature_drop = ["y_lag1", "h", "off_cpi", "off_retail"]
    for q in pd.period_range("2019Q1", "2026Q3", freq="Q"):
        X, train, test = design(q, monthly, y, real_dates, gdp_release)
        model = elastic_net().fit(train[VN_FEATURES], train.y)
        drop_model = elastic_net().fit(train[feature_drop], train.y)
        _, median_train, median_test = design(q, trailing, y, real_dates, gdp_release)
        median_model = elastic_net().fit(median_train[VN_FEATURES], median_train.y)
        alternative_test = {
            name: quarter_rows(X, y, [q], dates, gdp_release)
            for name, dates in shortcuts.items()
        }
        for h in (1, 2, 3):
            day = nowcast_date(q, h, gdp_release)
            index = (str(q), h)
            valid_row, valid_cells = vn_asof_row(q, h, day, X, y, real_dates, gdp_release, trace=True)
            valid = float(model.predict(pd.DataFrame([valid_row])[VN_FEATURES])[0])
            if not np.isclose(valid, reference.loc[index, "release_aware"], atol=1e-8, rtol=0):
                raise AssertionError(f"Primary forecast changed: {index}")
            row = {"quarter": str(q), "h": h, "cutoff_date": day.date().isoformat(),
                   "y_first": float(y[q]), "release_aware": valid,
                   "at_risk_unresolved_published_cell": index in at_risk}
            for name, dates in shortcuts.items():
                other, cells = vn_asof_row(q, h, day, X, y, dates, gdp_release, trace=True)
                expected = alternative_test[name].loc[alternative_test[name].h == h, VN_FEATURES].iloc[0]
                if not all(np.isclose(other[f], expected[f], atol=1e-11, equal_nan=True)
                           for f in VN_FEATURES):
                    raise AssertionError(f"Shortcut matrix mismatch: {name} {index}")
                row[name] = float(model.predict(pd.DataFrame([other])[VN_FEATURES])[0])
                if name == "first_vintage_reference_end" and not np.isclose(
                    row[name], reference.loc[index, "blind_fixed_model"], atol=1e-8, rtol=0
                ):
                    raise AssertionError(f"First-vintage shortcut differs from frozen V4.6 control: {index}")
                for gold, used in zip(valid_cells, cells, strict=True):
                    source = used["source_reference_month"]
                    if not source:
                        continue
                    actual = real_dates[pd.Period(source, "M")]
                    pseudo = dates[pd.Period(source, "M")]
                    if pseudo > day:
                        raise AssertionError("Shortcut used a value after its own pseudo date")
                    if actual > day:
                        late_rows.append({"rule": name, "quarter": str(q), "h": h,
                            "cutoff_date": day.date().isoformat(), "feature": used["feature"],
                            "quarter_month_slot": used["quarter_month_slot"],
                            "source_reference_month": source,
                            "pseudo_availability_date": pseudo.date().isoformat(),
                            "actual_report_date": actual.date().isoformat(),
                            "source_status": ledger.loc[
                                (ledger.reference_month == source) &
                                (ledger.series == next(k for k,v in VN_SERIES.items() if v[0] == used["feature"])),
                                "status"].iloc[0]})
                    gold_source = gold["source_reference_month"]
                    if gold_source and pd.Period(source, "M") < pd.Period(gold_source, "M"):
                        missing_rows.append({"rule": name, "quarter": str(q), "h": h,
                            "feature": used["feature"], "quarter_month_slot": used["quarter_month_slot"],
                            "source_reference_month": source, "available_source_skipped": gold_source})

            row["exclude_sparse_series"] = float(drop_model.predict(test.loc[test.h == h, feature_drop])[0])
            row["trailing_three_observed_median"] = float(
                median_model.predict(median_test.loc[median_test.h == h, VN_FEATURES])[0])
            forecast_rows.append(row)
        print("Timing and missingness", q, flush=True)

    # The final expanding-window fit contains each distinct historical training
    # row once.  Audit those rows at their *own* original forecast cutoff.
    for historical in train.itertuples(index=False):
        day = nowcast_date(historical.quarter, historical.h, gdp_release)
        for name, dates in shortcuts.items():
            _row, cells = vn_asof_row(historical.quarter, historical.h, day, X, y,
                                      dates, gdp_release, trace=True)
            for cell in cells:
                source = cell["source_reference_month"]
                if source and real_dates[pd.Period(source, "M")] > day:
                    training_late.append({"rule": name,
                        "quarter": str(historical.quarter), "h": historical.h,
                        "feature": cell["feature"], "quarter_month_slot": cell["quarter_month_slot"],
                        "source_reference_month": source,
                        "actual_report_date": real_dates[pd.Period(source, "M")].date().isoformat(),
                        "forecast_cutoff": day.date().isoformat()})

    F = pd.DataFrame(forecast_rows)
    L = pd.DataFrame(late_rows)
    W = pd.DataFrame(missing_rows, columns=[
        "rule", "quarter", "h", "feature", "quarter_month_slot",
        "source_reference_month", "available_source_skipped",
    ])
    H = pd.DataFrame(training_late)
    assert len(F) == 93
    assert len(L[L.rule == "first_vintage_reference_end"]) == 234
    assert len(H[H.rule == "first_vintage_reference_end"]) == 206
    assert len(synthetic) <= int(ledger.value_first.isna().sum())
    F.to_csv(out / "vn_protocol_and_missingness_forecasts.csv", index=False)
    L.to_csv(out / "vn_shortcut_late_source_slots.csv", index=False)
    W.to_csv(out / "vn_shortcut_available_source_skipped.csv", index=False)
    H.to_csv(out / "vn_shortcut_historical_training_late_slots.csv", index=False)

    report = {"scope": "Vietnam first-release GDP, 2019Q1--2026Q3, 93 quarter-horizon forecasts",
              "presample_fixed_lag_days_relative_to_reference_month_end": lag_days,
              "presample_calibration_months": 48,
              "unresolved_ledger_cells": int(ledger.value_first.isna().sum()),
              "hypothetically_filled_cells": len(synthetic),
              "unresolved_without_prior_observed_value": int(ledger.value_first.isna().sum()) - len(synthetic),
              "at_risk_forecasts_with_unresolved_published_cells": len(at_risk),
              "valid_rule": {"late_source_slots": 0, "rmse": rmse(F.release_aware, F.y_first)},
              "timing_shortcuts": {}, "missingness_sensitivity": {}}
    for name in shortcuts:
        bad = L[L.rule == name]
        report["timing_shortcuts"][name] = {
            "late_feature_slots_missed_by_pseudo_date_check": len(bad),
            "affected_forecasts": len(bad[["quarter", "h"]].drop_duplicates()),
            "historical_training_late_slots": int((H.rule == name).sum()),
            "high_coverage_cpi_retail_late_slots": int(bad.feature.isin(["off_cpi", "off_retail"]).sum()),
            "available_source_slots_skipped": int((W.rule == name).sum()) if not W.empty else 0,
            "forecast_changed": int((np.abs(F[name]-F.release_aware) > 1e-10).sum()),
            "rmse_fixed_valid_model": rmse(F[name], F.y_first),
            "rmse_ratio_ci90_descriptive": paired_quarter_bootstrap(F, name)}
    for name in ("exclude_sparse_series", "trailing_three_observed_median"):
        at = F[F.at_risk_unresolved_published_cell]
        clean = F[~F.at_risk_unresolved_published_cell]
        report["missingness_sensitivity"][name] = {
            "rmse": rmse(F[name], F.y_first),
            "rmse_ratio_ci90_descriptive": paired_quarter_bootstrap(F, name),
            "rmse_on_at_risk_forecasts": rmse(at[name], at.y_first) if len(at) else None,
            "rmse_primary_on_at_risk_forecasts": rmse(at.release_aware, at.y_first) if len(at) else None,
            "rmse_on_other_forecasts": rmse(clean[name], clean.y_first) if len(clean) else None,
            "n_prediction_changes": int((np.abs(F[name]-F.release_aware) > 1e-10).sum())}
    (out / "protocol_comparators_missingness_summary.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, default=Path("repo/vn-rtnowcast-main"))
    p.add_argument("--out", type=Path, default=Path("analysis_release_audit/comparator_results"))
    args = p.parse_args()
    sys.path.insert(0, str(args.repo.resolve()))
    print(json.dumps(run(args.repo, args.out), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
