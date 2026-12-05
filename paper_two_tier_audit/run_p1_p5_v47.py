"""Supplementary P1--P5 analysis for the V4.7 release-date audit.

Run from the directory containing ``work_v47`` (the verified V4.6 source archive)
and ``sources/V4.7_matched_forecasts.csv``.  Only P5 internal screening is possible
without the original 142 NSO report bodies; the script never calls that verified.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest


BASE = Path("work_v47")
OUT = Path("p1_p5_results")
OUT.mkdir(exist_ok=True)
EVAL = pd.read_csv("sources/V4.7_matched_forecasts.csv")
REPLAY = pd.read_csv(BASE / "analysis_release_audit/results/vn_replayed_forecasts.csv")
GDP = pd.read_csv(BASE / "repo/vn-rtnowcast-main/data/gdp_quarterly.csv")
VN_EVENTS = pd.read_csv(BASE / "analysis_release_audit/results/vn_publication_events.csv")
US_EVENTS = pd.read_csv(BASE / "analysis_release_audit/extension_results/us_daily_publication_events.csv")
LEDGER = pd.read_csv(BASE / "repo/vn-rtnowcast-main/results/vn_source_first_710_cell_ledger.csv")
CANDIDATE = pd.read_csv(BASE / "repo/vn-rtnowcast-main/data/nso_first_release_candidates_2015_2026.csv")
PANEL = pd.read_csv(BASE / "repo/vn-rtnowcast-main/data/monthly_official_source_first_candidate.csv")
ARCHIVE = pd.read_csv(BASE / "repo/vn-rtnowcast-main/results/nso_archive_index.csv")


def rmse(p: np.ndarray | pd.Series, y: np.ndarray | pd.Series) -> float:
    return float(np.sqrt(np.mean((np.asarray(p, float) - np.asarray(y, float)) ** 2)))


def bootstrap_ratio_by_quarter(frame: pd.DataFrame, model: str, baseline: str,
                               B: int = 5000, seed: int = 35) -> tuple[float, float]:
    """Circular stationary blocks, retaining all three within-quarter horizons."""
    a = frame.sort_values(["quarter", "h"])
    err = (a[model].to_numpy(float) - a.y_first.to_numpy(float)).reshape(-1, 3)
    ref = (a[baseline].to_numpy(float) - a.y_first.to_numpy(float)).reshape(-1, 3)
    n = len(err); rng = np.random.default_rng(seed); samples = np.empty(B)
    for b in range(B):
        ix = []
        while len(ix) < n:
            start = int(rng.integers(n)); run = int(rng.geometric(1/3))
            ix.extend((start + j) % n for j in range(min(run, n-len(ix))))
        ix = ix[:n]
        samples[b] = np.sqrt(np.mean(err[ix] ** 2) / np.mean(ref[ix] ** 2))
    return tuple(float(x) for x in np.quantile(samples, [.05, .95]))


def match_check() -> pd.DataFrame:
    assert len(EVAL) == 93 and len(REPLAY) == 93
    joined = EVAL.merge(REPLAY, on=["quarter", "h", "cutoff_date", "y_first"], validate="one_to_one")
    assert len(joined) == 93
    assert np.allclose(joined.release_aware, joined.replayed_elastic_net, atol=1e-9, rtol=0)
    return joined.sort_values(["quarter", "h"]).reset_index(drop=True)


F = match_check()


def p1_baselines() -> dict:
    """OLS AR(1) on consecutively observed first GDP labels, recursive if two steps ahead.

    The reference data start at 2014Q1.  A training pair is included only if
    both first-release labels are public by the forecast cutoff.  The
    random-walk forecast repeats the last publicly released GDP growth rate.
    """
    g = GDP.dropna(subset=["gdp_yoy_first", "first_release_date"]).copy()
    g["period"] = pd.PeriodIndex(g.quarter, freq="Q")
    g["first_release_date"] = pd.to_datetime(g.first_release_date)
    assert g.period.is_unique and g.period.min() <= pd.Period("2014Q1")
    g = g.set_index("period").sort_index()
    out = []
    for r in F.itertuples(index=False):
        cutoff = pd.Timestamp(r.cutoff_date)
        target = pd.Period(r.quarter, freq="Q")
        known = g[(g.index < target) & (g.first_release_date <= cutoff)]
        lagq = known.index.max()
        assert pd.notna(lagq)
        known_set = set(known.index)
        pairs = [(float(known.loc[q - 1, "gdp_yoy_first"]), float(known.loc[q, "gdp_yoy_first"]))
                 for q in known.index if q - 1 in known_set]
        assert len(pairs) >= 12
        x = np.array([a for a, _ in pairs]); y = np.array([b for _, b in pairs])
        coef = np.linalg.lstsq(np.column_stack([np.ones(len(x)), x]), y, rcond=None)[0]
        steps = int(target.ordinal - lagq.ordinal)
        assert 1 <= steps <= 2
        walk = float(known.loc[lagq, "gdp_yoy_first"])
        ar = walk
        for _ in range(steps):
            ar = float(coef[0] + coef[1] * ar)
        out.append({"quarter": r.quarter, "h": r.h, "cutoff_date": r.cutoff_date,
                    "y_first": r.y_first, "last_released_quarter": str(lagq),
                    "steps_ahead": steps, "n_ar_pairs": len(pairs),
                    "ar1_ols": ar, "random_walk": walk,
                    "elastic_net": r.release_aware, "timesfm_2_5_replay": r.rerun_timesfm_first_history,
                    "equal_mean_replay": r.replayed_equal_mean})
    table = pd.DataFrame(out)
    table.to_csv(OUT / "p1_baseline_93_forecasts.csv", index=False)
    scores = {c: rmse(table[c], table.y_first) for c in
              ["ar1_ols", "random_walk", "elastic_net", "timesfm_2_5_replay", "equal_mean_replay"]}
    return {"rmse": scores, "mean_improvement_vs_ar1_percent":
            100 * (1 - scores["equal_mean_replay"] / scores["ar1_ols"]),
            "mean_vs_ar1_rmse_ratio_ci90_descriptive":
            bootstrap_ratio_by_quarter(table, "equal_mean_replay", "ar1_ols"),
            "n_two_step_forecasts": int((table.steps_ahead == 2).sum())}


def p2_event_signs(frame: pd.DataFrame, *, eligible: bool) -> dict:
    if eligible:
        frame = frame[frame.eligible_before_target_release.astype(str).str.lower().eq("true")].copy()
    frame = frame.copy()
    assert frame.delta_se.notna().all()
    tol = 1e-10
    changed = frame[np.abs(frame.delta_forecast) > tol]
    signs = changed[np.abs(changed.delta_se) > tol]
    assert len(changed) == len(signs), "A prediction changed but SE was numerically tied"
    k = int((signs.delta_se < 0).sum()); n = len(signs)
    per_q = frame.groupby("quarter", sort=True).delta_se.sum().reset_index(name="sum_delta_se")
    per_q["sign"] = np.where(per_q.sum_delta_se < -tol, "lower",
                             np.where(per_q.sum_delta_se > tol, "higher", "tie"))
    nq = int((per_q.sign != "tie").sum()); kq = int((per_q.sign == "lower").sum())
    return {"n_events": len(frame), "n_changed": len(changed), "lower": k,
            "higher": n - k, "unchanged": len(frame) - len(changed),
            "event_two_sided_p_naive": binomtest(k, n).pvalue,
            "n_quarters": len(per_q), "quarter_lower": kq,
            "quarter_higher": nq-kq, "quarter_tie": len(per_q)-nq,
            "quarter_two_sided_p_descriptive": binomtest(kq, nq).pvalue if nq else None,
            "per_quarter": per_q}


def p2_sign_tests() -> dict:
    vn = p2_event_signs(VN_EVENTS, eligible=True)
    us = p2_event_signs(US_EVENTS, eligible=False)
    vn["per_quarter"].to_csv(OUT / "p2_vn_quarter_signs.csv", index=False)
    us["per_quarter"].to_csv(OUT / "p2_us_quarter_signs.csv", index=False)
    out = {k: {key: val for key, val in v.items() if key != "per_quarter"}
           for k, v in [("Vietnam", vn), ("United_States", us)]}
    for label, frame, eligible in [("Vietnam", VN_EVENTS, True), ("United_States", US_EVENTS, False)]:
        reduced = frame[~frame.quarter.str[:4].isin(["2020", "2021"])]
        out[label]["excluding_2020_2021"] = {k: v for k, v in
            p2_event_signs(reduced, eligible=eligible).items() if k != "per_quarter"}
    return out


def p3_forecast_impact() -> dict:
    result = {}
    rv = rmse(F.release_aware, F.y_first)
    for name in ["first_vintage_reference_end", "frozen_fixed_lag"]:
        d = (F[name] - F.release_aware).to_numpy(float)
        e = (F.y_first - F.release_aware).to_numpy(float)
        affected = np.abs(d) > 1e-10
        arr = np.abs(d[affected]); idx = int(np.argmax(np.abs(d)))
        mean_d2 = float(np.mean(d[affected] ** 2))
        mean_ed = float(np.mean(e[affected] * d[affected]))
        rho = float(np.sqrt(mean_d2) / rv)
        kappa = float(np.sqrt(np.mean(e[affected] ** 2)) / rv)
        pi = float(np.mean(affected))
        lhs = rmse(F[name], F.y_first) ** 2 / rv ** 2 - 1
        rhs = pi * (mean_d2 - 2 * mean_ed) / rv ** 2
        assert np.isclose(lhs, rhs, atol=1e-12)
        result[name] = {"n_forecasts_with_changed_prediction": int(affected.sum()),
            "share_changed": pi, "median_absolute_delta_pp_among_changed": float(np.median(arr)),
            "max_absolute_delta_pp": float(abs(d[idx])),
            "max_absolute_delta_quarter": str(F.loc[idx, "quarter"]),
            "max_absolute_delta_h": int(F.loc[idx, "h"]),
            "changed_more_than_half_pp": int(np.sum(arr > 0.5)),
            "sign_flip_across_zero": int(np.sum(np.sign(F.loc[affected, name]) != np.sign(F.loc[affected, "release_aware"]))),
            "rho": rho, "kappa": kappa, "pi_rho_squared": pi * rho**2,
            "minus_two_pi_mean_ed_over_MSE": -2 * pi * mean_ed / rv**2,
            "relative_MSE_change": lhs,
            "cauchy_bound": pi * (rho**2 + 2*kappa*rho)}
        F[f"delta_{name}"] = d
        F[f"delta_se_{name}"] = d**2 - 2*e*d
    F[["quarter", "h", "cutoff_date", "y_first", "release_aware",
       "first_vintage_reference_end", "frozen_fixed_lag",
       "delta_first_vintage_reference_end", "delta_frozen_fixed_lag",
       "delta_se_first_vintage_reference_end", "delta_se_frozen_fixed_lag"]].to_csv(
           OUT / "p3_shortcut_forecast_impacts.csv", index=False)
    return result


def stationary_ci_ratio(model: str, B: int = 5000, seed: int = 35) -> tuple[float, float]:
    return bootstrap_ratio_by_quarter(F, model, "release_aware", B=B, seed=seed)


def p4_sensitivity_map() -> dict:
    F["timesfm_2_5_replay"] = F.rerun_timesfm_first_history
    F["equal_mean_replay"] = F.replayed_equal_mean
    names = {
        "first_vintage_reference_end": "First value dated at month end",
        "frozen_fixed_lag": "Presample fixed lag",
        "exclude_sparse_series": "CPI + retail, refit",
        "trailing_three_observed_median": "Trailing median, refit",
        "timesfm_2_5_replay": "TimesFM 2.5 replay",
        "equal_mean_replay": "Equal mean (EN + TimesFM)",
    }
    base = rmse(F.release_aware, F.y_first)
    data = []
    for k, label in names.items():
        ratio = rmse(F[k], F.y_first) / base
        low, high = stationary_ci_ratio(k)
        data.append({"contrast": k, "label": label, "rmse": rmse(F[k], F.y_first),
                     "ratio_vs_valid_elastic_net": ratio,
                     "ci90_low": low, "ci90_high": high,
                     "different_model_or_fit": k not in ["first_vintage_reference_end", "frozen_fixed_lag"]})
    table = pd.DataFrame(data)
    table.to_csv(OUT / "p4_nonadditive_sensitivity_map.csv", index=False)
    fig, ax = plt.subplots(figsize=(8.1, 4.0))
    y = np.arange(len(table))
    x = table.ratio_vs_valid_elastic_net.to_numpy()
    ax.errorbar(x, y, xerr=np.vstack([x-table.ci90_low, table.ci90_high-x]), fmt="o", color="#19324f",
                ecolor="#6586a0", capsize=3, linewidth=1.5)
    ax.axvline(1, color="#777", linestyle="--", linewidth=1)
    ax.set_yticks(y, table.label)
    ax.invert_yaxis()
    ax.set_xlabel("RMSE ratio vs release-aware Elastic Net (90% quarter-block interval)")
    ax.set_title("Non-additive sensitivity contrasts on 93 matched predictions")
    ax.grid(axis="x", alpha=.15)
    fig.tight_layout()
    fig.savefig(OUT / "p4_sensitivity_map.png", dpi=220)
    fig.savefig(OUT / "p4_sensitivity_map.pdf")
    plt.close(fig)
    return {"baseline_rmse": base, "rows": data}


def p5_internal_screen() -> dict:
    """Internal consistency and exception queue only; no original-page verification."""
    assert len(LEDGER) == len(CANDIDATE) == 710
    keys = ["reference_month", "series"]
    assert not LEDGER.duplicated(keys).any() and not CANDIDATE.duplicated(keys).any()
    cross = LEDGER.merge(CANDIDATE, on=keys, how="outer", validate="one_to_one", suffixes=("_ledger", "_candidate"))
    assert len(cross) == 710
    cross["candidate_delta"] = (cross.value_first - cross.first_value_candidate).abs()
    value_mismatch = cross[cross.candidate_delta > .05]
    mask_mismatch = cross[cross.value_first.isna() != cross.first_value_candidate.isna()]
    date_mismatch = cross[cross.release_date != cross.issue_date]
    url_mismatch = cross[cross.report_url_ledger != cross.report_url_candidate]
    mapping = {"iip_yoy_first": "iip_yoy_nso_first", "retail_yoy_first": "retail_yoy_nso_first",
               "exports_yoy_first": "exports_yoy", "imports_yoy_first": "imports_yoy", "cpi_yoy_first": "cpi_yoy"}
    long = PANEL.melt(id_vars=["month", "nso_report_release_date"], var_name="column", value_name="panel_value")
    long["series"] = long.column.map({v:k for k,v in mapping.items()})
    long = long.rename(columns={"month":"reference_month"})
    assert long.series.notna().all()
    z = LEDGER.merge(long, on=keys, validate="one_to_one")
    panel_mismatch = z[(z.value_first - z.panel_value).abs() > .05]
    panel_mask = z[z.value_first.isna() != z.panel_value.isna()]
    panel_date = z[z.release_date != z.nso_report_release_date]
    assert len(z) == 710
    assert LEDGER.report_url.notna().all() and LEDGER.release_date.notna().all()
    assert LEDGER.reference_month.nunique() == 142 and LEDGER.report_url.nunique() == 142
    # A genuine independent extraction requires original report bodies.  Flag
    # anomalies here, but do not silently turn a latest/model value into truth.
    flags = []
    for r in LEDGER.itertuples(index=False):
        reasons = []
        if pd.isna(r.value_first): reasons.append("unresolved")
        if pd.notna(r.value_first) and pd.notna(r.original_model_value) and abs(r.value_first-r.original_model_value)>3:
            reasons.append("difference_from_original_model_value_gt_3pp_not_ground_truth")
        if reasons:
            flags.append({"reference_month": r.reference_month, "series": r.series,
                          "release_date": r.release_date, "value_first": r.value_first,
                          "report_url": r.report_url, "flags": ";".join(reasons)})
    # Exploratory jump screen, excluding January and February, with robust
    # thresholds defined by the supplied plan.  It does not imply an error.
    for ser, group in LEDGER.groupby("series"):
        g = group.copy().sort_values("reference_month")
        g["period"] = pd.PeriodIndex(g.reference_month, freq="M")
        g["d"] = g.value_first.diff()
        contiguous = g.period.astype("int64").diff().eq(1)
        diffs = g.loc[contiguous & g.d.notna(), "d"]
        med = diffs.median()
        mad = (diffs-med).abs().median()
        if not mad or pd.isna(mad): continue
        for row in g.loc[contiguous & g.d.notna()].itertuples(index=False):
            if row.period.month in (1,2): continue
            if abs(row.d-med) > 4*mad:
                flags.append({"reference_month": row.reference_month, "series": ser,
                              "release_date": row.release_date, "value_first": row.value_first,
                              "report_url": row.report_url, "flags": "month_jump_gt_4_MAD_review_only"})
    queue = pd.DataFrame(flags)
    if len(queue):
        queue = queue.groupby(["reference_month", "series", "release_date", "report_url"], dropna=False).agg(
            value_first=("value_first", "first"), flags=("flags", lambda x:";".join(sorted(set(";".join(x).split(";")))))).reset_index()
    queue.to_csv(OUT / "p5_exception_queue_UNVERIFIED.csv", index=False)
    counts = LEDGER.status.value_counts().to_dict()
    return {"ledger_cells": len(LEDGER), "report_urls": LEDGER.report_url.nunique(),
            "archive_index_rows": len(ARCHIVE), "status_counts": counts,
            "candidate_value_mismatch_gt_0_05": len(value_mismatch),
            "candidate_missingness_mismatch": len(mask_mismatch),
            "candidate_release_date_mismatch": len(date_mismatch),
            "candidate_report_url_mismatch": len(url_mismatch),
            "panel_value_mismatch_gt_0_05": len(panel_mismatch),
            "panel_missingness_mismatch": len(panel_mask),
            "panel_release_date_mismatch": len(panel_date),
            "exception_cells": len(queue),
            "exception_unresolved": int(queue["flags"].str.contains("unresolved").sum()),
            "exception_model_difference": int(queue["flags"].str.contains("difference_from_original_model_value").sum()),
            "exception_jump": int(queue["flags"].str.contains("month_jump").sum()),
            "independent_source_verification_completed": False,
            "reason": "The supplied archive does not include the original 142 HTML/PDF report bodies; candidate, panel and ledger derive from the same extraction."}


def main() -> None:
    results = {"P1": p1_baselines(), "P2": p2_sign_tests(),
               "P3": p3_forecast_impact(), "P4": p4_sensitivity_map(),
               "P5": p5_internal_screen()}
    (OUT / "p1_p5_summary.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: ({"P4_rows":len(v["rows"])} if k=="P4" else v) for k,v in results.items()},
                     indent=2, ensure_ascii=False)[:10000])


if __name__ == "__main__":
    main()
