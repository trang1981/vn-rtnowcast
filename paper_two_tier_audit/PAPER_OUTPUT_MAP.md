# Paper output map

Paper: *Accuracy Cannot Certify Timing: An Executable Point-in-Time Audit for Temporal Leakage in Machine Learning on Official Statistics* (ICCS 2027 submission, manuscript V6.20 of December 2026: Tables 1-3, Figs. 1-2, Algorithm 1).

Run `python fetch_sources.py`, `python run_clean.py` and `python extras_v5/run_extras.py` first. Paths are relative to this folder. Files under `extras_v5_results/` are created by `run_extras.py`; frozen copies of the main ones are in `extras_v5_results_V61/`, and `expected/` holds frozen reference values. Both are used only for comparison. File names containing "tier1" or "two_tier" refer to the horizon diagnostic and the injection experiment of the paper.

| Paper item | Generated evidence (frozen copy, if any) |
|---|---|
| Sect. 3.1 and Table 1 (top), coverage before and after 18 source recoveries | `p1_p5_results/p5_amended_18_ledger.csv`, `p5_amended_18_protocol_summary.json` (540 → 558 populated cells, 152 unresolved); paragraph checks in `P5_18_confirmed_current_source.csv` and `documentation/P5_source_review_VI.md` (`expected/p5_amended_18_protocol_summary.json`). |
| Table 1 (bottom), NSO reports available at each cutoff | `work_v47/analysis_release_audit/results/vn_publication_events.csv`, `p1_p5_results/p5_amended_18_vn_publication_events.csv`; dates from `p1_p5_results/P5_NSO_142_source_manifest_20261130.csv`. |
| Sect. 3.2, public-source recovery and verification | `p5_independent_nso_check.py` output (`expected/p5_public_source_second_pass_summary.json`). |
| Sect. 3.3, US day-stamped vintages | `work_v47/analysis_release_audit/external/us_daily/us_release_date_crosscheck.csv` (`expected/extension_summary.json`). |
| Sect. 4.1 and Algorithm 1, as-of construction | `run_p1_p5_v47.py` output (`expected/audit_summary.json`). |
| Sect. 5.1 and Table 2, timing shortcuts on the amended ledger | `p1_p5_results/p5_amended_18_protocol_summary.json`, `p5_amended_18_protocol_forecasts.csv`, `p5_amended_18_late_slots.csv` (`expected/p5_amended_18_protocol_summary.json`; US control in `expected/extension_summary.json`). |
| Sect. 5.2, Proposition 1 terms and Fig. 1, error budget | `extras_v5_results/p3_shortcut_impacts.log`; `p1_p5_results/p5_amended_18_sensitivity_map.csv` and `.png`; `extras_v5_results/combination_intervals.log` (`expected/p5_amended_18_protocol_summary.json`, `expected/p5_recovery_refit_summary.json`). |
| Sect. 5.3 and Fig. 2, injected leakage and horizon diagnostic | `extras_v5_results/two_tier_injection.csv`, `tier1_wilcoxon.csv`, `fig_two_tier.png`/`.pdf` (`extras_v5_results_V61/family_summary.csv`). |
| Table 3, model families | `extras_v5_results/fam_ridge.csv`, `fam_random_forest.csv`, `fam_gradient_boosting.csv`, `family_summary.csv` (`extras_v5_results_V61/`). |
| Table 3, row "EN refit" (Elastic Net refitted on leaky rows, ratio 0.754) | `extras_v5/leaky_refit.py` → `extras_v5_results/leaky_refit.csv`, `leaky_refit_preds.csv` (`extras_v5_results_V61/`). |
| Abstract, Sect. 5.3 and Sect. 8, evaluation window without 2020-2022 (month-end full dose 0.889-0.994; draws 0.84-1.07; quarter aggregation 5-13%; EN refit 0.835) | `extras_v5/window_sensitivity.py` → `extras_v5_results/window_sensitivity.csv`, built from the per-forecast predictions of the four families (`extras_v5_results_V61/injection_preds.csv.gz`, `window_sensitivity.csv`). |
| US replay (Sect. 5.3, last row of Table 3) | `extras_v5_results/us_two_tier.csv` (`extras_v5_results_V61/us_two_tier.csv`); source-day audit in `work_v47/analysis_release_audit/extension_results/`. |
| Sect. 5.4, report-day forecast updates | `p1_p5_results/p5_amended_18_vn_publication_events.csv`, `p2_vn_quarter_signs.csv`, `p2_us_quarter_signs.csv` (`expected/p5_amended_18_protocol_summary.json`, `expected/p1_p5_summary.json`). |
| Sect. 5.5, model choice and disagreement gates | `p1_p5_results/p5_amended_18_gate_summary.json`, `p5_amended_18_gate_forecasts.csv` (`expected/p5_amended_18_gate_summary.json`). |
| Sect. 5.6, audit of a published quarter-end assumption | `extras_v5_results/imf_timing.csv`, `imf_replay.csv` (`extras_v5_results_V61/imf_timing.csv`, `imf_replay.csv`). |
| Sect. 6, forward-chaining tuning | `extras_v5_results/forward_cv_p5_amended_18_protocol_summary.json`, `forward_cv_compare.log`. |
| Earlier-version figures kept for reference | `extras_v5_results/fig_injection.png`, `fig_rmse_by_quarter.png`, `fig_alpha_sweep.png`. |
