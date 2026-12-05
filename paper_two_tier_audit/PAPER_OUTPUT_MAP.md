# Paper output map

Paper: *Accuracy Cannot Certify Timing: A Two-Tier Audit for Temporal Leakage in Machine Learning on Official Statistics* (ICCS 2027 submission, version of 30 November 2026).

Run `python fetch_sources.py`, `python run_clean.py` and `python extras_v5/run_extras.py` first. Paths are relative to this folder. `expected/` and `extras_v5_results_V61/` hold frozen reference values and are used only for comparison.

| Paper item | Generated evidence |
|---|---|
| Table 1 | Literature synthesis; not generated from data. |
| Table 2, coverage before and after 18 source recoveries | `p1_p5_results/p5_amended_18_ledger.csv`, `p5_amended_18_protocol_summary.json` (540 → 558 populated cells, 152 unresolved); paragraph checks in `P5_18_confirmed_current_source.csv` and `documentation/P5_source_review_VI.md`. |
| Table 3, NSO reports available at each cutoff | `work_v47/analysis_release_audit/results/vn_publication_events.csv`, `p1_p5_results/p5_amended_18_vn_publication_events.csv`; dates from `p1_p5_results/P5_NSO_142_source_manifest_20261130.csv`. |
| Sect. 5.1, as-of assertions; Table 4, timing shortcuts on the amended ledger | `p1_p5_results/p5_amended_18_protocol_summary.json`, `p5_amended_18_protocol_forecasts.csv`, `p5_amended_18_late_slots.csv`; Proposition 1 terms in `extras_v5_results/p3_shortcut_impacts.log`. |
| Sect. 5.2 and Fig. 1, error budget | `p1_p5_results/p5_amended_18_sensitivity_map.csv` and `.png`; combination intervals in `extras_v5_results/combination_intervals.log`. |
| Sect. 5.3 and Fig. 2, injected leakage and Tier 1 | `extras_v5_results/two_tier_injection.csv`, `tier1_wilcoxon.csv`, `fig_two_tier.png`/`.pdf`. |
| Table 5, model families | `extras_v5_results/fam_ridge.csv`, `fam_random_forest.csv`, `fam_gradient_boosting.csv`, `family_summary.csv`. |
| US replay (Sects. 3, 5.3) | `extras_v5_results/us_two_tier.csv`; source-day audit in `work_v47/analysis_release_audit/extension_results/`. |
| Sect. 5.4 and Table 6, report-day replay and source-version sensitivity | `p1_p5_results/p5_amended_18_vn_publication_events.csv`, `p2_vn_quarter_signs.csv`, `p2_us_quarter_signs.csv`. |
| Sect. 5.5 and Table 7, matched RMSE on archived and amended ledgers | `p1_p5_results/p5_amended_18_gate_summary.json`, `p5_amended_18_gate_forecasts.csv`. |
| Sect. 5.6 and Table 8, quarter-end protocol audit | `extras_v5_results/imf_timing.csv`, `imf_replay.csv`. |
| Sect. 6, forward-chaining tuning | `extras_v5_results/forward_cv_p5_amended_18_protocol_summary.json`, `forward_cv_compare.log`. |
| Earlier-version figures kept for reference | `extras_v5_results/fig_injection.png`, `fig_rmse_by_quarter.png`, `fig_alpha_sweep.png`. |
