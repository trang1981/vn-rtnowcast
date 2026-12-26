# Paper output map

Paper: *Accuracy Cannot Certify Timing: An Executable Point-in-Time Audit for Temporal Leakage in Machine Learning on Official Statistics* (submitted to ICCS 2027): Tables 1-3, Figs. 1-2, Algorithm 1.

Run `python fetch_sources.py`, `python run_clean.py` and `python experiments/run_extras.py` first. Paths are relative to this folder. Files under `experiments_results/` are created by `run_extras.py`; frozen copies of the main ones are in `expected_experiments/`, and `expected/` holds frozen reference values. Both are used only for comparison.

| Paper item | Generated evidence (frozen copy, if any) |
|---|---|
| Sect. 3.1 and Table 1 (top), coverage before and after 18 source recoveries | `results/recovered_ledger_ledger.csv`, `recovered_ledger_protocol_summary.json` (540 → 558 populated cells, 152 unresolved); paragraph checks in `recovered_18_confirmed_current_source.csv` and `documentation/source_review_VI.md` (`expected/recovered_ledger_protocol_summary.json`). |
| Table 1 (bottom), NSO reports available at each cutoff | `core/release_audit/results/vn_publication_events.csv`, `results/recovered_ledger_vn_publication_events.csv`; dates from `results/NSO_142_source_manifest_20261130.csv`. |
| Sect. 3.2, public-source recovery and verification | `independent_nso_check.py` output (`expected/public_source_second_pass_summary.json`). |
| Sect. 3.3, US day-stamped vintages | `core/release_audit/external/us_daily/us_release_date_crosscheck.csv` (`expected/extension_summary.json`). |
| Sect. 4.1 and Algorithm 1, as-of construction | `run_audit.py` output (`expected/audit_summary.json`). |
| Sect. 5.1 and Table 2, timing shortcuts on the recovered ledger | `results/recovered_ledger_protocol_summary.json`, `recovered_ledger_protocol_forecasts.csv`, `recovered_ledger_late_slots.csv` (`expected/recovered_ledger_protocol_summary.json`; US control in `expected/extension_summary.json`). |
| Sect. 5.2, Proposition 1 terms and Fig. 1, error budget | `experiments_results/shortcut_impacts.log`; `results/recovered_ledger_sensitivity_map.csv` and `.png`; `experiments_results/combination_intervals.log` (`expected/recovered_ledger_protocol_summary.json`, `expected/recovery_refit_summary.json`). |
| Sect. 5.3 and Fig. 2, injected leakage and horizon diagnostic | `experiments_results/leakage_injection.csv`, `horizon_wilcoxon.csv`, `fig_injection.png`/`.pdf` (`expected_experiments/family_summary.csv`). |
| Table 3, model families | `experiments_results/fam_ridge.csv`, `fam_random_forest.csv`, `fam_gradient_boosting.csv`, `family_summary.csv` (`expected_experiments/`). |
| Table 3, row "EN refit" (Elastic Net refitted on leaky rows, ratio 0.754) | `experiments/leaky_refit.py` → `experiments_results/leaky_refit.csv`, `leaky_refit_preds.csv` (`expected_experiments/`). |
| Abstract, Sect. 5.3 and Sect. 8, evaluation window without 2020-2022 (month-end full dose 0.889-0.994; draws 0.84-1.07; quarter aggregation 5-13%; EN refit 0.835) | `experiments/window_sensitivity.py` → `experiments_results/window_sensitivity.csv`, built from the per-forecast predictions of the four families (`expected_experiments/injection_preds.csv.gz`, `window_sensitivity.csv`). |
| US replay (Sect. 5.3, last row of Table 3) | `experiments_results/us_injection.csv` (`expected_experiments/us_injection.csv`); source-day audit in `core/release_audit/extension_results/`. |
| Sect. 5.4, report-day forecast updates | `results/recovered_ledger_vn_publication_events.csv`, `p2_vn_quarter_signs.csv`, `p2_us_quarter_signs.csv` (`expected/recovered_ledger_protocol_summary.json`, `expected/protocol_summary.json`). |
| Sect. 5.5, model choice and disagreement gates | `results/recovered_ledger_gate_summary.json`, `recovered_ledger_gate_forecasts.csv` (`expected/recovered_ledger_gate_summary.json`). |
| Sect. 5.6, audit of a published quarter-end assumption | `experiments_results/imf_timing.csv`, `imf_replay.csv` (`expected_experiments/imf_timing.csv`, `imf_replay.csv`). |
| Sect. 6, forward-chaining tuning | `experiments_results/forward_cv_recovered_ledger_protocol_summary.json`, `forward_cv_compare.log`. |
| Additional figures (not in the paper) | `experiments_results/fig_rmse_by_quarter.png`, `fig_alpha_sweep.png`. |
