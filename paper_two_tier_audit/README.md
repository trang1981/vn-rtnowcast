# Accuracy Cannot Certify Timing: replication package

Code, publication-date ledgers and results for the paper

> Thu Trang Tran, Xuan Hien Hoang, Thi Thu Trang Ngo, Ha Nam Nguyen. *Accuracy Cannot Certify Timing: An Executable Point-in-Time Audit for Temporal Leakage in Machine Learning on Official Statistics.* Submitted to ICCS 2027.

The package rebuilds the source-verified publication ledger for Vietnam (142 NSO monthly reports), the as-of assertion on every consumed value, the 18-value source recovery, the injected-leakage experiments in four model families, the secondary horizon diagnostic, the US ALFRED replay and the audit of a published quarter-end protocol, and checks the results against frozen reference values.

## Run

Python 3.12 (tested 3.12.14; also runs on 3.13) in a fresh virtual environment:

```bash
python -m venv .venv && . .venv/bin/activate
python -m pip install -r requirements-tested.txt
python fetch_sources.py          # needs internet: publisher pages are not redistributed (see below)
python run_clean.py              # ~2 min, prints "PASS V4.8" (internal check label) after 538 numerical checks
python extras_v5/run_extras.py   # ~20 min, injected leakage, model families, leaky refit, window sensitivity, US replay, quarter-end audit, forward-chaining (Figs. 1-2, Table 3, Sects. 5.3-5.6 and 6)
```

`colab_replication.ipynb` runs the same steps on Google Colab.

`run_clean.py` deletes and recreates only generated outputs inside this directory. `expected/` and `extras_v5_results_V61/` hold frozen reference results, used only for comparison after the computations.

## Third-party sources (not redistributed)

The following files belong to their publishers and are downloaded by `fetch_sources.py`:

| File(s) | Publisher |
|---|---|
| `work_v47/repo/vn-rtnowcast-main/external/nso/reports/*.html` (144 pages: the 142 monthly reports of the ledger plus two auxiliary pages, the 2014 annual report and a 2023 trade-data update) | National Statistics Office of Vietnam, https://www.nso.gov.vn |
| `work_v47/repo/vn-rtnowcast-main/external/philly/*.xlsx` (4 workbooks) | Federal Reserve Bank of Philadelphia, Real-Time Data Set for Macroeconomists |
| `work_v47/repo/vn-rtnowcast-main/data/monthly_market.csv` | built by `scripts/01_download_market_data.py` from VNDirect, Yahoo Finance and FRED |

The paper used copies retrieved on 26-30 November 2026. Their SHA-256 values are in `INPUT_SHA256.txt`, and `p1_p5_results/P5_NSO_142_source_manifest_20261130.csv` records the URL, displayed publication date, size and hash of every NSO page. If a re-downloaded file differs, `run_clean.py` lists it in `changed_sources.txt`, treats it as a new source version and lets the numerical checks decide. Pages that NSO has since changed can therefore make some checks fail; the frozen copies are available from the corresponding author for peer review.

The ALFRED-derived US files in `work_v47/analysis_release_audit/external/us_daily/` are included (US federal statistics); `collect_us_daily.py` can refresh them into a separate directory.

## Contents

| Location | Purpose |
|---|---|
| `work_v47/repo/vn-rtnowcast-main/` | Original source, Vietnam data, 710-cell ledger, archived expert predictions |
| `work_v47/analysis_release_audit/` | Original as-of audit, US day-level audit, ALFRED vintages and agency date cross-check |
| `run_p1_p5_v47.py`, `p5_*.py`, `adjudicate_p5_18.py` | Baselines, timing controls, source recovery, amended replay, gate stress, source-paragraph check |
| `extras_v5/` | Proposition 1 quantities, injected leakage (`two_tier_injection.py`), Elastic Net leaky refit (`leaky_refit.py`), evaluation-window sensitivity (`window_sensitivity.py`), horizon diagnostic (`tier1_screen.py`; "Tier 1" in file names), model families, US replay, quarter-end protocol audit, forward-chaining tuning, figures |
| `documentation/P5_source_review_VI.md` | Paragraph-level review of the 18 recovered values (Vietnamese) |
| `PAPER_OUTPUT_MAP.md` | Map from each table and figure of the paper to the generated files |

## Limits

- TimesFM 2.5 forecasts are frozen inputs from a pinned checkpoint; recomputing them needs the model weights and is outside the offline replication.
- Contemporaneous snapshots of the historical NSO pages are unavailable, so the ledger records retrieval-day rather than original-day hashes.
- 152 ledger cells remain unresolved; the paper reports how they are treated.

## License

Author code: MIT. Compiled data and ledgers: CC BY 4.0 (see `LICENSE` and `LICENSE-DATA.md` at the repository root). These licenses do not cover third-party source material.
