# VN-RTNowcast: a release-consistent benchmark for nowcasting Vietnam's GDP

Release-consistent dataset, nowcasts and code for real-time nowcasting of Vietnam's GDP (Trần Thu Trang, Hoàng Xuân Hiển,
Ngô Thị Thu Trang, Nguyễn Hà Nam). Since v2.0.0 it also contains the replication package of the paper described below.

DOI: [10.5281/zenodo.24617130](https://doi.org/10.5281/zenodo.24617130) (v1.0.0; v2.0.0: [10.5281/zenodo.24858819](https://doi.org/10.5281/zenodo.24858819); all versions, always resolving to the latest: [10.5281/zenodo.24617129](https://doi.org/10.5281/zenodo.24617129)) · Data: CC BY 4.0 · Code: MIT

## New in v2.0.0 (documentation updated in v2.0.1; v2.0.2 adds the leaky-refit and evaluation-window scripts): point-in-time timing audit
The folder [`paper_two_tier_audit/`](paper_two_tier_audit/) contains the code, the source-verified NSO publication-date
ledger (142 monthly reports) and the experiments of the paper *Accuracy Cannot Certify Timing: An Executable Point-in-Time Audit for Temporal Leakage in Machine Learning on Official Statistics* (same authors, submitted to ICCS 2027). See
[`paper_two_tier_audit/README.md`](paper_two_tier_audit/README.md) to run it, and
[`paper_two_tier_audit/colab_replication.ipynb`](paper_two_tier_audit/colab_replication.ipynb) for Google Colab.
NSO report pages, Philadelphia Fed workbooks and market series are not redistributed; `fetch_sources.py` downloads them.
Everything below describes the v1.0.0 benchmark, which is unchanged.

## What the benchmark is
A pseudo-real-time dataset and protocol for nowcasting Vietnam's year-on-year real GDP growth. Every nowcast uses only
information published by its nowcast date:

1. **Official monthly data** (industrial production, retail sales, exports, imports, CPI) enter only from the
   publication date of the National Statistics Office (NSO) monthly report that contained them (154 reports,
   Dec 2013 – Oct 2026). First published estimates are used for industrial production and retail sales.
2. **Nowcast dates** are the ends of months 1, 2 and 3 of the quarter, but never on or after the first GDP release
   for that quarter: `v(q,h) = min(end of month h, GDP first-release date − 1 day)`. Until 2024Q2 GDP was published on
   the 27th–29th of the quarter's last month, so in 22 of the 31 test quarters the h=3 date moves to the day before
   the release.
3. **Lagged GDP** (q−1) is used only once released; months not yet released take the last released value.

Out-of-sample period 2019Q1–2026Q3 (31 quarters, 12 in 2020–2022), expanding window from 2015Q1. Accuracy is
reported as RMSE relative to AR(1) over the full sample and excluding 2020–2022, with the Diebold–Mariano test
(Harvey–Leybourne–Newbold correction) and a stationary block bootstrap (5,000 replications, mean block length 3).

## Repository layout
| path | content |
|---|---|
| `data/monthly_official.csv` | official monthly inputs, Brent price, World Bank stock index (for back-fill) and NSO report dates |
| `data/gdp_quarterly.csv` | GDP growth: first estimate, its release date, latest vintage, revision |
| `data/monthly_report_release_calendar.csv` | publication date of each NSO monthly report |
| `data/nowcast_dates.csv` | release-consistent nowcast date for every quarter and horizon |
| `data/realtime_panel_official.csv` | ready-to-use design matrix (official block) as available at each nowcast date |
| `data/codebook.csv`, `data/sources.csv` | variable definitions, sources and terms |
| `baselines/` | all nowcasts used in the paper: individual models, combinations, gates, conformal gate (Vietnam, ASEAN-4, 2012–2018 hold-out), Elastic Net decomposition |
| `vnrt/` | small Python package: information set, models, disagreement and conformal gates, tests |
| `scripts/01_download_market_data.py` | downloads the market series that are not redistributed (VN-Index, USD/VND, VIX) |
| `scripts/02_run_indicator_models.py` | re-estimates AR(1), U-MIDAS, DFM bridge, Elastic Net and XGBoost |
| `scripts/03_reproduce_paper.py` | reproduces the paper's tables and key numbers from `baselines/` |
| `colab/tsfm_nowcasts.py` | zero-shot TSFM nowcasts (TimesFM 2.5, Chronos-Bolt, Chronos-2, Moirai 2.0) on Google Colab |
| `research_code/` | the original research scripts, unchanged, for transparency (absolute paths, Vietnamese comments) |

## Reproducing the v1.0.0 benchmark results
```bash
pip install -r requirements.txt

# 1. Tables 1-4, false-alarm counts and the gate decomposition from the shipped nowcasts (offline, ~5 s).
#    The script recomputes the gated combinations from the expert nowcasts and checks them.
python scripts/03_reproduce_paper.py

# 2. Re-estimate the indicator models (needs internet for the market series; about a minute on a laptop CPU).
python scripts/01_download_market_data.py
python scripts/02_run_indicator_models.py                 # latest-vintage target
python scripts/02_run_indicator_models.py --target gdp_yoy_first
python scripts/02_run_indicator_models.py --official-only # no download needed

# 3. TSFM nowcasts: run colab/tsfm_nowcasts.py on Google Colab (see the header of the file).
```
Step 1 reproduces every number in the paper's tables exactly. Step 2 reproduced the shipped indicator nowcasts exactly
(maximum difference 0) with the market series as downloaded on 26 Nov 2026 and scikit-learn 1.9.1; series downloaded
later may differ slightly because of revisions, and other library versions may change the cross-validated Elastic Net.
The TSFM nowcasts in `baselines/` were produced on Google Colab in November 2026; `colab/tsfm_nowcasts.py` is a
cleaned version of that code and was not re-run in this package, and newer checkpoints or library versions may give
slightly different results.

## Using the benchmark for a new model
```python
import sys; sys.path.insert(0, '.')
import pandas as pd
from vnrt import load_monthly, load_gdp, make_calendar, quarter_rows, monthly_features
m = load_monthly(market=False)            # official block only; market=True after scripts/01
q = load_gdp(); y = q['gdp_yoy_latest'].dropna()
qrel = pd.to_datetime(q['first_release_date']).dropna().to_dict(); rel = make_calendar(m)
X = monthly_features(m)
panel = quarter_rows(X, y, [p for p in y.index if p >= pd.Period('2015Q1', 'Q')], rel, qrel)
```
Train on quarters before the target quarter and evaluate on 2019Q1–2026Q3; compare with
`baselines/vn_individual_models_latest.csv` (AR(1) is the reference).

## Caveats
* GDP history is the latest vintage (as of November 2026); only first estimates are available as a second target, so
  revision bias is not removed. A full real-time evaluation would need a vintage archive of Vietnamese GDP.
* TSFM checkpoints may have seen pre-release Vietnamese data during pretraining; the paper's release-date audit can
  reveal but not rule out memorisation.
* The ASEAN-4 series come from the World Bank Global Economic Monitor with a stylised release calendar.
* The conformal gate's bound on false openings holds under an exchangeability assumption that dependent macroeconomic
  data need not satisfy; the paper reports the empirical rates.

## Citation
See `CITATION.cff`. Please also cite the NSO, IMF and World Bank as sources of the underlying statistics.
