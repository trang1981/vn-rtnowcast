# Release-date audit extension

The extension adds two pre/post comparison checks to the V1 package:

1. A **timing-blind ablation** assigns each observation to the end of its
   reference month. It holds the fitted Elastic Net fixed, and separately
   refits a model trained under the same invalid timing rule.
2. An independent **daily US validation** reads ALFRED real-time period rows
   and first-publication dates for INDPRO, CPIAUCSL and GDPC1. For every US
   first release of IP or CPI in 2019Q1–2024Q4, it fits an expanding-window
   model on GDP labels available before that day, then measures the difference
   between the previous day and release day with that same model. It verifies
   all 144 source dates against Federal Reserve G.17 and BLS calendars.

The Philadelphia Fed monthly-vintage check remains in V1; the new US data
source is an independent, finer-grained replay. ALFRED first GDP growth and
the Philadelphia first GDP series agree within 0.0018 percentage points over
the 24 test quarters. They are not silently pooled into the same metric.

## Reproduce from this archive

Run from the extracted root with Python 3.12 and network access:

```bash
python -m pip install -r analysis_release_audit/requirements-core.txt
python analysis_release_audit/release_audit.py --download-us
python analysis_release_audit/collect_us_daily.py
python analysis_release_audit/complete_missing_checks.py
```

The first command downloads the four Philadelphia Fed XLSX sources absent
from the archive; the second downloads six ALFRED CSV extracts and seven BLS
yearly calendars plus the Federal Reserve G.17 historical calendar. Raw US
source levels are fetched from their publishers, not redistributed here.
`source_provenance.json` and `extension_summary.json` hold the input hashes.

The primary output files are:

| File | Meaning |
|---|---|
| `vn_timing_blind_forecasts.csv` | 93 release-aware, fixed-model blind, and blind-refit forecasts |
| `vn_timing_blind_late_slots.csv` | Every truly future NSO value used by the blind rule |
| `us_daily_gdp_first_crosscheck.csv` | ALFRED versus Philadelphia first GDP target comparison |
| `us_daily_historical_training_rows.csv` | Source-date historical feature matrix and permitted GDP labels |
| `us_daily_timing_blind_forecasts.csv` | 24 paired US forecasts and 48 deliberately premature monthly observations |
| `us_daily_publication_candidates.csv` | 144 first-release days in the evaluation quarters |
| `us_daily_publication_events.csv` | Held-fixed before/after forecasts and squared-error change |
| `us_daily_series_impacts.csv` | Separate IP and CPI effects on every event day |
| `us_daily_information_set_trace.csv` | The actual numerator and denominator dates for each consumed YoY indicator |
| `us_release_date_crosscheck.csv` | 144 ALFRED/agency day comparisons |

Negative `delta_se` means an event reduced the paired squared error. Events
within the same GDP quarter are correlated. The quarter-block bootstrap is
descriptive and uses adjacent circular blocks of mean length three quarters.
The intentionally blind forecasts **are invalid backtests**, even when they
produce a smaller RMSE. The day-level US check uses end-of-day availability;
the underlying sources do not permit within-day sequencing.
