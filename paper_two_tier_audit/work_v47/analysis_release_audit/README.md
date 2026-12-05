# Publication-time information-set audit

This package replays a GDP nowcast at its permitted information cutoff and
attributes forecast changes to individual source releases. It has two checks:

| Check | Information timestamp | Evaluation | Target |
|---|---|---|---|
| Vietnam | Date of original NSO monthly report | 31 quarters, 93 archived forecasts, 62 eligible report events | First-publication quarterly GDP year-on-year growth |
| United States | Conservative **month-end bound** of a Philadelphia Fed vintage | 24 quarters, 24 month-to-month vintage transitions | First-release annualized quarterly GDP growth |

The US vintage files do not encode the day of each IP/CPI publication. Thus the
US check verifies a coarser version of the information-set protocol; its
monthly transitions must not be described as exact daily publication effects.

## Run

From the extracted package root, install Python 3.12 and the pinned core
dependencies:

```bash
python -m pip install -r analysis_release_audit/requirements-core.txt
python analysis_release_audit/release_audit.py \
  --repo repo/vn-rtnowcast-main \
  --out analysis_release_audit/results \
  --download-us
```

`--download-us` gets the four missing XLSX vintage sources from the Federal
Reserve Bank of Philadelphia. They are not redistributed in this archive.
Without this option, the sources must already exist in
`repo/vn-rtnowcast-main/external/philly/`.

For full inference replay of the pinned TimesFM 2.5 GDP-history anchor, install
`timesfm==3.0.2` and its compatible PyTorch dependencies, then append
`--rerun-timesfm`. The two original TimesFM scripts and the archived anchor
outputs are included. TimesFM may fetch its checkpoint on first use. The
default audit verifies the archived anchor's first-vintage GDP history and
the exact 50:50 combination; it independently refits every Elastic Net
indicator forecast. The report accompanying this package documents a fresh
offline rerun of both TimesFM scripts.

## Invariants and attribution

1. At each cutoff, a value is usable only when its source availability date
   is no later than that cutoff. The target GDP release must be later; each
   training GDP label must already have appeared by the training date.
2. A synthetic future-dated report is injected into the date checker and
   must be rejected. Real candidate values that arrive after a cutoff are
   counted in the trace and withheld from the forecast. A missing cell is
   never silently replaced with a revised/latest value.
3. Original covariates and Elastic Net forecasts are rebuilt, then compared
   against the archived forecasts at a tolerance of `1e-8`.
4. Each Vietnam event compares `report_date - 1 day` and `report_date` with
   the **same fitted model and fixed horizon**. Report events on the target
   GDP date are excluded because within-day ordering is unknown. The
   per-series forecast effects sum to the total report effect to numerical
   precision. The anchor is held fixed for the 50:50 comparison, after
   checking that its historical GDP input did not change across the event.
5. Each US event compares the previous and current monthly vintage at the
   **same second-month model, training sample, GDP lag, and horizon**.
   Revisions of previously observed months are separated from newly observed
   months by a hybrid vintage. Two series' effects sum to the total update.

`delta_se` means `(forecast_after - y_first)^2 -
(forecast_before - y_first)^2`: negative is a smaller squared error in that
paired counterfactual. These are descriptive, correlated events; they are
neither randomized causal effects nor a predictive performance guarantee.

## Output

| File | Contents |
|---|---|
| `audit_summary.json` | Counts, checks, hashes, environment, series aggregates |
| `vn_information_set_trace.csv` | Every official series × quarter-month slot × archived cutoff, including source report link, first value, release date, and withheld flag |
| `vn_training_information_set_trace.csv` | As-of source check for unique historical model training rows |
| `vn_replayed_forecasts.csv` | Refitted Elastic Net, pinned TimesFM first-GDP-history anchor, and 50:50 |
| `vn_publication_events.csv` | 93 report dates, eligibility and 62 paired before/after effects, including 50:50 |
| `vn_series_impacts.csv` | Five official-series effects within each eligible report |
| `us_historical_information_set_rows.csv` | US historical model input rows and their selected vintages |
| `us_replayed_forecasts.csv` | 24 refitted indicator nowcasts and first-GDP-history anchors |
| `us_monthly_vintage_events.csv` | 24 paired month-level transitions with held-fixed model and 50:50 |
| `us_vintage_trace.csv`, `us_series_impacts.csv` | Vintage provenance and split of new observations versus older revisions |

The code in `vnrt/` and the original scripts are MIT-licensed in the source
package. Compiled author data and source attribution follow `LICENSE-DATA.md`.
Underlying publisher data retain their publisher terms. The US XLSX files
are fetched from their publisher rather than bundled here.
