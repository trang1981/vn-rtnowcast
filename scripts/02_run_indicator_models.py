"""Re-estimate the indicator models (AR(1), U-MIDAS, DFM bridge, Elastic Net, XGBoost) on the release-consistent
information set, 2019Q1-2026Q3, and the exact decomposition of the Elastic Net used in Fig. 3b.
Requires data/monthly_market.csv (scripts/01_download_market_data.py); with --official-only it runs the models that
use official data only. Writes results/indicator_models_<target>.csv and compares them with baselines/.
Usage: python scripts/02_run_indicator_models.py [--target gdp_yoy_latest|gdp_yoy_first] [--official-only]"""
import sys, argparse
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import pandas as pd
from vnrt import models

ap = argparse.ArgumentParser(); ap.add_argument('--target', default='gdp_yoy_latest'); ap.add_argument('--official-only', action='store_true')
a = ap.parse_args(); (ROOT / 'results').mkdir(exist_ok=True)
R = models.run(target=a.target, market=not a.official_only); R.to_csv(ROOT / 'results' / f'indicator_models_{a.target}.csv', index=False)
B = pd.read_csv(ROOT / 'baselines' / f"vn_individual_models_{a.target.split('_')[-1]}.csv", keep_default_na=False)
m = R.merge(B, on=['quarter', 'h', 'model', 'info'], suffixes=('', '_shipped'))
print('max |difference| from shipped nowcasts by model:'); print(m.assign(d=(m.pred - m.pred_shipped).abs()).groupby(['model', 'info']).d.max().to_string())
if not a.official_only and a.target == 'gdp_yoy_latest':
    D = models.en_decomposition(); D.to_csv(ROOT / 'results' / 'vn_en_decomposition.csv', index=False)
    print('decomposition written: results/vn_en_decomposition.csv')
