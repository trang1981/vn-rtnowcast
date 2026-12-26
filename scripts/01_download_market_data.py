"""Download the third-party market series that are NOT redistributed in this repository and build data/monthly_market.csv.

  vnindex_yoy : VN-Index, monthly mean of daily closes (VNDirect dchart API); months before the API coverage
                (Aug 2017) are back-filled with the World Bank GEM stock index (shipped in monthly_official.csv)
                rescaled by the mean VN-Index/GEM ratio over the first 24 overlapping months; y/y % change.
  usdvnd_yoy  : USD/VND market rate, monthly mean of daily closes (Yahoo Finance VND=X, values outside
                15,000-40,000 dropped as errors); y/y % change.
  vix         : CBOE VIX, monthly mean of daily values (FRED series VIXCLS).

Values downloaded at a later date can differ slightly from those shipped in baselines/ (data revisions, API changes);
results reproduce exactly with the series as of 26 Nov 2026. Use of each source is subject to its own terms.
Usage: python scripts/01_download_market_data.py
"""
import sys, time, io
from pathlib import Path
import numpy as np, pandas as pd, requests
ROOT = Path(__file__).resolve().parents[1]; H = {'User-Agent': 'Mozilla/5.0'}
START = 1356998400  # 2013-01-01

def vndirect(symbol='VNINDEX'):
    j = requests.get(f'https://dchart-api.vndirect.com.vn/dchart/history?resolution=D&symbol={symbol}&from={START}&to={int(time.time())}',
                     headers=H, timeout=60).json()
    d = pd.DataFrame({'t': j['t'], 'c': j['c']}); d['date'] = pd.to_datetime(d.t, unit='s').dt.normalize()
    return d.dropna().groupby('date').c.last()

def yahoo(symbol='VND=X'):
    r = requests.get(f'https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?period1={START}&period2={int(time.time())}&interval=1d',
                     headers=H, timeout=60).json()['chart']['result'][0]
    d = pd.DataFrame({'t': r['timestamp'], 'c': r['indicators']['quote'][0]['close']})
    d['date'] = pd.to_datetime(d.t, unit='s').dt.normalize(); return d.dropna().groupby('date').c.last()

def fred(series='VIXCLS'):
    d = pd.read_csv(io.StringIO(requests.get(f'https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}&cosd=2010-01-01',
                                             headers=H, timeout=60).text), na_values='.')
    d.columns = ['date', 'v']; d['date'] = pd.to_datetime(d.date); return d.set_index('date').v.dropna()

def monthly_mean(s): return s.groupby(s.index.to_period('M')).mean()

def build(vn_daily, fx_daily, vix_daily):
    off = pd.read_csv(ROOT / 'data' / 'monthly_official.csv'); off['month'] = pd.PeriodIndex(off.month, freq='M'); off = off.set_index('month')
    idx = off.index
    vnm = monthly_mean(vn_daily); ratio = (vnm / off.stock_index_gem).dropna()
    vn = vnm.reindex(idx).fillna(off.stock_index_gem * ratio.iloc[:24].mean())
    fx = fx_daily[(fx_daily > 15000) & (fx_daily < 40000)]; fx = monthly_mean(fx).reindex(idx)
    out = pd.DataFrame({'vnindex_yoy': 100 * (vn / vn.shift(12) - 1), 'usdvnd_yoy': 100 * (fx / fx.shift(12) - 1),
                        'vix': monthly_mean(vix_daily).reindex(idx)}, index=idx)
    out.index.name = 'month'; return out

if __name__ == '__main__':
    out = build(vndirect(), yahoo(), fred())
    out.to_csv(ROOT / 'data' / 'monthly_market.csv'); print('wrote data/monthly_market.csv', out.dropna().index.min(), '-', out.dropna().index.max())
