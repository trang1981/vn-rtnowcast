"""Data loading and the release-consistent information set.

Rules (see README):
  * an official monthly value enters only from the release date of the NSO report that published it;
  * nowcast date v(q,h) = min(end of month h of quarter q, first GDP release date of q - 1 day);
  * lagged GDP (q-1) is used only once released, otherwise q-2;
  * unreleased months of the current quarter take the last released value.
"""
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'

def load_monthly(market=True):
    """Official monthly inputs (shipped) merged with market inputs (downloaded by scripts/01_download_market_data.py)."""
    m = pd.read_csv(DATA / 'monthly_official.csv')
    m['month'] = pd.PeriodIndex(m['month'], freq='M'); m = m.set_index('month')
    f = DATA / 'monthly_market.csv'
    if market:
        if not f.exists():
            raise FileNotFoundError('data/monthly_market.csv not found: run scripts/01_download_market_data.py first '
                                    '(or call load_monthly(market=False) for the official-only information set).')
        k = pd.read_csv(f); k['month'] = pd.PeriodIndex(k['month'], freq='M'); m = m.join(k.set_index('month'), how='left')
    return m

def load_gdp():
    q = pd.read_csv(DATA / 'gdp_quarterly.csv')
    q['quarter'] = pd.PeriodIndex(q['quarter'], freq='Q'); return q.set_index('quarter')

def make_calendar(m):
    """Release date of each reference month's official data. Missing dates: end of the reference month before
    2024-07, the 6th of the following month afterwards (the NSO's publication practice)."""
    rel = pd.to_datetime(m['nso_report_release_date'])
    for p in m.index[rel.isna()]:
        rel[p] = p.to_timestamp(how='end').normalize() if p < pd.Period('2024-07', 'M') else (p + 1).to_timestamp() + pd.Timedelta(days=5)
    return rel

def last_month_available(block, nd, rel):
    if block in ('off', 'dfm'):
        return rel[rel <= nd].index.max()
    return pd.Period(nd, 'M')            # market data: available up to the nowcast month

def nowcast_date(q, h, qrel):
    months = pd.period_range(q.asfreq('M', 'start'), periods=3, freq='M')
    nd = months[h - 1].to_timestamp(how='end').normalize()
    r = qrel.get(q)
    if r is not None and r <= nd: nd = r - pd.Timedelta(days=1)
    return nd

def quarter_rows(XM, y, quarters, rel, qrel, horizons=(1, 2, 3)):
    rows = []
    for q in quarters:
        months = pd.period_range(q.asfreq('M', 'start'), periods=3, freq='M')
        for h in horizons:
            nd = nowcast_date(q, h, qrel)
            yl = y.get(q - 1, np.nan) if qrel.get(q - 1, nd) <= nd else y.get(q - 2, np.nan)
            r = {'quarter': q, 'h': h, 'y_lag1': yl}; cache = {}
            for c in XM.columns:
                b = c.split('_')[0]
                if b not in cache: cache[b] = last_month_available(b, nd, rel)
                la = cache[b]; s = XM[c].loc[:la].ffill()
                last = s.iloc[-1] if len(s) else np.nan
                vals = [s.get(mm, np.nan) if mm <= la else last for mm in months]
                r[c] = np.nanmean(vals) if np.isfinite(vals).any() else np.nan
                if b == 'off':
                    for i, v in enumerate(vals): r[f'{c}_m{i+1}'] = v
            r['y'] = y.get(q, np.nan); rows.append(r)
    return pd.DataFrame(rows)

def monthly_features(m):
    X = pd.DataFrame(index=m.index)
    X['off_iip'] = m['iip_yoy_nso_first']; X['off_retail'] = m['retail_yoy_nso_first']
    X['off_exports'] = m['exports_yoy']; X['off_imports'] = m['imports_yoy']; X['off_cpi'] = m['cpi_yoy']
    if 'vnindex_yoy' in m: X['fin_vnindex'] = m['vnindex_yoy']
    if 'usdvnd_yoy' in m: X['fin_usdvnd'] = m['usdvnd_yoy']
    if 'vix' in m: X['fin_vix'] = m['vix']
    X['fin_brent'] = 100 * np.log(m['brent_usd'] / m['brent_usd'].shift(12))
    return X

def dfm_factors(X, train_end, k=2):
    """Two-step DFM factors (standardise + PCA on official and market blocks), estimated on data up to train_end only."""
    cols = [c for c in X.columns if c.startswith(('off', 'fin'))]
    tr = X.loc[:train_end, cols].loc['2014-01':]
    mu, sd = tr.mean(), tr.std(); Z = (X[cols] - mu) / sd
    pca = PCA(k).fit(Z.loc[tr.index].fillna(0))
    F = pd.DataFrame(pca.transform(Z.fillna(0)), index=X.index, columns=[f'dfm_f{i+1}' for i in range(k)])
    F[Z.isna().all(axis=1)] = np.nan
    return F
