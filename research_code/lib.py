# ---------- D. MÔ HÌNH (pseudo-real-time theo LỊCH CÔNG BỐ THẬT, cửa sổ mở rộng) ----------
import numpy as np, pandas as pd, warnings
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNetCV, LinearRegression
from xgboost import XGBRegressor
from scipy import stats
warnings.filterwarnings('ignore')

def load(DATA):
    m = pd.read_csv(f'{DATA}/csv/monthly.csv'); m['month'] = pd.PeriodIndex(m['month'], freq='M'); m = m.set_index('month')
    q = pd.read_csv(f'{DATA}/csv/gdp_quarterly.csv'); q['quarter'] = pd.PeriodIndex(q['quarter'], freq='Q'); q = q.set_index('quarter')
    kw = pd.read_csv(f'{DATA}/csv/gtrends_keywords.csv')
    return m, q, kw

def monthly_features(m, kw, viirs=None):
    X = pd.DataFrame(index=m.index)
    X['off_iip'] = m['iip_yoy_nso_first']; X['off_retail'] = m['retail_yoy_nso_first']
    X['off_exports'] = m['exports_yoy'];   X['off_imports'] = m['imports_yoy']; X['off_cpi'] = m['cpi_yoy']
    X['fin_vnindex'] = m['vnindex_yoy']; X['fin_usdvnd'] = m['usdvnd_yoy']; X['fin_vix'] = m['g_vix']
    X['fin_brent'] = 100*np.log(m['g_brent_usd']/m['g_brent_usd'].shift(12))
    G = pd.DataFrame({f'gt_{r.id}': 100*(np.log1p(m[f'gt_{r.id}']) - np.log1p(m[f'gt_{r.id}'].shift(12))) for r in kw.itertuples()})
    themes = {t: [f'gt_{i}' for i in kw.loc[kw.theme == t, 'id']] for t in kw.theme.unique()}
    if viirs is not None: X['sat_viirs'] = viirs.reindex(m.index)
    return X, G, themes

def trend_factors(G, themes, train_end):
    """PCA 1 nhân tố/chủ đề, ước lượng CHỈ trên dữ liệu đến train_end (không rò rỉ tương lai)."""
    F = pd.DataFrame(index=G.index)
    for t, cols in themes.items():
        tr = G.loc[:train_end, cols].dropna()
        sc = StandardScaler().fit(tr); pca = PCA(1).fit(sc.transform(tr))
        full = G[cols]; ok = full.notna().all(axis=1)
        f = pd.Series(np.nan, index=G.index); f[ok] = pca.transform(sc.transform(full[ok]))[:, 0]
        if np.corrcoef(f[ok].loc[:train_end], tr.mean(axis=1).reindex(f[ok].loc[:train_end].index))[0, 1] < 0: f = -f
        F[f'gt_{t}'] = f
    return F

def dfm_factors(X, train_end, k=2):
    """DFM 2 bước (Stock–Watson/Giannone): chuẩn hoá & PCA trên khối chính thức + tài chính, chỉ dùng dữ liệu đến train_end."""
    cols = [c for c in X.columns if c.startswith(('off', 'fin'))]
    tr = X.loc[:train_end, cols].loc['2014-01':]
    mu, sd = tr.mean(), tr.std()
    Z = ((X[cols] - mu) / sd)
    pca = PCA(k).fit(Z.loc[tr.index].fillna(0))
    F = pd.DataFrame(pca.transform(Z.fillna(0)), index=X.index, columns=[f'dfm_f{i+1}' for i in range(k)])
    F[Z.isna().all(axis=1)] = np.nan
    return F

# ----- Lịch công bố THẬT -----
def make_calendar(m):
    """Ngày công bố số liệu chính thức của từng tháng tham chiếu (cột nso_report_release_date).
    Thiếu ngày -> giả định: trước 07/2024 công bố cuối chính tháng đó, từ 07/2024 công bố ngày 6 tháng sau."""
    rel = pd.to_datetime(m['nso_report_release_date'])
    for p in m.index[rel.isna()]:
        rel[p] = p.to_timestamp(how='end').normalize() if p < pd.Period('2024-07', 'M') else (p + 1).to_timestamp() + pd.Timedelta(days=5)
    return rel

LAG = {'fin': 0, 'gt': 0, 'sat': 1}            # khối không theo lịch NSO: số tháng trễ
def last_month_available(block, nd, rel):
    """Tháng tham chiếu gần nhất đã có tại ngày nowcast nd."""
    if block in ('off', 'dfm'):
        ok = rel[rel <= nd]; return ok.index.max()
    return pd.Period(nd, 'M') - LAG[block]

def quarter_rows(XM, y, quarters, rel, qrel, horizons=(1, 2, 3)):
    """Mỗi quý q, mỗi thời điểm nowcast h = cuối tháng thứ h của quý. Biến = TB 3 tháng của quý, tháng chưa công bố
    lấy giá trị đã công bố gần nhất. Thêm cột _m1,_m2,_m3 cho U-MIDAS."""
    rows = []
    for q in quarters:
        months = pd.period_range(q.asfreq('M', 'start'), periods=3, freq='M')
        for h in horizons:
            nd = months[h-1].to_timestamp(how='end').normalize()
            # GDP quý trước: dùng nếu đã công bố tại nd, nếu chưa thì dùng quý q-2
            yl = y.get(q-1, np.nan) if qrel.get(q-1, nd) <= nd else y.get(q-2, np.nan)
            r = {'quarter': q, 'h': h, 'y_lag1': yl}
            cache = {}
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

INFO_SETS = {'a_official': ['off'], 'b_+financial': ['off', 'fin'], 'c_+trends': ['off', 'fin', 'gt'], 'e_all': ['off', 'fin', 'gt', 'sat']}

def ml_models():
    return {'ElasticNet': make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), ElasticNetCV(l1_ratio=[.1, .5, .9], cv=5, max_iter=20000)),
            'XGBoost': XGBRegressor(n_estimators=300, max_depth=2, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8,
                                    min_child_weight=3, reg_lambda=5.0, random_state=0, n_jobs=2)}
ols = lambda: make_pipeline(SimpleImputer(strategy='median'), LinearRegression())

def run_gdp(DATA, target='gdp_yoy_latest', oos_start='2019Q1', train_start='2015Q1', viirs=None, verbose=True):
    m, q, kw = load(DATA); y = q[target].dropna()
    qrel = pd.to_datetime(q['first_release_date']).dropna().to_dict()
    rel = make_calendar(m); X, G, themes = monthly_features(m, kw, viirs)
    out = []
    for qq in [p for p in y.index if p >= pd.Period(oos_start, 'Q')]:
        train_q = [p for p in y.index if pd.Period(train_start, 'Q') <= p < qq]
        te_ = (qq - 1).asfreq('M', 'end')
        XM = pd.concat([X, trend_factors(G, themes, te_), dfm_factors(X, te_)], axis=1)
        tr = quarter_rows(XM, y, train_q, rel, qrel); te = quarter_rows(XM, y, [qq], rel, qrel)
        def add(model, info, cols, mdl):
            mdl.fit(tr[cols], tr['y'])
            for h in (1, 2, 3):
                out.append({'quarter': qq, 'h': h, 'model': model, 'info': info, 'y': y[qq], 'pred': float(mdl.predict(te.loc[te.h == h, cols])[0])})
        add('AR(1)', '-', ['y_lag1'], ols())
        add('U-MIDAS', 'official', ['y_lag1', 'h'] + [f'off_{v}_m{i}' for v in ('iip', 'retail') for i in (1, 2, 3)], ols())
        add('DFM-bridge', 'off+fin', ['y_lag1', 'dfm_f1', 'dfm_f2'], ols())
        for info, blocks in INFO_SETS.items():
            cols = ['y_lag1', 'h'] + [c for c in XM.columns if c.split('_')[0] in blocks]
            if 'sat' in blocks and not any(c.startswith('sat') for c in cols): continue
            for name, mdl in ml_models().items(): add(name, info, cols, mdl)
        if verbose: print(qq, end=' ')
    return pd.DataFrame(out)

# ----- CPI tháng (biến mục tiêu 2) -----
def run_cpi(DATA, oos_start='2019-01', train_start='2015-01', verbose=True):
    """Nowcast lạm phát CPI y/y của tháng t vào NGÀY 20 của tháng t (trước khi NSO công bố):
    đã có CPI đến t-1, giá dầu/tỷ giá/VN-Index/Trends của tháng t (TB tháng – xấp xỉ).
    Mô hình dự báo thay đổi Δcpi_yoy rồi cộng lại vào mức tháng trước."""
    m, q, kw = load(DATA); X, G, themes = monthly_features(m, kw)
    y = m['cpi_yoy'].dropna()
    D = pd.DataFrame(index=m.index)
    D['y'] = m['cpi_yoy']; D['y_l1'] = D.y.shift(1); D['dy_l1'] = D.y.diff().shift(1); D['dy_l12'] = D.y.diff().shift(12)
    for c in ['food', 'transport', 'housing_utilities', 'education', 'health']: D[f'off_cpi_{c}_l1'] = m[f'cpi_{c}_yoy'].shift(1)
    D['off_core_l1'] = m['core_inflation_yoy_nso'].shift(1)
    D['fin_brent'] = X.fin_brent; D['fin_usdvnd'] = X.fin_usdvnd; D['fin_vnindex'] = X.fin_vnindex
    D['fin_rice'] = 100*np.log(m['g_rice_thai_usd_t']/m['g_rice_thai_usd_t'].shift(12)).shift(1)  # công bố trễ
    D['tet'] = m['tet_month']; D['dy'] = D.y - D.y_l1
    sets = {'a_official': ['off'], 'b_+financial': ['off', 'fin'], 'c_+trends': ['off', 'fin', 'gt']}
    out = []
    for t in [p for p in y.index if p >= pd.Period(oos_start, 'M')]:
        F = trend_factors(G, themes, t - 1); DD = pd.concat([D, F], axis=1)
        tr = DD.loc[pd.Period(train_start, 'M'):t - 1].dropna(subset=['dy', 'y_l1'])
        te = DD.loc[[t]]
        out.append({'month': t, 'model': 'Random walk', 'info': '-', 'y': y[t], 'pred': te.y_l1.iloc[0]})
        ar = ols().fit(tr[['dy_l1', 'dy_l12']], tr.dy)
        out.append({'month': t, 'model': 'AR', 'info': '-', 'y': y[t], 'pred': te.y_l1.iloc[0] + ar.predict(te[['dy_l1', 'dy_l12']])[0]})
        for info, blocks in sets.items():
            cols = ['dy_l1', 'dy_l12', 'tet'] + [c for c in DD.columns if c.split('_')[0] in blocks]
            for name, mdl in ml_models().items():
                mdl.fit(tr[cols], tr.dy)
                out.append({'month': t, 'model': name, 'info': info, 'y': y[t], 'pred': te.y_l1.iloc[0] + float(mdl.predict(te[cols])[0])})
        if verbose and t.month == 12: print(t.year, end=' ')
    return pd.DataFrame(out)

def dm_test(e1, e2, h=1):
    """Diebold–Mariano, hiệu chỉnh Harvey–Leybourne–Newbold."""
    d = e1**2 - e2**2; T = len(d); dbar = d.mean()
    gamma = [np.sum((d[k:] - dbar) * (d[:T-k] - dbar)) / T for k in range(h)]
    var = (gamma[0] + 2*sum(gamma[1:])) / T
    stat = dbar / np.sqrt(var) * np.sqrt((T + 1 - 2*h + h*(h-1)/T) / T)
    return stat, 2 * stats.t.sf(abs(stat), df=T-1)

def summary(res, base='AR(1)', key='quarter', by=('h',), exclude=None):
    r = res.copy(); r['err'] = r['pred'] - r['y']
    if exclude: r = r[~r[key].astype(str).isin(exclude)]
    idx = [key] + list(by)
    b = r[r.model == base].set_index(idx)['err']; rows = []
    for g_key, g in r.groupby(['model', 'info'] + list(by)):
        e = g.set_index(idx)['err']; bb = b.reindex(e.index)
        rmse = np.sqrt((e**2).mean()); p = np.nan if g_key[0] == base else dm_test(e.values, bb.values)[1]
        row = dict(zip(['model', 'info_set'] + list(by), g_key))
        row.update({'RMSE': round(rmse, 3), f'rel_RMSE_vs_{base}': round(rmse/np.sqrt((bb**2).mean()), 3), 'DM_p': None if np.isnan(p) else round(p, 3), 'n': len(e)})
        rows.append(row)
    return pd.DataFrame(rows).sort_values(list(by) + [f'rel_RMSE_vs_{base}'])

def shap_blocks(DATA, target='gdp_yoy_latest', h=3, info='c_+trends', viirs=None):
    import shap
    m, q, kw = load(DATA); y = q[target].dropna(); rel = make_calendar(m)
    qrel = pd.to_datetime(q['first_release_date']).dropna().to_dict()
    X, G, themes = monthly_features(m, kw, viirs)
    XM = pd.concat([X, trend_factors(G, themes, y.index[-1].asfreq('M', 'end'))], axis=1)
    D = quarter_rows(XM, y, [p for p in y.index if p >= pd.Period('2015Q1', 'Q')], rel, qrel, horizons=(h,))
    cols = ['y_lag1', 'h'] + [c for c in XM.columns if c.split('_')[0] in INFO_SETS[info]]
    mdl = ml_models()['XGBoost'].fit(D[cols], D['y'])
    S = pd.DataFrame(shap.TreeExplainer(mdl).shap_values(D[cols]), columns=cols, index=D.quarter.astype(str))
    blocks = {'GDP quý trước': ['y_lag1'], 'Chính thức': [c for c in cols if c.startswith('off')], 'Tài chính': [c for c in cols if c.startswith('fin')],
              'Google Trends': [c for c in cols if c.startswith('gt')], 'VIIRS': [c for c in cols if c.startswith('sat')]}
    return pd.DataFrame({k: S[v].sum(axis=1) for k, v in blocks.items() if v}), S


