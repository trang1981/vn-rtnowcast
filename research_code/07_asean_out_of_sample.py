# ---------- H. KIỂM ĐỊNH NGOÀI MẪU FAB-Gate TRÊN 4 NƯỚC ASEAN (Thái Lan, Indonesia, Malaysia, Philippines) ----------
# Tham số FAB-Gate GIỮ NGUYÊN như Việt Nam (τ = 2, κ = 2, thang MAD) – không tinh chỉnh.
# Dữ liệu: World Bank Global Economic Monitor (GEM, source = 15), công khai, không cần khoá:
#   GDP thực SA (quý), sản xuất công nghiệp, xuất khẩu, nhập khẩu (tháng, chính thức); chỉ số chứng khoán, tỷ giá (tháng, tài chính);
#   VIX, giá dầu Brent lấy từ bộ dữ liệu Việt Nam.
# Lịch công bố cách điệu (không có lịch thật): GDP quý q−1 có từ cuối tháng thứ 2 của quý q; số liệu chính thức tháng trễ 2 tháng; tài chính trễ 0.
ASEAN = {'THA': 'Thái Lan', 'IDN': 'Indonesia', 'MYS': 'Malaysia', 'PHL': 'Philippines'}
GEM_M = {'IPTOTNSKD': 'off_ip', 'DXGSRMRCHNSCD': 'off_exports', 'DMGSRMRCHNSCD': 'off_imports', 'DSTKMKTXN': 'fin_stock', 'DPANUSSPB': 'fin_fx'}
GEM_Q = 'NYGDPMKTPSAKN'
ASEAN_LAG = {'off': 2, 'fin': 0}

def fetch_gem(path):
    """Tải GEM cho 4 nước (cần internet) -> path/gem_monthly.csv, gem_quarterly.csv."""
    import requests; os.makedirs(path, exist_ok=True); mon, qtr = {}, {}
    cs = ';'.join(ASEAN)
    for ind in list(GEM_M) + [GEM_Q]:
        dr = '2005Q1:2026Q4' if ind == GEM_Q else '2005M01:2026M12'
        j = requests.get(f'https://api.worldbank.org/v2/country/{cs}/indicator/{ind}?source=15&format=json&date={dr}&per_page=5000', timeout=120).json()
        for x in j[1] or []:
            if x['value'] is None: continue
            c = x['country']['id']
            if ind == GEM_Q: qtr.setdefault(f'{c}_{ind}', {})[pd.Period(x['date'], 'Q')] = x['value']
            else: mon.setdefault(f'{c}_{ind}', {})[pd.Period(x['date'].replace('M', '-'), 'M')] = x['value']
    M = pd.DataFrame(mon).sort_index(); Q = pd.DataFrame(qtr).sort_index(); M.index.name = 'month'; Q.index.name = 'quarter'
    M.to_csv(f'{path}/gem_monthly.csv'); Q.to_csv(f'{path}/gem_quarterly.csv'); return M, Q

def load_asean(path):
    M = pd.read_csv(f'{path}/gem_monthly.csv'); M['month'] = pd.PeriodIndex(M.month, freq='M'); M = M.set_index('month')
    Q = pd.read_csv(f'{path}/gem_quarterly.csv'); Q['quarter'] = pd.PeriodIndex(Q.quarter, freq='Q'); Q = Q.set_index('quarter')
    return M, Q

def asean_features(c, M, vnm):
    X = pd.DataFrame(index=M.index)
    for ind, nm in GEM_M.items():
        s = M.get(f'{c}_{ind}')
        if s is not None: X[nm] = 100 * np.log(s / s.shift(12))
    X['fin_vix'] = vnm['g_vix'].reindex(X.index)
    X['fin_brent'] = (100 * np.log(vnm['g_brent_usd'] / vnm['g_brent_usd'].shift(12))).reindex(X.index)
    return X

def asean_rows(X, y, quarters, horizons=(1, 2, 3)):
    rows = []
    for q in quarters:
        months = pd.period_range(q.asfreq('M', 'start'), periods=3, freq='M')
        for h in horizons:
            nm = months[h - 1]
            r = {'quarter': q, 'h': h, 'y_lag1': y.get(q - 1 if h >= 2 else q - 2, np.nan), 'y': y.get(q, np.nan)}
            for col in X.columns:
                la = nm - ASEAN_LAG[col.split('_')[0]]; s = X[col].loc[:la].ffill(); last = s.iloc[-1] if len(s) else np.nan
                vals = [s.get(mm, np.nan) if mm <= la else last for mm in months]
                r[col] = np.nanmean(vals) if np.isfinite(vals).any() else np.nan
            rows.append(r)
    return pd.DataFrame(rows)

def run_asean_country(c, M, Q, vnm, oos_start='2019Q1', train_start='2007Q1', with_fm=True):
    y = (100 * np.log(Q[f'{c}_{GEM_Q}'] / Q[f'{c}_{GEM_Q}'].shift(4))).dropna()
    X = asean_features(c, M, vnm); out = []
    oos = [p for p in y.index if p >= pd.Period(oos_start, 'Q')]
    cols = ['y_lag1', 'h'] + [k for k in X.columns]
    for qq in oos:
        tr = asean_rows(X, y, [p for p in y.index if pd.Period(train_start, 'Q') <= p < qq - 1])   # quý qq−1 chưa chắc đã công bố
        te = asean_rows(X, y, [qq])
        for name, mdl, cc in [('AR(1)', ols(), ['y_lag1']), ('ElasticNet', ml_models()['ElasticNet'], cols), ('XGBoost', ml_models()['XGBoost'], cols)]:
            mdl.fit(tr[cc], tr['y'])
            for h in (1, 2, 3):
                out.append({'country': c, 'quarter': qq, 'h': h, 'model': name, 'info': '-' if name == 'AR(1)' else 'b_+financial',
                            'y': y[qq], 'pred': float(mdl.predict(te.loc[te.h == h, cc])[0])})
    if with_fm:   # TimesFM 2.5 đơn biến, lịch sử GDP đến quý đã công bố
        tasks = []
        for qq in oos:
            for h in (1, 2, 3):
                L = qq - 1 if h >= 2 else qq - 2
                tasks.append(dict(id=f'{qq}_{h}', period=qq, h=h, y=y[qq], k=int((qq - L).n), hist=y.loc[:L]))
        for r in run_timesfm(tasks): out.append({'country': c, 'quarter': r['period'], 'h': r['h'], 'model': 'TimesFM-2.5', 'info': 'univariate', 'y': r['y'], 'pred': r['pred']})
    return pd.DataFrame(out)

def add_combinations(R, key='quarter', by=('country', 'h')):
    """Thêm FAB-Gate (tham số cố định), trung bình EN+TimesFM, trung bình 3 mô hình, Bates–Granger (EN, TimesFM)."""
    R = R.copy(); R['ex'] = R.model + '|' + R['info']; out = []
    for gk, D in R.groupby(list(by)):
        P = D.pivot_table(index=key, columns='ex', values='pred'); yv = D.groupby(key)['y'].first().reindex(P.index).values
        a, b = P['ElasticNet|b_+financial'].values, P['TimesFM-2.5|univariate'].values
        F = np.c_[a, b]; F3 = np.c_[a, b, P['XGBoost|b_+financial'].values]
        preds = {'FAB-Gate (đề xuất)': fab_gate(a, b, yv)[0], 'Mean (EN, TimesFM)': F.mean(1), 'Mean (EN, XGB, TimesFM)': F3.mean(1),
                 'Bates-Granger (EN, TimesFM)': combo_benchmarks(F, yv)['Bates-Granger']}
        for nm, p in preds.items():
            for i, idx in enumerate(P.index):
                out.append({**dict(zip(by, gk)), key: idx, 'model': nm, 'info': 'combination', 'y': yv[i], 'pred': float(p[i])})
    return pd.concat([R.drop(columns='ex'), pd.DataFrame(out)], ignore_index=True)

def boot_ratio_test(e1, e2, B=5000, block=3, seed=0):
    """Bootstrap khối dừng cho tỷ số RMSE(e1)/RMSE(e2): trả về tỷ số, KTC 90% và p-value một phía H0: tỷ số ≥ 1."""
    rng = np.random.default_rng(seed); T = len(e1); r0 = np.sqrt((e1**2).mean() / (e2**2).mean()); rs = []
    for _ in range(B):
        ix = []
        while len(ix) < T:
            s = rng.integers(T); ix += [(s + j) % T for j in range(rng.geometric(1 / block))]
        ix = np.array(ix[:T]); rs.append(np.sqrt((e1[ix]**2).mean() / (e2[ix]**2).mean()))
    rs = np.array(rs)
    return r0, np.quantile(rs, .05), np.quantile(rs, .95), (rs >= 1).mean()

def boot_table(R, key, pairs, by=('country', 'h'), exclude=None):
    rows = []
    R = R if not exclude else R[~R[key].astype(str).isin(exclude)]
    for gk, D in R.groupby(list(by)):
        P = D.pivot_table(index=key, columns='model', values='pred'); yv = D.groupby(key)['y'].first().reindex(P.index).values
        for m1, m2 in pairs:
            if m1 not in P or m2 not in P: continue
            r0, lo, hi, p = boot_ratio_test(P[m1].values - yv, P[m2].values - yv)
            rows.append({**dict(zip(by, gk)), 'model': m1, 'vs': m2, 'rel_RMSE': round(r0, 3), 'CI90_lo': round(lo, 3), 'CI90_hi': round(hi, 3), 'boot_p(ratio>=1)': round(p, 3)})
    return pd.DataFrame(rows)
