# ---------- G. PHƯƠNG PHÁP ĐỀ XUẤT: FAB-Gate (Foundation-model Anchor + Break-detection Gate) ----------
# Ý tưởng: mô hình nền tảng (TimesFM) cho 'quỹ đạo neo' ngoại suy từ lịch sử; mô hình chỉ báo (Elastic Net + dữ liệu chính thức/tài chính)
# chỉ được tin khi nó báo hiệu một CÚ GÃY có ý nghĩa so với quỹ đạo neo:
#     w_t = σ( κ · ( |f_ind,t − f_anc,t| / s_t − τ ) ),   ŷ_t = f_anc,t + w_t (f_ind,t − f_anc,t)
# s_t = 1.4826 × trung vị |sai số quá khứ của mô hình neo| (MAD, chỉ dùng các kỳ đã công bố); τ = 2, κ = 2 cố định trước (quy tắc 2σ, không tinh chỉnh).
# Đối chứng: SAGE (cổng logistic học được từ tín hiệu cú sốc), trung bình, trung vị, Bates–Granger, trọng số tĩnh NNLS, oracle COVID.
# Hai tầng, hoàn toàn pseudo-real-time (chỉ dùng sai số dự báo của các kỳ đã công bố):
#  (1) trong mỗi nhóm chuyên gia (ML: Elastic Net, XGBoost | FM: TimesFM, Chronos-2+cov) trọng số ∝ 1/MSE chiết khấu (δ = 0.9);
#  (2) cổng (gate) học được g_t = σ(a + b·z_t) trộn hai nhóm, z_t = chỉ số cú sốc có tại ngày nowcast
#      (VIX, độ lệch bất thường của IIP/giá dầu, độ bất đồng giữa các chuyên gia), (a,b) ước lượng ridge trên các kỳ trước.
from scipy.optimize import minimize, nnls

SAGE_EXPERTS = {'ML': ['ElasticNet|b_+financial', 'XGBoost|b_+financial'],
                'FM': ['TimesFM-2.5|univariate', 'Chronos-2|b_+covariates']}

def _ez(x):
    """z-score mở rộng: chuẩn hoá x_t bằng TB/độ lệch chuẩn của x_1..x_{t-1} (không nhìn tương lai)."""
    x = pd.Series(x, dtype=float); mu = x.expanding().mean().shift(1); sd = x.expanding().std().shift(1)
    return ((x - mu) / sd).replace([np.inf, -np.inf], np.nan).fillna(0).clip(-3, 3)

def shock_signals_gdp(DATA, keys):
    """keys: DataFrame (quarter, h). Tín hiệu có tại cuối tháng h của quý: VIX tháng đó; |IIP mới nhất − TB 12 tháng trước|."""
    m, q, kw = load(DATA); rel = make_calendar(m); X, G, th = monthly_features(m, kw); out = []
    for qq, h in keys[['quarter', 'h']].itertuples(index=False):
        mth = qq.asfreq('M', 'start') + (h - 1); nd = mth.to_timestamp(how='end').normalize()
        la = last_month_available('off', nd, rel); iip = X['off_iip'].loc[:la].dropna()
        out.append({'vix': X['fin_vix'].get(mth, np.nan), 'surprise': abs(iip.iloc[-1] - iip.iloc[-13:-1].mean()) if len(iip) > 13 else np.nan})
    return pd.DataFrame(out, index=keys.index).ffill().bfill()

def shock_signals_cpi(DATA, months):
    m, q, kw = load(DATA); X, G, th = monthly_features(m, kw)
    vix = X['fin_vix'].reindex(months).values
    oil = (X['fin_brent'] - X['fin_brent'].shift(1)).abs().reindex(months).values     # cú sốc giá dầu tháng t
    return pd.DataFrame({'vix': vix, 'surprise': oil}).ffill().bfill()

def _inv_mse_w(E, delta=0.9, min_obs=2):
    """E: ma trận sai số quá khứ (s × k). Trọng số ∝ 1/MSE chiết khấu; ít dữ liệu -> bằng nhau."""
    k = E.shape[1]
    if len(E) < min_obs: return np.ones(k) / k
    d = delta ** np.arange(len(E))[::-1]; mse = (d[:, None] * E**2).sum(0) / d.sum()
    w = 1 / np.maximum(mse, 1e-6); return w / w.sum()

def sage_path(W, y, z, delta=0.9, lam=1.0, min_gate=4, use_gate=True):
    """W: dict nhóm -> ma trận dự báo (T × k_g); y: thực tế (T); z: chỉ số cú sốc (T). Trả về dự báo, cổng g_t, dự báo nhóm."""
    T = len(y); grp = {g: np.zeros(T) for g in W}; pred = np.zeros(T); gate = np.full(T, .5)
    for t in range(T):
        for g, F in W.items():
            grp[g][t] = F[t] @ _inv_mse_w(F[:t] - y[:t, None], delta)
        if use_gate and t >= min_gate:
            d = grp['ML'][:t] - grp['FM'][:t]; r = y[:t] - grp['FM'][:t]; zz = z[:t]
            obj = lambda p: ((r - d / (1 + np.exp(-(p[0] + p[1] * zz))))**2).sum() + lam * (p**2).sum()
            p = minimize(obj, np.zeros(2), method='BFGS').x
            gate[t] = 1 / (1 + np.exp(-(p[0] + p[1] * z[t])))
        pred[t] = grp['FM'][t] + gate[t] * (grp['ML'][t] - grp['FM'][t])
    return pred, gate, grp


def fab_gate(a, b, y, tau=2.0, kappa=2.0, scale='mad', min_obs=4):
    """a: dự báo mô hình chỉ báo; b: dự báo neo (FM); y: thực tế. Trả về (dự báo kết hợp, trọng số w_t)."""
    T = len(y); w = np.full(T, .5); out = np.zeros(T)
    for t in range(T):
        e = b[:t] - y[:t]
        if t >= min_obs:
            s = 1.4826 * np.median(np.abs(e)) if scale == 'mad' else np.sqrt((e**2).mean())
            if s > 0: w[t] = 1 / (1 + np.exp(-kappa * (abs(a[t] - b[t]) / s - tau)))
        out[t] = b[t] + w[t] * (a[t] - b[t])
    return out, w

FAB_PAIR = ('ElasticNet|b_+financial', 'TimesFM-2.5|univariate')     # (mô hình chỉ báo, mô hình neo)

def combo_benchmarks(F, y):
    """F: T × k dự báo các chuyên gia. Trung bình, trung vị, Bates–Granger (1/MSE mở rộng), trọng số tĩnh ước lượng (NNLS, tổng = 1)."""
    T, k = F.shape; bg = np.zeros(T); gr = np.zeros(T)
    for t in range(T):
        bg[t] = F[t] @ _inv_mse_w(F[:t] - y[:t, None], delta=1.0)
        if t >= 4:
            w, _ = nnls(F[:t], y[:t]); w = w / w.sum() if w.sum() > 0 else np.ones(k) / k
        else: w = np.ones(k) / k
        gr[t] = F[t] @ w
    return {'Mean': F.mean(1), 'Median': np.median(F, 1), 'Bates-Granger': bg, 'Static-OLS (NNLS)': gr}

gate_log = []
def run_sage(R, key, sig, by=None):
    """R: kết quả dài (key, [h], model, info, y, pred). sig: tín hiệu cú sốc (cùng thứ tự với khoá). Trả về các dòng kết hợp."""
    R = R.copy(); R['ex'] = R.model + '|' + R['info']; out = []
    groups = [((), R)] if by is None else list(R.groupby(by))
    for gk, D in groups:
        P = D.pivot_table(index=key, columns='ex', values='pred'); yv = D.groupby(key)['y'].first().reindex(P.index).values
        exps = SAGE_EXPERTS['ML'] + SAGE_EXPERTS['FM']; F = P[exps].values
        S = sig(P.index, gk) if callable(sig) else sig
        disagree = F.std(1)
        z = np.nanmean(np.c_[_ez(S['vix'].values), _ez(S['surprise'].values), _ez(disagree)], axis=1)
        W = {'ML': P[SAGE_EXPERTS['ML']].values, 'FM': P[SAGE_EXPERTS['FM']].values}
        preds = {'SAGE (cổng học được)': sage_path(W, yv, z)[0],
                 'SAGE không cổng (g=0.5)': sage_path(W, yv, z, use_gate=False)[0],
                 'SAGE cổng không tín hiệu (b·z=0)': sage_path(W, yv, np.zeros_like(z))[0]}
        preds.update(combo_benchmarks(F, yv))
        ind, anc = P[FAB_PAIR[0]].values, P[FAB_PAIR[1]].values
        preds['FAB-Gate (đề xuất)'], wfab = fab_gate(ind, anc, yv)
        preds['FAB-Gate nhóm (ML TB vs FM TB)'] = fab_gate(W['ML'].mean(1), W['FM'].mean(1), yv)[0]
        preds['FAB-Gate neo Chronos-2+cov'] = fab_gate(ind, P['Chronos-2|b_+covariates'].values, yv)[0]
        cv = np.array([str(i)[:4] in ('2020', '2021', '2022') for i in P.index])
        preds['Oracle COVID (EN khi COVID, TimesFM khi khác)'] = np.where(cv, ind, anc)
        gate_log.append(pd.DataFrame({key: P.index, **({} if by is None else {by: gk}), 'w_FAB_indicator': wfab, 'shock_z': z}))
        hval = {} if by is None else {by: gk}
        for nm, p in preds.items():
            for i, idx in enumerate(P.index):
                out.append({key: idx, **hval, 'model': nm, 'info': 'combination', 'y': yv[i], 'pred': float(p[i])})
    return pd.DataFrame(out)

# ----- Model Confidence Set (Hansen, Lunde & Nason 2011), thống kê T_max, bootstrap khối dừng -----
def mcs(L, alpha=0.10, B=2000, block=3, seed=0):
    """L: DataFrame tổn thất (T × mô hình). Trả về Series p-value MCS cho từng mô hình (≥ alpha: nằm trong MCS)."""
    rng = np.random.default_rng(seed); L = L.dropna(); T = len(L); names = list(L.columns); pv = {}; pmax = 0.0
    idx_b = []
    for _ in range(B):
        ix = [];
        while len(ix) < T:
            s = rng.integers(T); ln = rng.geometric(1 / block); ix += [(s + j) % T for j in range(ln)]
        idx_b.append(ix[:T])
    idx_b = np.array(idx_b); Lv = L.values
    alive = list(range(len(names)))
    while len(alive) > 1:
        X = Lv[:, alive]; dbar = X.mean(0) - X.mean()                     # d_i. = L_i − TB các mô hình
        Xb = X[idx_b].mean(1); db = Xb - Xb.mean(1, keepdims=True)         # B × m
        var = ((db - dbar)**2).mean(0); t = dbar / np.sqrt(var)
        tb = ((db - dbar) / np.sqrt(var)).max(1)
        p = (tb >= t.max()).mean(); pmax = max(pmax, p)
        worst = alive[int(np.argmax(t))]; pv[names[worst]] = pmax
        if p >= alpha: break
        alive.remove(worst)
    for i in alive: pv.setdefault(names[i], 1.0 if len(alive) == 1 else pmax)
    return pd.Series(pv)

def mcs_table(R, key, base, by=None, exclude=None, alpha=0.10):
    R = R.copy(); R['ex'] = R.model + ' | ' + R['info']
    if exclude: R = R[~R[key].astype(str).isin(exclude)]
    rows = []
    for gk, D in ([((), R)] if by is None else list(R.groupby(by))):
        Lm = D.pivot_table(index=key, columns='ex', values='pred').sub(D.groupby(key)['y'].first(), axis=0)**2
        p = mcs(Lm, alpha)
        for ex, v in p.items():
            rows.append({**({} if by is None else {by: gk}), 'model': ex.split(' | ')[0], 'info_set': ex.split(' | ')[1], 'MCS_p': round(v, 3), 'in_MCS_90': v >= alpha})
    return pd.DataFrame(rows)

# ----- Kiểm tra rò rỉ: chỉ đánh giá giai đoạn SAU ngày phát hành công khai của từng mô hình nền tảng -----
FM_RELEASE = {'Chronos-Bolt': '2024-11', 'Moirai-2.0': '2025-08', 'TimesFM-2.5': '2025-09', 'Chronos-2': '2025-10'}

def leakage_table(R, key, base, freq):
    rows = []
    for fm, rd in FM_RELEASE.items():
        start = pd.Period(rd, 'M') + 1
        D = R.copy(); per = D[key].apply(lambda p: p.asfreq('M', 'end') if freq == 'Q' else p)
        for lab, msk in [('trước phát hành', per < start), ('sau phát hành', per >= start)]:
            S = D[msk]
            for info in S[S.model == fm]['info'].unique():
                e = S[(S.model == fm) & (S['info'] == info)].set_index(list(S.columns.intersection([key, 'h'])))
                b = S[S.model == base].set_index(list(S.columns.intersection([key, 'h'])))
                b = b.reindex(e.index)
                if len(e) == 0: continue
                rm = np.sqrt(((e.pred - e.y)**2).mean()); rb = np.sqrt(((b.pred - b.y)**2).mean())
                rows.append({'model': fm, 'info_set': info, 'release': rd, 'period': lab, 'n': len(e), 'RMSE': round(rm, 3), f'rel_RMSE_vs_{base}': round(rm / rb, 3)})
    return pd.DataFrame(rows)

def fab_sensitivity(R, key, base, by=None, exclude=None):
    """Độ nhạy của FAB-Gate theo τ và cách đo thang s_t."""
    R = R.copy(); R['ex'] = R.model + '|' + R['info']; rows = []
    for gk, D in ([((), R)] if by is None else list(R.groupby(by))):
        P = D.pivot_table(index=key, columns='ex', values='pred'); yv = D.groupby(key)['y'].first().reindex(P.index).values
        bse = P[base].values; m = np.ones(len(P), bool) if not exclude else ~P.index.astype(str).isin(exclude)
        for tau in (1.0, 1.5, 2.0, 2.5, 3.0):
            for sc in ('mad', 'rmse'):
                p, _ = fab_gate(P[FAB_PAIR[0]].values, P[FAB_PAIR[1]].values, yv, tau=tau, scale=sc)
                e, eb = (p - yv)[m], (bse - yv)[m]
                rows.append({**({} if by is None else {by: gk}), 'tau': tau, 'scale': sc, 'rel_RMSE': round(np.sqrt((e**2).mean() / (eb**2).mean()), 3), 'DM_p': round(dm_test(e, eb)[1], 3)})
    return pd.DataFrame(rows)
