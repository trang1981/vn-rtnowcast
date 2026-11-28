# ---------- F. MÔ HÌNH NỀN TẢNG CHUỖI THỜI GIAN (zero-shot, cùng khung pseudo-real-time) ----------
# Chronos-Bolt (Amazon), Chronos-2 (Amazon, có biến ngoại sinh), TimesFM 2.5 (Google), Moirai 2.0 (Salesforce).
# Không huấn luyện lại: mô hình chỉ nhìn lịch sử (và biến ngoại sinh) có tại ngày nowcast.
import importlib, traceback
FM_COV_GDP = ['off_iip', 'off_retail', 'off_exports', 'off_imports', 'fin_vnindex', 'fin_usdvnd']

def _pip(*a):
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q'] + list(a), check=False)

def fm_device():
    try:
        import torch; return 'cuda' if torch.cuda.is_available() else 'cpu'
    except Exception: return 'cpu'

def gdp_fm_tasks(DATA, target='gdp_yoy_latest', oos_start='2019Q1'):
    """Mỗi (quý qq, h): ngày nowcast nd = cuối tháng h của quý; lịch sử GDP = các quý đã công bố tại nd;
    biến ngoại sinh = TB quý của các tháng đã công bố tại nd (tháng chưa có lấy giá trị gần nhất)."""
    m, q, kw = load(DATA); y = q[target].dropna()
    qrel = pd.to_datetime(q['first_release_date']).dropna().to_dict()
    rel = make_calendar(m); X, G, themes = monthly_features(m, kw)
    tasks = []
    for qq in [p for p in y.index if p >= pd.Period(oos_start, 'Q')]:
        months = pd.period_range(qq.asfreq('M', 'start'), periods=3, freq='M')
        for h in (1, 2, 3):
            nd = months[h-1].to_timestamp(how='end').normalize()
            L = qq - 1 if qrel.get(qq - 1, nd) <= nd else qq - 2
            hist = y.loc[:L]
            qs = pd.period_range(hist.index[0], qq, freq='Q')
            cov = {}
            for c in FM_COV_GDP:
                la = last_month_available(c.split('_')[0], nd, rel)
                s = X[c].loc[:la].ffill()
                full = s.reindex(pd.period_range(qs[0].asfreq('M', 'start'), qq.asfreq('M', 'end'), freq='M')).ffill()
                cov[c] = full.groupby(full.index.asfreq('Q')).mean().reindex(qs)
            cov = pd.DataFrame(cov).ffill().bfill().fillna(0)
            tasks.append(dict(id=f'{qq}_h{h}', period=qq, h=h, y=y[qq], k=int((qq - L).n), hist=hist, cov=cov, cov_start=pd.Period('2014Q1', 'Q')))
    return tasks

def cpi_fm_tasks(DATA, oos_start='2019-01'):
    """CPI y/y tháng t, nowcast ngày 20 của tháng t: lịch sử CPI đến t-1; ngoại sinh biết trước tại t: dầu Brent, tỷ giá, VN-Index, Tết;
    ngoại sinh chỉ có quá khứ: CPI nhóm lương thực/giao thông/nhà ở, lạm phát cơ bản."""
    m, q, kw = load(DATA); X, G, themes = monthly_features(m, kw)
    y = m['cpi_yoy'].dropna()
    fut = pd.DataFrame({'fin_brent': X.fin_brent, 'fin_usdvnd': X.fin_usdvnd, 'fin_vnindex': X.fin_vnindex, 'tet': m['tet_month']}).ffill().bfill()
    past = pd.DataFrame({f'cpi_{c}': m[f'cpi_{c}_yoy'] for c in ['food', 'transport', 'housing_utilities']})
    past['core'] = m['core_inflation_yoy_nso']; past = past.ffill().bfill()
    tasks = []
    for t in [p for p in y.index if p >= pd.Period(oos_start, 'M')]:
        hist = y.loc[:t - 1]; ps = pd.period_range(hist.index[0], t, freq='M')
        cov = pd.concat([fut.reindex(ps), past.reindex(ps)], axis=1)
        cov.loc[t, past.columns] = np.nan           # quá khứ-only: không biết tại t
        tasks.append(dict(id=str(t), period=t, h=1, y=y[t], k=1, hist=hist, cov=cov, past_only=list(past.columns), cov_start=pd.Period('2014-01', 'M')))
    return tasks

def _ts(p): return p.to_timestamp(how='start')

def run_chronos(tasks, model_id, name, use_cov=False):
    from chronos import BaseChronosPipeline
    pipe = BaseChronosPipeline.from_pretrained(model_id, device_map=fm_device())
    out = []
    for k in sorted({t['k'] for t in tasks}):
        T = [t for t in tasks if t['k'] == k]; ctx, fut = [], []
        for t in T:
            hist = t['hist'].loc[t['cov_start']:] if use_cov else t['hist']
            c = pd.DataFrame({'id': t['id'], 'timestamp': [_ts(p) for p in hist.index], 'target': hist.values})
            if use_cov:
                cv = t['cov']; po = t.get('past_only', [])
                for col in cv.columns: c[col] = cv[col].reindex(hist.index).values
                f = pd.DataFrame({'id': t['id'], 'timestamp': [_ts(p) for p in cv.index[-k:]]})
                for col in cv.columns:
                    if col not in po: f[col] = cv[col].iloc[-k:].values
                fut.append(f)
            ctx.append(c)
        kw = dict(prediction_length=k, quantile_levels=[0.1, 0.5, 0.9], id_column='id', timestamp_column='timestamp', target='target')
        if use_cov: kw['future_df'] = pd.concat(fut)
        P = pipe.predict_df(pd.concat(ctx), **kw)
        P = P.sort_values(['id', 'timestamp']).groupby('id').tail(1).set_index('id')
        for t in T:
            out.append({'period': t['period'], 'h': t['h'], 'model': name, 'info': 'b_+covariates' if use_cov else 'univariate',
                        'y': t['y'], 'pred': float(P.loc[t['id'], '0.5'])})
    return out

def run_timesfm(tasks, name='TimesFM-2.5'):
    import timesfm, torch
    if not hasattr(timesfm, 'TimesFM_2p5_200M_torch'):
        _pip('git+https://github.com/google-research/timesfm.git'); importlib.reload(timesfm)
    mdl = timesfm.TimesFM_2p5_200M_torch.from_pretrained('google/timesfm-2.5-200m-pytorch')
    mdl.compile(timesfm.ForecastConfig(max_context=512, max_horizon=8, normalize_inputs=True, use_continuous_quantile_head=True,
                                       force_flip_invariance=True, infer_is_positive=False, fix_quantile_crossing=True))
    point, _ = mdl.forecast(horizon=max(t['k'] for t in tasks), inputs=[t['hist'].values.astype(float) for t in tasks])
    return [{'period': t['period'], 'h': t['h'], 'model': name, 'info': 'univariate', 'y': t['y'], 'pred': float(point[i, t['k'] - 1])}
            for i, t in enumerate(tasks)]

def run_moirai(tasks, freq, name='Moirai-2.0'):
    """Gọi trực tiếp forward() của Moirai 2.0 (tránh xung đột phiên bản gluonts)."""
    import torch
    from uni2ts.model.moirai2 import Moirai2Forecast, Moirai2Module
    module = Moirai2Module.from_pretrained('Salesforce/moirai-2.0-R-small'); out = []
    ql = list(module.quantile_levels); iq = int(np.argmin([abs(x - 0.5) for x in ql]))
    for k in sorted({t['k'] for t in tasks}):
        T = [t for t in tasks if t['k'] == k]; C = max(len(t['hist']) for t in T)
        mdl = Moirai2Forecast(module=module, prediction_length=k, context_length=C, target_dim=1,
                              feat_dynamic_real_dim=0, past_feat_dynamic_real_dim=0).eval()
        tgt = np.zeros((len(T), C, 1), 'float32'); pad = np.ones((len(T), C), bool)
        for i, t in enumerate(T):
            v = t['hist'].values.astype('float32'); tgt[i, C - len(v):, 0] = v; pad[i, C - len(v):] = False
        with torch.no_grad():
            q = mdl(past_target=torch.tensor(tgt), past_observed_target=torch.tensor(~pad[..., None]), past_is_pad=torch.tensor(pad))
        q = q.cpu().numpy()
        for i, t in enumerate(T):
            out.append({'period': t['period'], 'h': t['h'], 'model': name, 'info': 'univariate', 'y': t['y'], 'pred': float(q[i, iq, k - 1].squeeze())})
    return out

def run_fm_all(tasks, freq):
    rows, log = [], {}
    jobs = [('Chronos-Bolt', lambda: run_chronos(tasks, 'amazon/chronos-bolt-base', 'Chronos-Bolt')),
            ('Chronos-2', lambda: run_chronos(tasks, 'amazon/chronos-2', 'Chronos-2')),
            ('Chronos-2 +cov', lambda: run_chronos(tasks, 'amazon/chronos-2', 'Chronos-2', use_cov=True)),
            ('TimesFM-2.5', lambda: run_timesfm(tasks)),
            ('Moirai-2.0', lambda: run_moirai(tasks, freq))]
    for nm, f in jobs:
        t0 = time.time()
        try: r = f(); rows += r; log[nm] = f'OK ({len(r)} dự báo, {time.time()-t0:.0f}s)'
        except Exception as e: log[nm] = 'LỖI: ' + repr(e)[:200]
        print(f'  {nm}: {log[nm]}')
    return pd.DataFrame(rows), log
