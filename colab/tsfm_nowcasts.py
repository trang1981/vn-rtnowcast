"""Zero-shot TSFM nowcasts for Vietnam (TimesFM 2.5, Chronos-Bolt, Chronos-2 with and without covariates, Moirai 2.0).
Run on Google Colab (GPU optional) after cloning the repository and running scripts/01_download_market_data.py:

    !git clone https://github.com/trang1981/vn-rtnowcast && cd vn-rtnowcast
    !pip install -q -r requirements.txt timesfm chronos-forecasting uni2ts
    !python scripts/01_download_market_data.py && python colab/tsfm_nowcasts.py

Each TSFM sees only the GDP history released by the nowcast date; Chronos-2 with covariates also receives the
quarterly averages of the official and market indicators available on that date (release-consistent, Sect. 3).
The shipped baselines were produced with the model versions available in November 2026; checkpoints or libraries
updated later may give slightly different numbers. Output: results/tsfm_nowcasts.csv."""
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd
from vnrt.data import load_monthly, load_gdp, make_calendar, monthly_features, nowcast_date, last_month_available
COV = ['off_iip', 'off_retail', 'off_exports', 'off_imports', 'fin_vnindex', 'fin_usdvnd']

def device():
    try:
        import torch; return 'cuda' if torch.cuda.is_available() else 'cpu'
    except Exception: return 'cpu'

def tasks(target='gdp_yoy_latest', oos_start='2019Q1'):
    m = load_monthly(); q = load_gdp(); y = q[target].dropna()
    qrel = pd.to_datetime(q['first_release_date']).dropna().to_dict(); rel = make_calendar(m); X = monthly_features(m); T = []
    for qq in [p for p in y.index if p >= pd.Period(oos_start, 'Q')]:
        for h in (1, 2, 3):
            nd = nowcast_date(qq, h, qrel); L = qq - 1 if qrel.get(qq - 1, nd) <= nd else qq - 2; hist = y.loc[:L]
            qs = pd.period_range(hist.index[0], qq, freq='Q'); cov = {}
            for c in COV:
                s = X[c].loc[:last_month_available(c.split('_')[0], nd, rel)].ffill()
                full = s.reindex(pd.period_range(qs[0].asfreq('M', 'start'), qq.asfreq('M', 'end'), freq='M')).ffill()
                cov[c] = full.groupby(full.index.asfreq('Q')).mean().reindex(qs)
            T.append(dict(id=f'{qq}_h{h}', quarter=str(qq), h=h, y=y[qq], k=int((qq - L).n), hist=hist,
                          cov=pd.DataFrame(cov).ffill().bfill().fillna(0), cov_start=pd.Period('2014Q1', 'Q')))
    return T

def _ts(p): return p.to_timestamp(how='start')

def chronos(T, model_id, name, use_cov=False):
    from chronos import BaseChronosPipeline
    pipe = BaseChronosPipeline.from_pretrained(model_id, device_map=device()); out = []
    for k in sorted({t['k'] for t in T}):
        S = [t for t in T if t['k'] == k]; ctx, fut = [], []
        for t in S:
            hist = t['hist'].loc[t['cov_start']:] if use_cov else t['hist']
            c = pd.DataFrame({'id': t['id'], 'timestamp': [_ts(p) for p in hist.index], 'target': hist.values})
            if use_cov:
                cv = t['cov']
                for col in cv.columns: c[col] = cv[col].reindex(hist.index).values
                f = pd.DataFrame({'id': t['id'], 'timestamp': [_ts(p) for p in cv.index[-k:]]})
                for col in cv.columns: f[col] = cv[col].iloc[-k:].values
                fut.append(f)
            ctx.append(c)
        kw = dict(prediction_length=k, quantile_levels=[0.1, 0.5, 0.9], id_column='id', timestamp_column='timestamp', target='target')
        if use_cov: kw['future_df'] = pd.concat(fut)
        P = pipe.predict_df(pd.concat(ctx), **kw).sort_values(['id', 'timestamp']).groupby('id').tail(1).set_index('id')
        out += [{'quarter': t['quarter'], 'h': t['h'], 'model': name, 'info': 'b_+covariates' if use_cov else 'univariate',
                 'y': t['y'], 'pred': float(P.loc[t['id'], '0.5'])} for t in S]
    return out

def timesfm_(T, name='TimesFM-2.5'):
    import timesfm
    mdl = timesfm.TimesFM_2p5_200M_torch.from_pretrained('google/timesfm-2.5-200m-pytorch')
    mdl.compile(timesfm.ForecastConfig(max_context=512, max_horizon=8, normalize_inputs=True, use_continuous_quantile_head=True,
                                       force_flip_invariance=True, infer_is_positive=False, fix_quantile_crossing=True))
    point, _ = mdl.forecast(horizon=max(t['k'] for t in T), inputs=[t['hist'].values.astype(float) for t in T])
    return [{'quarter': t['quarter'], 'h': t['h'], 'model': name, 'info': 'univariate', 'y': t['y'], 'pred': float(point[i, t['k'] - 1])}
            for i, t in enumerate(T)]

def moirai(T, name='Moirai-2.0'):
    import torch
    from uni2ts.model.moirai2 import Moirai2Forecast, Moirai2Module
    module = Moirai2Module.from_pretrained('Salesforce/moirai-2.0-R-small'); out = []
    iq = int(np.argmin([abs(x - 0.5) for x in module.quantile_levels]))
    for k in sorted({t['k'] for t in T}):
        S = [t for t in T if t['k'] == k]; C = max(len(t['hist']) for t in S)
        mdl = Moirai2Forecast(module=module, prediction_length=k, context_length=C, target_dim=1,
                              feat_dynamic_real_dim=0, past_feat_dynamic_real_dim=0).eval()
        tgt = np.zeros((len(S), C, 1), 'float32'); pad = np.ones((len(S), C), bool)
        for i, t in enumerate(S):
            v = t['hist'].values.astype('float32'); tgt[i, C - len(v):, 0] = v; pad[i, C - len(v):] = False
        with torch.no_grad():
            qv = mdl(past_target=torch.tensor(tgt), past_observed_target=torch.tensor(~pad[..., None]), past_is_pad=torch.tensor(pad)).cpu().numpy()
        out += [{'quarter': t['quarter'], 'h': t['h'], 'model': name, 'info': 'univariate', 'y': t['y'], 'pred': float(qv[i, iq, k - 1].squeeze())}
                for i, t in enumerate(S)]
    return out

if __name__ == '__main__':
    T = tasks(); rows = []
    for nm, f in [('TimesFM-2.5', lambda: timesfm_(T)), ('Chronos-Bolt', lambda: chronos(T, 'amazon/chronos-bolt-base', 'Chronos-Bolt')),
                  ('Chronos-2', lambda: chronos(T, 'amazon/chronos-2', 'Chronos-2')),
                  ('Chronos-2 +cov', lambda: chronos(T, 'amazon/chronos-2', 'Chronos-2', use_cov=True)), ('Moirai-2.0', lambda: moirai(T))]:
        t0 = time.time()
        try: r = f(); rows += r; print(f'{nm}: {len(r)} nowcasts, {time.time()-t0:.0f}s')
        except Exception as e: print(f'{nm}: FAILED {e!r}'[:300])
    (ROOT / 'results').mkdir(exist_ok=True); pd.DataFrame(rows).to_csv(ROOT / 'results' / 'tsfm_nowcasts.csv', index=False)
