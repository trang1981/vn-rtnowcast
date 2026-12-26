"""Indicator models re-estimated on an expanding window (Sect. 5 of the paper)."""
import numpy as np, pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import ElasticNetCV, LinearRegression
from .data import load_monthly, load_gdp, make_calendar, quarter_rows, monthly_features, dfm_factors

INFO_SETS = {'a_official': ['off'], 'b_+financial': ['off', 'fin']}

def elastic_net():
    return make_pipeline(SimpleImputer(strategy='median'), StandardScaler(),
                         ElasticNetCV(l1_ratio=[.1, .5, .9], cv=5, max_iter=20000))

def ml_models():
    from xgboost import XGBRegressor
    return {'ElasticNet': elastic_net(),
            'XGBoost': XGBRegressor(n_estimators=300, max_depth=2, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8,
                                    min_child_weight=3, reg_lambda=5.0, random_state=0, n_jobs=2)}

def ols(): return make_pipeline(SimpleImputer(strategy='median'), LinearRegression())

def design(qq, m, y, rel, qrel, train_start='2015Q1'):
    """Training rows (quarters before qq) and test rows (qq, h=1,2,3) as available at each nowcast date."""
    X = monthly_features(m); te_ = (qq - 1).asfreq('M', 'end')
    XM = pd.concat([X, dfm_factors(X, te_)], axis=1)
    train_q = [p for p in y.index if pd.Period(train_start, 'Q') <= p < qq]
    return XM, quarter_rows(XM, y, train_q, rel, qrel), quarter_rows(XM, y, [qq], rel, qrel)

def run(target='gdp_yoy_latest', oos_start='2019Q1', market=True, verbose=True):
    m = load_monthly(market=market); q = load_gdp(); y = q[target].dropna()
    qrel = pd.to_datetime(q['first_release_date']).dropna().to_dict(); rel = make_calendar(m)
    sets = INFO_SETS if market else {'a_official': ['off']}
    out = []
    for qq in [p for p in y.index if p >= pd.Period(oos_start, 'Q')]:
        XM, tr, te = design(qq, m, y, rel, qrel)
        def add(model, info, cols, mdl):
            mdl.fit(tr[cols], tr['y'])
            for h in (1, 2, 3):
                out.append({'quarter': str(qq), 'h': h, 'model': model, 'info': info, 'y': y[qq],
                            'pred': float(mdl.predict(te.loc[te.h == h, cols])[0])})
        add('AR(1)', '-', ['y_lag1'], ols())
        add('U-MIDAS', 'official', ['y_lag1', 'h'] + [f'off_{v}_m{i}' for v in ('iip', 'retail') for i in (1, 2, 3)], ols())
        if market: add('DFM-bridge', 'off+fin', ['y_lag1', 'dfm_f1', 'dfm_f2'], ols())
        for info, blocks in sets.items():
            cols = ['y_lag1', 'h'] + [c for c in XM.columns if c.split('_')[0] in blocks]
            for name, mdl in ml_models().items(): add(name, info, cols, mdl)
        if verbose: print(qq, end=' ', flush=True)
    if verbose: print()
    return pd.DataFrame(out)

def en_decomposition(target='gdp_yoy_latest', oos_start='2019Q1'):
    """Exact additive decomposition of the indicator expert (Elastic Net, official + market):
    pred = training mean + sum_j coef_j * standardised x_j (Sect. 6.3, Fig. 3b)."""
    m = load_monthly(); q = load_gdp(); y = q[target].dropna()
    qrel = pd.to_datetime(q['first_release_date']).dropna().to_dict(); rel = make_calendar(m); out = []
    for qq in [p for p in y.index if p >= pd.Period(oos_start, 'Q')]:
        XM, tr, te = design(qq, m, y, rel, qrel)
        cols = ['y_lag1', 'h'] + [c for c in XM.columns if c.split('_')[0] in INFO_SETS['b_+financial']]
        mdl = elastic_net().fit(tr[cols], tr['y']); imp, sc, en = (s[1] for s in mdl.steps)
        for h in (1, 2, 3):
            x = te.loc[te.h == h, cols]; c = en.coef_ * sc.transform(imp.transform(x))[0]
            r = {'quarter': str(qq), 'h': h, 'pred': float(mdl.predict(x)[0]), 'intercept': en.intercept_}
            r.update({('c_h' if k == 'h' else k): v for k, v in zip(cols, c)}); out.append(r)
    return pd.DataFrame(out)
