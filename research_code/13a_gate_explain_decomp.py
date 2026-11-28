"""Explain gate openings: exact additive decomposition of the Elastic Net indicator expert
(official+financial blocks, release-consistent dates). pred = ybar_train + sum_j coef_j*(x_j-mu_j)/sd_j."""
import sys; sys.path.insert(0,'/home/user/work'); sys.path.insert(0,'/home/user/work/cal')
import pandas as pd, numpy as np, lib, run_cal
lib.quarter_rows=run_cal.quarter_rows
DATA='/mnt/project-files/nowcasting_data/'
m,q,kw=lib.load(DATA); y=q['gdp_yoy_latest'].dropna()
qrel=pd.to_datetime(q['first_release_date']).dropna().to_dict(); rel=lib.make_calendar(m)
X,G,themes=lib.monthly_features(m,kw)
blocks=lib.INFO_SETS['b_+financial']; out=[]
for qq in [p for p in y.index if p>=pd.Period('2019Q1','Q')]:
    train_q=[p for p in y.index if pd.Period('2015Q1','Q')<=p<qq]; te_=(qq-1).asfreq('M','end')
    XM=pd.concat([X,lib.trend_factors(G,themes,te_),lib.dfm_factors(X,te_)],axis=1)
    tr=lib.quarter_rows(XM,y,train_q,rel,qrel); te=lib.quarter_rows(XM,y,[qq],rel,qrel)
    cols=['y_lag1','h']+[c for c in XM.columns if c.split('_')[0] in blocks]
    mdl=lib.ml_models()['ElasticNet'].fit(tr[cols],tr['y'])
    imp,sc,en=mdl.steps[0][1],mdl.steps[1][1],mdl.steps[2][1]
    for h in (1,2,3):
        x=te.loc[te.h==h,cols]; z=sc.transform(imp.transform(x))[0]; c=en.coef_*z
        r={'quarter':str(qq),'h':h,'pred':float(mdl.predict(x)[0]),'intercept':en.intercept_}
        r.update({('c_h' if k=='h' else k):v for k,v in zip(cols,c)}); out.append(r)
    print(qq,end=' ',flush=True)
D=pd.DataFrame(out); D.to_csv('en_decomp_raw.csv',index=False); print()
