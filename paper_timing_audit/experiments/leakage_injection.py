"""Dose-response for two leakage types and two ledger-free diagnostics:
G = 1 - MSE(h3)/MSE(h1) (information gain across the quarter) and
mean |revision h1->h3|. Also count audited late slots."""
import sys, os, warnings
os.chdir(sys.argv[1]); sys.path.insert(0, os.getcwd()); warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import recovered_ledger_protocol as P
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
FAMILY = sys.argv[3] if len(sys.argv) > 3 else "elastic_net"
def make_model():
    if FAMILY == "elastic_net": return P.elastic_net()
    base = {"ridge": RidgeCV(alphas=np.logspace(-3, 3, 25)),
            "random_forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=3, random_state=0, n_jobs=1),
            "gradient_boosting": GradientBoostingRegressor(n_estimators=300, max_depth=2, learning_rate=0.03, subsample=0.8, random_state=0)}[FAMILY]
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), base)
from recovered_ledger_protocol import vn_asof_row, VN_FEATURES, make_calendar, nowcast_date, design, elastic_net
monthly,y,gr,ledger=P.amend(); real=make_calendar(monthly); months=list(real.index)
early={"month_end":pd.Series({m:m.to_timestamp(how="end").normalize() for m in months}),
       "quarter_start":pd.Series({m:m.asfreq("Q").asfreq("M","start").to_timestamp(how="start") for m in months})}
fits=[]
for q in pd.period_range("2019Q1","2026Q3",freq="Q"):
    X,train,test=design(q,monthly,y,real,gr); m=make_model().fit(train[VN_FEATURES],train.y)
    for h in (1,2,3): fits.append((q,h,nowcast_date(q,h,gr),X,m))
yv=np.array([float(y[f[0]]) for f in fits]); H=np.array([f[1] for f in fits])
rng=np.random.default_rng(2028); rows=[]; preds={}
for kind,cal in early.items():
    for s in np.round(np.arange(0,1.01,.1),1):
        for d in range(20 if 0<s<1 else 1):
            pick=rng.random(len(months))<s if 0<s<1 else np.full(len(months),bool(s))
            pseudo=real.copy(); pseudo[pick]=cal[pick].values
            if kind=="quarter_start": pseudo=pseudo[::-1].cummin()[::-1]
            pr=[];late=0
            for q,h,day,X,m in fits:
                r,tr=vn_asof_row(q,h,day,X,y,pseudo,gr,trace=True)
                pr.append(float(m.predict(pd.DataFrame([r])[VN_FEATURES])[0]))
                late+=sum(1 for t in tr if t["source_reference_month"] and real[pd.Period(t["source_reference_month"],"M")]>day)
            pr=np.array(pr); e=yv-pr
            mse=lambda k: np.mean(e[H==k]**2)
            rev=np.abs(pr[H==3]-pr[H==1])
            rows.append(dict(family=FAMILY,kind=kind,share=s,draw=d,late=late,rmse=np.sqrt(np.mean(e**2)),
                rmse_h1=np.sqrt(mse(1)),rmse_h3=np.sqrt(mse(3)),G=1-mse(3)/mse(1),mean_rev=rev.mean()))
            preds[(kind,s,d)]=pr
pd.DataFrame(rows).to_csv(sys.argv[2],index=False)
np.save(sys.argv[2].replace('.csv','_preds.npy'),{"y":yv,"H":H,"preds":preds},allow_pickle=True)
