"""Leakage-injection dose-response: a share s of monthly reports is
re-dated to the end of its reference month (the month-end shortcut);
the validly trained Elastic Net is held fixed. Reports late slots found
by the ledger audit vs. the RMSE ratio change (Proposition 1 terms)."""
import sys, os, warnings, time
os.chdir(sys.argv[1]); sys.path.insert(0, os.getcwd())
import numpy as np, pandas as pd
import p5_amended_18_protocol as P
from p5_amended_18_protocol import vn_asof_row, VN_FEATURES, make_calendar, nowcast_date, design, elastic_net
out=sys.argv[2]; draws=int(sys.argv[3]) if len(sys.argv)>3 else 25
warnings.filterwarnings("ignore")
monthly,y,gr,ledger=P.amend(); real=make_calendar(monthly)
fits=[]
for q in pd.period_range("2019Q1","2026Q3",freq="Q"):
    X,train,test=design(q,monthly,y,real,gr)
    m=elastic_net().fit(train[VN_FEATURES],train.y)
    for h in (1,2,3):
        day=nowcast_date(q,h,gr); r,_=vn_asof_row(q,h,day,X,y,real,gr)
        fits.append((q,h,day,X,m,float(m.predict(pd.DataFrame([r])[VN_FEATURES])[0])))
yv=np.array([float(y[f[0]]) for f in fits]); valid=np.array([f[5] for f in fits])
base=np.sqrt(np.mean((valid-yv)**2))
months=list(real.index); mend=pd.Series({m:m.to_timestamp(how="end").normalize() for m in months})
rng=np.random.default_rng(2027); rows=[]
for s in np.round(np.arange(0,1.01,.1),1):
    for d in range(draws if 0<s<1 else 1):
        pick=rng.random(len(months))<s if 0<s<1 else np.full(len(months),bool(s))
        pseudo=real.copy(); pseudo[pick]=mend[pick].values
        pred=[];late=0;fl=0
        for q,h,day,X,m,_ in fits:
            r,tr=vn_asof_row(q,h,day,X,y,pseudo,gr,trace=True)
            pred.append(float(m.predict(pd.DataFrame([r])[VN_FEATURES])[0]))
            k=sum(1 for c in tr if c["source_reference_month"] and real[pd.Period(c["source_reference_month"],"M")]>day)
            late+=k; fl+=k>0
        pred=np.array(pred); dlt=pred-valid; e=yv-valid; A=np.abs(dlt)>1e-10; pi=A.mean()
        rows.append(dict(share=s,draw=d,late_slots=late,forecasts_with_late=fl,changed=int(A.sum()),
            rmse_ratio=np.sqrt(np.mean((pred-yv)**2))/base,
            rel_mse=np.mean((pred-yv)**2)/base**2-1,
            pi_rho2=np.mean(dlt**2)/base**2, cross=-2*np.mean(e*dlt)/base**2,
            bound=(np.mean(dlt**2)+2*np.sqrt(np.mean(e[A]**2)*np.mean(dlt[A]**2))*pi)/base**2 if A.any() else 0.0,
            max_abs_change=float(np.abs(dlt).max())))
    print(s, time.strftime("%X"), flush=True)
pd.DataFrame(rows).to_csv(out,index=False)
