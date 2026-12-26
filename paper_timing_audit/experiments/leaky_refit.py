"""Table 3, row "EN refit": Vietnam leaky refit at 100% dose (quarter aggregation): training rows and nowcasts both built
under the quarter-start pseudo-calendar; model refit at each target quarter. Compare with valid and fixed-model leaky.
Usage: python experiments/leaky_refit.py <package root> <out.csv>; also writes <out>_preds.csv (per-forecast predictions)."""
import sys, os, warnings
os.chdir(sys.argv[1]); sys.path.insert(0, os.getcwd()); warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
import recovered_ledger_protocol as P
from recovered_ledger_protocol import vn_asof_row, VN_FEATURES, make_calendar, nowcast_date, design
monthly,y,gr,ledger=P.amend(); real=make_calendar(monthly); months=list(real.index)
qs=pd.Series({m:m.asfreq("Q").asfreq("M","start").to_timestamp(how="start") for m in months})
pseudo=real.copy(); pseudo[:]=qs.values; pseudo=pseudo[::-1].cummin()[::-1]
out={}; PRED={}
for name,cal_fit,cal_pred in (("valid",real,real),("leaky_fixed",real,pseudo),("leaky_refit",pseudo,pseudo)):
    pr=[];yy=[];H=[];late=0
    for q in pd.period_range("2019Q1","2026Q3",freq="Q"):
        X,train,test=design(q,monthly,y,cal_fit,gr); m=P.elastic_net().fit(train[VN_FEATURES],train.y)
        if cal_pred is not cal_fit: X,_,_=design(q,monthly,y,cal_pred,gr)
        for h in (1,2,3):
            day=nowcast_date(q,h,gr)
            r,tr=vn_asof_row(q,h,day,X,y,cal_pred,gr,trace=True)
            late+=sum(1 for t in tr if t["source_reference_month"] and real[pd.Period(t["source_reference_month"],"M")]>day)
            pr.append(float(m.predict(pd.DataFrame([r])[VN_FEATURES])[0])); yy.append(float(y[q])); H.append(h)
    pr=np.array(pr);yy=np.array(yy);H=np.array(H);e=yy-pr; PRED[name]=pr; PRED["y"]=yy; PRED["h"]=H
    E=e.reshape(-1,3); d=np.abs(E[:,0])-np.abs(E[:,2]); d=d[np.abs(d)>1e-9]
    out[name]=dict(late=late,rmse=np.sqrt(np.mean(e**2)),h1=np.sqrt(np.mean(E[:,0]**2)),h3=np.sqrt(np.mean(E[:,2]**2)),
        G=1-np.mean(E[:,2]**2)/np.mean(E[:,0]**2),rev=np.mean(np.abs(pr[H==3]-pr[H==1])),diag_p=wilcoxon(d,alternative="greater").pvalue)
R=pd.DataFrame(out).T; R["ratio"]=R.rmse/R.loc["valid","rmse"]; print(R.round(4).to_string())
R.to_csv(sys.argv[2])
qs=[str(q) for q in pd.period_range("2019Q1","2026Q3",freq="Q") for h in (1,2,3)]
pd.DataFrame({"quarter":qs,"h":PRED["h"],"y":PRED["y"],"valid":PRED["valid"],"leaky_fixed":PRED["leaky_fixed"],"leaky_refit":PRED["leaky_refit"]}).to_csv(sys.argv[2].replace(".csv","_preds.csv"),index=False)
