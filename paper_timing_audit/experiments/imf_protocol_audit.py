"""Apply the Tier-2 audit to the timing assumption of a published study
(IMF WP/25/252: indicators 'assumed available at the end of each quarter').
(a) compare quarter end with Vietnam's first GDP release and month-3 report days;
(b) replay the third-cutoff nowcast with all three months treated as known."""
import sys, os, warnings
os.chdir(sys.argv[1]); sys.path.insert(0, os.getcwd()); warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import recovered_ledger_protocol as P
from recovered_ledger_protocol import vn_asof_row, VN_FEATURES, make_calendar, nowcast_date, design, elastic_net
monthly,y,gr,ledger=P.amend(); real=make_calendar(monthly); months=list(real.index)
rows=[]
for q in pd.period_range("2015Q1","2026Q3",freq="Q"):
    qe=q.to_timestamp(how="end").normalize(); m3=q.asfreq("M","end")
    rows.append(dict(quarter=str(q),quarter_end=qe.date(),gdp_first_release=pd.Timestamp(gr[q]).date(),
                     month3_report=pd.Timestamp(real[m3]).date(),gdp_published_by_quarter_end=pd.Timestamp(gr[q])<=qe,
                     month3_with_or_after_gdp=pd.Timestamp(real[m3])>=pd.Timestamp(gr[q]),
                     month3_after_quarter_end=pd.Timestamp(real[m3])>qe))
T=pd.DataFrame(rows); T.to_csv(sys.argv[2]+"_timing.csv",index=False)
w=T[(T.quarter>="2018Q1")&(T.quarter<="2024Q2")]
print("IMF window 2018Q1-2024Q2:",len(w),"quarters; GDP already published by quarter end:",int(w.gdp_published_by_quarter_end.sum()),
      "; month-3 report released with or after GDP:",int(w.month3_with_or_after_gdp.sum()))
x=T[T.quarter>="2019Q1"]; print("2019Q1-2026Q3:",len(x),"GDP by quarter end:",int(x.gdp_published_by_quarter_end.sum()),"month-3 after quarter end:",int(x.month3_after_quarter_end.sum()))
# replay: all three months treated as known at the third cutoff
pseudo=pd.Series({m:min(real[m], m.asfreq("Q").asfreq("M","start").to_timestamp(how="start")) for m in months})
out=[]
for q in pd.period_range("2019Q1","2026Q3",freq="Q"):
    X,train,test=design(q,monthly,y,real,gr); m=elastic_net().fit(train[VN_FEATURES],train.y)
    day=nowcast_date(q,3,gr)
    rv,_=vn_asof_row(q,3,day,X,y,real,gr); rl,tr=vn_asof_row(q,3,day,X,y,pseudo,gr,trace=True)
    late=sum(1 for t in tr if t["source_reference_month"] and real[pd.Period(t["source_reference_month"],"M")]>day)
    out.append(dict(quarter=str(q),y=float(y[q]),valid=float(m.predict(pd.DataFrame([rv])[VN_FEATURES])[0]),
                    all_months_known=float(m.predict(pd.DataFrame([rl])[VN_FEATURES])[0]),late_slots=late))
O=pd.DataFrame(out); O.to_csv(sys.argv[2]+"_replay.csv",index=False)
r=lambda c: float(np.sqrt(np.mean((O.y-O[c])**2)))
print("third-cutoff RMSE valid",round(r("valid"),3),"all-months-known",round(r("all_months_known"),3),"late slots",int(O.late_slots.sum()),"in",int((O.late_slots>0).sum()),"quarters")
