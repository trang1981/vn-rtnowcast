"""US check of both tiers on ALFRED day-stamped vintages, 2019Q1-2024Q4.
Valid: features as of each monthly cutoff (month end, h=1,2,3).
Leaky: the same model sees the quarter's indicators as of the day before first GDP
release (all three months known), i.e. values from up to ~2 months later.
Tier 2 counts consumed values whose ALFRED release day is after the cutoff;
Tier 1 is the one-sided Wilcoxon test of |e_h1| - |e_h3| > 0."""
import sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
root=Path(sys.argv[1]).resolve(); out=sys.argv[2]
sys.path[:0]=[str(root/"work_v47/repo/vn-rtnowcast-main"),str(root/"work_v47/analysis_release_audit")]
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
from complete_missing_checks import RealTimeSeries, us_aggregate, us_yoy, US_FEATURES
from vnrt.models import elastic_net
src=root/"work_v47/analysis_release_audit/external/us_daily"
ip=RealTimeSeries(src/"INDPRO_periods.csv","INDPRO"); cpi=RealTimeSeries(src/"CPIAUCSL_periods.csv","CPIAUCSL")
rows=pd.read_csv(root/"work_v47/analysis_release_audit/extension_results/us_daily_historical_training_rows.csv")
def feats(q,h,asof,cutoff):
    asof=pd.Timestamp(asof); f={"h":h}; late=0
    for name,s in (("off_ip",ip),("off_cpi",cpi)):
        level,starts=s.asof(asof); yoy=us_yoy(level.sort_index()); f[name]=us_aggregate(yoy,q)
        known=yoy.dropna()
        for mm in pd.period_range(q.asfreq("M","start"),periods=3,freq="M"):
            ref=mm if mm in known.index else known.index[-1]
            late+=sum(1 for p in (ref,ref-12) if starts[p]>pd.Timestamp(cutoff).date().isoformat())
    return f,late
res=[]
for qs in sorted(rows.quarter.unique()):
    q=pd.Period(qs,"Q")
    if q<pd.Period("2019Q1","Q"): continue
    for h in (1,2,3):
        r=rows[(rows.quarter==qs)&(rows.h==h)].iloc[0]; cut=r.cutoff_date
        train=rows[(rows.quarter<qs)&(rows.first_gdp_release_date<=cut)]
        m=elastic_net().fit(train[US_FEATURES],train.y)
        late_day=pd.Timestamp(r.first_gdp_release_date)-pd.Timedelta(days=1)
        fv,lv=feats(q,h,cut,cut); fl,ll=feats(q,h,late_day,cut)
        assert lv==0
        for d in (fv,fl): d["y_lag1"]=r.y_lag1
        p=lambda d: float(m.predict(pd.DataFrame([d])[US_FEATURES])[0])
        res.append(dict(quarter=qs,h=h,y=r.y,valid=p(fv),leaky=p(fl),late_slots=ll))
R=pd.DataFrame(res); R.to_csv(out,index=False)
nq=len(R)//3
for c in ("valid","leaky"):
    e=(R.y-R[c]).to_numpy().reshape(nq,3); d=np.abs(e[:,0])-np.abs(e[:,2]); d=d[np.abs(d)>1e-9]
    print(c,"RMSE",round(float(np.sqrt(np.mean((R.y-R[c])**2))),3),"h1/h3",[round(float(np.sqrt(np.mean(e[:,k]**2))),3) for k in (0,2)],
          "improve",int((d>0).sum()),"of",len(d),"Wilcoxon p",round(float(wilcoxon(d,alternative="greater").pvalue),4))
print("late slots (Tier 2):",int(R.late_slots.sum()),"in",int((R.late_slots>0).sum()),"of",len(R),"forecasts")
