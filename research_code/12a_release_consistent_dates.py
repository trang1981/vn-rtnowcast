"""Issue 1: release-consistent nowcast dates. h-th nowcast date = min(end of month h, GDP(q) first release - 1 day)."""
import sys; sys.path.insert(0,'/home/user/work')
import pandas as pd, numpy as np, lib
DATA='/mnt/project-files/nowcasting_data/'
_orig_rows=lib.quarter_rows
def nowcast_date(q,h,qrel):
    months=pd.period_range(q.asfreq('M','start'),periods=3,freq='M')
    nd=months[h-1].to_timestamp(how='end').normalize()
    r=qrel.get(q)
    if r is not None and r<=nd: nd=r-pd.Timedelta(days=1)
    return nd
def quarter_rows(XM, y, quarters, rel, qrel, horizons=(1,2,3)):
    rows=[]
    for q in quarters:
        months=pd.period_range(q.asfreq('M','start'),periods=3,freq='M')
        for h in horizons:
            nd=nowcast_date(q,h,qrel)
            yl=y.get(q-1,np.nan) if qrel.get(q-1,nd)<=nd else y.get(q-2,np.nan)
            r={'quarter':q,'h':h,'y_lag1':yl}; cache={}
            for c in XM.columns:
                b=c.split('_')[0]
                if b not in cache: cache[b]=lib.last_month_available(b,nd,rel)
                la=cache[b]; s=XM[c].loc[:la].ffill()
                last=s.iloc[-1] if len(s) else np.nan
                vals=[s.get(mm,np.nan) if mm<=la else last for mm in months]
                r[c]=np.nanmean(vals) if np.isfinite(vals).any() else np.nan
                if b=='off':
                    for i,v in enumerate(vals): r[f'{c}_m{i+1}']=v
            r['y']=y.get(q,np.nan); rows.append(r)
    return pd.DataFrame(rows)
if __name__=='__main__':
    m,qd,kw=lib.load(DATA); rel=lib.make_calendar(m)
    qrel=pd.to_datetime(qd['first_release_date']).dropna().to_dict()
    # audit table
    A=[]
    for q in pd.period_range('2019Q1','2026Q3',freq='Q'):
        for h in (1,2,3):
            months=pd.period_range(q.asfreq('M','start'),periods=3,freq='M')
            old=months[h-1].to_timestamp(how='end').normalize(); new=nowcast_date(q,h,qrel)
            A.append({'quarter':str(q),'h':h,'gdp_release':qrel[q].date(),'old_nowcast_date':old.date(),'violates':qrel[q]<=old,
                      'new_nowcast_date':new.date(),'last_official_month_old':str(lib.last_month_available('off',old,rel)),
                      'last_official_month_new':str(lib.last_month_available('off',new,rel)),'gdp_lag_quarter_new':str(q-1 if qrel[q-1]<=new else q-2)})
    A=pd.DataFrame(A); A.to_csv('cal/release_audit.csv',index=False)
    print(A[A.h==3].to_string()); print('violations:',A.violates.sum(),'of',len(A))
    if len(sys.argv)>1:
        lib.quarter_rows=quarter_rows
        R=lib.run_gdp(DATA,target=sys.argv[1]); R.to_csv(f'cal/res_cal_{sys.argv[1]}.csv',index=False)
