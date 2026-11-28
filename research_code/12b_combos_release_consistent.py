import sys; sys.path.insert(0,'/home/user/work'); sys.path.insert(0,'/home/user/work/cal')
import pandas as pd, numpy as np, lib
from run_cal import nowcast_date
S='/mnt/project-files/nowcasting_data/scripts/'; ND='/mnt/project-files/nowcasting_data/new_data/'; OUT=ND+'calendar_fix/'
DATA='/mnt/project-files/nowcasting_data/'
ns=vars(lib).copy(); exec(open(S+'06_fab_gate_combination.py').read(),ns)
m,qd,kw=lib.load(DATA); rel=lib.make_calendar(m); X,G,th=lib.monthly_features(m,kw)
qrel=pd.to_datetime(qd['first_release_date']).dropna().to_dict()
def sig(idx,h):
    out=[]
    for qq in idx:
        qq=pd.Period(qq,'Q'); nd=nowcast_date(qq,h,qrel); mth=pd.Period(nd,'M')
        la=lib.last_month_available('off',nd,rel); iip=X['off_iip'].loc[:la].dropna()
        out.append({'vix':X['fin_vix'].get(mth,np.nan),'surprise':abs(iip.iloc[-1]-iip.iloc[-13:-1].mean()) if len(iip)>13 else np.nan})
    return pd.DataFrame(out).ffill().bfill()
target=sys.argv[1] if len(sys.argv)>1 else 'gdp_yoy_latest'
N=pd.read_csv(f'cal/res_cal_{target}.csv'); N['quarter']=N.quarter.astype(str)
F=pd.read_csv(ND+f'fm_results_gdp_gdp_yoy_latest.csv'); F=F.rename(columns={'period':'quarter'}) if 'period' in F else F; F['quarter']=F.quarter.astype(str)
if target!='gdp_yoy_latest':   # same FM predictions, evaluated against first-release target
    yy=N.groupby('quarter').y.first(); F['y']=F.quarter.map(yy)
# Chronos-2 + covariates uses month-3 official covariates at old h=3 date in 22 quarters -> proxy with its h=2 nowcast
aff=[str(q) for q in pd.period_range('2019Q1','2024Q2',freq='Q')]
c2=F[(F.model=='Chronos-2')&(F['info']=='b_+covariates')].set_index(['quarter','h']).pred
mask=(F.model=='Chronos-2')&(F['info']=='b_+covariates')&(F.h==3)&F.quarter.isin(aff)
F.loc[mask,'pred']=[c2[(q,2)] for q in F.loc[mask,'quarter']]
if len(sys.argv)>2:   # exact Colab re-run available
    E=pd.read_csv(sys.argv[2]); E['quarter']=E.quarter.astype(str); e=E.set_index('quarter').pred
    F.loc[mask,'pred']=[e[q] for q in F.loc[mask,'quarter']]
ALL=pd.concat([N,F],ignore_index=True); ALL.to_csv(OUT+f'all_models_{target}.csv',index=False)
keep=['AR(1)|-','U-MIDAS|official','ElasticNet|b_+financial','XGBoost|b_+financial','TimesFM-2.5|univariate','Chronos-2|b_+covariates']
R=ALL[(ALL.model+'|'+ALL['info']).isin(keep)].copy(); R['quarter']=R.quarter.apply(lambda s: pd.Period(s,'Q'))
C=ns['run_sage'](R,'quarter',lambda idx,h: sig(idx,h),by='h')
R=pd.concat([R,C],ignore_index=True); R['quarter']=R.quarter.astype(str)
R.to_csv(OUT+f'combo_results_gdp_{target}.csv',index=False)
print('done',R.shape)
