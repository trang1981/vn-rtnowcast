import sys; sys.path.insert(0,'/home/user/work'); import pandas as pd, numpy as np, lib
sys.argv=['x']; exec(open('/home/user/work/run_fab2.py').read().split("VARS=")[0])  # dm, boot
O='/mnt/project-files/nowcasting_data/new_data/calendar_fix/'; COV=('2020','2021','2022')
ns=vars(lib).copy(); exec(open('/mnt/project-files/nowcasting_data/scripts/06_fab_gate_combination.py').read(),ns)
C=pd.read_csv(O+'combo_results_gdp_gdp_yoy_latest.csv'); C['ex']=C.model
FC=pd.read_csv(O+'fabC_results.csv'); FC=FC[(FC.country=='VNM')&(FC.h==3)&(FC.model=='FAB-Gate-C (calibrated, main)')]
def P(h,ex=False,src=C):
    D=src[src.h==h]; 
    if ex: D=D[~D.quarter.str[:4].isin(COV)]
    p=D.pivot_table(index='quarter',columns='ex',values='pred'); y=D.groupby('quarter').y.first().reindex(p.index); return p,y
for ex in (False,True):
    p,y=P(3,ex); fc=FC.set_index('quarter').pred.reindex(p.index)
    e=lambda c:(p[c]-y).values
    fab=e('FAB-Gate (đề xuất)')
    print('ex' if ex else 'full')
    for c in ['Mean','ElasticNet','TimesFM-2.5','Oracle COVID (EN khi COVID, TimesFM khi khác)','Median']:
        print('  FAB vs',c,np.round(boot(fab,e(c)),3))
    print('  FABC vs TimesFM',np.round(boot((fc-y).values,e('TimesFM-2.5')),3),' FABC vs Mean4',np.round(boot((fc-y).values,e('Mean')),3))
    L=(p.sub(y,axis=0)**2); L=L.loc[:,~L.T.duplicated()]
    pv=ns['mcs'](L,0.10); print('  MCS kept:',[k for k,v in pv.items() if v>=0.10])
for h in (1,2):
    p,y=P(h); ar=(p['AR(1)']-y)
    print('h',h,{c:round(np.sqrt(((p[c]-y)**2).mean()/(ar**2).mean()),3) for c in ['FAB-Gate (đề xuất)','Mean','TimesFM-2.5','ElasticNet']})
p,y=P(3); a=p['ElasticNet'].values; b=p['TimesFM-2.5'].values
out,w=ns['fab_gate'](a,b,y.values); print('weights',dict(zip(p.index,np.round(w,2))))
for tau in (1,1.5,2,2.5,3):
    pr,_=ns['fab_gate'](a,b,y.values,tau=tau); e=pr-y.values; ear=(p['AR(1)']-y).values; m=~p.index.str[:4].isin(COV)
    print('tau',tau,round(np.sqrt((e**2).mean()/(ear**2).mean()),3),round(np.sqrt((e[m]**2).mean()/(ear[m]**2).mean()),3))
A=pd.read_csv(O+'all_models_gdp_yoy_latest.csv'); A['quarter']=A.quarter.apply(lambda s:pd.Period(s,'Q'))
A3=A[A.h==3]; print(ns['leakage_table'](A3,'quarter','AR(1)','Q').to_string())
# first-release target
C1=pd.read_csv(O+'combo_results_gdp_gdp_yoy_first.csv'); C1['ex']=C1.model
for ex in (False,True):
    p,y=P(3,ex,C1); ar=(p['AR(1)']-y)
    print('FIRST',ex,len(y),{c:round(np.sqrt(((p[c]-y)**2).mean()/(ar**2).mean()),3) for c in ['FAB-Gate (đề xuất)','Mean','TimesFM-2.5','ElasticNet','Oracle COVID (EN khi COVID, TimesFM khi khác)']})
