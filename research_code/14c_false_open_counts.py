import pandas as pd, numpy as np
O='/mnt/project-files/nowcasting_data/new_data/calendar_fix/'
R=pd.read_csv(O+'conformal_gate_results.csv'); R['set']=R.set.fillna('VN 2019-26')
R=R[R.set!='ASEAN 2019-26']; R['covid']=R.quarter.astype(str).str[:4].isin(['2020','2021','2022'])
out=[]
for al in (5,10,20):
    for hs,lab in [((1,2,3),'all h'),((3,),'h=3')]:
        D=R[R.h.isin(hs)&(R[f'w{al}']!=0.5)]
        for s,g in list(D.groupby('set'))+[('pooled',D)]:
            c=g[~g.covid]; v=g[g.covid]
            out.append({'alpha':al/100,'horizons':lab,'set':s,'calm_open':int((c[f'w{al}']==1).sum()),'calm_n':len(c),'calm_rate':(c[f'w{al}']==1).mean(),
                        'covid_open':int((v[f'w{al}']==1).sum()),'covid_n':len(v),'covid_rate':(v[f'w{al}']==1).mean() if len(v) else np.nan})
T=pd.DataFrame(out); T.to_csv(O+'table25_cp_false_open_counts.csv',index=False)
pd.set_option('display.width',200); print(T.round(3).to_string())
B=R[R[f'w10']==0.5]; print('burn-in excluded:',len(B), B.groupby('set').size().to_dict())
