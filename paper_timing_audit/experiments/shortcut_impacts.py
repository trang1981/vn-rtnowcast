import pandas as pd, numpy as np, sys
R=sys.argv[1]
F=pd.read_csv(R+'/recovered_ledger_protocol_forecasts.csv')
y=F.y_first; v=F.release_aware; e=y-v; mse=(e**2).mean(); N=len(F)
print('N',N,'valid RMSE',np.sqrt(mse))
for c in ['first_vintage_reference_end','frozen_fixed_lag']:
    d=F[c]-v; A=d.abs()>1e-12; pi=A.mean()
    rho=np.sqrt((d[A]**2).mean()/mse); kappa=np.sqrt((e[A]**2).mean()/mse)
    t1=pi*(d[A]**2).mean()/mse; t2=-2*pi*(e[A]*d[A]).mean()/mse
    obs=((y-F[c])**2).mean()/mse-1
    print(c,'nA',A.sum(),'pi',round(pi,3),'median|d|',round(d[A].abs().median(),3),'max|d|',round(d[A].abs().max(),3),
      '>0.5',int((d[A].abs()>0.5).sum()),'>0.25',int((d[A].abs()>0.25).sum()),'rho',round(rho,3),'kappa',round(kappa,3),
      'terms',round(t1,5),round(t2,5),'obs',round(obs,5),'bound',round(pi*(rho**2+2*kappa*rho),4),
      'RMSEratio',round(np.sqrt(((y-F[c])**2).mean()/mse),4))
    # sign of better/worse per forecast
    dse=(y-F[c])**2-e**2
    print('  lower SE',int((dse[A]<0).sum()),'higher',int((dse[A]>0).sum()))
    # direction change vs valid: does shortcut flip sign of forecast revision relative to previous horizon? skip
    q=F.loc[A,'quarter']; print('  affected quarters',q.nunique(),'from',q.min(),'to',q.max(), ' after2024Q2 share', round((q>'2024Q2').mean(),3))
L=pd.read_csv(R+'/recovered_ledger_late_slots.csv')
for r,g in L.groupby('rule'): print(r,len(g),'after 2024Q2:',int((g.quarter>'2024Q2').sum()),'src months>=2024-07:',int((g.source_reference_month>='2024-07').sum()))
