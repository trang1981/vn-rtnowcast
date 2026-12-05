import sys, json, numpy as np, pandas as pd
root=sys.argv[1]; out=sys.argv[2]
sys.path.insert(0, root+'/work_v47/repo/vn-rtnowcast-main')
from vnrt.gates import cp_gate
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
G=pd.read_csv(root+'/p1_p5_results/p5_amended_18_gate_forecasts.csv')
d=(G.pred_a-G.pred_b).to_numpy(); q=G.quarter.to_numpy(); y=G.y_first.to_numpy()
pand=G.quarter.between('2020Q1','2022Q4').to_numpy()
r=lambda f,m: float(np.sqrt(np.mean((y[m]-f[m])**2)))
alphas=[0.01,0.02,0.03,0.05,0.075,0.10,0.15,0.20,0.25,0.30,0.40,0.50]
rows=[]
mean=G.equal_mean.to_numpy(); allm=np.ones(len(G),bool)
for a in alphas:
    w,p=cp_gate(d,q,a); f=G.pred_b.to_numpy()+w*d
    rows.append(dict(alpha=a,switches=int((w==1).sum()),warmup=int((w==.5).sum()),rmse_all=r(f,allm),rmse_calm=r(f,~pand),rmse_pand=r(f,pand)))
R=pd.DataFrame(rows); R['mean_all']=r(mean,allm); R['mean_calm']=r(mean,~pand); R['mean_pand']=r(mean,pand)
R.to_csv(out+'/alpha_sweep_amended.csv',index=False); print(R.round(3).to_string())
fig,axs=plt.subplots(1,3,figsize=(7.2,2.4),sharex=True)
for ax,(k,t) in zip(axs,[('all','All 93 forecasts'),('calm','Outside 2020–2022 (57)'),('pand','2020–2022 (36)')]):
    ax.plot(R.alpha,R['rmse_'+k],color='#1f3a5f',lw=2,marker='o',ms=4,label='Conformal gate')
    ax.axhline(R['mean_'+k].iloc[0],color='#7a8ca3',lw=1.5,ls='--',label='50:50 mean')
    ax.axvline(0.10,color='#bbbbbb',lw=1,ls=':')
    ax.set_title(t,fontsize=9); ax.tick_params(labelsize=8); ax.grid(axis='y',color='#eeeeee')
    for s in ('top','right'): ax.spines[s].set_visible(False)
    ax.set_xlabel('α',fontsize=9)
axs[0].set_ylabel('RMSE (pp)',fontsize=9); axs[0].legend(fontsize=7,frameon=False)
fig.tight_layout(); fig.savefig(out+'/fig_alpha_sweep.png',dpi=300); fig.savefig(out+'/fig_alpha_sweep.pdf')
