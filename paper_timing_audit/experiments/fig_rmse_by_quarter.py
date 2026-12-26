import sys, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
G=pd.read_csv(sys.argv[1]+'/recovered_ledger_gate_forecasts.csv'); out=sys.argv[2]
q=sorted(G.quarter.unique()); x=np.arange(len(q))
def qr(c): return G.groupby('quarter').apply(lambda g: np.sqrt(((g.y_first-g[c])**2).mean())).reindex(q)
S=pd.DataFrame({'Elastic Net':qr('pred_a'),'TimesFM 2.5':qr('pred_b'),'50:50 mean':qr('equal_mean')})
S.to_csv(out+'/rmse_by_quarter_recovered.csv')
fig,ax=plt.subplots(figsize=(7.2,2.5))
ax.axvspan(x[q.index('2020Q1')]-.5,x[q.index('2022Q4')]+.5,color='#f2f2f2',lw=0)
for (c,col,ls,mk) in [('Elastic Net','#1f3a5f','-','o'),('TimesFM 2.5','#c0763a','-','s'),('50:50 mean','#7a8ca3','--','')]:
    ax.plot(x,S[c],color=col,lw=1.8,ls=ls,marker=mk or None,ms=3.5,label=c)
ax.set_ylabel('RMSE (pp)',fontsize=8); ax.set_ylim(0,12)
ax.set_xticks(x[::4]); ax.set_xticklabels([q[i] for i in range(0,len(q),4)],fontsize=7); ax.tick_params(labelsize=7)
for s in ('top','right'): ax.spines[s].set_visible(False)
ax.grid(axis='y',color='#eeeeee'); ax.legend(fontsize=7,frameon=False,ncol=3,loc='lower center',bbox_to_anchor=(0.5,1.0))
ax.text(x[q.index('2020Q1')]-0.3,11,'2020–2022',fontsize=7,color='#666666',ha='left')
fig.tight_layout(); fig.savefig(out+'/fig_rmse_by_quarter.png',dpi=300); fig.savefig(out+'/fig_rmse_by_quarter.pdf')
print(S.round(2).to_string())
