import pandas as pd, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, sys
d=pd.read_csv(sys.argv[1]); t=pd.read_csv(sys.argv[2]); out=sys.argv[3]
base=d[(d.kind=='month_end')&(d.share==0)].rmse.iloc[0]; d['ratio']=d.rmse/base
t['flag']=t.pw>0.05
C={'month_end':('#c0581b','Month-end dating (days early)'),'quarter_start':('#2a5caa','Quarter aggregation (months early)')}
fig,ax=plt.subplots(1,3,figsize=(7.4,2.5))
for k,(col,lab) in C.items():
    g=d[d.kind==k].groupby('share'); x=g.size().index*100
    ax[0].plot(x,g.late.mean(),'o-',ms=2.5,color=col,label=lab)
    ax[1].fill_between(x,g.ratio.quantile(.05),g.ratio.quantile(.95),color=col,alpha=.2,lw=0); ax[1].plot(x,g.ratio.mean(),'o-',ms=2.5,color=col)
    f=t[t.kind==k].groupby('share').flag.mean(); ax[2].plot(f.index*100,f.values*100,'o-',ms=2.5,color=col)
ax[1].axhline(1,color='k',lw=.6)
ax[0].set(title='(a) Source audit (Tier 2)',ylabel='Late slots flagged')
ax[1].set(title='(b) Pooled accuracy',ylabel='RMSE ratio to valid',ylim=(.9,1.05))
ax[2].set(title='(c) Horizon screen (Tier 1)',ylabel='Runs flagged (%)',ylim=(-3,103))
for a in ax:
    a.set_xlabel('Reports re-dated (%)'); a.title.set_fontsize(8.5); a.tick_params(labelsize=7); a.xaxis.label.set_fontsize(7.5); a.yaxis.label.set_fontsize(7.5)
    for s in ('top','right'): a.spines[s].set_visible(False)
ax[1].legend(handles=ax[0].get_lines(),fontsize=6.2,frameon=False,loc='lower left')
fig.tight_layout(); fig.savefig(out+'.png',dpi=300); fig.savefig(out+'.pdf')
