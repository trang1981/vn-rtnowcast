"""Figure: leakage-injection dose response (V5.2 main figure)."""
import sys; import pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
d=pd.read_csv(sys.argv[1]); out=sys.argv[2]
g=d.groupby("share"); q=lambda p:(lambda x:x.quantile(p))
L=g.late_slots.agg(["mean",q(.05),q(.95)]); R=g.rmse_ratio.agg(["mean",q(.05),q(.95)])
fig,ax=plt.subplots(1,2,figsize=(7.2,2.7))
x=L.index*100
ax[0].fill_between(x,L.iloc[:,1],L.iloc[:,2],color="#c6d4e8"); ax[0].plot(x,L["mean"],"o-",color="#2a5caa",ms=3)
ax[0].set(xlabel="Reports re-dated to month end (%)",ylabel="Late slots flagged by ledger",title="(a) Audit: detection grows with dose")
import numpy as np
ub=np.sqrt(1+g.bound.mean()); lb=np.sqrt(np.clip(1-g.bound.mean(),0,None))
ax[1].fill_between(x,lb,ub,color="#eeeeee",label="Prop. 1 bound")
ax[1].fill_between(x,R.iloc[:,1],R.iloc[:,2],color="#f3c9a8",label="5–95% of draws")
ax[1].plot(x,R["mean"],"o-",color="#c0581b",ms=3,label="mean"); ax[1].axhline(1,color="k",lw=.6)
ax[1].set(xlabel="Reports re-dated to month end (%)",ylabel="RMSE ratio (leaky / valid)",title="(b) Accuracy: no signal",ylim=(.9,1.1))
ax[1].legend(fontsize=7,frameon=False,loc="upper left")
for a in ax: a.title.set_fontsize(9); a.tick_params(labelsize=8); a.xaxis.label.set_fontsize(8); a.yaxis.label.set_fontsize(8)
fig.tight_layout(); fig.savefig(out+".png",dpi=300); fig.savefig(out+".pdf")
