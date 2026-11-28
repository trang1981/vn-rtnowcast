import pandas as pd, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
O='/mnt/project-files/nowcasting_data/new_data/calendar_fix/'
C=pd.read_csv(O+'combo_results_gdp_gdp_yoy_latest.csv'); C=C[C.h==3]
P=C.pivot_table(index='quarter',columns='model',values='pred'); y=C.groupby('quarter').y.first().reindex(P.index)
W=pd.read_csv(O+'fabC_weights.csv'); W=W[(W.country=='VNM')&(W.h==3)]
wo=W[W.variant=='orig'].set_index('quarter').w.reindex(P.index); wc=W[W.variant=='calib'].set_index('quarter').w.reindex(P.index)
x=np.arange(len(P)); plt.rcParams.update({'font.family':'serif','font.size':8})
fig,ax=plt.subplots(2,1,figsize=(6.2,3.9),sharex=True,gridspec_kw={'height_ratios':[2.2,1]})
cv=[i for i,q in enumerate(P.index) if q[:4] in ('2020','2021','2022')]
for a in ax: a.axvspan(cv[0]-.5,cv[-1]+.5,color='0.92',zorder=0)
ax[0].plot(x,y,'k-',lw=1.6,label='Actual'); ax[0].plot(x,P['TimesFM-2.5'],'--',color='#1f77b4',lw=1,label='TimesFM 2.5 (anchor)')
ax[0].plot(x,P['ElasticNet'],':',color='#d62728',lw=1.2,label='Elastic Net (indicators)'); ax[0].plot(x,P['FAB-Gate (đề xuất)'],'-',color='#2ca02c',lw=1.2,label='FAB-Gate')
ax[0].set_ylabel('GDP growth, % y/y'); ax[0].legend(loc='lower left',ncol=2,fontsize=6.5,frameon=False,bbox_to_anchor=(0,1.0))
ax[1].plot(x,wo,'-o',color='#2ca02c',ms=2.5,lw=1,label='FAB-Gate'); ax[1].plot(x,wc,'-s',color='#9467bd',ms=2.5,lw=1,label='FAB-Gate-C')
ax[1].set_ylabel('weight $w_v$'); ax[1].set_ylim(-.05,1.05); ax[1].legend(loc='upper right',fontsize=6.5,frameon=False)
yt=[i for i,q in enumerate(P.index) if q.endswith('Q1')]; ax[1].set_xticks(yt); ax[1].set_xticklabels([P.index[i][:4] for i in yt])
fig.tight_layout(); fig.savefig('/mnt/project-files/icisn2027_submission/fig2_gate.pdf'); fig.savefig('/tmp/icw/fig2.png',dpi=300)
