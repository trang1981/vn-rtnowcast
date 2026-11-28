import pandas as pd, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
O='/mnt/project-files/nowcasting_data/new_data/calendar_fix/'
R=pd.read_csv(O+'gate_explain_decomposition.csv')
q=pd.read_csv('/mnt/project-files/nowcasting_data/csv/gdp_quarterly.csv').set_index('quarter')
plt.rcParams.update({'font.family':'serif','font.size':7.5,'axes.spines.top':False,'axes.spines.right':False})
fig=plt.figure(figsize=(6.3,2.3))
gs=fig.add_gridspec(2,2,width_ratios=[1,1.15],height_ratios=[2.3,1],hspace=0.12,wspace=0.32)
a0=fig.add_subplot(gs[0,0]); a1=fig.add_subplot(gs[1,0],sharex=a0); b=fig.add_subplot(gs[:,1])
Q=['2021Q2','2021Q3','2021Q4']; S=R[R.quarter.isin(Q)].sort_values(['quarter','h']); x=np.arange(len(S))
mon=['Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
for i,qq in enumerate(Q):
    a0.hlines(q.loc[qq,'gdp_yoy_first'],3*i-.35,3*i+2.35,color='k',lw=1.6,label='Actual (first release)' if i==0 else None)
    if i: 
        for a in (a0,a1): a.axvline(3*i-.5,color='0.85',lw=.6)
a0.plot(x,S.anchor,'--o',color='#1f77b4',ms=2.5,lw=1,label='TimesFM 2.5 (anchor)')
a0.plot(x,S.EN,':s',color='#d62728',ms=2.5,lw=1.1,label='Elastic Net')
a0.plot(x,S.FAB,'-^',color='#2ca02c',ms=3,lw=1.2,label='FAB-Gate')
a0.set_ylabel('GDP growth, % y/y'); a0.legend(fontsize=5.8,frameon=False,loc='lower left',ncol=2,columnspacing=0.8,handlelength=1.8)
a0.set_title('(a) Nowcasts for 2021Q2–Q4, month by month',fontsize=7.5,loc='left')
for i,qq in enumerate(Q): a0.text(3*i+1,10.2,qq,ha='center',fontsize=6.5,color='0.35')
a0.set_ylim(-15,11); plt.setp(a0.get_xticklabels(),visible=False)
a1.bar(x,S.w,width=.6,color='#2ca02c'); a1.set_ylim(0,1.05); a1.set_ylabel('gate $w_v$'); a1.set_yticks([0,1])
a1.set_xticks(x); a1.set_xticklabels(mon,fontsize=6.5)
# (b) decomposition at gate-open quarters, h=3
G=['Retail sales','Financial markets','Lagged GDP','CPI','Industrial production','Trade','Base: train mean − anchor']
L=['Retail sales','Financial markets','Lagged GDP','CPI','Industrial production','Trade','Base level']
C=['#257de0','#f47230','#00b894','#f2a600','#ee7fac','#008a17','#bdbdbd']
O3=R[(R.h==3)&(R.w>0.5)].set_index('quarter'); xb=np.arange(len(O3))
pos=np.zeros(len(O3)); neg=np.zeros(len(O3))
for g,l,c in zip(G,L,C):
    v=O3[g].values; base=np.where(v>=0,pos,neg)
    b.bar(xb,v,bottom=base,width=.62,color=c,label=l,edgecolor='white',linewidth=.5,hatch='////' if g.startswith('Base') else None)
    pos+=np.clip(v,0,None); neg+=np.clip(v,None,0)
b.scatter(xb,O3['EN − anchor'],marker='D',s=14,color='k',zorder=5,label='Total gap (EN − anchor)')
b.axhline(0,color='0.4',lw=.6); b.set_xticks(xb); b.set_xticklabels([i[2:4]+i[4:] for i in O3.index],fontsize=6.5)
b.set_ylabel('contribution to EN − anchor, pp'); b.set_title('(b) Why the gate opened ($h=3$, $w_v>0.5$)',fontsize=7.5,loc='left')
b.legend(fontsize=5.6,frameon=False,ncol=3,loc='lower left',columnspacing=0.8,handlelength=1.5)
b.set_ylim(-19,11)
fig.savefig('/tmp/tx/fig3_case.pdf',bbox_inches='tight'); fig.savefig('/tmp/icw/fig3.png',dpi=300,bbox_inches='tight')
