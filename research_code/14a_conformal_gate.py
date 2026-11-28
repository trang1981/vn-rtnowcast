"""Conformal FAB-Gate (FAB-Gate-CP), pre-specified 27/11/2026 before evaluation.
Nonconformity of disagreement d=a-b at nowcast (q,h): r = |d - m|, m = median of {calibration set U current}.
Calibration set = every disagreement from strictly EARLIER quarters (any h) [amended 27/11 after a first run: same-quarter earlier horizons were
excluded because they reflect the same shock and break exchangeability],
including pre-sample quarters when available. Conformal p-value p = #{j in cal U cur : r_j >= r_cur} / (n+1).
Gate: w = 1 if p <= alpha else 0 (alpha = 0.10 main). w = 0.5 while n+1 < 1/alpha (gate cannot yet reach level alpha).
Guarantee: if disagreements are exchangeable in the absence of a break, P(gate opens) <= alpha (finite sample)."""
import numpy as np, pandas as pd, sys
sys.path.insert(0,'/home/user/work'); import lib
from fab2 import fab
exec(open('/home/user/work/run_fab2.py').read().split("VARS=")[0])
O='/mnt/project-files/nowcasting_data/new_data/calendar_fix/'; COVID=('2020','2021','2022')
def cp_gate(d, qidx, alpha=0.10, pre=()):
    """d: disagreements in chronological nowcast order; qidx: quarter label per item.
    Calibration = items from strictly earlier quarters (same-quarter earlier horizons share the same shock, so they are excluded)."""
    pre=list(pre); w=np.full(len(d),.5); p=np.full(len(d),np.nan); qidx=np.asarray(qidx)
    for t in range(len(d)):
        cal=np.array(pre+list(d[:t][qidx[:t]!=qidx[t]])); n=len(cal)
        if n+1 < 1/alpha: continue
        allv=np.append(cal,d[t]); m=np.median(allv); r=np.abs(allv-m)
        p[t]=(r>=r[-1]).sum()/(n+1); w[t]=1.0 if p[t]<=alpha else 0.0
    return w,p
def panel(R,a_key,b_key):
    """R long: quarter,h,model,info?,y,pred -> wide sorted by (quarter,h)"""
    P=R.pivot_table(index=['quarter','h'],columns='key',values='pred').sort_index()
    y=R.groupby(['quarter','h']).y.first().reindex(P.index)
    return P,y
def run(country,R,a_key,b_key,ar_key,pre=None,alphas=(0.05,0.10,0.20),stylised=False):
    P,y=panel(R,a_key,b_key); a=P[a_key].values; b=P[b_key].values; d=a-b
    pred=d0=None; out=[]
    pre_d=[] if pre is None else list(pre)
    res={}
    for al in alphas:
        w,p=cp_gate(d,P.index.get_level_values(0).astype(str),al,pre_d); res[al]=(b+w*(a-b),w,p)
    df=P.reset_index()[['quarter','h']].copy(); df['country']=country; df['y']=y.values; df['a']=a; df['b']=b; df['ar']=P[ar_key].values
    for al,(pr,w,p) in res.items(): df[f'cp{int(al*100)}']=pr; df[f'w{int(al*100)}']=w; df[f'p{int(al*100)}']=p
    # FAB and FAB-C by horizon for comparison
    df['fab']=np.nan; df['fabc']=np.nan
    for h in (1,2,3):
        m=df.h==h; D=df[m]; T=m.sum(); yy=D.y.values
        if stylised: avail=np.maximum(np.arange(T)-(1 if h==1 else 0),0)
        else: avail=np.arange(T)
        df.loc[m,'fab']=fab(D.a.values,D.b.values,yy,avail,'orig')[0]; df.loc[m,'fabc']=fab(D.a.values,D.b.values,yy,avail,'calib')[0]
    df['mean']=(df.a+df.b)/2
    return df
def summarize(df,label,h=3,samples=('full','ex')):
    rows=[]
    D0=df[df.h==h]
    for s in samples:
        D=D0 if s=='full' else D0[~D0.quarter.astype(str).str[:4].isin(COVID)]
        ea=(D.ar-D.y).values
        for k,nm in [('b','TimesFM'),('a','Elastic Net'),('mean','Mean'),('fab','FAB-Gate'),('fabc','FAB-Gate-C'),('cp5','CP a=.05'),('cp10','CP a=.10'),('cp20','CP a=.20')]:
            e=(D[k]-D.y).values; rows.append({'set':label,'country':D.country.iloc[0],'sample':s,'model':nm,'n':len(e),'rel':np.sqrt((e**2).mean()/(ea**2).mean()),'DM_p':dm(e,ea),
                     'open_rate':(D['w10']==1).mean() if nm=='CP a=.10' else np.nan})
    return rows
