"""Tier 1 horizon screen: one-sided Wilcoxon test of within-quarter error reduction, on injected and valid designs."""
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, binomtest
import sys
ROOT,OUT=sys.argv[1],sys.argv[2]
PREDS=sys.argv[3] if len(sys.argv)>3 else OUT+'/two_tier_injection_preds.npy'
TAG=sys.argv[4] if len(sys.argv)>4 else ''
D=np.load(PREDS,allow_pickle=True).item(); y=D['y']; nq=len(y)//3
def stats(p):
    e=(y-p).reshape(nq,3); d=np.abs(e[:,0])-np.abs(e[:,2])
    imp=(d>1e-9).sum(); wor=(d<-1e-9).sum()
    pw=wilcoxon(d[np.abs(d)>1e-9],alternative='greater').pvalue if (np.abs(d)>1e-9).sum()>5 else 1.0
    pb=binomtest(int(imp),int(imp+wor),alternative='greater').pvalue if imp+wor>0 else 1.0
    return imp,wor,pw,pb
rows=[]
for (kind,s,dd),p in D['preds'].items():
    imp,wor,pw,pb=stats(p); rows.append(dict(kind=kind,share=s,draw=dd,imp=imp,wor=wor,pw=pw,pb=pb))
T=pd.DataFrame(rows)
T.to_csv(OUT+'/tier1_wilcoxon'+TAG+'.csv',index=False)
T['flag_w']=T.pw>0.05; T['flag_b']=T.pb>0.05
print(T.groupby(['kind','share']).agg(imp=('imp','mean'),wor=('wor','mean'),pw=('pw','median'),flag_w=('flag_w','mean'),flag_b=('flag_b','mean')).round(3).to_string())
if TAG: sys.exit(0)
F=pd.read_csv(ROOT+'/p1_p5_results/p5_amended_18_protocol_forecasts.csv').sort_values(['quarter','h'])
FC=pd.read_csv(OUT+'/forward_cv_p5_amended_18_protocol_forecasts.csv').sort_values(['quarter','h'])
for nm,p in [('valid EN',F.release_aware),('drop sparse',F.exclude_sparse_series),('trailing median',F.trailing_three_observed_median),('forward-CV',FC.release_aware),('50:50 mean',F.equal_mean_replay)]:
    print(nm, stats(p.values))
