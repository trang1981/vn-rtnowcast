"""Summarise the leakage injection by model family: RMSE ratio, late slots, horizon-diagnostic warning rate, conclusion flip."""
import sys, numpy as np, pandas as pd
from scipy.stats import wilcoxon
out_dir, fams = sys.argv[1], sys.argv[2].split(',')
rows=[]
for f in fams:
    T=pd.read_csv(f'{out_dir}/fam_{f}.csv') if f!='elastic_net' else pd.read_csv(f'{out_dir}/detect.csv')
    D=np.load(f'{out_dir}/fam_{f}_preds.npy' if f!='elastic_net' else f'{out_dir}/detect_preds.npy',allow_pickle=True).item()
    y=D['y']; nq=len(y)//3
    def pw(p):
        e=(y-p).reshape(nq,3); d=np.abs(e[:,0])-np.abs(e[:,2]); d=d[np.abs(d)>1e-9]
        return wilcoxon(d,alternative='greater').pvalue if len(d)>5 else 1.0
    base=T[(T.share==0)].iloc[0]
    for (k,s),g in T.groupby(['kind','share']):
        ps=[pw(D['preds'][(k,s,dd)]) for dd in g.draw]
        rows.append(dict(family=f,kind=k,share=s,late=g.late.mean(),ratio_min=(g.rmse/base.rmse).min(),ratio_max=(g.rmse/base.rmse).max(),
            rmse_h1=g.rmse_h1.mean(),rmse_h3=g.rmse_h3.mean(),G=g.G.mean(),rev=g.mean_rev.mean(),diag_flag=np.mean(np.array(ps)>0.05)))
R=pd.DataFrame(rows); R.to_csv(f'{out_dir}/family_summary.csv',index=False)
pd.set_option('display.width',200)
for f in fams:
    r=R[R.family==f]; print('\n==',f); print(r[r.share.isin([0,0.1,0.5,0.8,1.0])].round(3).to_string(index=False))
