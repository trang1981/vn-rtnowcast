import sys, numpy as np, pandas as pd
R=sys.argv[1]
G=pd.read_csv(R+'/recovered_ledger_gate_forecasts.csv'); B=pd.read_csv(R+'/p1_baseline_93_forecasts.csv')
G=G.merge(B[['quarter','h']+[c for c in B.columns if c.lower().startswith(('ar','random','rw'))]],on=['quarter','h'])
print(G.columns[-4:].tolist())
def ci(a,b,y,seed=21,n=5000):
    a=(a-y).to_numpy().reshape(-1,3); b=(b-y).to_numpy().reshape(-1,3); rng=np.random.default_rng(seed); t=len(a); out=[]
    for _ in range(n):
        ix=[]
        while len(ix)<t:
            s=int(rng.integers(t)); ix.extend((s+np.arange(rng.geometric(1/3))).tolist())
        ix=np.asarray(ix[:t])%t; out.append(np.sqrt((a[ix]**2).mean()/(b[ix]**2).mean()))
    return np.sqrt((a**2).mean()/(b**2).mean()), np.quantile(out,[.05,.95]), np.mean(np.array(out)>=1)
G=G.sort_values(['quarter','h']).reset_index(drop=True); y=G.y_first
arc=[c for c in G.columns if c.lower().startswith('ar')][0]
for nm,c in [('EN','pred_a'),('TimesFM','pred_b'),('AR1',arc)]:
    r,q,p=ci(G.equal_mean,G[c],y); print('mean/'+nm, round(r,3), q.round(3), 'share>=1', round(p,3))
post=G.quarter>='2025Q4'
for c in ['pred_a','pred_b','equal_mean',arc]: print('post-release',c, round(np.sqrt(((y[post]-G[c][post])**2).mean()),3), post.sum())
calm=~G.quarter.between('2020Q1','2022Q4')
for c in ['pred_a','pred_b','equal_mean',arc]: print('calm',c, round(np.sqrt(((y[calm]-G[c][calm])**2).mean()),3))
