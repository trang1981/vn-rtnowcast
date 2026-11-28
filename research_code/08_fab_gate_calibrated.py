# ---------- I. FAB-Gate-C: ngưỡng tự hiệu chỉnh từ phân phối độ lệch quá khứ (chạy trên dự báo đã lưu của 06 và 07) ----------
# Thiết kế CỐ ĐỊNH TRƯỚC khi chạy (26/11/2026), dựa trên chẩn đoán báo động giả ở ASEAN:
#   z_t = |(a_t − b_t) − m_t| / s_t,  m_t = trung vị, s_t = 1.4826·MAD của các độ lệch quá khứ d_j = a_j − b_j (j < t, cùng h)
#   w_t = σ(κ (z_t − τ)),  τ = 2, κ = 2  (ngưỡng tuyệt đối m_t ± 2 s_t do phân phối độ lệch trong mẫu huấn luyện quyết định)
#   d_j không cần GDP thực tế -> không có vấn đề lịch công bố; w = 0.5 cho 4 kỳ đầu.
# Biến thể phụ (báo cáo đầy đủ, không chọn theo kết quả):
#   V1 'joint':  s_t = sqrt(s_a² + s_b²), s_a, s_b = 1.4826·MAD sai số quá khứ của từng chuyên gia (kỳ đã công bố), không trừ trung vị
#   V3 'quant':  thang s_t như bản gốc (MAD sai số neo), ngưỡng τ_t = phân vị 90% của |a_j − b_j|/s_j quá khứ (tối thiểu 2)
import numpy as np, pandas as pd, sys
sys.path.insert(0, '/home/user/work')

def sig(x): return 1 / (1 + np.exp(-x))
def mad(x): x = np.asarray(x, float); return 1.4826 * np.median(np.abs(x - 0)) if len(x) else np.nan
def madc(x): x = np.asarray(x, float); return 1.4826 * np.median(np.abs(x - np.median(x)))

def fab(a, b, y, avail, variant='orig', tau=2.0, kappa=2.0, min_obs=4):
    """avail[t] = số kỳ đầu có GDP thực tế đã công bố tại thời điểm nowcast t."""
    T = len(y); w = np.full(T, .5); zs = np.full(T, np.nan); taus = np.full(T, np.nan); zhist = []
    for t in range(T):
        k = avail[t]; eb = b[:k] - y[:k]; ea = a[:k] - y[:k]; d = a[:t] - b[:t]; tt = tau
        if variant == 'orig':
            ok = k >= min_obs; s = mad(eb) if ok else np.nan; z = abs(a[t] - b[t]) / s if ok and s > 0 else np.nan
        elif variant == 'calib':
            ok = t >= min_obs; s = madc(d) if ok else np.nan; z = abs(a[t] - b[t] - np.median(d)) / s if ok and s > 0 else np.nan
        elif variant == 'joint':
            ok = k >= min_obs; s = np.sqrt(mad(ea)**2 + mad(eb)**2) if ok else np.nan; z = abs(a[t] - b[t]) / s if ok and s > 0 else np.nan
        elif variant == 'quant':
            ok = k >= min_obs; s = mad(eb) if ok else np.nan; z = abs(a[t] - b[t]) / s if ok and s > 0 else np.nan
            if ok and len(zhist) >= min_obs: tt = max(tau, np.quantile(zhist, .9))
        if np.isfinite(z): w[t] = sig(kappa * (z - tt)); zs[t] = z; taus[t] = tt
        if variant == 'quant' and np.isfinite(z): zhist.append(z)
        elif variant == 'quant' and k >= min_obs: pass
    return b + w * (a - b), w, zs, taus

import pandas as pd, numpy as np
from scipy import stats
ND='/mnt/project-files/nowcasting_data/new_data/'
COVID=('2020','2021','2022')
def dm(e1,e2,h=1):
    d=e1**2-e2**2; T=len(d); db=d.mean(); g0=((d-db)**2).mean(); v=g0/T
    st=db/np.sqrt(v); k=np.sqrt((T+1-2*h+h*(h-1)/T)/T); st*=k
    return 2*stats.t.sf(abs(st),T-1)
def boot(e1,e2,B=5000,block=3,seed=0):
    rng=np.random.default_rng(seed); T=len(e1); r0=np.sqrt((e1**2).mean()/(e2**2).mean()); rs=[]
    for _ in range(B):
        ix=[]
        while len(ix)<T:
            s=rng.integers(T); ix+=[(s+j)%T for j in range(rng.geometric(1/block))]
        ix=np.array(ix[:T]); rs.append(np.sqrt((e1[ix]**2).mean()/(e2[ix]**2).mean()))
    rs=np.array(rs); return r0,np.quantile(rs,.05),np.quantile(rs,.95),(rs>=1).mean()
VARS={'orig':'FAB-Gate (τ=2, anchor MAD)','calib':'FAB-Gate-C (calibrated, main)','joint':'FAB-Gate-J (joint scale)','quant':'FAB-Gate-Q (quantile τ)'}
def build(R, country, stylised):
    R=R.copy(); R['ex']=R.model+'|'+R['info']; out=[]; wl=[]
    for h in (1,2,3):
        D=R[R.h==h]; P=D.pivot_table(index='quarter',columns='ex',values='pred').sort_index(); y=D.groupby('quarter').y.first().reindex(P.index).values
        a=P['ElasticNet|b_+financial'].values; b=P['TimesFM-2.5|univariate'].values; T=len(y)
        avail=np.maximum(np.arange(T)-(1 if (stylised and h==1) else 0),0)
        base={'AR(1)':P['AR(1)|-'].values,'Elastic Net':a,'TimesFM 2.5':b,'Mean (EN, TimesFM)':(a+b)/2}
        if 'XGBoost|b_+financial' in P: base['XGBoost']=P['XGBoost|b_+financial'].values
        for v,nm in VARS.items():
            p,w,z,tt=fab(a,b,y,avail,v); base[nm]=p
            wl.append(pd.DataFrame({'country':country,'h':h,'quarter':P.index,'variant':v,'w':w,'z':z,'tau':tt}))
        for nm,p in base.items():
            for i,q in enumerate(P.index): out.append({'country':country,'quarter':q,'h':h,'model':nm,'y':y[i],'pred':p[i]})
    return pd.DataFrame(out), pd.concat(wl)
V=pd.read_csv(ND+'combo_results_gdp_gdp_yoy_latest.csv'); V['country']='VNM'
A=pd.read_csv(ND+'asean_results.csv')
res=[];wls=[]
r,w=build(V,'VNM',False); res.append(r); wls.append(w)
for c in ['THA','IDN','MYS','PHL']:
    r,w=build(A[A.country==c],c,True); res.append(r); wls.append(w)
R=pd.concat(res); W=pd.concat(wls)
R.to_csv(ND+'fabC_results.csv',index=False); W.to_csv(ND+'fabC_weights.csv',index=False)
rows=[]; brow=[]
for (c,h),D in R.groupby(['country','h']):
    for samp in ('full','exCOVID'):
        S=D if samp=='full' else D[~D.quarter.str[:4].isin(COVID)]
        P=S.pivot_table(index='quarter',columns='model',values='pred'); y=S.groupby('quarter').y.first().reindex(P.index).values
        ear=P['AR(1)'].values-y
        for m in P:
            e=P[m].values-y
            rows.append({'country':c,'h':h,'sample':samp,'model':m,'n':len(y),'rel_RMSE_AR':np.sqrt((e**2).mean()/(ear**2).mean()),'DM_p':np.nan if m=='AR(1)' else dm(e,ear,1)})
        if h==3:
            for m in ['FAB-Gate-C (calibrated, main)']:
                for vs in ['AR(1)','Elastic Net','TimesFM 2.5','Mean (EN, TimesFM)','FAB-Gate (τ=2, anchor MAD)']:
                    r0,lo,hi,p=boot(P[m].values-y,P[vs].values-y)
                    brow.append({'country':c,'sample':samp,'model':m,'vs':vs,'ratio':r0,'lo90':lo,'hi90':hi,'boot_p':p})
T=pd.DataFrame(rows); B=pd.DataFrame(brow)
T.to_csv(ND+'table18_fabC_all.csv',index=False); B.to_csv(ND+'table19_bootstrap_fabC.csv',index=False)
pd.set_option('display.width',250)
for samp in ('full','exCOVID'):
  for h in (1,2,3):
    X=T[(T['sample']==samp)&(T.h==h)].pivot_table(index='model',columns='country',values='rel_RMSE_AR')
    X['avg4']=X[['THA','IDN','MYS','PHL']].mean(1); print(samp,'h',h); print(X.round(3).sort_values('avg4')); print()
print(B.round(3).to_string())
