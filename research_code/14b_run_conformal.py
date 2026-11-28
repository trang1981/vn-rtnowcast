exec(open('/home/user/work/conf/conformal_gate.py').read())
ALL=[];ROWS=[];FULL=[]
# Vietnam
V=pd.read_csv(O+'combo_results_gdp_gdp_yoy_latest.csv'); V['key']=V.model
df=run('VNM',V,'ElasticNet','TimesFM-2.5','AR(1)'); FULL.append(df); ROWS+=summarize(df,'VN 2019-26')
# ASEAN pre-sample (holdout) and 2019+
H=pd.read_csv(O+'asean_pre2019_ml.csv'); TF=pd.read_csv(O+'timesfm_asean_2012_2018.csv')
A=pd.read_csv(O+'asean_results.csv')
for c in ['THA','IDN','MYS','PHL']:
    h=H[H.country==c].copy(); h['key']=h.model
    t=TF[TF.country==c].merge(h[h.model=='AR(1)'][['quarter','h','y']],on=['quarter','h']); t['key']='TimesFM-2.5'
    HH=pd.concat([h[h.model.isin(['AR(1)','ElasticNet'])],t]); dh=run(c,HH,'ElasticNet','TimesFM-2.5','AR(1)',stylised=True); dh['set']='holdout'
    FULL.append(dh); ROWS+=summarize(dh,'Holdout 2012-18',samples=('full',))
    a=A[A.country==c].copy(); a['key']=a.model
    pre=(dh.a-dh.b).values  # disagreements 2012-2018 known before 2019
    for lab,pr in [('ASEAN 2019-26',None),('ASEAN 2019-26 +pre-cal',pre)]:
        da=run(c,a[a.model.isin(['AR(1)','ElasticNet','TimesFM-2.5'])],'ElasticNet','TimesFM-2.5','AR(1)',pre=pr,stylised=True); da['set']=lab
        FULL.append(da); ROWS+=summarize(da,lab)
S=pd.DataFrame(ROWS); S.to_csv(O+'table24_conformal_gate.csv',index=False); pd.concat(FULL).to_csv(O+'conformal_gate_results.csv',index=False)
pv=S.pivot_table(index=['set','sample','model'],columns='country',values='rel')
pv['avg4']=pv[[c for c in ['THA','IDN','MYS','PHL'] if c in pv]].mean(1)
pd.set_option('display.width',200); print(pv.round(3).to_string())
print(S[S.model=='CP a=.10'][['set','country','sample','open_rate','DM_p']].round(3).to_string())
