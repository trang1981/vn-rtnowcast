import pandas as pd,numpy as np
O='/mnt/project-files/nowcasting_data/new_data/calendar_fix/'
D=pd.read_csv('en_decomp_raw.csv')
C=pd.read_csv(O+'combo_results_gdp_gdp_yoy_latest.csv')
P=C.pivot_table(index=['quarter','h'],columns='model',values='pred')
W=pd.read_csv(O+'fabC_weights.csv'); W=W[(W.country=='VNM')&(W.variant=='orig')].set_index(['quarter','h']).w
G={'Lagged GDP':['y_lag1'],'Industrial production':['off_iip'],'Retail sales':['off_retail'],'Trade':['off_exports','off_imports'],
   'CPI':['off_cpi'],'Financial markets':['fin_vnindex','fin_usdvnd','fin_vix','fin_brent'],'Horizon':['c_h']}
D=D.set_index(['quarter','h'])
R=pd.DataFrame({k:D[v].sum(axis=1) for k,v in G.items()})
R['Base: train mean − anchor']=D.intercept-P['TimesFM-2.5'].reindex(D.index)
R['EN − anchor']=D.pred-P['TimesFM-2.5'].reindex(D.index)
R['w']=W.reindex(D.index); R['EN']=D.pred; R['anchor']=P['TimesFM-2.5'].reindex(D.index); R['FAB']=P['FAB-Gate (đề xuất)'].reindex(D.index)
R['y']=C.groupby(['quarter','h']).y.first().reindex(D.index)
R.round(3).to_csv(O+'gate_explain_decomposition.csv')
pd.set_option('display.width',250)
print(R[(R.w>0.5)].xs(3,level='h').round(2).to_string())
print(R.loc['2021Q3'].round(2).to_string())
# shares: abs contribution share among indicator groups at gate-open h=3
o=R[(R.w>0.5)]
ind=['Industrial production','Retail sales','Trade','CPI','Financial markets']
print((o[ind+['Lagged GDP']].abs().sum()/o[ind+['Lagged GDP']].abs().sum().sum()).round(3))
