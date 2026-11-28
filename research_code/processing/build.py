"""Build clean nowcasting dataset for Vietnam (GDP quarterly, CPI monthly + predictors)."""
import json,re,pandas as pd,numpy as np
R='/home/user/nc/raw/'; O='/home/user/nc/out/'
idx=pd.period_range('2013-01','2026-11',freq='M')
M=pd.DataFrame(index=idx); M.index.name='month'
def put(name,pairs,fmt):
    s={}
    for k,v in pairs:
        if v is None: continue
        p=pd.Period(fmt(k),freq='M'); s[p]=float(v)
    M[name]=pd.Series(s).reindex(idx)
# ---------- IMF (CPI, ER, trade, reserves) ----------
imf=json.load(open(R+'imf.json')); fi=lambda k:k.replace('-M','-')
put('cpi_index_2024',imf['CPI:VNM.CPI._T.IX.M'],fi)
put('cpi_yoy',imf['CPI:VNM.CPI._T.YOY_PCH_PA_PT.M'],fi)
coicop={'CP01':'food','CP02':'alcohol_tobacco','CP03':'clothing','CP04':'housing_utilities','CP05':'furnishings','CP06':'health','CP07':'transport','CP08':'communication','CP09':'recreation','CP10':'education','CP12':'misc_goods_services'}
for c,n in coicop.items(): put(f'cpi_{n}_yoy',imf[f'CPI:VNM.CPI.{c}.YOY_PCH_PA_PT.M'],fi)
put('usdvnd_avg_imf',imf['ER:VNM.XDC_USD.PA_RT.M'],fi)
put('usdvnd_eop_imf',imf['ER:VNM.XDC_USD.EOP_RT.M'],fi)
put('exports_usd_mn_imf',[(k,None if v is None else v/1e6) for k,v in imf['ITG:VNM.XG.FOB_USD.M']],fi)
put('imports_usd_mn_imf',[(k,None if v is None else v/1e6) for k,v in imf['ITG:VNM.MG.CIF_USD.M']],fi)
put('reserves_exgold_usd_mn',imf['IL:VNM.RXF11_REVS.USD.M'] if 'IL:VNM.RXF11_REVS.USD.M' in imf else [],fi)
# ---------- World Bank GEM ----------
gem=json.load(open(R+'gem.json')); fg=lambda k:k.replace('M','-')
put('exports_usd_mn_gem',gem['M_DXGSRMRCHNSCD']['obs'],fg)
put('imports_usd_mn_gem',gem['M_DMGSRMRCHNSCD']['obs'],fg)
put('stock_index_gem',gem['M_DSTKMKTXN']['obs'],fg)
put('reer_gem',gem['M_REER']['obs'],fg)
# ---------- DBnomics (IMF IFS archive): interest rates, money ----------
db=json.load(open(R+'dbnomics.json'))
def putdb(name,key):
    s=db[key]; put(name,list(zip(s['period'],[None if v=='NA' else v for v in s['value']])),lambda k:k)
putdb('policy_rate_refinancing','IMF/IFS/M.VN.FPOLM_PA')
putdb('lending_rate','IMF/IFS/M.VN.FILR_PA')
putdb('deposit_rate','IMF/IFS/M.VN.FIDR_PA')
putdb('broad_money_vnd_bn','IMF/IFS/M.VN.35L___XDC')
# ---------- NSO text (first releases) ----------
nso=pd.read_csv(R+'nso_monthly_parsed.csv')
nso['p']=pd.PeriodIndex(nso.ref_month,freq='M'); nso=nso.set_index('p')
for c,n in [('iip_yoy','iip_yoy_nso_first'),('retail_yoy','retail_yoy_nso_first'),('retail_bn','retail_vnd_trn_nso_first'),('core_yoy','core_inflation_yoy_nso'),('cpi_yoy_text','cpi_yoy_nso_text'),('iip_q_yoy','iip_quarter_yoy_nso'),('exp_usd_bn','exports_usd_bn_nso_first'),('imp_usd_bn','imports_usd_bn_nso_first'),('fdi_disb_ytd_usd_bn','fdi_disbursed_ytd_usd_bn_nso')]:
    M[n]=nso[c].reindex(idx)
M['nso_report_release_date']=nso['release_date'].reindex(idx)
# CPI: IMF series; months after IMF's last observation filled with NSO headline y/y (flagged)
M['cpi_yoy_source']=np.where(M.cpi_yoy.notna(),'IMF',None)
m_=M.cpi_yoy.isna()&M.cpi_yoy_nso_text.notna()&(M.index>pd.Period('2026-06',freq='M'))
M.loc[m_,'cpi_yoy']=M.loc[m_,'cpi_yoy_nso_text']; M.loc[m_,'cpi_yoy_source']='NSO press release'
M=M.drop(columns=['cpi_yoy_nso_text'])
# IIP: quarter-end months are not reported monthly y/y in NSO quarterly reports -> impute m3 = 3*q - m1 - m2 (flagged)
M['iip_yoy_imputed_flag']=0
for p in M.index[M.index.month%3==0]:
    q=M.at[p,'iip_quarter_yoy_nso']; m1,m2=M.at[p-2,'iip_yoy_nso_first'],M.at[p-1,'iip_yoy_nso_first']
    if pd.isna(M.at[p,'iip_yoy_nso_first']) and pd.notna(q) and pd.notna(m1) and pd.notna(m2):
        M.at[p,'iip_yoy_nso_first']=round(3*q-m1-m2,1); M.at[p,'iip_yoy_imputed_flag']=1
# retail level parser sometimes picks YTD cumulative (> 1.2x neighbours) -> drop those
r=M['retail_vnd_trn_nso_first']; med=r.rolling(5,center=True,min_periods=2).median()
M.loc[r>1.5*med,'retail_vnd_trn_nso_first']=np.nan
# ---------- Exports/imports: spliced series (IMF customs, extended by NSO first estimates) ----------
for x in ['exports','imports']:
    s=M[f'{x}_usd_mn_imf'].copy()
    s=s.fillna(M[f'{x}_usd_mn_gem'])
    s=s.fillna(M[f'{x}_usd_bn_nso_first']*1000)
    M[f'{x}_usd_mn']=s; M[f'{x}_yoy']=100*(s/s.shift(12)-1)
M['trade_balance_usd_mn']=M.exports_usd_mn-M.imports_usd_mn
# ---------- Markets ----------
yh=json.load(open(R+'yahoo.json'))
def ydaily(sym):
    v=yh[sym]; d=pd.DataFrame({'t':v['t'],'c':v['c']}); d['date']=pd.to_datetime(d.t,unit='s').dt.normalize(); return d.dropna().groupby('date').c.last()
fx=ydaily('VND=X'); fx=fx[(fx>15000)&(fx<40000)]
M['usdvnd_avg_market']=fx.groupby(fx.index.to_period('M')).mean().reindex(idx)
vnd=json.load(open(R+'vndirect.json'))
D={}
for s in ['VNINDEX','HNX','VN30','UPCOM']:
    d=pd.DataFrame(vnd[s],columns=['t','close','volume']); d['date']=pd.to_datetime(d.t,unit='s').dt.normalize()
    D[s]=d.set_index('date')[['close','volume']]
vn=D['VNINDEX'].close
vnm=vn.groupby(vn.index.to_period('M')).mean()
ratio=(vnm/M['stock_index_gem']).dropna(); 
M['vnindex_avg']=vnm.reindex(idx)
back=M['stock_index_gem']*ratio.iloc[:24].mean()
M['vnindex_avg']=M['vnindex_avg'].fillna(back)
M['vnindex_eop']=vn.groupby(vn.index.to_period('M')).last().reindex(idx)
M['vnindex_ret_m']=100*np.log(M.vnindex_avg).diff()
M['vnindex_yoy']=100*(M.vnindex_avg/M.vnindex_avg.shift(12)-1)
etf=ydaily('E1VFVN30.VN'); M['vn30etf_e1vfvn30_avg']=etf.groupby(etf.index.to_period('M')).mean().reindex(idx)
etf2=ydaily('VNM'); M['vanEck_vnm_etf_usd_avg']=etf2.groupby(etf2.index.to_period('M')).mean().reindex(idx)
# ---------- Global (FRED monthly averages) ----------
fred=json.load(open(R+'fred.json'))
names={'DCOILBRENTEU':'brent_usd','VIXCLS':'vix','DEXCHUS':'cny_per_usd','DGS10':'us10y_yield','DTWEXBGS':'usd_broad_index','INDPRO':'us_ip_index','CPIAUCSL':'us_cpi_index','FEDFUNDS':'fed_funds_rate','PCOPPUSDM':'copper_usd_t','PRICENPQUSDM':'rice_thai_usd_t','CHNCPIALLMINMEI':'china_cpi_index','XTEXVA01CNM667S':'china_exports_usd_sa'}
for k,n in names.items():
    v=fred.get(k)
    if not isinstance(v,str) or v.startswith('ERR'): continue
    put('g_'+n,[x.split(':') for x in v.split(';')],lambda k:k)
# ---------- Google Trends ----------
gt=json.load(open(R+'gtrends.json')); kw=pd.read_csv(O+'google_trends_keywords.csv')
for _,row in kw.iterrows():
    v=gt[row.keyword_vi]
    M['gt_'+row.id]=pd.Series({pd.Timestamp(t,unit='s').to_period('M'):val for t,val in v}).reindex(idx)
# ---------- Calendar / dummies ----------
tet={2013:'2013-02-10',2014:'2014-01-31',2015:'2015-02-19',2016:'2016-02-08',2017:'2017-01-28',2018:'2018-02-16',2019:'2019-02-05',2020:'2020-01-25',2021:'2021-02-12',2022:'2022-02-01',2023:'2023-01-22',2024:'2024-02-10',2025:'2025-01-29',2026:'2026-02-17'}
M['tet_month']=0
for y,d in tet.items(): M.loc[pd.Period(d[:7],freq='M'),'tet_month']=1
M['covid_2020_2021']=((M.index>=pd.Period('2020-02',freq='M'))&(M.index<=pd.Period('2021-12',freq='M'))).astype(int)
M['covid_lockdown_q3_2021']=M.index.isin(pd.period_range('2021-07','2021-09',freq='M')).astype(int)
# derived growth rates
M['cpi_mom']=100*(M.cpi_index_2024/M.cpi_index_2024.shift(1)-1)
M['usdvnd_yoy']=100*(M.usdvnd_avg_market/M.usdvnd_avg_market.shift(12)-1)
M['reserves_exgold_usd_mn']=M['reserves_exgold_usd_mn']
# drop helper columns that duplicate spliced ones
M=M.drop(columns=['exports_usd_bn_nso_first','imports_usd_bn_nso_first'])
# ---------- Quarterly GDP ----------
Q=pd.read_csv(O+'gdp_quarterly_vintages_manual.csv')
# ---------- Daily ----------
Dd=pd.concat({s:D[s].close for s in D},axis=1); Dd.columns=[c.lower()+'_close' for c in Dd.columns]
Dd['vnindex_volume']=D['VNINDEX'].volume
Dd=Dd.join(fx.rename('usdvnd_market'),how='outer').join(etf.rename('e1vfvn30_etf_close'),how='outer')
Dd=Dd[Dd.index>='2013-01-01']; Dd.index.name='date'
M.to_pickle('/home/user/nc/raw/M.pkl'); Dd.to_pickle('/home/user/nc/raw/D.pkl')
print(M.shape, Dd.shape); print('vn ratio stats',ratio.describe())
print(M.loc['2014-01':].notna().sum().to_string())
