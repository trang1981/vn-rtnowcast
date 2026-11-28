"""Cập nhật lại các nguồn API (chạy trên máy cá nhân) – để tái lập / cập nhật bộ dữ liệu.
pip install requests pandas pytrends
python 04_update_api_sources.py
Tạo thư mục update_YYYYMMDD/ với: fred.csv, wb_gem.csv, imf_cpi.csv, imf_er.csv, imf_trade.csv,
vndirect_indices.csv, yahoo_daily.csv, gtrends_draw*.csv
"""
import requests, pandas as pd, time, json, os, datetime as dt
OUT = 'update_' + dt.date.today().strftime('%Y%m%d'); os.makedirs(OUT, exist_ok=True)
H = {'User-Agent': 'Mozilla/5.0 (research data download)'}

# 1) FRED (không cần API key với fredgraph.csv)
FRED = ['DCOILBRENTEU','VIXCLS','DEXCHUS','DGS10','DTWEXBGS','INDPRO','CPIAUCSL','FEDFUNDS','PCOPPUSDM','PRICENPQUSDM','CHNCPIALLMINMEI','XTEXVA01CNM667S']
fr = []
for s in FRED:
    d = pd.read_csv(f'https://fred.stlouisfed.org/graph/fredgraph.csv?id={s}&cosd=2010-01-01', na_values='.')
    d.columns = ['date', s]; d['date'] = pd.to_datetime(d['date']); fr.append(d.set_index('date'))
pd.concat(fr, axis=1).resample('MS').mean().to_csv(f'{OUT}/fred_monthly.csv'); print('FRED ok')

# 2) World Bank Global Economic Monitor (source=15)
GEM = ['CPTOTNSXN','DXGSRMRCHNSCD','DMGSRMRCHNSCD','DPANUSLCU','DSTKMKTXN','REER']
rows = []
for i in GEM:
    j = requests.get(f'https://api.worldbank.org/v2/country/VNM/indicator/{i}?source=15&format=json&frequency=M&date=2010M01:2030M12&per_page=1000', headers=H, timeout=60).json()
    rows += [{'month': o['date'].replace('M','-'), 'indicator': i, 'value': o['value']} for o in j[1] or [] if o['value'] is not None]
pd.DataFrame(rows).pivot(index='month', columns='indicator', values='value').to_csv(f'{OUT}/wb_gem.csv'); print('GEM ok')

# 3) IMF SDMX 2.1 (CPI, tỷ giá, thương mại)
def imf(flow, key):
    j = requests.get(f'https://api.imf.org/external/sdmx/2.1/data/IMF.STA,{flow}/{key}?startPeriod=2010', headers={**H, 'Accept': 'application/json'}, timeout=120).json()
    dims = j['structure']['dimensions']; T = [v['id'] for v in dims['observation'][0]['values']]; out = {}
    for sk, s in j['dataSets'][0]['series'].items():
        name = '.'.join(dims['series'][i]['values'][int(x)]['id'] for i, x in enumerate(sk.split(':')))
        out[name] = {T[int(t)]: (float(o[0]) if o[0] is not None else None) for t, o in s['observations'].items()}
    return pd.DataFrame(out)
imf('CPI', 'VNM.CPI..IX+YOY_PCH_PA_PT.M').to_csv(f'{OUT}/imf_cpi.csv')
imf('ER', 'VNM...M').to_csv(f'{OUT}/imf_er.csv'); imf('ITG', 'VNM...M').to_csv(f'{OUT}/imf_trade.csv'); print('IMF ok')

# 4) VNDirect – chỉ số chứng khoán ngày (từ 08/2017)
vd = {}
for s in ['VNINDEX','HNX','VN30','UPCOM']:
    j = requests.get(f'https://dchart-api.vndirect.com.vn/dchart/history?resolution=D&symbol={s}&from=1356998400&to={int(time.time())}', headers=H, timeout=60).json()
    vd[s.lower()+'_close'] = pd.Series(j['c'], index=pd.to_datetime(j['t'], unit='s').normalize())
pd.DataFrame(vd).to_csv(f'{OUT}/vndirect_indices.csv', index_label='date'); print('VNDirect ok')

# 5) Yahoo Finance – USD/VND, ETF
yh = {}
for s in ['VND=X','E1VFVN30.VN','VNM']:
    j = requests.get(f'https://query1.finance.yahoo.com/v8/finance/chart/{s}?period1=1356998400&period2={int(time.time())}&interval=1d', headers=H, timeout=60).json()['chart']['result'][0]
    yh[s] = pd.Series(j['indicators']['quote'][0]['close'], index=pd.to_datetime(j['timestamp'], unit='s').normalize())
pd.DataFrame(yh).to_csv(f'{OUT}/yahoo_daily.csv', index_label='date'); print('Yahoo ok')

# 6) Google Trends – tải NHIỀU LẦN (khác ngày) rồi lấy trung bình để giảm nhiễu lấy mẫu
from pytrends.request import TrendReq
kw = pd.read_csv('../csv/gtrends_keywords.csv') if os.path.exists('../csv/gtrends_keywords.csv') else pd.read_csv('gtrends_keywords.csv')
py = TrendReq(hl='vi-VN', tz=-420, retries=3, backoff_factor=2)
draw = {}
for _, r in kw.iterrows():
    for a in range(4):
        try:
            py.build_payload([r.keyword_vi], geo='VN', timeframe='2014-01-01 ' + dt.date.today().strftime('%Y-%m-%d'))
            df = py.interest_over_time(); draw['gt_' + r.id] = df[r.keyword_vi]; break
        except Exception as e:
            print(r.keyword_vi, 'thử lại', e); time.sleep(30 * (a + 1))
    time.sleep(5)
n = len([f for f in os.listdir(OUT) if f.startswith('gtrends_draw')]) + 1
pd.DataFrame(draw).to_csv(f'{OUT}/gtrends_draw{n}.csv'); print('Google Trends ok – lần tải', n)
