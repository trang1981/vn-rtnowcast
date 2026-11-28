"""VIIRS night-time lights cho Việt Nam bằng Python (earthengine-api).
Cách chạy (Anaconda Prompt):
    pip install earthengine-api pandas
    earthengine authenticate          # đăng nhập Google một lần
    python 02_viirs_earth_engine.py --project TEN-CLOUD-PROJECT-CUA-BAN
Kết quả: viirs_vn_national_monthly.csv và viirs_vn_province_monthly.csv trong thư mục hiện tại.
"""
import argparse, ee, pandas as pd

ap = argparse.ArgumentParser(); ap.add_argument('--project', required=True)
ap.add_argument('--start', default='2014-01-01'); ap.add_argument('--end', default='2026-11-01')
ap.add_argument('--min_cf', type=int, default=2); a = ap.parse_args()
ee.Initialize(project=a.project)

col = ee.ImageCollection('NOAA/VIIRS/DNB/MONTHLY_V1/VCMSLCFG').filterDate(a.start, a.end)
vn = ee.FeatureCollection('FAO/GAUL/2015/level0').filter(ee.Filter.eq('ADM0_NAME', 'Viet Nam'))
prov = ee.FeatureCollection('FAO/GAUL/2015/level1').filter(ee.Filter.eq('ADM0_NAME', 'Viet Nam'))

def prep(img):
    cf = img.select('cf_cvg')
    rad = img.select('avg_rad').updateMask(cf.gte(a.min_cf)).max(0).rename('rad')
    return rad.addBands(cf.gte(a.min_cf).rename('valid')).copyProperties(img, ['system:time_start'])

def month_table(fc, name_props):
    rows = []
    dates = col.aggregate_array('system:time_start').getInfo()
    for t in dates:
        img = ee.Image(prep(ee.Image(col.filter(ee.Filter.eq('system:time_start', t)).first())))
        red = ee.Reducer.sum().combine(ee.Reducer.mean(), '', True)
        r = img.reduceRegions(collection=fc, reducer=red, scale=463.83, tileScale=4).getInfo()
        m = pd.Timestamp(t, unit='ms').strftime('%Y-%m')
        for f in r['features']:
            p = f['properties']
            row = {'month': m, 'rad_sum': p.get('rad_sum'), 'rad_mean': p.get('rad_mean'), 'valid_share': p.get('valid_mean')}
            for k in name_props: row[k] = p.get(k)
            rows.append(row)
        print(m, 'ok')
    return pd.DataFrame(rows)

nat = month_table(vn, []); nat.to_csv('viirs_vn_national_monthly.csv', index=False)
pv = month_table(prov, ['ADM1_CODE', 'ADM1_NAME']); pv.to_csv('viirs_vn_province_monthly.csv', index=False)
# Biến đưa vào mô hình: log-difference so với cùng kỳ
import numpy as np
nat['viirs_yoy'] = 100 * (np.log(nat.rad_sum) - np.log(nat.rad_sum.shift(12)))
nat.to_csv('viirs_vn_national_monthly.csv', index=False)
print('Xong. Số tháng:', nat.month.nunique())
