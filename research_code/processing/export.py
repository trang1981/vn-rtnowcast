import pandas as pd,numpy as np,json
O='/home/user/nc/out/'
M=pd.read_pickle('/home/user/nc/raw/M.pkl'); D=pd.read_pickle('/home/user/nc/raw/D.pkl')
Q=pd.read_csv(O+'gdp_quarterly_vintages_manual.csv')
kw=pd.read_csv(O+'google_trends_keywords.csv')
# order columns
first=['nso_report_release_date']
M=M.copy()[[c for c in M.columns if c not in first]+first]
M=M.reset_index(); M['month']=M['month'].astype(str)
D=D.reset_index(); D['date']=D['date'].dt.strftime('%Y-%m-%d')
CB={ # name: (mô tả, đơn vị, nguồn, ghi chú)
'cpi_index_2024':('Chỉ số giá tiêu dùng (CPI) chung','Chỉ số (IMF rebased)','IMF CPI dataflow (api.imf.org), số liệu gốc của NSO','Đến 2026-09'),
'cpi_yoy':('Lạm phát CPI so với cùng kỳ (BIẾN MỤC TIÊU 2)','%','IMF CPI; 2026-10 từ thông cáo NSO','Xem cpi_yoy_source'),
'cpi_yoy_source':('Nguồn của cpi_yoy','text','',''),
'cpi_mom':('CPI so với tháng trước','%','Tính từ cpi_index_2024',''),
'core_inflation_yoy_nso':('Lạm phát cơ bản so với cùng kỳ','%','Báo cáo KT-XH tháng của NSO (trích tự động)','Thiếu nhiều tháng trước 2021'),
'usdvnd_avg_imf':('Tỷ giá trung tâm VND/USD bình quân tháng','VND/USD','IMF ER dataflow',''),
'usdvnd_eop_imf':('Tỷ giá trung tâm VND/USD cuối tháng','VND/USD','IMF ER dataflow',''),
'usdvnd_avg_market':('Tỷ giá thị trường USD/VND bình quân tháng','VND/USD','Yahoo Finance VND=X (ngày → TB tháng)','Cao hơn tỷ giá trung tâm ~2–4% từ 2023'),
'usdvnd_yoy':('Thay đổi tỷ giá thị trường so với cùng kỳ','%','Tính từ usdvnd_avg_market',''),
'exports_usd_mn_imf':('Xuất khẩu hàng hóa (FOB)','triệu USD','IMF ITG (số liệu Hải quan)','2015-02 đến 2026-07'),
'imports_usd_mn_imf':('Nhập khẩu hàng hóa (CIF)','triệu USD','IMF ITG (số liệu Hải quan)','2015-02 đến 2026-07'),
'exports_usd_mn_gem':('Xuất khẩu hàng hóa','triệu USD','World Bank GEM',''),
'imports_usd_mn_gem':('Nhập khẩu hàng hóa','triệu USD','World Bank GEM',''),
'exports_usd_mn':('Xuất khẩu hàng hóa – chuỗi ghép (dùng cho mô hình)','triệu USD','IMF ITG → GEM → NSO ước tính đầu (các tháng gần nhất)',''),
'imports_usd_mn':('Nhập khẩu hàng hóa – chuỗi ghép','triệu USD','IMF ITG → GEM → NSO ước tính đầu',''),
'exports_yoy':('Tăng trưởng xuất khẩu so với cùng kỳ','%','Tính từ exports_usd_mn',''),
'imports_yoy':('Tăng trưởng nhập khẩu so với cùng kỳ','%','Tính từ imports_usd_mn',''),
'trade_balance_usd_mn':('Cán cân thương mại hàng hóa','triệu USD','exports − imports',''),
'reserves_exgold_usd_mn':('Dự trữ ngoại hối (không gồm vàng)','triệu USD','IMF International Liquidity',''),
'stock_index_gem':('Chỉ số chứng khoán (World Bank, đã đổi gốc)','chỉ số','World Bank GEM','= VN-Index / 5,0176'),
'reer_gem':('Tỷ giá thực hiệu dụng (REER)','chỉ số','World Bank GEM','Đến 2024-10'),
'policy_rate_refinancing':('Lãi suất tái cấp vốn NHNN','%/năm','IMF IFS (qua DBnomics)','Đến 2023-12; cập nhật thêm bằng tay từ sbv.gov.vn nếu cần'),
'lending_rate':('Lãi suất cho vay bình quân','%/năm','IMF IFS (qua DBnomics)','Đến 2023-12'),
'deposit_rate':('Lãi suất huy động bình quân','%/năm','IMF IFS (qua DBnomics)','Đến 2023-12'),
'broad_money_vnd_bn':('Tổng phương tiện thanh toán M2','tỷ VND','IMF IFS (qua DBnomics)','Đến 2023-11'),
'iip_yoy_nso_first':('Chỉ số sản xuất công nghiệp IIP so với cùng kỳ – số ước tính lần đầu','%','Báo cáo KT-XH tháng của NSO','Tháng cuối quý thường không công bố; một số tháng được suy ra (xem cờ)'),
'iip_yoy_imputed_flag':('Cờ: IIP tháng cuối quý được suy ra = 3×IIP quý − 2 tháng trước','0/1','Tính toán',''),
'iip_quarter_yoy_nso':('IIP cả quý so với cùng kỳ','%','Báo cáo quý của NSO','Chỉ trích được một số quý'),
'retail_yoy_nso_first':('Tổng mức bán lẻ hàng hóa và doanh thu dịch vụ tiêu dùng (giá hiện hành) so với cùng kỳ – ước tính lần đầu','%','Báo cáo KT-XH tháng của NSO',''),
'retail_vnd_trn_nso_first':('Tổng mức bán lẻ hàng hóa và doanh thu dịch vụ tiêu dùng – ước tính lần đầu','nghìn tỷ VND','Báo cáo KT-XH tháng của NSO',''),
'fdi_disbursed_ytd_usd_bn_nso':('Vốn FDI thực hiện, lũy kế từ đầu năm','tỷ USD','Báo cáo KT-XH tháng của NSO','Lấy hiệu số tháng để có số tháng'),
'nso_report_release_date':('Ngày NSO công bố báo cáo của tháng tham chiếu','ngày','nso.gov.vn','Dùng để dựng lịch thông tin thời gian thực (ragged edge)'),
'vnindex_avg':('VN-Index bình quân tháng','điểm','VNDirect (từ 2017-08); trước đó = World Bank GEM × 5,0176','Hệ số nối ổn định (độ lệch chuẩn 0,001)'),
'vnindex_eop':('VN-Index cuối tháng','điểm','VNDirect','Từ 2017-08'),
'vnindex_ret_m':('Lợi suất log VN-Index theo tháng','%','Tính từ vnindex_avg',''),
'vnindex_yoy':('VN-Index so với cùng kỳ','%','Tính từ vnindex_avg',''),
'vn30etf_e1vfvn30_avg':('Giá quỹ ETF VFMVN30 (đại diện VN30) bình quân tháng','VND','Yahoo Finance E1VFVN30.VN','Từ 2014-10'),
'vanEck_vnm_etf_usd_avg':('Giá quỹ VanEck Vietnam ETF (VNM, Mỹ) bình quân tháng','USD','Yahoo Finance VNM','Đại diện dòng vốn ngoại'),
'g_brent_usd':('Giá dầu Brent','USD/thùng','FRED DCOILBRENTEU (TB tháng)',''),
'g_vix':('Chỉ số biến động VIX','điểm','FRED VIXCLS (TB tháng)',''),
'g_cny_per_usd':('Tỷ giá CNY/USD','CNY/USD','FRED DEXCHUS (TB tháng)',''),
'g_us10y_yield':('Lợi suất trái phiếu Mỹ 10 năm','%','FRED DGS10 (TB tháng)',''),
'g_usd_broad_index':('Chỉ số USD rộng','chỉ số','FRED DTWEXBGS (TB tháng)',''),
'g_us_ip_index':('Sản xuất công nghiệp Mỹ','chỉ số 2017=100','FRED INDPRO',''),
'g_us_cpi_index':('CPI Mỹ','chỉ số','FRED CPIAUCSL',''),
'g_fed_funds_rate':('Lãi suất Fed funds','%','FRED FEDFUNDS',''),
'g_copper_usd_t':('Giá đồng','USD/tấn','FRED PCOPPUSDM',''),
'g_rice_thai_usd_t':('Giá gạo Thái 5%','USD/tấn','FRED PRICENPQUSDM',''),
'g_china_cpi_index':('CPI Trung Quốc','chỉ số','FRED CHNCPIALLMINMEI','Đến 2025-04'),
'g_china_exports_usd_sa':('Xuất khẩu Trung Quốc (đã điều chỉnh mùa vụ)','USD','FRED XTEXVA01CNM667S',''),
'tet_month':('Biến giả tháng có Tết Nguyên đán','0/1','Lịch âm',''),
'covid_2020_2021':('Biến giả giai đoạn COVID-19 (2020-02 đến 2021-12)','0/1','',''),
'covid_lockdown_q3_2021':('Biến giả giãn cách quý III/2021','0/1','',''),
}
for c in M.columns:
    if c.startswith('cpi_') and c.endswith('_yoy') and c not in CB:
        CB[c]=('CPI nhóm '+c[4:-4].replace('_',' ')+' so với cùng kỳ','%','IMF CPI (theo COICOP)','')
for _,r in kw.iterrows():
    CB['gt_'+r.id]=(f'Google Trends: "{r.keyword_vi}" ({r.english}); chủ đề {r.theme}','0–100 (chuẩn hóa riêng từng từ khóa)','Google Trends, VN, 2014-01→2026-10, tải 26/11/2026','Mỗi từ khóa tải riêng nên không so sánh mức giữa các từ khóa; nên lấy trung bình nhiều lần tải')
rows=[]
for c in M.columns:
    if c=='month': continue
    s=M.set_index('month')[c]; nn=s.dropna()
    d=CB.get(c,('','','',''))
    rows.append({'sheet':'monthly','variable':c,'description_vi':d[0],'unit':d[1],'source':d[2],'notes':d[3],'n_obs':len(nn),'first':nn.index[0] if len(nn) else '','last':nn.index[-1] if len(nn) else ''})
QB={'quarter':'Quý','gdp_yoy_first':'Tăng trưởng GDP thực so với cùng kỳ – số công bố lần đầu (BIẾN MỤC TIÊU 1, phiên bản thời gian thực)','first_release_date':'Ngày NSO công bố số lần đầu','gdp_yoy_latest':'Tăng trưởng GDP thực so với cùng kỳ – số mới nhất NSO đã công bố (BIẾN MỤC TIÊU 1, phiên bản mới nhất)','revision_pp':'Mức điều chỉnh = mới nhất − lần đầu (điểm %)','latest_source':'Báo cáo chứa số mới nhất','first_release_url':'Đường dẫn báo cáo công bố lần đầu'}
for c in Q.columns:
    nn=Q[c].dropna(); rows.append({'sheet':'gdp_quarterly','variable':c,'description_vi':QB[c],'unit':'%' if 'yoy' in c or 'pp' in c else '','source':'Báo cáo tình hình KT-XH quý của NSO (nso.gov.vn)','notes':'Số 2011–2020 trong cột latest đã phản ánh đợt đánh giá lại quy mô GDP năm 2021' if c=='gdp_yoy_latest' else '','n_obs':len(nn),'first':Q.quarter[nn.index[0]] if len(nn) else '','last':Q.quarter[nn.index[-1]] if len(nn) else ''})
DB={'vnindex_close':'VN-Index đóng cửa','hnx_close':'HNX-Index đóng cửa','vn30_close':'VN30 đóng cửa','upcom_close':'UPCoM-Index đóng cửa','vnindex_volume':'Khối lượng khớp VN-Index (cổ phiếu)','usdvnd_market':'Tỷ giá USD/VND thị trường (Yahoo VND=X)','e1vfvn30_etf_close':'Giá ETF VFMVN30'}
for c in D.columns:
    if c=='date': continue
    nn=D.set_index('date')[c].dropna(); rows.append({'sheet':'daily_markets','variable':c,'description_vi':DB.get(c,''),'unit':'','source':'VNDirect dchart API (chỉ số), Yahoo Finance (tỷ giá, ETF)','notes':'Chỉ số từ 2017-08-24; trước đó tải bằng vnstock trên máy (script kèm theo)' if 'close' in c and 'etf' not in c else '','n_obs':len(nn),'first':nn.index[0],'last':nn.index[-1]})
CBdf=pd.DataFrame(rows)
# release calendar
cal=M[['month','nso_report_release_date']].dropna().rename(columns={'month':'reference_month','nso_report_release_date':'nso_release_date'})
cal['lag_days']=(pd.to_datetime(cal.nso_release_date)-pd.PeriodIndex(cal.reference_month,freq='M').to_timestamp(how='end').normalize()).dt.days
srcs=pd.DataFrame([
 ['NSO/GSO báo cáo KT-XH tháng & quý','https://www.nso.gov.vn/bao-cao-tinh-hinh-kinh-te-xa-hoi-hang-thang/','154 báo cáo 12/2013–10/2026, trích văn bản tự động + kiểm tra tay GDP','26/11/2026'],
 ['IMF Data API (CPI, ER, ITG, IL)','https://api.imf.org/external/sdmx/2.1/','SDMX JSON','26/11/2026'],
 ['World Bank Global Economic Monitor','https://api.worldbank.org/v2/sources/15','Cập nhật 08/09/2026','26/11/2026'],
 ['DBnomics (IMF IFS lưu trữ)','https://db.nomics.world/IMF/IFS','Lãi suất, M2 (đến 2023)','26/11/2026'],
 ['FRED','https://fred.stlouisfed.org','Biến quốc tế','26/11/2026'],
 ['Google Trends','https://trends.google.com','45 từ khóa, VN, tháng, 1 lần tải','26/11/2026'],
 ['VNDirect dchart API','https://dchart-api.vndirect.com.vn/dchart/history','VN-Index, HNX, VN30, UPCoM ngày từ 2017-08','26/11/2026'],
 ['Yahoo Finance','https://query1.finance.yahoo.com/v8/finance/chart/','VND=X, E1VFVN30.VN, VNM','26/11/2026'],
],columns=['source','url','notes','accessed'])
readme=pd.DataFrame({'README':[
'BỘ DỮ LIỆU NOWCASTING GDP & CPI VIỆT NAM – phiên bản 26/11/2026',
'Sheet gdp_quarterly: biến mục tiêu GDP quý (y/y), 2011Q1–2026Q3; hai phiên bản: lần đầu (thời gian thực) và mới nhất.',
'Sheet monthly: 2013-01 → 2026-11, biến mục tiêu CPI (cpi_yoy) và các biến dự báo: chính thức, tài chính, quốc tế, Google Trends (gt_*), biến giả.',
'Sheet daily_markets: VN-Index, HNX, VN30, UPCoM, tỷ giá USD/VND, ETF VN30.',
'Sheet release_calendar: ngày NSO công bố từng tháng → dựng lịch ragged-edge.',
'Sheet gtrends_keywords: danh sách từ khóa ĐĂNG KÝ TRƯỚC (cố định ngày 26/11/2026, chưa xem tương quan với GDP/CPI).',
'Sheet codebook: mô tả, đơn vị, nguồn, số quan sát từng biến.',
'Chưa có: VIIRS (cần tài khoản Earth Engine) và VN-Index trước 08/2017 dạng ngày (cần vnstock) – xem thư mục scripts/ và HUONG_DAN.md.',
'Lưu ý: số liệu chính thức tháng là số ƯỚC TÍNH LẦN ĐẦU trong báo cáo NSO (gần với thông tin thời gian thực), riêng CPI/XNK lấy từ IMF là số mới nhất.',
]})
with pd.ExcelWriter(O+'vietnam_nowcast_dataset.xlsx',engine='openpyxl') as w:
    readme.to_excel(w,sheet_name='README',index=False); CBdf.to_excel(w,sheet_name='codebook',index=False)
    Q.to_excel(w,sheet_name='gdp_quarterly',index=False); M.to_excel(w,sheet_name='monthly',index=False)
    D.to_excel(w,sheet_name='daily_markets',index=False); cal.to_excel(w,sheet_name='release_calendar',index=False)
    kw.to_excel(w,sheet_name='gtrends_keywords',index=False); srcs.to_excel(w,sheet_name='sources',index=False)
import os; os.makedirs(O+'csv',exist_ok=True)
Q.to_csv(O+'csv/gdp_quarterly.csv',index=False); M.to_csv(O+'csv/monthly.csv',index=False)
D.to_csv(O+'csv/daily_markets.csv',index=False); cal.to_csv(O+'csv/release_calendar.csv',index=False)
CBdf.to_csv(O+'csv/codebook.csv',index=False); kw.to_csv(O+'csv/gtrends_keywords.csv',index=False); srcs.to_csv(O+'csv/sources.csv',index=False)
print(M.shape,D.shape,Q.shape,len(CBdf)); print(cal.lag_days.describe())
