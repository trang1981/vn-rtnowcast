"""Tải dữ liệu thị trường Việt Nam bằng vnstock (chạy trên máy cá nhân, không chạy được trong sandbox).
Cài đặt (Anaconda Prompt):   pip install -U vnstock pandas openpyxl
Chạy:                        python 03_vnstock_markets.py
Kết quả: vnstock_indices_daily.csv (VN-Index, HNX, VN30, UPCoM từ 2013) và vnstock_indices_monthly.csv
Ghi chú: vnstock thay đổi API khá thường xuyên. Script thử lần lượt các nguồn VCI → TCBS → MSN.
Nếu lỗi, chạy `pip install -U vnstock` rồi thử lại, hoặc xem https://vnstocks.com/docs
"""
import pandas as pd, time

START, END = '2013-01-01', pd.Timestamp.today().strftime('%Y-%m-%d')
SYMBOLS = ['VNINDEX', 'HNXINDEX', 'VN30', 'UPCOMINDEX']

def fetch(symbol):
    from vnstock import Vnstock
    last = None
    for src in ['VCI', 'TCBS', 'MSN']:
        try:
            q = Vnstock().stock(symbol=symbol, source=src).quote
            df = q.history(start=START, end=END, interval='1D')
            if df is not None and len(df):
                df = df.rename(columns=str.lower)
                df['time'] = pd.to_datetime(df['time']).dt.normalize()
                print(f'{symbol}: {len(df)} dòng từ {src} ({df.time.min().date()} → {df.time.max().date()})')
                return df.set_index('time')[['close', 'volume']].add_prefix(symbol.lower() + '_')
        except Exception as e:
            last = e; time.sleep(2)
    print(f'{symbol}: không tải được ({last})'); return None

frames = [f for f in (fetch(s) for s in SYMBOLS) if f is not None]
daily = pd.concat(frames, axis=1).sort_index()
daily.to_csv('vnstock_indices_daily.csv', index_label='date')
closes = daily[[c for c in daily.columns if c.endswith('_close')]]
monthly = closes.resample('MS').mean()
import numpy as np
if 'vnindex_close' in monthly: monthly['vnindex_ret_m'] = 100 * np.log(monthly['vnindex_close']).diff()
monthly.index = monthly.index.strftime('%Y-%m'); monthly.to_csv('vnstock_indices_monthly.csv', index_label='month')
print('Xong:', daily.shape, monthly.shape)

# (Tuỳ chọn) Thanh khoản và khối ngoại: vnstock có thể cung cấp giao dịch khối ngoại theo mã;
# nếu cần, thêm vào đây sau khi kiểm tra phiên bản vnstock đang dùng.
