# ---------- J. FAB-UC: cổng theo độ bất định của mô hình nền tảng + đồng thuận nhiều tín hiệu ----------
# THIẾT KẾ CỐ ĐỊNH TRƯỚC KHI CHẠY (27/11/2026, trước khi có quantile TimesFM). Cùng quy tắc cho cả 5 nước, không tinh chỉnh.
# Tại ngày nowcast v (cuối tháng h của quý q):
#   Neo b_v = trung vị TimesFM 2.5; khoảng dự báo [L_v, U_v] = phân vị 10% và 90% của TimesFM (khoảng 80%, khoảng rộng nhất TimesFM xuất ra).
#   Ba tín hiệu cú sốc:
#     (i)  Elastic Net nằm ngoài [L_v, U_v]  -> phiếu theo phía (trên/dưới)
#     (ii) XGBoost nằm ngoài [L_v, U_v]      -> phiếu theo phía
#     (iii) Thị trường: VIX tháng v > phân vị 90% quá khứ của VIX, HOẶC thay đổi log 3 tháng của chỉ số chứng khoán trong nước
#          < phân vị 10% quá khứ (phân vị tính trên dữ liệu trước tháng v). Phiếu không có phía.
#   Cổng mở nếu (số phiếu chỉ báo cùng một phía) + phiếu thị trường >= 2.
#   Khi mở: ŷ = TB các mô hình chỉ báo đã bỏ phiếu ở phía đó; khi đóng: ŷ = b_v.
# SỬA 27/11/2026 (trước khi chạy lần nào): máy chạy không tải được trọng số TimesFM (HuggingFace bị chặn), nên khoảng [L_v, U_v]
#   lấy theo kiểu conformal từ sai số quá khứ của chính TimesFM: L_v = b_v + Q10(e), U_v = b_v + Q90(e), e_j = y_j − b_j
#   trên các quý đã công bố tại v (cùng h, cửa sổ mở rộng, tối thiểu 4 quan sát; chưa đủ thì hai phiếu chỉ báo = 0).
#   Nếu có file timesfm_quantiles.csv (q1 = 10%, q9 = 90% của TimesFM) thì dùng khoảng của mô hình (bản gốc của thiết kế).
# Biến thể khai báo trước (báo cáo đầy đủ):
#   FAB-U  : chỉ (i): mở khi EN ngoài khoảng, ŷ = EN.
#   FAB-U2 : (i) và (ii) cùng phía, không dùng thị trường.
#   FAB-UC : quy tắc chính ở trên.
import numpy as np, pandas as pd
import sys, os
from scipy import stats
D = '/mnt/project-files/nowcasting_data/'
ND = D + 'new_data/'
sys.path.insert(0, '/home/user/work')            # lib.py = mục D của nowcast_colab_one_cell.py (hàm load)
COVID = ('2020', '2021', '2022')

def market_flags():
    from lib import load
    m, q, kw = load(D)
    vix = m['g_vix'].dropna()
    M = pd.read_csv(D + 'asean/gem_monthly.csv'); M['month'] = pd.PeriodIndex(M.month, freq='M'); M = M.set_index('month')
    stocks = {'VNM': m['vnindex_avg'].dropna(), **{c: M[f'{c}_DSTKMKTXN'].dropna() for c in ['THA', 'IDN', 'MYS', 'PHL']}}
    rows = []
    for c, s in stocks.items():
        ch3 = (np.log(s) - np.log(s.shift(3))).dropna()
        for qq in pd.period_range('2019Q1', '2026Q3', freq='Q'):
            for h in (1, 2, 3):
                nm = qq.asfreq('M', 'start') + (h - 1)
                pv = vix.loc[:nm - 1]; fv = bool(nm in vix.index and vix[nm] > np.quantile(pv, .9))
                pc = ch3.loc[:nm - 1]; fs = bool(nm in ch3.index and ch3[nm] < np.quantile(pc, .1))
                rows.append({'country': c, 'quarter': str(qq), 'h': h, 'vix_flag': fv, 'stock_flag': fs, 'market_vote': fv or fs})
    return pd.DataFrame(rows)

def uc_gate(b, lo, hi, en, xg, mk, variant='UC'):
    out = np.empty(len(b)); opened = np.zeros(len(b), bool)
    for t in range(len(b)):
        ve = 1 if en[t] > hi[t] else (-1 if en[t] < lo[t] else 0)
        vx = 1 if xg[t] > hi[t] else (-1 if xg[t] < lo[t] else 0)
        y = b[t]
        if variant == 'U':
            if ve != 0: y = en[t]; opened[t] = True
        else:
            for side in (1, -1):
                voters = [v for v, s in ((en[t], ve), (xg[t], vx)) if s == side]
                n = len(voters) + (int(mk[t]) if variant == 'UC' else 0)
                if voters and n >= 2: y = float(np.mean(voters)); opened[t] = True
        out[t] = y
    return out, opened

def dm(e1, e2, h=1):
    d = e1**2 - e2**2; T = len(d); st = d.mean() / np.sqrt(((d - d.mean())**2).mean() / T)
    st *= np.sqrt((T + 1 - 2*h + h*(h - 1)/T) / T); return 2 * stats.t.sf(abs(st), T - 1)

def boot(e1, e2, B=5000, block=3, seed=0):
    rng = np.random.default_rng(seed); T = len(e1); r0 = np.sqrt((e1**2).mean() / (e2**2).mean()); rs = []
    for _ in range(B):
        ix = []
        while len(ix) < T:
            s = rng.integers(T); ix += [(s + j) % T for j in range(rng.geometric(1/block))]
        ix = np.array(ix[:T]); rs.append(np.sqrt((e1[ix]**2).mean() / (e2[ix]**2).mean()))
    rs = np.array(rs); return r0, np.quantile(rs, .05), np.quantile(rs, .95), (rs >= 1).mean()

if __name__ == '__main__':
    MK = market_flags(); MK.to_csv(ND + 'fabUC_market_flags.csv', index=False)
    fq = sys.argv[1] if len(sys.argv) > 1 else ND + 'timesfm_quantiles.csv'
    TQ = pd.read_csv(fq) if os.path.exists(fq) else None
    print('Khoảng dự báo:', 'quantile TimesFM' if TQ is not None else 'conformal từ sai số quá khứ của TimesFM')
    C = pd.read_csv(ND + 'fabC_results.csv')                       # các chuyên gia + FAB-Gate + FAB-Gate-C (script 08)
    C['quarter'] = C.quarter.astype(str)
    # kiểm tra trung vị TimesFM chạy lại khớp dự báo đã lưu
    if TQ is not None:
        chk = C[C.model == 'TimesFM 2.5'].merge(TQ, on=['country', 'quarter', 'h'])
        print('max |TimesFM rerun - saved| =', np.abs(chk.pred_x - chk.pred_y).max())
    rows = []
    for (c, h), G in C.groupby(['country', 'h']):
        P = G.pivot_table(index='quarter', columns='model', values='pred').sort_index()
        y = G.groupby('quarter').y.first().reindex(P.index).values
        T = None if TQ is None else TQ[(TQ.country == c) & (TQ.h == h)].set_index('quarter').reindex(P.index)
        K = MK[(MK.country == c) & (MK.h == h)].set_index('quarter').reindex(P.index)
        b = P['TimesFM 2.5'].values
        if T is not None:
            lo, hi = T['q1'].values, T['q9'].values
        else:
            lo, hi = np.full(len(b), -np.inf), np.full(len(b), np.inf)
            for t in range(len(b)):
                k = max(t - (1 if (c != 'VNM' and h == 1) else 0), 0); e = y[:k] - b[:k]
                if k >= 4: lo[t], hi[t] = b[t] + np.quantile(e, .1), b[t] + np.quantile(e, .9)
        for v in ('U', 'U2', 'UC'):
            p, op = uc_gate(b, lo, hi, P['Elastic Net'].values, P['XGBoost'].values, K.market_vote.fillna(False).values, v)
            P[f'FAB-{v}'] = p; P[f'open_{v}'] = op
        P['y'] = y; P['country'] = c; P['h'] = h; P['fm_lo'] = lo; P['fm_hi'] = hi; P['market_vote'] = K.market_vote.values
        rows.append(P.reset_index())
    R = pd.concat(rows); R.to_csv(ND + 'fabUC_results.csv', index=False)
    MODELS = ['AR(1)', 'TimesFM 2.5', 'Elastic Net', 'XGBoost', 'Mean (EN, TimesFM)', 'FAB-Gate (τ=2, anchor MAD)', 'FAB-Gate-C (calibrated, main)', 'FAB-U', 'FAB-U2', 'FAB-UC']
    tab, bt, cov = [], [], []
    for (c, h), G in R.groupby(['country', 'h']):
        for samp in ('full', 'exCOVID'):
            S = G if samp == 'full' else G[~G.quarter.str[:4].isin(COVID)]
            y = S.y.values; ear = S['AR(1)'].values - y
            for mname in MODELS:
                e = S[mname].values - y
                tab.append({'country': c, 'h': h, 'sample': samp, 'model': mname, 'n': len(y), 'rel_RMSE_AR': np.sqrt((e**2).mean() / (ear**2).mean()), 'DM_p': np.nan if mname == 'AR(1)' else dm(e, ear)})
            inside = ((y >= S.fm_lo) & (y <= S.fm_hi)).mean()
            cov.append({'country': c, 'h': h, 'sample': samp, 'fm80_coverage': inside, 'open_rate_UC': S.open_UC.mean(), 'open_rate_U': S.open_U.mean()})
            if h == 3:
                for vs in ['AR(1)', 'TimesFM 2.5', 'Elastic Net', 'Mean (EN, TimesFM)', 'FAB-Gate (τ=2, anchor MAD)', 'FAB-Gate-C (calibrated, main)']:
                    r0, l, u, p = boot(S['FAB-UC'].values - y, S[vs].values - y)
                    bt.append({'country': c, 'sample': samp, 'model': 'FAB-UC', 'vs': vs, 'ratio': r0, 'lo90': l, 'hi90': u, 'boot_p': p})
    pd.DataFrame(tab).to_csv(ND + 'table20_fabUC_all.csv', index=False)
    pd.DataFrame(bt).to_csv(ND + 'table21_bootstrap_fabUC.csv', index=False)
    pd.DataFrame(cov).to_csv(ND + 'table22_fabUC_coverage.csv', index=False)
    try:   # MCS 90% (arch), h = 3
        from arch.bootstrap import MCS
        mc = []
        for (c), G in R[R.h == 3].groupby('country'):
            for samp in ('full', 'exCOVID'):
                S = G if samp == 'full' else G[~G.quarter.str[:4].isin(COVID)]
                L = pd.DataFrame({mm: (S[mm].values - S.y.values)**2 for mm in MODELS})
                rep = {}                                        # mô hình trùng hệt dự báo (ví dụ cổng không mở) -> gộp, gán cùng kết quả
                for mm in MODELS:
                    same = [k for k in rep if np.allclose(L[k], L[mm])]
                    if same: rep[mm] = rep[same[0]]
                    else: rep[mm] = mm
                U = L[[k for k in MODELS if rep[k] == k]]
                mcs = MCS(U, size=0.10, method='R', block_size=3, seed=0, reps=5000); mcs.compute()
                pv = mcs.pvalues['Pvalue']
                for mm in MODELS: mc.append({'country': c, 'sample': samp, 'model': mm, 'MCS_p': float(pv.get(rep[mm], np.nan)), 'in_MCS90': rep[mm] in mcs.included})
        pd.DataFrame(mc).to_csv(ND + 'table23_fabUC_mcs.csv', index=False)
    except Exception as ex: print('MCS lỗi:', ex)
