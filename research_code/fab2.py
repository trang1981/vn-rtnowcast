# ---------- I. FAB-Gate với ngưỡng tự hiệu chỉnh (FAB-Gate-C) ----------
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
