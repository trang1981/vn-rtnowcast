"""disagreement gate, calibrated disagreement gate and the conformal gate conformal gate."""
import numpy as np

def _sig(x): return 1 / (1 + np.exp(-x))
def _s(x): x = np.asarray(x, float); return 1.4826 * np.median(np.abs(x)) if len(x) else np.nan                 # median absolute error
def _madc(x): x = np.asarray(x, float); return 1.4826 * np.median(np.abs(x - np.median(x)))                   # centred MAD

def dgate(a, b, y, avail, variant='orig', tau=2.0, kappa=2.0, min_obs=4):
    """a: indicator nowcasts, b: anchor (TSFM) nowcasts, y: outcomes, all in time order for one horizon.
    avail[t]: number of leading outcomes already released at nowcast t (only these enter the scale).
    variant 'orig' = disagreement gate (eq. 1), 'calib' = calibrated disagreement gate (eq. 2). Returns (nowcast, weight)."""
    a, b, y = map(lambda v: np.asarray(v, float), (a, b, y)); T = len(y); w = np.full(T, .5)
    for t in range(T):
        k = avail[t]; d = a[:t] - b[:t]
        if variant == 'orig':
            ok = k >= min_obs; s = _s(b[:k] - y[:k]) if ok else np.nan; z = abs(a[t] - b[t]) / s if ok and s > 0 else np.nan
        else:
            ok = t >= min_obs; s = _madc(d) if ok else np.nan; z = abs(a[t] - b[t] - np.median(d)) / s if ok and s > 0 else np.nan
        if np.isfinite(z): w[t] = _sig(kappa * (z - tau))
    return b + w * (a - b), w

def cp_gate(d, quarter, alpha=0.10, pre=()):
    """Conformal gate (eq. 3). d: disagreements a-b in chronological nowcast order (all horizons);
    quarter: quarter label of each item; pre: disagreements from a pre-sample period.
    Calibration set = items from strictly earlier quarters (+ pre). Score r = |d - median(cal U {d_t})|.
    p = #{r_j >= r_t} / (n+1); w = 1{p <= alpha}; w = 0.5 while n+1 < 1/alpha.
    Under exchangeability of disagreements in the absence of a break, P(p <= alpha) <= alpha."""
    d = np.asarray(d, float); q = np.asarray(quarter); pre = list(pre)
    w = np.full(len(d), .5); p = np.full(len(d), np.nan)
    for t in range(len(d)):
        cal = np.array(pre + list(d[:t][q[:t] != q[t]])); n = len(cal)
        if n + 1 < 1 / alpha: continue
        allv = np.append(cal, d[t]); r = np.abs(allv - np.median(allv))
        p[t] = (r >= r[-1]).sum() / (n + 1); w[t] = 1.0 if p[t] <= alpha else 0.0
    return w, p
