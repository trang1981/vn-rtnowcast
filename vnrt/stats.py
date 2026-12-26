"""Accuracy measures and tests used in the benchmark."""
import numpy as np
from scipy import stats

def rel_rmse(e, e_ref):
    e, e_ref = np.asarray(e, float), np.asarray(e_ref, float)
    return np.sqrt((e ** 2).mean() / (e_ref ** 2).mean())

def dm_hln(e1, e2, h=1):
    """Two-sided Diebold-Mariano test with the Harvey-Leybourne-Newbold correction (squared loss)."""
    d = np.asarray(e1, float) ** 2 - np.asarray(e2, float) ** 2; T = len(d); db = d.mean()
    st = db / np.sqrt(((d - db) ** 2).mean() / T) * np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    return 2 * stats.t.sf(abs(st), T - 1)

def block_bootstrap(e1, e2, B=5000, block=3, seed=0):
    """Stationary block bootstrap of the RMSE ratio e1/e2. Returns ratio, 5% and 95% quantiles, P(ratio >= 1)."""
    e1, e2 = np.asarray(e1, float), np.asarray(e2, float)
    rng = np.random.default_rng(seed); T = len(e1); rs = []
    for _ in range(B):
        ix = []
        while len(ix) < T:
            s = rng.integers(T); ix += [(s + j) % T for j in range(rng.geometric(1 / block))]
        ix = np.array(ix[:T]); rs.append(np.sqrt((e1[ix] ** 2).mean() / (e2[ix] ** 2).mean()))
    rs = np.array(rs); return rel_rmse(e1, e2), np.quantile(rs, .05), np.quantile(rs, .95), (rs >= 1).mean()
