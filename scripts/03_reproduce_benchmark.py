"""Reproduce the benchmark results from the shipped nowcasts (no network, no GPU, about one minute).
Writes CSV files to results/ and prints a summary. Gates (Disagreement gate, Calibrated disagreement gate, Conformal gate) are recomputed from the
expert nowcasts with vnrt.gates and checked against the shipped values.
Usage: python scripts/03_reproduce_benchmark.py"""
import sys, warnings
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from vnrt.gates import dgate, cp_gate
from vnrt.stats import rel_rmse, dm_hln, block_bootstrap
B, R = ROOT / 'baselines', ROOT / 'results'; R.mkdir(exist_ok=True)
COVID = ('2020', '2021', '2022'); rd = lambda f: pd.read_csv(B / f, keep_default_na=False)
def calm(idx): return ~pd.Index(idx).astype(str).str[:4].isin(COVID)

def score(P, y, ref='AR(1)'):
    ex = calm(P.index); rows = []
    for c in P.columns:
        e, ea = P[c] - y, P[ref] - y
        rows.append({'model': c, 'full': rel_rmse(e, ea), 'full_p': dm_hln(e, ea) if c != ref else np.nan,
                     'exCOVID': rel_rmse(e[ex], ea[ex]), 'exCOVID_p': dm_hln(e[ex], ea[ex]) if c != ref else np.nan})
    return pd.DataFrame(rows)

# ---- Individual models, h=3 ----
A = rd('vn_individual_models_latest.csv'); A = A[A.h == 3]; A['name'] = A.model + ' [' + A['info'] + ']'
P = A.pivot_table(index='quarter', columns='name', values='pred'); y = A.groupby('quarter').y.first()
T1 = score(P, y, 'AR(1) [-]'); T1.to_csv(R / 'individual_models.csv', index=False)
ar = P['AR(1) [-]'] - y
print('Individual models (h=3)  AR(1) RMSE pp: full %.3f, ex-COVID %.3f' % (np.sqrt((ar ** 2).mean()), np.sqrt((ar[calm(ar.index)] ** 2).mean())))
print(T1.round(3).to_string(index=False))

# ---- Combinations (+ gates recomputed) ----
C = rd('vn_combinations_latest.csv'); F = rd('gate_variants_vn_asean.csv'); F = F[F.country == 'VNM']
out = []
for h in (1, 2, 3):
    D = C[C.h == h]; P = D.pivot_table(index='quarter', columns='model', values='pred'); y = D.groupby('quarter').y.first()
    pr, w = dgate(P['ElasticNet'].values, P['TimesFM-2.5'].values, y.values, np.arange(len(y)), 'orig')
    assert np.allclose(pr, P['Disagreement gate'].values), 'Disagreement gate does not reproduce'
    prc, wc = dgate(P['ElasticNet'].values, P['TimesFM-2.5'].values, y.values, np.arange(len(y)), 'calib'); P['Calibrated disagreement gate'] = prc
    fc = F[(F.h == h) & (F.model.str.startswith('Calibrated disagreement gate'))].set_index('quarter').pred.reindex(P.index)
    assert np.allclose(prc, fc.values), 'Calibrated disagreement gate does not reproduce'
    s = score(P, y); s.insert(0, 'h', h); out.append(s)
    if h == 3:
        e = lambda m: (P[m] - y).values
        for a_, b_ in [('Disagreement gate', 'ElasticNet'), ('Disagreement gate', 'TimesFM-2.5'), ('Disagreement gate', 'Mean')]:
            r = block_bootstrap(e(a_), e(b_)); print(f'bootstrap {a_} vs {b_}: ratio {r[0]:.3f}, P(ratio>=1) = {r[3]:.3f}')
        ex = calm(P.index); r = block_bootstrap(e('Disagreement gate')[ex], e('Mean')[ex]); print(f'bootstrap Disagreement gate vs Mean ex-COVID: ratio {r[0]:.3f}, p = {r[3]:.3f}')
        r = block_bootstrap(e('Disagreement gate')[ex], e('TimesFM-2.5')[ex]); print(f'Disagreement gate vs TimesFM ex-COVID: ratio {r[0]:.3f}, P(ratio>=1) = {r[3]:.3f}')
        W = pd.DataFrame({'quarter': P.index, 'w_dgate': w, 'w_dgatec': wc}); W.to_csv(R / 'vn_gate_weights_h3.csv', index=False)
T2 = pd.concat(out); T2.to_csv(R / 'combinations.csv', index=False)
print('\nCombinations (h=3)'); print(T2[T2.h == 3].round(3).to_string(index=False))

# ---- Five economies (gate variants) ----
F = rd('gate_variants_vn_asean.csv'); F = F[F.h == 3]; rows = []
for c, g in F.groupby('country'):
    P = g.pivot_table(index='quarter', columns='model', values='pred'); y = g.groupby('quarter').y.first()
    s = score(P, y); s.insert(0, 'country', c); rows.append(s)
T3 = pd.concat(rows); T3.to_csv(R / 'five_economies.csv', index=False)
print('\nFive economies (h=3, relative RMSE)'); print(T3.pivot_table(index='model', columns='country', values=['full', 'exCOVID']).round(3).to_string())

# ---- Conformal gate by country and false-alarm counts ----
G = rd('conformal_gate_vn_asean_holdout.csv'); G['set'] = G['set'].replace('', 'VN 2019-26')
chk = []
for (s, c), g in G.groupby(['set', 'country']):
    g = g.sort_values(['quarter', 'h']); pre = ()
    if s == 'ASEAN 2019-26 +pre-cal':
        H = G[(G.set == 'holdout') & (G.country == c)].sort_values(['quarter', 'h']); pre = (H.a - H.b).values
    for al in (5, 10, 20):
        w, p = cp_gate((g.a - g.b).values, g.quarter.values, al / 100, pre); chk.append(np.array_equal(w, g[f'w{al}'].values))
assert all(chk), 'conformal gate does not reproduce'
G = G[G.set != 'ASEAN 2019-26']; G['covid'] = ~calm(G.quarter); cnt = []
for al in (5, 10, 20):
    for hs, lab in [((1, 2, 3), 'all h'), ((3,), 'h=3')]:
        D = G[G.h.isin(hs) & (G[f'w{al}'] != 0.5)]
        for s, g in list(D.groupby('set')) + [('pooled', D)]:
            cl, cv = g[~g.covid], g[g.covid]
            cnt.append({'alpha': al / 100, 'horizons': lab, 'set': s, 'calm_open': int((cl[f'w{al}'] == 1).sum()), 'calm_n': len(cl),
                        'covid_open': int((cv[f'w{al}'] == 1).sum()), 'covid_n': len(cv)})
K = pd.DataFrame(cnt); K['calm_rate'] = K.calm_open / K.calm_n; K.to_csv(R / 'cp_false_open_counts.csv', index=False)
print('\nConformal gate: calm-period openings (pooled, all horizons)')
print(K[(K.set == 'pooled') & (K.horizons == 'all h')].round(3).to_string(index=False))
rows = []
for s, g in G[G.h == 3].groupby(['set', 'country']):
    for smp in ('full', 'ex'):
        d = g if smp == 'full' else g[~g.covid]; ea = d.ar - d.y
        for k, nm in [('b', 'TimesFM'), ('mean', 'Mean'), ('dgate', 'Disagreement gate'), ('dgatec', 'Calibrated disagreement gate'), ('cp10', 'Conformal gate')]:
            rows.append({'set': s[0], 'country': s[1], 'sample': smp, 'model': nm, 'rel': rel_rmse(d[k] - d.y, ea)})
T4 = pd.DataFrame(rows); T4.to_csv(R / 'conformal_gate_by_country.csv', index=False)
T4['set'] = T4['set'].str.replace(' +pre-cal', '', regex=False)
print('\nConformal gate by country (h=3; ASEAN-4 = mean of four countries)')
print(T4.groupby(['set', 'sample', 'model']).rel.mean().unstack('model').round(3).to_string())

# ---- Gate explanation ----
D = rd('vn_en_decomposition.csv'); C3 = rd('vn_combinations_latest.csv')
Pq = C3.pivot_table(index=['quarter', 'h'], columns='model', values='pred'); D = D.set_index(['quarter', 'h'])
grp = {'Lagged GDP': ['y_lag1'], 'Industrial production': ['off_iip'], 'Retail sales': ['off_retail'], 'Trade': ['off_exports', 'off_imports'],
       'CPI': ['off_cpi'], 'Financial markets': ['fin_vnindex', 'fin_usdvnd', 'fin_vix', 'fin_brent'], 'Horizon': ['c_h']}
X = pd.DataFrame({k: D[v].sum(axis=1) for k, v in grp.items()})
X['Base: train mean - anchor'] = D.intercept - Pq['TimesFM-2.5'].reindex(D.index); X['EN - anchor'] = D.pred - Pq['TimesFM-2.5'].reindex(D.index)
assert np.allclose(D.pred, Pq['ElasticNet'].reindex(D.index)), 'decomposition does not match the Elastic Net nowcasts'
Wt = pd.read_csv(R / 'vn_gate_weights_h3.csv').set_index('quarter').w_dgate
O = X.xs(3, level='h'); O = O[Wt.reindex(O.index) > 0.5]; O.to_csv(R / 'gate_openings_decomposition_h3.csv')
ind = ['Industrial production', 'Retail sales', 'Trade', 'CPI', 'Financial markets', 'Lagged GDP']
print('\nShare of absolute indicator contributions at the h=3 gate openings:')
print((O[ind].abs().sum() / O[ind].abs().sum().sum()).round(3).to_string())
print('\nAll checks passed: Disagreement gate, Calibrated disagreement gate, Conformal gate and the decomposition reproduce the shipped nowcasts.')
