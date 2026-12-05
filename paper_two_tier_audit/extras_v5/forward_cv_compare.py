import json, sys, numpy as np, pandas as pd
A=json.load(open(sys.argv[1]+'/p1_p5_results/p5_amended_18_protocol_summary.json'))
B=json.load(open(sys.argv[2]+'/p1_p5_results/p5_amended_18_protocol_summary.json'))
for k in ['P4_baseline_rmse']: print(k, round(A[k],3), round(B[k],3))
for s in ['first_vintage_reference_end','frozen_fixed_lag']:
    a=A['P3_shortcuts'][s]; b=B['P3_shortcuts'][s]
    print(s, {x:(round(a[x],4) if isinstance(a[x],float) else a[x], round(b[x],4) if isinstance(b[x],float) else b[x]) for x in ['late_slots','changed_forecasts','rmse','relative_mse_change','pi_rho_squared','cross_term','median_abs_change_pp','max_abs_change_pp','kappa','rho']}, 'ci', [round(v,3) for v in b['ratio_ci90_descriptive']])
print('P2', A['P2_Vietnam'], '\n  TS', B['P2_Vietnam'])
for a,b in zip(A['P4_contrasts'],B['P4_contrasts']): print(a['contrast'], round(a['ratio'],3), '->', round(b['ratio'],3), round(b['rmse'],3), [round(b['ci90_low'],3),round(b['ci90_high'],3)])
F=pd.read_csv(sys.argv[2]+'/p1_p5_results/p5_amended_18_protocol_forecasts.csv')
B0=pd.read_csv(sys.argv[1]+'/p1_p5_results/p1_baseline_93_forecasts.csv')
y=F.y_first; r=lambda p: np.sqrt(((y-p)**2).mean())
print('EN',r(F.release_aware),'TFM',r(F.timesfm_2_5_replay),'mean',r(F.equal_mean_replay),'AR',r(B0.ar1_ols))
sys.path[:0]=[sys.argv[2], sys.argv[2]+'/work_v47/repo/vn-rtnowcast-main']
import os; os.chdir(sys.argv[2])
from p5_amended_18_gate_stress import evaluate
F['original_a']=F.release_aware
G0=pd.read_csv(sys.argv[1]+'/p1_p5_results/p5_amended_18_gate_forecasts.csv')
F=F.merge(G0[['quarter','h','n_released_oos_outcomes']],on=['quarter','h'])
d,S=evaluate(F,'release_aware','ts')
print({k:round(v,3) for k,v in S['rmse'].items()}, 'cp10 switches',S['cp_0.10_switches'])
