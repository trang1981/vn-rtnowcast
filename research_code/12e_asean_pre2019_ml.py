import sys; sys.path.insert(0,'/home/user/work'); import pandas as pd, numpy as np, lib
ns=vars(lib).copy(); S='/mnt/project-files/nowcasting_data/scripts/'
exec(open(S+'06_fab_gate_combination.py').read(),ns); exec(open(S+'07_asean_out_of_sample.py').read().split("if __name__")[0],ns)
M,Q=ns['load_asean']('/mnt/project-files/nowcasting_data/asean'); m,q,kw=lib.load('/mnt/project-files/nowcasting_data/')
out=[]
for c in ['THA','IDN','MYS','PHL']:
    R=ns['run_asean_country'](c,M,Q,m,oos_start='2012Q1',train_start='2007Q1',with_fm=False); out.append(R[R.quarter<pd.Period('2019Q1','Q')]); print(c,len(R))
pd.concat(out).to_csv('/mnt/project-files/nowcasting_data/new_data/calendar_fix/asean_pre2019_ml.csv',index=False)
