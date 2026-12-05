import pandas as pd, sys
R=sys.argv[1]; out=sys.argv[2]
Q=pd.read_csv(R+'/p5_exception_queue_UNVERIFIED.csv'); pop=Q[Q.value_first.notna()]
S=pd.read_csv(R+'/p5_public_source_second_pass.csv')
m=pop.merge(S[['reference_month','series','second_unique_value','second_candidates','second_candidate_count','ledger_value_in_second_candidates']],on=['reference_month','series'],how='left')
ok=(m.second_candidate_count==1)&(m.ledger_value_in_second_candidates==True)
six=m[~ok]; six.to_csv(out,index=False); print(six[['reference_month','series','value_first','flags','second_candidates']].to_string())
