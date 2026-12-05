import pandas as pd, json, sys
R=sys.argv[1]
print(json.dumps({k:v for k,v in json.load(open(R+'/p1_p5_summary.json')).items() if 'exception' in k or 'p5' in k.lower()},indent=0)[:1500])
Q=pd.read_csv(R+'/p5_exception_queue_UNVERIFIED.csv')
fl=Q['flags']
pop=Q[Q.value_first.notna()]
print('queue',len(Q),'populated flagged',len(pop))
print('jump',int(pop['flags'].str.contains('jump').sum()),'modeldiff',int(pop['flags'].str.contains('difference').sum()),'both',int((pop['flags'].str.contains('jump')&pop['flags'].str.contains('difference')).sum()))
S=pd.read_csv(R+'/p5_public_source_second_pass.csv')
m=pop.merge(S[['reference_month','series','second_unique_value','ledger_value_in_second_candidates','second_candidate_count']],on=['reference_month','series'],how='left')
m['agree']=(m.second_candidate_count==1)&(m.ledger_value_in_second_candidates==True)
print('flagged populated that second extractor uniquely confirms',int(m.agree.sum()),'not confirmed',int((~m.agree).sum()))
non=S[(S.ledger_value.notna())&~((S.second_candidate_count==1)&(S.ledger_value_in_second_candidates==True))]
k=set(zip(pop.reference_month,pop.series)); u=set(zip(non.reference_month,non.series))
print('union cells needing reread (76 unconfirmed OR flagged):',len(k|u),' flagged&unconfirmed',len(k&u))
