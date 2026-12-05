import sys, json, numpy as np, pandas as pd
from pathlib import Path
root=Path.cwd(); sys.path[:0]=[str(root), str(root/'work_v47/repo/vn-rtnowcast-main'), str(root/'work_v47/analysis_release_audit')]
import vnrt.models as M
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import ElasticNetCV
class QuarterForwardCV:
    """Forward-chaining folds over whole quarters (rows are sorted, 3 horizons per quarter)."""
    def __init__(self,n_splits=5,per=3): self.n_splits=n_splits; self.per=per
    def get_n_splits(self,X=None,y=None,groups=None): return self.n_splits
    def split(self,X,y=None,groups=None):
        n=len(X); nq=n//self.per; k=self.n_splits; blk=max(1,nq//(k+1))
        for i in range(k):
            tr_end=nq-(k-i)*blk; va_end=tr_end+blk
            yield np.arange(0,tr_end*self.per), np.arange(tr_end*self.per, min(n,va_end*self.per))
def en_ts():
    return make_pipeline(SimpleImputer(strategy='median'), StandardScaler(),
                         ElasticNetCV(l1_ratio=[.1,.5,.9], cv=QuarterForwardCV(), max_iter=20000))
M.elastic_net=en_ts
import p5_amended_18_protocol as P
P.elastic_net=en_ts
P.run()
