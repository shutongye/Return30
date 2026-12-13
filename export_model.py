"""Export the gradient boosting benchmark as numeric trees, without pickle."""
import hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import HistGradientBoostingClassifier
from train import features,split
from predict import score

d=pd.read_csv('cohort.csv',true_values=['t'],false_values=['f'])
d.dis=pd.to_datetime(d.dis,utc=True)
d[features]=d[features].astype(float)
a,b,_=split(d)
m=HistGradientBoostingClassifier(max_iter=80,max_leaf_nodes=7,min_samples_leaf=30,l2_regularization=2,random_state=42).fit(a[features],a.any30)
trees=[]
for stage in m._predictors:
    nodes=stage[0].nodes
    trees.append([[float(n['value'])] if n['is_leaf'] else
                  [int(n['feature_idx']),float(n['num_threshold']),int(n['left']),int(n['right'])] for n in nodes])
obj=dict(version='return30-hgb-v1',features=features,cohort_sha256=hashlib.sha256(Path('cohort.csv').read_bytes()).hexdigest(),bias=float(m._baseline_prediction.item()),trees=trees)
f=Path('boosting.json')
f.write_text(json.dumps(obj,allow_nan=False,indent=1)+'\n')
obj=json.loads(f.read_text())
pred=np.array([score(obj,r) for r in d[features].to_dict('records')])
np.testing.assert_allclose(pred,m.predict_proba(d[features])[:,1],rtol=0,atol=1e-12)
print(len(pred),roc_auc_score(b.any30,pred[b.index]),hashlib.sha256(f.read_bytes()).hexdigest())
