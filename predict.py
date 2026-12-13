"""Score a complete synthetic record using only Python's standard library."""
import json,math
from pathlib import Path

def score(model,row):
    if set(row)!=set(model['features']): raise ValueError('Expected exactly seven features')
    x=[float(row[f]) for f in model['features']]
    if not all(map(math.isfinite,x)): raise ValueError('Missing or non-finite features')
    total=model['bias']
    for tree in model['trees']:
        node=tree[0]
        while len(node)>1:
            j,t,l,r=node
            node=tree[l if x[j]<=t else r]
        total+=node[0]
    return 1/(1+math.exp(-total))

if __name__=='__main__':
    model=json.loads(Path('boosting.json').read_text())
    print(score(model,dict(age_years=72,stay_days=4,prior_ip=1,prior_ed=2,hypertension=True,diabetes=False,heart_failure=False)))
