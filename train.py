import hashlib,json,joblib
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss
from sklearn.calibration import calibration_curve

features='age_years stay_days prior_ip prior_ed hypertension diabetes heart_failure'.split()

def split(d):
    cutoff=pd.Timestamp('2022-01-01',tz='UTC')
    a=d[d.dis+pd.Timedelta(days=30)<cutoff]
    b=d[d.dis>=cutoff]
    return a,b,b[~b.pid.isin(a.pid)]

def scores(y,p):
    obs,pred=calibration_curve(y,p,n_bins=5,strategy='quantile')
    return {'ROC-AUC':roc_auc_score(y,p),'AP':average_precision_score(y,p),
            'Brier':brier_score_loss(y,p),'mean':float(p.mean()),'bins':list(zip(pred.tolist(),obs.tolist()))}

def train():
    d=pd.read_csv('cohort.csv',true_values=['t'],false_values=['f'])
    d.dis=pd.to_datetime(d.dis,utc=True)
    assert not d.isna().any().any() and not d.duplicated(['pid','dis']).any()
    assert (d.ed30<=d.any30).all()
    d[features]=d[features].astype(float)
    a,b,new=split(d)
    def counts(g):
        return dict(n=len(g),patients=int(g.pid.nunique()),events=int(g.any30.sum()),ed=int(g.ed30.sum()))
    report=dict(qc=json.loads(Path('qc.json').read_text()),cohort=counts(d),train=counts(a),test=counts(b),
                unseen=counts(new),gap=len(d)-len(a)-len(b),models={})
    models={'Logistic':make_pipeline(StandardScaler(),LogisticRegression(max_iter=500)),
            'Boosting':HistGradientBoostingClassifier(max_iter=80,max_leaf_nodes=7,min_samples_leaf=30,l2_regularization=2,random_state=42)}
    for key,m in {'Prevalence':None,**models}.items():
        if m is not None:m.fit(a[features],a.any30)
        report['models'][key]={}
        for group,g in [('test',b),('unseen',new)]:
            if g.any30.nunique()!=2: continue
            p=np.full(len(g),a.any30.mean()) if m is None else m.predict_proba(g[features])[:,1]
            report['models'][key][group]=scores(g.any30,p)
    report['drift']={k:float((b[k].mean()-a[k].mean())/(a[k].std() or 1)) for k in features}
    digest=hashlib.sha256()
    for f in ['build.py','train.py','cohort.sql','cohort.csv']:digest.update(Path(f).read_bytes())
    report['version']='any30-'+digest.hexdigest()[:12]
    # Fixed in advance. Test metrics are never used to select the API model.
    joblib.dump((report['version'],models['Logistic'],features),'model.joblib')
    Path('metrics.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    html=Path('template.html').read_text().replace('DATA_HERE',json.dumps(report))
    Path('report.html').write_text(html)
    print(report['cohort'],report['train'],report['test'],report['unseen'])
if __name__=='__main__':train()
