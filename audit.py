"""Post-hoc sensitivity checks on the previously inspected test period."""
from train import features,split
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,average_precision_score
from sklearn.inspection import permutation_importance
import pandas as pd,numpy as np

d=pd.read_csv('cohort.csv',true_values=['t'],false_values=['f'])
d.dis=pd.to_datetime(d.dis,utc=True)
d[features]=d[features].astype(float)
a,b,u=split(d)
assert a.dis.max()+pd.Timedelta(days=30)<b.dis.min()
assert not set(u.pid)&set(a.pid)
assert not set(features)&{'days','dis','pid','any30','ed30'}
def fit(cols):
    return HistGradientBoostingClassifier(max_iter=80,max_leaf_nodes=7,min_samples_leaf=30,l2_regularization=2,random_state=42).fit(a[cols],a.any30)
m=fit(features)
rows=[]
def report(label,g,p):
    rows.append([label,len(g),g.pid.nunique(),int(g.any30.sum()),g.any30.mean(),roc_auc_score(g.any30,p),average_precision_score(g.any30,p)])
report('Prior admissions count as score',b,b.prior_ip)
for cols in [['prior_ip'],features]:
    model=make_pipeline(StandardScaler(),LogisticRegression(max_iter=500)).fit(a[cols],a.any30)
    report(f'Logistic {len(cols)}',b,model.predict_proba(b[cols])[:,1])
for label,g in [('All',b),('Unseen',u),('Seen',b[b.pid.isin(a.pid)]),('First test discharge per patient',b.sort_values('dis').drop_duplicates('pid'))]:
    report(label,g,m.predict_proba(g[features])[:,1])
for removed in [['prior_ip'],['stay_days'],['prior_ip','stay_days'],['prior_ip','prior_ed']]:
    cols=[x for x in features if x not in removed]
    report('Without '+' + '.join(removed),b,fit(cols).predict_proba(b[cols])[:,1])
tab=pd.DataFrame(rows,columns=['model','discharges','patients','events','rate','auc','average_precision'])
print(tab.round(4).to_string(index=False))
tab.to_csv('audit.csv',index=False)
r=permutation_importance(m,b[features],b.any30,n_repeats=20,random_state=17,scoring='roc_auc')
imp=pd.DataFrame(dict(feature=features,mean_auc_drop=r.importances_mean,sd=r.importances_std)).sort_values('mean_auc_drop',ascending=False)
print(imp.to_string(index=False))
imp.to_csv('importance.csv',index=False)
print(b.groupby(pd.cut(b.prior_ip,[-1,0,1,3,6,99])).any30.agg(['size','sum','mean']))
# Paired patient bootstrap using tied-score midranks with discharge weights.
ix=pd.factorize(b.pid)[0]
n=ix.max()+1
w=np.random.default_rng(501).multinomial(n,np.full(n,1/n),size=2000)[:,ix]
def auc_draws(scores):
    _,bins=np.unique(scores,return_inverse=True)
    pos=b.any30.to_numpy()==1
    def counts(mask):
        return np.array([np.bincount(bins[mask],weights=row[mask],minlength=bins.max()+1) for row in w])
    p,q=counts(pos),counts(~pos)
    return (p*(np.cumsum(q,axis=1)-q/2)).sum(1)/(p.sum(1)*q.sum(1))
diff=auc_draws(m.predict_proba(b[features])[:,1])-auc_draws(b.prior_ip)
print('95% paired interval for difference in ROC-AUC',np.percentile(diff,[2.5,97.5]))
print('distinct patients with events',b.loc[b.any30==1,'pid'].nunique())
