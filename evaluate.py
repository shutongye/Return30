"""Offline comparison. All probabilities concern synthetic outcomes only."""
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from scipy.optimize import minimize,brentq
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.ensemble import HistGradientBoostingClassifier
from train import features,split

def cox(x,days,y,test):
    # Breslow partial likelihood; risk sets include censoring at the event time.
    scale=StandardScaler().fit(x)
    x=scale.transform(x)
    t,counts=np.unique(days[y==1],return_counts=True)
    risk=(t[:,None]<=days[None,:]).astype(float)
    total=x[y==1].sum(0)
    def objective(beta):
        w=np.exp(x@beta)
        denom=risk@w
        return counts@np.log(denom)-total@beta, ((counts/denom@risk)*w)@x-total
    fit=minimize(objective,np.zeros(x.shape[1]),jac=True,method='BFGS')
    assert np.linalg.norm(fit.jac)<1e-3
    jumps=counts/(risk@np.exp(x@fit.x))
    rr=np.exp(scale.transform(test)@fit.x)
    return np.stack([-np.expm1(-rr*jumps[t<=h].sum()) for h in [7,14,30]])

def logistic(z,y,u):
    m=LogisticRegression(C=np.inf,tol=1e-10).fit(z[:,None],y)
    return m.predict_proba(u[:,None])[:,1],float(m.coef_[0,0])

def intercept(z,y):
    return brentq(lambda a:expit(z+a).mean()-y.mean(),-50,50)

def odds(p):return logit(np.clip(p,1e-6,1-1e-6))

def compare(pred,g,group,ref='Original',h=30):
    y=((g.any30==1)&(g.days<=h)).astype(int).to_numpy()
    ix=pd.factorize(g.pid)[0]
    n=ix.max()+1
    # Paired patient resampling. Repeated discharges travel together.
    rng=np.random.default_rng(321)
    weights=rng.multinomial(n,np.full(n,1/n),size=2000)[:,ix].astype(float)
    weights/=weights.sum(axis=1,keepdims=True)
    rows=[]
    for name,p in pred.items():
        assert np.isfinite(p).all() and p.min()>=0 and p.max()<=1
        loss=(p-y)**2
        change=loss-(pred[ref]-y)**2
        lo,hi=np.percentile(weights@change,[2.5,97.5])
        rows.append(dict(group=group,days=h,model=name,n=len(y),patients=n,events=y.sum(),
           observed=y.mean(),predicted=p.mean(),auc=roc_auc_score(y,p),ap=average_precision_score(y,p),
           brier=loss.mean(),reference=ref,delta=change.mean(),low=lo,high=hi,
           offset=intercept(odds(p),y),slope=logistic(odds(p),y,odds(p))[1]))
    return rows

def run():
    d=pd.read_csv('cohort.csv',true_values=['t'],false_values=['f'])
    d.dis=pd.to_datetime(d.dis,utc=True)
    d[features]=d[features].astype(float)
    assert d.days.between(0,30,inclusive='right').all() and (d.days[d.any30==0]==30).all()
    full,test,new=split(d)
    cutoff=pd.Timestamp('2021-01-01',tz='UTC')
    a=full[full.dis+pd.Timedelta(days=30)<cutoff]
    cal=full[full.dis>=cutoff]
    assert a.dis.max()+pd.Timedelta(days=30)<cal.dis.min()
    assert cal.dis.max()+pd.Timedelta(days=30)<test.dis.min()
    print([(len(g),int(g.any30.sum())) for g in (a,cal,full,test,new)])
    def boost(g):
        return HistGradientBoostingClassifier(max_iter=80,max_leaf_nodes=7,min_samples_leaf=30,
            l2_regularization=2,random_state=42).fit(g[features],g.any30)
    base=boost(full)
    short=boost(a)
    z=short.decision_function(cal[features])
    u=short.decision_function(test[features])
    y=cal.any30.to_numpy()
    surv=cox(full[features],full.days.to_numpy(),full.any30.to_numpy(),test[features])
    assert (np.diff(surv,axis=0)>=0).all()
    pred={'Original':base.predict_proba(test[features])[:,1],'Short':expit(u),
          'Intercept':expit(u+intercept(z,y)),'Platt':logistic(z,y,u)[0],
          'Isotonic':IsotonicRegression(out_of_bounds='clip').fit(z,y).predict(u),'Cox':surv[-1]}
    rows=compare(pred,test,'All')
    mask=test.index.isin(new.index)
    rows+=compare({k:p[mask] for k,p in pred.items()},new,'Unseen')
    rows+=compare({k:pred[k] for k in ['Short','Intercept','Platt','Isotonic']},test,'Matched','Short')
    for i,h in enumerate([7,14]):
        temp=full.copy()
        temp.any30=((temp.any30==1)&(temp.days<=h)).astype(int)
        rows+=compare({'Boost':boost(temp).predict_proba(test[features])[:,1],'Cox':surv[i]},test,'Early','Boost',h)
    table=pd.DataFrame(rows)
    table.to_csv('comparison.csv',index=False)
    print(table[['group','days','model','observed','predicted','auc','brier','delta','low','high','slope']].round(5).to_string(index=False))
if __name__=='__main__':run()
