import joblib,pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel,Field,ConfigDict

app=FastAPI(title='Return30 • synthetic demonstration only')
version,model,cols=joblib.load('model.joblib')
class Record(BaseModel):
    model_config=ConfigDict(extra='forbid',strict=True,allow_inf_nan=False)
    age_years:int=Field(ge=18,le=120)
    stay_days:float=Field(ge=0)
    prior_ip:int=Field(ge=0)
    prior_ed:int=Field(ge=0)
    hypertension:bool
    diabetes:bool
    heart_failure:bool

@app.get('/health')
def health():return {'version':version,'model':'logistic','synthetic_only':True}

@app.post('/score')
def score(row:Record):
    x=pd.DataFrame([row.model_dump()])[cols].astype(float)
    return {**health(),'any_inpatient_return_30d':float(model.predict_proba(x)[0,1])}
