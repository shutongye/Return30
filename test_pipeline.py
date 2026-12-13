import unittest,tempfile
from pathlib import Path
import pandas as pd
from fastapi.testclient import TestClient
from api import app
from build import execute
from train import split

class Pipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            (p/'people.csv').write_text('a,1950-01-01,\nb,1950-01-01,\nc,1950-01-01,\n')
            (p/'visits.csv').write_text("""1,a,IMP,2021-01-01,2021-01-04
2,a,IMP,2021-01-02,2021-01-03
3,a,IMP,2021-01-04,2021-01-05
4,a,EMER,2021-02-03,2021-02-04
5,a,IMP,2021-02-04,2021-02-05
6,b,IMP,2021-01-01,2021-01-05
7,b,EMER,2021-01-08,2021-01-09
8,b,IMP,2021-02-05,2021-02-06
9,c,IMP,2024-12-28,2024-12-30
""")
            (p/'dx.csv').write_text('a,44054006,2021-01-06\na,59621000,2021-01-05\n')
            execute(p)
            cls.d=pd.read_csv(p/'cohort.csv')
            cls.client=TestClient(app)
            cls.row=dict(age_years=72,stay_days=4.0,prior_ip=1,prior_ed=2,hypertension=True,diabetes=False,heart_failure=False)
    def test_merge_nested_transfers(self):
        self.assertEqual(list(self.d.stay_days),[4,1,4,1])
    def test_30_inclusive(self):
        self.assertEqual(list(self.d.any30),[1,0,0,0])
    def test_ed_alone_not_readmission(self):
        self.assertEqual(list(self.d.ed30),[1,0,0,0])
    def test_future_diagnosis(self):
        self.assertEqual(list(self.d.diabetes),['f','t','f','f'])
        self.assertEqual(self.d.hypertension.iat[0],'t')
    def test_censored(self):
        self.assertNotIn('c',self.d.pid.values)
    def test_maturity_and_new_patients(self):
        x=pd.DataFrame(dict(pid=list('abab'),dis=pd.to_datetime(['2021-12-01','2021-12-03','2022-01-01','2022-01-02'],utc=True)))
        a,b,c=split(x)
        self.assertEqual((len(a),len(b),list(c.pid)),(1,2,['b']))
    def test_api(self):
        result=self.client.post('/score',json=self.row).json()
        self.assertTrue(0<=result['any_inpatient_return_30d']<=1)
        self.assertEqual(result['version'],self.client.get('/health').json()['version'])
    def test_reject_invalid_and_leakage(self):
        for change in [dict(prior_ip=-1),dict(any30=1),dict(age_years=12)]:
            self.assertEqual(self.client.post('/score',json=self.row|change).status_code,422)
