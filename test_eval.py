import unittest
import numpy as np
from evaluate import cox,compare
import pandas as pd

class SurvivalTests(unittest.TestCase):
    def test_breslow_ties_and_censoring(self):
        x=np.zeros((4,1))
        p=cox(x,np.array([7,7,14,30]),np.array([1,1,1,0]),x)
        np.testing.assert_allclose(p[:,0],1-np.exp(-np.array([.5,1,1])))
    def test_paired_intervals(self):
        g=pd.DataFrame(dict(pid=list('aabcd'),days=[3,30,30,24,30],any30=[1,0,0,1,0]))
        p=np.array([.1,.2,.3,.4,.5])
        row=compare(dict(Original=p,copy=p),g,'fixture')[1]
        self.assertEqual((row['low'],row['high'],row['patients']),(0,0,4))
