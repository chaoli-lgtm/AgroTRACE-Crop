import unittest
import numpy as np
import pandas as pd
from agrotrace_crop import potato,custom,diagnostics,transfer

class Workflows(unittest.TestCase):
    def test_crop(self):
        v,w=custom.synthetic()
        par=custom.calibrate(v[v.split=="train"],w)
        z=custom.predict(v[v.split=="test"],w,par,allocation=lambda f,c: f.progress*.25)
        self.assertTrue(np.allclose(z.harvest,z.biomass*z.progress*.25))
        self.assertEqual(len(z),24)
        with self.assertRaises(ValueError):
            custom.calibrate(v,w)
        with self.assertRaises(ValueError):
            custom.predict(v,w.iloc[:30])
    def test_errors(self):
        v,w=potato.synthetic()
        v["reference_lai"]=v.lai
        v.loc[1,"reference_lai"]=np.nan
        scores,t=diagnostics.potato_diagnostics(v,w)
        self.assertEqual(len(scores),8)
        self.assertEqual(scores.loc[scores.scenario=="S2","n"].item(),25)
        self.assertAlmostEqual(scores.loc[scores.scenario=="S2","reduction_pct"].item(),0.)
        self.assertTrue(np.allclose(t.net_error,t.biomass_term+t.hi_term+t.interaction))
        self.assertEqual(len(diagnostics.ablation(v,w)),14)
    def test_retained(self):
        v,w=potato.synthetic("highland")
        result,info=transfer.transfer(v,w,"hebei")
        y,_=transfer.transfer(v.assign(observed_biomass=-5,observed_tuber=2,lai=0),w,"hebei")
        self.assertTrue(np.allclose(y.tuber,result.tuber))
        self.assertEqual(info["reference_n"],30000)
        self.assertNotIn("observed_tuber",y)
    def test_experiment(self):
        a,b=potato.synthetic()
        c,d=potato.synthetic("highland")
        frame=pd.concat([a,c],ignore_index=True)
        weather=pd.concat([b,d])
        z=transfer.validate_groups(frame,weather)
        self.assertEqual(len(z),4)
        self.assertTrue((z.n==30).all())
        frame["region"]=np.arange(len(frame))%2
        with self.assertRaises(ValueError):
            list(transfer.group_folds(frame,"region"))

