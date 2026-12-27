import unittest
from unittest.mock import patch
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, RandomForestRegressor
import torch
from ssmtl.forest import ForestTable
from ssmtl.deep import SoftSharingMLP
from experiments.v5_cover import transform
from experiments.v6_extensions import neighbor_targets
from experiments.v6_inference import CoverPredictor, EvidenceMap


class Inference(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(921)
        self.x = rng.uniform(-50.,250.,size=(90,54))
        self.x[:,10:14] = np.eye(4)[rng.integers(4,size=90)]
        self.x[:,14:] = np.eye(40)[rng.integers(40,size=90)]
        self.y = np.arange(70)%7

    def test_unequal_depth_leaves_and_thresholds(self):
        for kind in (ExtraTreesClassifier,RandomForestClassifier):
            forest = kind(n_estimators=11,random_state=41).fit(self.x[:70],self.y)
            table = ForestTable(forest)
            x = self.x.copy()
            root = forest.estimators_[0].tree_
            x[0,root.feature[0]] = root.threshold[0]
            np.testing.assert_allclose(table.predict_proba(x),forest.predict_proba(x),atol=1.e-14)
            # All nodes in the constant-label model are terminal.
            fixed = kind(n_estimators=2,random_state=41).fit(x[:70],self.y*0)
            np.testing.assert_array_equal(ForestTable(fixed).predict_proba(x),np.ones((90,1)))
            with self.assertRaises(ValueError):
                table.predict_proba(x[:,1:])
            x[0,0] = np.nan
            with self.assertRaises(ValueError):
                table.predict_proba(x)
        with self.assertRaises(ValueError):
            ForestTable(RandomForestRegressor(n_estimators=1).fit(self.x[:70],self.y))

    def test_leave_out_and_cached_probabilities(self):
        x,y = self.x,self.y
        m,train = EvidenceMap.build(x[:70],y,37,64)
        np.testing.assert_array_equal(m.neighbor_targets,neighbor_targets(x[:70],y))
        (a,b),_ = transform([x[:70],x[70:]],y,37,64)
        np.testing.assert_allclose(a,train,atol=1.e-6)
        np.testing.assert_allclose(m.views(x[70:]),b,atol=1.e-6)
        np.testing.assert_allclose(m.views(x[70:73]),b[:,:3],atol=1.e-6)
        with self.assertRaises(ValueError):
            EvidenceMap.build(x[:70],y[:-1],37,64)
        net = SoftSharingMLP(54,7)
        with torch.no_grad():
            net.weights[1][:,:6] = 0.
        p = CoverPredictor(m,net,torch.ones(7),torch.zeros(7))
        ref = p.predict_proba(x[70:],fast=False)
        np.testing.assert_allclose(ref.sum(1),np.ones(20),atol=2.e-7)
        with patch.object(m.forests[0],'predict_proba',side_effect=AssertionError):
            np.testing.assert_allclose(p.predict_proba(x[70:],chunk=3),ref,atol=1.e-6)
        self.assertEqual(p.predict_proba(x[:0]).shape,(0,7))
        with self.assertRaises(ValueError):
            p.predict_proba(x,chunk=0)
        with self.assertRaises(ValueError):
            CoverPredictor.train(x[:70],y,x[70:],y[:20],policy='test')

    def test_smoothed_predictor(self):
        x,y = self.x,self.y
        with self.assertRaises(ValueError):
            CoverPredictor.train(x[:70],y,x[70:],y[:20]%6,smoothing=True)
        est = CoverPredictor.train(x[:70],y,x[70:],y[:20],smoothing=True,correct_prior=True)
        self.assertFalse(hasattr(est.mapping,'neighbor_targets'))
        p = est.predict_proba(x[70:])
        np.testing.assert_allclose(p.sum(1),1.,atol=3.e-7)
        np.testing.assert_allclose(p,est.predict_proba(x[70:],fast=False),atol=2.e-6)
