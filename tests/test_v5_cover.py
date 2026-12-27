import unittest

import numpy as np
import torch

from experiments.v5_cover import (transform, forest_probabilities, local_probabilities,
                                 draw, prior_shift, fit, REG)
from experiments.deep import split_indices


class CoverTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(30)
        self.x = rng.normal(size=(70,54))
        self.x[:,:10] *= 100
        self.x[:,10:14] = np.eye(4)[rng.integers(4,size=70)]
        self.x[:,14:] = np.eye(40)[rng.integers(40,size=70)]
        self.y = np.arange(42)%7

    def test_sampling(self):
        y = np.repeat(np.arange(7), [4200,5500,720,80,240,380,480])
        for seed in (95,99):
            a,b,c = draw(y,seed,'natural')
            for x, ref in zip((a,b,c), split_indices(y,2000,seed)):
                np.testing.assert_array_equal(x,ref)
            tr,va,te = draw(y,seed,'sqrt')
            np.testing.assert_array_equal(b,va)
            np.testing.assert_array_equal(c,te)
            self.assertEqual(len(np.unique(np.r_[tr,va,te])),2000)
            self.assertEqual(len(tr),1200)
            self.assertGreater((y[tr]==3).sum(),(y[a]==3).sum())
            np.testing.assert_array_equal(draw(y,seed,'sqrt')[0],tr)
        with self.assertRaises(ValueError):
            draw(y,95,'unknown')

    def test_fixed_train_and_query_independence(self):
        x,y = self.x,self.y
        f,d = transform([x[:42],x[42:56],x[56:]],y,84,48)
        g,c = transform([x[:42],x[42:56]],y,84,48)
        self.assertEqual(f[0].shape,(7,42,54))
        for i in range(2):
            np.testing.assert_array_equal(f[i],g[i])
            np.testing.assert_allclose(d[i],c[i],atol=1e-13)
        with self.assertRaises(ValueError):
            transform([x[:42],x[42:]],y[:-1],84,48)

    def test_training_row_cannot_supply_own_label(self):
        y = self.y.copy()
        y[0] = 4
        (p,r),(q,s) = [local_probabilities(self.x,labels) for labels in (self.y,y)]
        for a,b in zip(p+[r], q+[s]):
            np.testing.assert_allclose(a[0],b[0],atol=1e-12)
        # Rebuild tree predictions manually from each row's non-sampling trees.
        from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
        tr,te = self.x[:42],self.x[42:]
        out = list(forest_probabilities(tr,self.y,te,15,64))
        for cls,prob in zip([ExtraTreesClassifier,RandomForestClassifier],out):
            forest = cls(n_estimators=64, max_features=.5, bootstrap=True,
                         random_state=15,n_jobs=1).fit(tr,self.y)
            for i in (0,11,26):
                use = [est.predict_proba(tr[i:i+1])[0] for est,ids in
                       zip(forest.estimators_,forest.estimators_samples_) if i not in ids]
                np.testing.assert_allclose(np.mean(use,axis=0),prob[i])
            np.testing.assert_allclose(forest.predict_proba(te),prob[len(tr):])

    def test_prior_and_fixed_refit(self):
        a = np.arange(1,8)
        b = a[::-1]
        p = (a/a.sum())*np.exp(prior_shift(b,a).numpy())
        np.testing.assert_allclose(p,b/b.sum(),rtol=2e-7)
        with self.assertRaises(ValueError):
            prior_shift(a,a-1)
        # A refit has no access to validation or test scores.
        x = np.broadcast_to(self.x[None,:42],(7,42,54)).astype(np.float32)
        model,w,log = fit(x,self.y,11,REG,epochs=2)
        self.assertEqual(log, {'epochs':2})
        self.assertFalse(model.training)
        self.assertEqual(len(w),7)
