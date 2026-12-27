"""Independent checks of the regional training map and structured restarts."""
import unittest
import numpy as np
import torch
from scipy.spatial.distance import cdist

from experiments.v8_terrain import Terrain, ridge
from experiments.v8_cover import Predictor, config
from experiments.v8_stable import StablePredictor, choose, quality
from experiments.v8_speed import dense_reference
from experiments.v8_fast import FastPredictor
from experiments.v7_geometric import coefficients
from tests.test_v7_cover import sample


class RegionalMap(unittest.TestCase):
    def test_ridge_against_deleted_systems(self):
        x,y,_ = sample()
        for m in (1,2,11):
            d = cdist(x[:m,:10],x[:m,:10])
            target = np.eye(7)[y[:m]]
            loo,coef = ridge(d,target)
            gram = np.exp(-d/2400.)+.06*np.eye(m)
            np.testing.assert_allclose(coef,np.linalg.solve(gram,target),atol=1.e-12)
            for i in range(m):
                keep = np.arange(m)!=i
                prediction = gram[i,keep]@np.linalg.solve(gram[keep][:,keep],target[keep])
                np.testing.assert_allclose(loo[i],prediction,atol=1.e-12)

    def test_own_label_excluded_before_standardization(self):
        x,y,_ = sample()
        ref,_,soft = Terrain.fit_transform(x,y)
        votes,z,r = ref._evidence(x,np.eye(7)[y])
        for i in (0,8,73):
            other = y.copy()
            other[i] = (y[i]+3)%7
            new,_,t = Terrain.fit_transform(x,other)
            local,a,b = new._evidence(x,np.eye(7)[other])
            for src,dst in zip([*votes,z,r,soft],[*local,a,b,t]):
                np.testing.assert_allclose(src[i],dst[i],atol=1.e-11,rtol=0.)

    def test_unseen_region_and_batch_independence(self):
        x,y,q = sample()
        x[:,10:14] = [1.,0.,0.,0.]
        q[-1,10:14] = [0.,0.,0.,1.]
        ref,_,_ = Terrain.fit_transform(x,y)
        votes,_,r = ref._evidence(q,None)
        for v in votes:
            np.testing.assert_allclose(v[-1],np.bincount(y)/len(y))
        np.testing.assert_array_equal(r[-1],0.)
        a,p = ref.transform(q)
        b,t = ref.transform(q[-1:])
        np.testing.assert_allclose(a[:,-1:],b,atol=1.e-6)
        np.testing.assert_allclose(p[-1:],t,atol=1.e-11)

    def test_invalid_inputs_and_counts(self):
        x,y,q = sample()
        for malformed in (y[:-1],y.astype(float),y%6,np.repeat(range(7),[1,13,14,14,14,14,14])):
            with self.assertRaises(ValueError):
                Terrain.fit_transform(x,malformed)
        with self.assertRaises(ValueError):
            Predictor.train(x,y,target_counts=np.full(7,np.nan))
        q[0,10:14] = 0.
        with self.assertRaises(ValueError):
            Terrain.fit_transform(x,y)[0].transform(q)

    def test_dense_and_packed_geometry(self):
        x,y,q = sample()
        cfg = config(13101)
        self.assertAlmostEqual(np.prod(cfg['scale']),1.)
        for row,p in zip(cfg['penalties'],coefficients(1.e-6,1.e-5,2.)):
            self.assertEqual(row,vars(p))
        state = torch.random.get_rng_state()
        model = Predictor.train(x,y,13101)
        expected = dense_reference(x,y,13101,q)
        self.assertTrue(torch.equal(state,torch.random.get_rng_state()))
        for chunk in (1,6,512):
            np.testing.assert_allclose(model.predict_proba(q,chunk=chunk),expected,atol=2.e-6)

    def test_selection_and_cached_adapter(self):
        x,y,q = sample()
        model = StablePredictor.train(x,y)
        self.assertEqual(model.selected,choose(model.history))
        self.assertEqual(quality(model.history[model.selected]['layers']),
                         max(quality(h['layers']) for h in model.history))
        fast = FastPredictor.from_predictor(model)
        np.testing.assert_allclose(model.predict_proba(q),fast.predict_proba(q),atol=2.e-6)

    def test_choose_only_reads_structure(self):
        def item(n):
            keys = ['neuron_zero','weight_zero','net_r','unit_r']
            return dict(layers=[{k:(1,-1,1,-1)[j]*i if j<n else 0.
                                  for j,k in enumerate(keys)} for i in (0.,.1,.2)])
        self.assertEqual(choose([item(0),item(2),item(4)]),2)
        self.assertEqual(choose([item(i) for i in (1,3,3,2,0)]),1)
        for seq in ([],[item(1)],[item(4),item(1)],[item(0)]*6):
            with self.assertRaises(ValueError):
                choose(seq)
