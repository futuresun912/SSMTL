"""Independent checks on coordinate scaling, training labels and prediction."""
import unittest
import numpy as np
import torch
from experiments.v7_map import TerrainEvidence
from experiments.v7_cover import Predictor, fit, config, initialize, _fit
from experiments.v7_geometric import settings, coefficients, figure_settings, FIGURES
from ssmtl.deep import Penalty
from ssmtl.depth import layer_penalty


def sample():
    rng = np.random.default_rng(23)
    x = rng.uniform(0.,250.,(94,54))
    x[:,0] += 2400
    x[:,4] -= 100
    x[:,10:14] = np.eye(4)[rng.integers(4,size=len(x))]
    x[:,14:] = np.eye(40)[rng.integers(40,size=len(x))]
    return x[:84],rng.permutation(np.arange(84)%7),x[84:]


class Terrain(unittest.TestCase):
    def test_exclusion_in_teacher_and_raw_channels(self):
        x,y,q = sample()
        ref,a,t = TerrainEvidence.fit_transform(x,y)
        # Undo unsupervised per-channel scaling to test evidence before standardization.
        raw = (a.transpose(1,0,2)[:,:,:42]*ref.sd+ref.mean)
        for i in [0,8,73]:
            other = y.copy()
            other[i] = (other[i]+1)%7
            new,b,soft = TerrainEvidence.fit_transform(x,other)
            np.testing.assert_allclose(soft[i],t[i],atol=1.e-11)
            mask = (np.abs(a[:,i,:42])<4.999)&(np.abs(b[:,i,:42])<4.999)
            self.assertGreater(mask.sum(),260)
            np.testing.assert_allclose((b[:,i,:42]*new.sd+new.mean)[mask],raw[i][mask],
                                       atol=1.e-6)
        self.assertEqual(ref.transform(q)[0].shape,(7,10,54))

    def test_block_and_query_independence(self):
        x,y,q = sample()
        x[:,10:14] = [1.,0.,0.,0.]
        m,_,_ = TerrainEvidence.fit_transform(x,y)
        views,probs = m.transform(q)
        q[:-1] = x[:9]
        v,p = m.transform(q[-1:])
        np.testing.assert_allclose(v,views[:,-1:],atol=1.e-6)
        np.testing.assert_allclose(p,probs[-1:],atol=1.e-10)
        np.testing.assert_allclose(probs.sum(1),1.)

    def test_invalid_inputs(self):
        x,y,q = sample()
        for target in (y[:-1],y.astype(float),y%6,y-1):
            with self.assertRaises(ValueError):
                TerrainEvidence.fit_transform(x,target)
        for i in [3,5,9,10]:
            bad = x.copy()
            bad[0,i] = -1
            with self.assertRaises(ValueError):
                TerrainEvidence.fit_transform(bad,y)

    def test_geometric_coefficients_and_homogeneity(self):
        cfg = settings(17,'geometric')
        model,_ = initialize(cfg['init'],cfg['sd'],cfg['exponent'])
        x = torch.arange(54,dtype=torch.float32)[None]/54
        before = model(x).detach()
        with torch.no_grad():
            acc = 1.
            for w,b,s in zip(model.weights,model.biases,cfg['scale']):
                w.mul_(s)
                acc *= s
                b.mul_(acc)
        torch.testing.assert_close(model(x),before,atol=1.e-6,rtol=1.e-6)
        for g1,g2,phi in ((1.e-6,1.e-4,2.),(1.e-6,1.e-5,2.),(.001,.04,5.)):
            terms = coefficients(g1,g2,phi)
            score = sum(layer_penalty(w,p) for w,p in zip(model.weights,terms))
            torch.testing.assert_close(score,model.penalty(Penalty(g1,g2,phi)))
        self.assertEqual(settings(17,'figure')['penalties'],config(17,'table')['penalties'])

    def test_figure_controls(self):
        full = figure_settings(11501,'full')
        self.assertEqual(full['penalties'],config(11501,'table')['penalties'])
        self.assertAlmostEqual(np.prod(full['scale']),1.)
        for arm in FIGURES:
            cfg = figure_settings(11501,arm)
            self.assertEqual(cfg['init'],11501 if arm=='varied' else 42)
            self.assertEqual(cfg['rates'],full['rates'])
            for penalty in cfg['penalties']:
                self.assertEqual(penalty['direction'],0.)
                for key in ('network','neuron'):
                    self.assertEqual(penalty[key]>0,arm not in ('none','feature'))
                for key in ('row','entry'):
                    self.assertEqual(penalty[key]>0,arm not in ('none','task'))

    def test_training_and_predictor(self):
        x,y,q = sample()
        m,views,soft = TerrainEvidence.fit_transform(x,y)
        for bad in (soft[:-1],soft*.4,soft*np.nan):
            with self.assertRaises(ValueError):
                fit(views,y,bad,7)
        old = torch.random.get_rng_state()
        net = Predictor.train(x,y,seed=772)
        self.assertTrue(torch.equal(old,torch.random.get_rng_state()))
        probs = net.predict_proba(q)
        np.testing.assert_allclose(probs.sum(1),1.,atol=4.e-7)
        np.testing.assert_allclose(probs,net.predict_proba(q,chunk=1),atol=2.e-6)
        self.assertEqual(net.predict_proba(q[:0]).shape,(0,7))
        with self.assertRaises(ValueError):
            net.predict_proba(q,chunk=0)
