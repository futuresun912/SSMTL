import unittest
import numpy as np
from ssmtl import Problem, fit_hybrid
from ssmtl.hybrid import _task_gradient, _data_operator
from ssmtl.shallow import weights, penalty
from experiments.v4_baselines import control
from experiments.v4_shallow import voice


class HybridTests(unittest.TestCase):
    def test_task_laplacians_match_all_pairs(self):
        rng = np.random.default_rng(6101)
        x = rng.normal(size=(3, 9, 6))
        x[:, :, 0] = x[:, :, 1]
        x[0, :, 2] = x[0, :, 1] + .001
        tv, te, *_ = weights(.2, .1, 2., 3, 'full')
        ref = np.zeros_like(x)
        for i,j in zip(*np.triu_indices(6, 1)):
            d = x[:, :, i]-x[:, :, j]
            h = 2*te[:, 0] + tv[:, 0]/np.maximum(.1, np.linalg.norm(d, axis=1)[:, None])
            ref[:, :, i] += h*d
            ref[:, :, j] -= h*d
        np.testing.assert_allclose(_task_gradient(x,tv,te,.1), ref, atol=1e-12)

    def test_shared_and_distinct_designs(self):
        rng = np.random.default_rng(7151)
        for xs in ([rng.normal(size=(n, 5))]*3 for n in (2, 50)):
            for designs in (xs, [*xs[:2],rng.normal(size=(15, 5))]):
                prob = Problem(designs, [rng.normal(size=len(x)) for x in designs])
                fun, lip = _data_operator(prob)
                w = rng.normal(size=(5, 3))
                expected = np.column_stack([x.T@(x@w[:, i]-y)
                                             for i,(x,y) in enumerate(prob.data)])
                np.testing.assert_allclose(fun(w), expected, atol=1.e-11)
                self.assertAlmostEqual(lip,max(np.linalg.norm(x,2)**2 for x,_ in prob.data))
                self.assertNotIn('edges', vars(prob))

    def test_agreement_beyond_radius(self):
        rng = np.random.default_rng(5001)
        xs = [rng.normal(size=(30+i, 8)) for i in range(6)]
        ys = [x@rng.normal(size=8) for x in xs]
        prob = Problem(xs,ys)
        args = dict(gamma1=.02, gamma2=.08, h=1, tol=1e-9, max_iter=5000)
        mod, log = fit_hybrid(prob, **args, radius=.1)
        self.assertNotIn('edges',vars(prob))
        ref = prob.fit(**args)
        self.assertTrue(mod.converged_ and ref.converged_)
        self.assertEqual(log.smooth_pairs,0)
        np.testing.assert_allclose(mod.coef_, ref.coef_, atol=2.e-7)
        v = penalty(mod.components_,.02,.08,2.)
        v += sum(.5*np.mean((y-pred)**2) for y,pred in zip(ys,mod.predict(xs)))
        self.assertAlmostEqual(v,log.objective)

    def test_zero_design_and_smoothing_count(self):
        p = Problem([np.ones((12, 4))]*3,[np.arange(12)]*3)
        m, log = fit_hybrid(p)
        self.assertEqual(log.smooth_pairs, 6)
        self.assertEqual(np.count_nonzero(m.coef_), 0)
        np.testing.assert_array_equal(m.intercept_, [5.5]*3)
        self.assertGreater(log.pair_error_bound, 0)
        for bad in (dict(radius=-1.),dict(tol=-1.),dict(max_iter=0),dict(init=np.ones(2))):
            with self.assertRaises(ValueError):
                fit_hybrid(p,**bad)

    def test_closed_form_baselines(self):
        x = [np.eye(3)*np.sqrt(3)]*2
        y = [np.array([1.,0.,.2])*np.sqrt(3), np.array([.1,1.2,0.])*np.sqrt(3)]
        p = Problem(x,y,intercept=False)
        for mode in ('lasso','gl'):
            m = control(p,mode,.1,.2,tol=1e-10)
            ref = p.fit(gamma2=.1,mode=mode,h=1,tol=1e-10)
            np.testing.assert_allclose(m.coef_, ref.coef_, atol=1e-8)
        m = control(p,'rmtfl',.1,.2,tol=1e-9)
        self.assertTrue(m.converged_)
        # The row and column KKT residuals must share the same data gradient.
        residual = np.stack(y,axis=1)/np.sqrt(3)-m.coef_
        for axis, strength in ((1,.1), (0,.1*np.sqrt(1.5))):
            u = m.components_[1-axis]
            norm = np.linalg.norm(u, axis=axis, keepdims=True)
            self.assertTrue(np.all(np.linalg.norm(residual,axis=axis)<=strength+1e-7))
            np.testing.assert_allclose(norm*residual,strength*u,atol=1e-7)

    def test_invalid_control_settings(self):
        p = Problem([np.eye(3)], [np.arange(3.)])
        for kw in (dict(limit=0), dict(tol=-1.), dict(tol=np.nan)):
            with self.assertRaises(ValueError):
                control(p, 'gl', .1, .2, **kw)

    def test_voice_inductive(self):
        rng = np.random.default_rng(29)
        parts = [([rng.lognormal(size=(n,16))for _ in range(4)],
                  [rng.normal(size=n)for _ in range(4)]) for n in (20,7,5)]
        a = voice(parts,rank=12)
        b = voice(parts[:2],rank=12)
        for j in (0,1):
            np.testing.assert_allclose(a[j][0],b[j][0])
