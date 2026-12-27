import unittest

import numpy as np

from experiments.shallow import metrics, split, standardize
from experiments.shallow_benchmark import reference, operators
from ssmtl.shallow import Problem, weights, penalty
from ssmtl.spg import fit_spg, smooth_penalty_grad


class ShallowTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(837)

    def test_table1_penalty(self):
        w = self.rng.normal(size=(3, 4, 5))
        ref = 0.
        for l, part in enumerate(w, 1):
            s = 2**l
            ref += .02 * s * sum(map(np.linalg.norm, part))
            ref += .02 / s * np.abs(part).sum()
            for i in range(5):
                for j in range(i):
                    d = part[:, i] - part[:, j]
                    ref += .01/s * np.linalg.norm(d) + .01*s * d @ d
        self.assertAlmostEqual(penalty(w, .01, .02, 2.), ref)

    def test_sparse_group_prox_orthogonal(self):
        p, m = 7, 3
        b = self.rng.normal(size=(p, m))
        prob = Problem([np.eye(p)*np.sqrt(p)]*m, list(np.sqrt(p)*b.T), False)
        fit = prob.fit(gamma1=0, gamma2=.2, phi=2, h=1, tol=1e-10)
        self.assertTrue(fit.converged_)
        soft = np.sign(b) * np.maximum(abs(b)-.1, 0.)
        target = soft * np.maximum(1-.4/np.linalg.norm(soft, axis=1, keepdims=True), 0)
        np.testing.assert_allclose(fit.coef_, target, atol=1e-8)

    def test_pair_closed_form(self):
        # Two tasks: y=[1,-1], p=1, tv=.05, te=.2. Symmetry gives
        # (a-1)^2 + .1 |a| + .8 a^2, minimized at .95/1.8.
        prob = Problem([[[1.]], [[1.]]], [[1.], [-1.]], False)
        model = prob.fit(gamma1=.1, gamma2=0., phi=2, h=1, tol=1e-10)
        np.testing.assert_allclose(model.coef_, [[.95/1.8, -.95/1.8]], atol=1e-8)

    def test_train_intercepts_and_mixed_dimensions(self):
        xs = [self.rng.normal(size=(n, 6)) for n in (4, 12, 8)]
        ys = [np.full(len(x), k+20.) for k, x in enumerate(xs)]
        fit = Problem(xs, ys).fit()
        self.assertEqual(np.count_nonzero(fit.coef_), 0)
        for i, pred in enumerate(fit.predict([x[:2] for x in xs])):
            np.testing.assert_allclose(pred, i+20.)

    def test_mixed_dual_prox(self):
        xs = [self.rng.normal(size=(n, 7)) for n in (4, 15)]
        ys = [self.rng.normal(size=len(x)) for x in xs]
        prob = Problem(xs, ys)
        prob._prepare(.4)
        trial = self.rng.normal(size=(7, 2))
        prox = prob._prox(trial)
        for i, (x, y) in enumerate(prob.data):
            expected = np.linalg.solve(x.T @ x + .4 * np.eye(7), x.T @ y + .4*trial[:, i])
            np.testing.assert_allclose(prox[:, i], expected, atol=1e-11)

    def test_full_multi_component_optimality(self):
        xs = [self.rng.normal(size=(n, 4)) for n in (3, 6, 7)]
        ys = [self.rng.normal(size=len(x)) for x in xs]
        prob = Problem(xs, ys)
        fit = prob.fit(.01, .025, 2., h=2, tol=1e-9)
        self.assertTrue(fit.converged_)
        def objective(w):
            res = sum(np.sum((x @ w.sum(0)[:, t]-y)**2)
                      for t, (x, y) in enumerate(prob.data))
            return .5*res + penalty(w, .01, .025, 2.)
        w = fit.components_
        for delta in self.rng.normal(size=(40, *w.shape)):
            self.assertGreaterEqual(objective(w + .0001*delta), objective(w)-1.e-9)

    def test_smoothed_gradient(self):
        w = self.rng.normal(size=(2, 5, 4)) * .1
        d = self.rng.normal(size=w.shape)
        prob = Problem([np.eye(5)]*4, [np.ones(5)]*4)
        params = weights(.1, .02, 2., 2, "full")
        def smooth(x):
            return smooth_penalty_grad(x, prob.edges, params, .005)
        f, g = smooth(w)
        a, b = reference(w, list(operators(5, 4)), params, .005)
        self.assertAlmostEqual(f, a)
        np.testing.assert_allclose(g, b, atol=1e-12)
        fd = (smooth(w+1e-6*d)[0] - smooth(w-1e-6*d)[0])/2.e-6
        self.assertAlmostEqual(fd, np.sum(g*d), places=7)

    def test_tiny_step_does_not_imply_convergence(self):
        x = np.array([[1.], [-1.]])
        problem = Problem([x, x], [x, x])
        model, _ = fit_spg(problem, gamma1=1., gamma2=0., phi=5., mu=1e-8, max_iter=1)
        self.assertFalse(model.converged_)
        self.assertGreater(model.residual_, .9)

    def test_spg_monotone(self):
        xs = self.rng.normal(size=(3, 30, 5))
        ys = self.rng.normal(size=(3, 30))
        prob = Problem(xs, ys)
        m, history = fit_spg(prob, mu=1e-4)
        self.assertTrue(np.all(np.diff(history) <= 1e-10))
        self.assertLess(history[-1], history[0])
        self.assertTrue(np.isfinite(m.coef_).all())

    def test_disjoint_and_train_only(self):
        x = self.rng.normal(size=(1000, 5))
        x[:, 0] = np.arange(1000)
        y = self.rng.normal(size=(1000, 2))
        parts = split([(x, y)], "rf1", 2023)
        self.assertEqual([len(a[0]) for a, _ in parts], [600, 200, 200])
        self.assertEqual(len(set(np.concatenate([a[0][:, 0] for a, _ in parts]))), 1000)
        old = standardize(parts)[0]
        parts[2][0][0][:] += 1.e8
        parts[2][1][1][:] += 1.e8
        new = standardize(parts)[0]
        for a, b in zip(old, new):
            np.testing.assert_array_equal(a, b)

    def test_metric_identity(self):
        y = [np.arange(n) for n in (15, 17, 31)]
        pred = [v + i for i, v in enumerate(y)]
        result = metrics(y, pred)
        self.assertAlmostEqual(result["mae"], 1.)
        self.assertAlmostEqual(result["ev"], 1.)
        self.assertAlmostEqual(result["nmse"], np.mean([i*i/v.var() for i, v in enumerate(y)]))

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            Problem([[[1]]], [[np.nan]])
        with self.assertRaises(ValueError):
            Problem([[[1]]], [[1]]).fit(phi=-2)
        with self.assertRaises(ValueError):
            metrics([[1, 1]], [[2, 2]])


if __name__ == "__main__":
    unittest.main()
