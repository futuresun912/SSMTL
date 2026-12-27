"""Reference constructions independent of the implicit projector implementation."""
from itertools import product
from unittest import TestCase
import numpy as np
import torch

from ssmtl import GenGL, Term, GroupMap, ssmtl_terms, decomposition, fit_cascade, Problem
from ssmtl.shallow import penalty, weights
from ssmtl.spg import smooth_penalty_grad
from ssmtl.gengl_torch import tensor_penalty, deep_penalty


def blocks(shape, modes):
    """Explicit vec_F Kronecker formulation, suitable only for tiny tests."""
    options = []
    for n, m in zip(shape, modes):
        eye = np.eye(n)
        if not isinstance(m, str):
            options.append([a[None, :] for a in m])
        elif m == "C":
            options.append([eye])
        elif m == "F":
            options.append([a[None, :] for a in eye])
        else:
            options.append([(eye[i]-eye[j])[None, :] for i in range(n) for j in range(i+1, n)])
    for ops in product(*options):
        mat = np.ones((1, 1))
        for m in reversed(ops):
            mat = np.kron(mat, m)
        yield mat


class Operators(TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1066)

    def test_all_9_matrix_and_27_tensor_partitions(self):
        for shape in ((3, 4), (2, 3, 3)):
            x = self.rng.normal(size=shape)
            for modes in product(("C", "F", "F2"), repeat=len(shape)):
                with self.subTest(shape=shape, modes=modes):
                    op = GroupMap(shape, modes)
                    y = op.apply(x)
                    explicit = list(blocks(shape, modes))
                    norms = [np.linalg.norm(d @ x.ravel(order="F")) for d in explicit]
                    self.assertEqual(len(norms), op.groups)
                    np.testing.assert_allclose(op.norms(y).ravel(), norms, atol=1.e-12)
                    z = self.rng.normal(size=y.shape)
                    self.assertAlmostEqual(np.vdot(y, z), np.vdot(x, op.adjoint(z)))
                    projected = op.project(z)
                    self.assertLessEqual(op.norms(projected).max(), 1.+1.e-12)
                    np.testing.assert_allclose(op.project(projected), projected)

    def test_large_pair_axis_is_scattered(self):
        x = self.rng.normal(size=(2, 51, 3))
        op = GroupMap(x.shape, ("F2", "F2", "C"))
        y = self.rng.normal(size=op.output_shape)
        self.assertAlmostEqual(np.vdot(op.apply(x), y), np.vdot(x, op.adjoint(y)))

    def test_mixed_order_four_with_custom_contrasts(self):
        x = self.rng.normal(size=(4, 2, 3, 2))
        modes = (np.diff(np.eye(4), n=2, axis=0), "F2", "C", "F")
        terms = (Term(modes, .41), Term(("C", "C", "F2", "F2"), .11, True))
        p = GenGL(x.shape, terms)
        t = torch.tensor(x, requires_grad=True)
        for mu in (None, 2.5):
            val, g = p.value_grad(x, mu)
            torch_value = tensor_penalty(t, terms, mu)
            self.assertAlmostEqual(val, torch_value.item())
            np.testing.assert_allclose(torch.autograd.grad(torch_value, t)[0], g, atol=1.e-12)
            q = self.rng.normal(size=x.shape)
            ref = (p(x+1.e-6*q, mu)-p(x-1.e-6*q, mu))/2.e-6
            self.assertAlmostEqual(ref, np.vdot(g, q), places=7)

    def test_degenerate_difference_zero_and_invalid_inputs(self):
        x = np.zeros((2, 1))
        p = GenGL(x.shape, (Term(("C", "F2")), Term(("F", "C"))))
        self.assertEqual(p.groups, 2)
        f, g = p.value_grad(x)
        self.assertEqual(f, 0.)
        np.testing.assert_array_equal(g, 0.)
        for wrong in (("C",), ("bad", "F"), (np.eye(3), "F")):
            with self.assertRaises(ValueError):
                GroupMap(x.shape, wrong)
        with self.assertRaises(ValueError):
            p(x, 0.)
        with self.assertRaises(ValueError):
            Term(("F",), -1.)

    def test_smoothing_upper_bound_and_gradients(self):
        x = self.rng.normal(size=(4, 3))
        terms = ssmtl_terms(2, .17, .2, level=1, difference="absolute")
        p = GenGL(x.shape, terms)
        mu = p.smoothing(.5)
        v, g = p.value_grad(x, mu)
        self.assertGreaterEqual(p(x)-v, -1.e-12)
        self.assertLessEqual(p(x)-v, .25+1.e-12)
        exact = 0.
        grad = np.zeros(x.size)
        for term in terms:
            for d in blocks(x.shape, term.modes):
                u = term.gamma * (d @ x.ravel(order="F"))
                beta = u / max(mu, np.linalg.norm(u))
                exact += beta @ (u-.5*mu*beta)
                grad += term.gamma * (d.T @ beta)
        self.assertAlmostEqual(v, exact)
        np.testing.assert_allclose(g.ravel(order="F"), grad, atol=1.e-12)

    def test_shallow_table_and_spg_parity(self):
        x = self.rng.normal(size=(3, 5, 4))
        edges = Problem([np.eye(5)]*4, [np.zeros(5)]*4).edges
        for mode in ("full", "feature", "task", "element", "vector"):
            for diff in ("squared", "absolute"):
                regs = [GenGL(w.shape, ssmtl_terms(2, .07, .03, 2, j, mode, diff))
                        for j, w in enumerate(x, 1)]
                self.assertAlmostEqual(decomposition(x, regs)[0],
                                       penalty(x, .07, .03, 2, mode, difference=diff))
                if diff == "squared":
                    f, g = decomposition(x, regs, mu=.2)
                    sf, sg = smooth_penalty_grad(x, edges, weights(.07, .03, 2, 3, mode), .2)
                    self.assertAlmostEqual(f, sf)
                    np.testing.assert_allclose(g, sg, atol=1.e-12)

    def test_deep_generic_and_fused_composition(self):
        layers = [torch.tensor(self.rng.normal(size=(3, k, d)), requires_grad=True)
                  for k, d in [(3, 4), (2, 3), (1, 2)]]
        for mode in ("full", "feature", "task", "vector", "element"):
            for mu in (None, .2):
                fused = deep_penalty(layers, .1, .2, mode=mode, mu=mu)
                generic = sum(tensor_penalty(w.permute(2, 1, 0),
                              ssmtl_terms(3, .1, .2, 2., i, mode), mu)
                              for i, w in enumerate(layers, 1))
                self.assertAlmostEqual(fused.item(), generic.item())
                for a, b in zip(torch.autograd.grad(fused, layers), torch.autograd.grad(generic, layers)):
                    torch.testing.assert_close(a, b, atol=1.e-12, rtol=1.e-12)


class Solver(TestCase):
    def test_scalar_pair_closed_forms(self):
        problem = Problem([[[1.]]]*2, [[1.], [0.]], intercept=False)
        for kind, d in [("absolute", .04), ("squared", .08/1.16)]:
            fit = problem.fit(gamma1=.02, gamma2=0., h=1, mode="element",
                              difference=kind, tol=1.e-10)
            np.testing.assert_allclose(fit.coef_[0], [1-d, d], atol=1.e-9)

    def test_algorithm_one_literal_steps(self):
        problem = Problem([[[1.]]], [[1.]], intercept=False)
        for rule, eta in (("main", .2), ("supplement", .8)):
            fit, log = fit_cascade(problem, 0., 0., h=1, eta=eta, step_rule=rule,
                                   max_iter=3, tol=0.)
            # w1=.2, w2=.36, extrapolate by .25 * (.36-.2), w3=.52.
            self.assertAlmostEqual(fit.coef_.item(), .52)
            self.assertAlmostEqual(log.objective[-1], .5*(.52-1)**2)
        with self.assertRaises(ValueError):
            fit_cascade(problem, eta=10.)

    def test_serial_residual_and_arbitrary_components(self):
        problem = Problem([[[1.]]], [[1.]], intercept=False)
        regs = [GenGL((1, 1), [Term(("F", "C"), .1)]),
                GenGL((1, 1), [Term(("C", "F"), .2)])]
        fit, log = fit_cascade(problem, regularizers=regs, epsilon=.1, eta=1., max_iter=1)
        np.testing.assert_allclose(fit.components_[:, 0, 0], [.25, .1875])
        self.assertAlmostEqual(log.smoothing, .05)
        self.assertEqual(log.group_count, 2)

    def test_smoothed_lasso_and_unequal_task_intercepts(self):
        problem = Problem([np.eye(3)], [[1., -.6, 0.]], intercept=False)
        p = GenGL((3, 1), [Term(("F", "F"), .1)])
        fit, log = fit_cascade(problem, h=1, regularizers=[p], mu=.01, tol=1.e-14)
        np.testing.assert_allclose(fit.coef_.ravel(), [.7, -.3, 0.], atol=1.e-6)
        self.assertLess(log.gradient_inf, 1.e-6)
        xs = [np.arange(k)[:, None] for k in (7, 11)]
        fit, _ = fit_cascade(Problem(xs, [2*x[:, 0]+3 for x in xs]),
                             0., 0., h=2, tol=1.e-12)
        np.testing.assert_allclose(fit.intercept_, [3, 3], atol=1.e-5)

    def test_task_last_multilinear(self):
        from ssmtl import fit_multilinear
        rng = np.random.default_rng(18)
        w = rng.normal(size=(3, 2, 2, 3))
        xs = [rng.normal(size=(k, *w.shape[:-1])) for k in (50, 55, 60)]
        y = [np.einsum("nijk,ijk->n", x, w[..., t])+t for t, x in enumerate(xs)]
        reg = GenGL(w.shape, [Term(("C", "C", "F", "F2"), 1.e-6)])
        fit, trace = fit_multilinear(xs, y, [reg], mu=.001, tol=1.e-10)
        self.assertEqual(trace.group_count, 6)
        self.assertEqual(fit.components_.shape, (1, *w.shape))
        np.testing.assert_allclose(fit.coef_, w, atol=1.e-6)
        for a, b in zip(fit.predict(xs), y):
            np.testing.assert_allclose(a, b, atol=1.e-6)
        with self.assertRaises(ValueError):
            fit.predict([x.transpose(0, 2, 1, 3) for x in xs])


class PairConventions(TestCase):
    def test_equation_six_ordered_pairs_and_table_one_unordered_pairs(self):
        x = np.arange(12.).reshape(3, 4)
        op = GroupMap(x.shape, ("C", "F2_all"))
        np.testing.assert_array_equal(op.apply(x).reshape(3, 4, 4),
                                      x[:, :, None] - x[:, None, :])
        self.assertEqual(op.groups, 16)
        self.assertEqual(op.norm_sq, 8)
        for squared in (False, True):
            a = GenGL(x.shape, [Term(("C", "F2"), .25, squared)])
            b = GenGL(x.shape, [Term(("C", "F2_all"), .25, squared)])
            for mu in (None, .4):
                fa, ga = a.value_grad(x, mu)
                fb, gb = b.value_grad(x, mu)
                self.assertAlmostEqual(fb, 2*fa)
                np.testing.assert_allclose(gb, 2*ga, atol=1.e-12)
                w = torch.tensor(x, requires_grad=True)
                val = tensor_penalty(w, b.terms, mu)
                self.assertAlmostEqual(val.item(), fb)
                np.testing.assert_allclose(torch.autograd.grad(val, w)[0], gb, atol=1.e-12)


class AnalyticGradient(TestCase):
    def test_analytic_matches_autograd_under_fusion_and_zero_groups(self):
        rng = np.random.default_rng(4101)
        a = rng.normal(size=(4, 3, 5))
        a[1] = a[0]
        a[:, 0] = 0.
        a[2, 1] = 0.
        params = [torch.tensor(a, requires_grad=True).transpose(1, 2),
                  torch.tensor(a[:, :, :1], requires_grad=True)]
        for mode in ("full", "task", "feature", "element", "vector"):
            args = dict(gamma1=.008, gamma2=.04, phi=5., mode=mode)
            normal = deep_penalty(params, **args)
            fast = deep_penalty(params, **args, analytic=True)
            torch.testing.assert_close(normal, fast)
            for g1, g2 in zip(torch.autograd.grad(normal, params), torch.autograd.grad(fast, params)):
                torch.testing.assert_close(g1, g2, atol=1.e-12, rtol=1.e-12)
        with self.assertRaises(ValueError):
            deep_penalty(params, .1, .1, mu=.02, analytic=True)

    def test_analytic_finite_difference(self):
        rng = np.random.default_rng(526)
        w = torch.tensor(rng.normal(size=(3, 2, 4)), requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(
            lambda t: deep_penalty([t], .25, .6, analytic=True), (w,)))
