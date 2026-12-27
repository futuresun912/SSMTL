"""Checks for training-only structural selection and constrained ADMM."""
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from experiments.v2_synthetic_compare import paired
from experiments.v2_synthetic_refit import (
    Proposal, _proposal, _restricted_data_prox, refit, restricted_fit, row_refit,
)
from ssmtl.shallow import Problem


class TestRestricted(unittest.TestCase):
    def test_dense_prox_solves_reduced_quadratic(self):
        rng = np.random.default_rng(713)
        x = rng.normal(size=(2, 5, 9))
        y = rng.normal(size=(2, 5))
        v = rng.normal(size=(9, 2))
        prior = np.exp(rng.normal(size=9))
        rho = .34
        prob = Problem(x, y, intercept=False)
        prox = _restricted_data_prox(prob, {0: prior}, rho)
        got = prox(v)
        for i, (a, b) in enumerate(prob.data):
            basis = prior[:, None]*a.T if i == 0 else np.eye(9)
            quadratic = a.T @ a + rho*np.eye(9)
            linear = a.T @ b + rho*v[:, i]
            expected = basis @ np.linalg.solve(basis.T @ quadratic @ basis, basis.T @ linear)
            assert_allclose(got[:, i], expected, atol=1.e-10)

    def test_unrestricted_matches_core_four_penalties(self):
        rng = np.random.default_rng(731)
        x = rng.normal(size=(4, 14, 8))
        y = rng.normal(size=(4, 14))
        settings = dict(gamma1=.01, gamma2=.03, tol=1.e-8, max_iter=3000)
        got, log = restricted_fit(x, y, _proposal(np.zeros((8, 4))), **settings)
        scale = np.sqrt(np.mean(y**2))
        model = Problem(x, y/scale, intercept=False).fit(**settings)
        self.assertTrue(log['converged'] and model.converged_)
        assert_allclose(got, model.coef_*scale, atol=1.e-9)

    def test_tied_columns_and_mask_match_analytic_solution(self):
        x = np.array([np.eye(2), np.eye(2)])*np.sqrt(2.)
        y = np.array([[3., 5.], [4., -4.]])
        groups = np.zeros(2, dtype=int)
        proposal = Proposal("pooled", np.zeros((2, 2)), groups,
                            np.array([[True, True], [False, False]]), {})
        got, log = restricted_fit(x, y, proposal, gamma1=.01, gamma2=.04, tol=1.e-9)
        self.assertTrue(log['converged'])
        # Task differences vanish, leaving the cheaper of two sparse group slopes.
        slope = min(.04*(s/np.sqrt(2.) + 1./s) for s in (2., 4.))
        expected = y[:, 0].mean()/np.sqrt(2.) - slope*np.sqrt(np.mean(y**2))
        assert_allclose(got[0], expected, atol=1.e-7)
        assert_array_equal(got[1], 0.)
        assert_array_equal(got[:, 0], got[:, 1])
        proposal.support[1, 0] = True
        with self.assertRaisesRegex(ValueError, 'identical support'):
            restricted_fit(x, y, proposal)


class TestPairing(unittest.TestCase):
    def test_reordered_rows_pair_by_seed_and_bad_blocks_fail(self):
        methods = [dict(scenario="GL", seed=i, method="x") for i in (8, 2, 5)]
        ordered = paired(methods, "GL", "x", (2, 5, 8))
        self.assertEqual([r["seed"] for r in ordered], [2, 5, 8])
        for bad in (methods[:2], methods + methods[:1], [methods[0]]*3):
            with self.assertRaisesRegex(ValueError, "Missing or duplicated"):
                paired(bad, "GL", "x", (2, 5, 8))


class TestSelection(unittest.TestCase):
    def test_robust_support_does_not_depend_on_outlier_position(self):
        rng = np.random.default_rng(769)
        x = rng.normal(size=(12, 24, 32))
        w = np.zeros((32, 12))
        w[[3, 7, 9]] = rng.normal(size=(3, 12))
        w[:, 4] += rng.normal(size=32)
        y = np.einsum('mnp,pm->mn', x, w) + .01*rng.normal(size=x.shape[:2])
        pilot = np.stack([np.linalg.lstsq(a, b, rcond=None)[0] for a, b in zip(x, y)], 1)
        found = row_refit(x, y, pilot, robust=True)
        self.assertEqual(list(found.priors), [4])
        assert_array_equal(found.support, w != 0)
        perm = rng.permutation(len(x))
        again = row_refit(x[perm], y[perm], pilot[:, perm], robust=True)
        assert_allclose(again.coef, found.coef[:, perm], atol=1.e-10)

    def test_pooled_selection_on_small_interleaved_design(self):
        rng = np.random.default_rng(773)
        x = rng.normal(size=(8, 20, 6))
        w = np.zeros((6, 8))
        w[0, ::2] = 2.
        w[3, 1::2] = -2.
        y = np.einsum('mnp,pm->mn', x, w) + .02*rng.normal(size=x.shape[:2])
        original = (x.copy(), y.copy())
        found, _, _, log = refit(x, y)
        self.assertEqual(log["selected"], "pooled")
        self.assertEqual(log["groups"], 2)
        assert_array_equal(found.support, w != 0)
        assert_array_equal(found.coef[:, 0], found.coef[:, 6])
        assert_array_equal(found.coef[:, 1], found.coef[:, 7])
        assert_array_equal(x, original[0])
        assert_array_equal(y, original[1])


if __name__ == "__main__":
    unittest.main()
