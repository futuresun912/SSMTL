"""Numerical and protocol checks for the direct synthetic audit."""
from itertools import combinations
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from experiments.v3_synthetic import SEEDS, setting, train, score, upper_cluster
from experiments.v3_synthetic_extra import design_scale, ward_f1
from experiments.v3_synthetic_summary import comparison
from ssmtl.shallow import Problem, penalty
from ssmtl.gengl import GenGL, ssmtl_terms


class DirectSynthetic(unittest.TestCase):
    def test_direct_fit_matches_core_for_both_contrasts(self):
        rng = np.random.default_rng(824)
        x = rng.normal(size=(6, 15, 12))
        y = rng.normal(size=(6, 15))
        x0, y0 = x.copy(), y.copy()
        for difference in ("squared", "absolute"):
            got, info = train(x, y, "full", difference=difference)
            params = setting(x.shape, "full")
            fit = Problem(x, y, intercept=False).fit(**params, difference=difference)
            assert_array_equal(got, fit.coef_)
            self.assertEqual(info["converged"], fit.converged_)
            generic = sum(GenGL(w.shape, ssmtl_terms(
                2, params["gamma1"], params["gamma2"], params["phi"], level,
                difference=difference))(w) for level, w in enumerate(fit.components_, 1))
            direct = penalty(fit.components_, params["gamma1"], params["gamma2"],
                             params["phi"], difference=difference)
            self.assertAlmostEqual(generic, direct)
        assert_array_equal(x0, x)
        assert_array_equal(y0, y)

    def test_ablation_settings_and_seed_blocks(self):
        data = (9, 17, 29)
        base = setting(data, "full")
        for variant in ("feature", "task", "vector", "element", "single", "triple"):
            params = setting(data, variant)
            for k in ("gamma1", "gamma2", "phi"):
                self.assertEqual(base[k], params[k])
        for mode in ("feature", "task", "vector", "element"):
            expected = dict(setting(data, "interaction2"), mode=mode)
            self.assertEqual(setting(data, "interaction_"+mode), expected)
        for h in (1, 2, 3):
            self.assertEqual(setting(data, "interaction"+str(h))["h"], h)
        self.assertEqual(setting(data, "single")["h"], 1)
        self.assertEqual(setting(data, "triple")["h"], 3)
        for left, right in combinations(SEEDS.values(), 2):
            self.assertFalse(set(left).intersection(right))

    def test_no_implicit_thresholding(self):
        truth = np.array([[1., 2., -1.], [0., 0., 0.], [0., 0., 0.]])
        perturbed = truth.copy()
        perturbed[2, 1] = 1.e-14
        result = score("GL", 1, perturbed, truth, np.array([0]))
        self.assertEqual(result["exact_rows"], 0)
        self.assertEqual(result["exact_entries"], 0)
        self.assertEqual(result["row_precision"], .5)
        self.assertEqual(result["entry_precision"], .75)

    def test_one_dimensional_clustering_ties_and_permutations(self):
        values = np.array([7., 1., 6., 6., 2., 1.])
        expected = np.array([1, 0, 1, 1, 0, 0], bool)
        assert_array_equal(upper_cluster(values), expected)
        assert_array_equal(upper_cluster(values[::-1]), expected[::-1])
        self.assertFalse(upper_cluster(np.ones(10)).any())

    def test_scale_is_positive_and_permutation_equivariant(self):
        w = np.random.default_rng(814).normal(size=(25, 10))
        w[:, ::2] *= .1
        scale = design_scale(w)
        self.assertTrue(np.all((scale > 0) & (scale <= 1.5)))
        assert_allclose(design_scale(w[:, ::-1]), scale[:, ::-1])
        grouped = np.repeat(np.eye(5), 4, axis=1)
        self.assertEqual(ward_f1(grouped, grouped), 1.)

    def test_comparison_fails_on_mismatched_pairs(self):
        rows = [dict(scenario="GL", series="fresh", seed=k, fresh_nmse=.3,
                     entry_recall=.9, row_precision=.5) for k in [6001, 6002]]
        self.assertEqual(comparison(rows, rows)["ties"], 2)
        with self.assertRaisesRegex(ValueError, "identical"):
            comparison(rows, rows[::-1])


if __name__ == "__main__":
    unittest.main()
