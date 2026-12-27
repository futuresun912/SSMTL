"""Check the experimental controls independently of the main SSMTLm solver."""
import unittest

import numpy as np

from experiments.synthetic import (
    SIZES, evaluate, generate, grouped_baseline, pair_baseline, ranking,
)
from experiments.synthetic_audit import support_stats


class SyntheticTests(unittest.TestCase):
    def test_generation(self):
        for name, (p, m) in SIZES.items():
            X, y, W, active = generate(name, 3)
            self.assertEqual(X.shape, (m, 50, p))
            self.assertEqual(y.shape, (m, 50))
            self.assertEqual(W.shape, (p, m))
            np.testing.assert_array_equal(y, generate(name, 3)[1])
            noise = y - (X @ W.T[..., None])[..., 0]
            self.assertAlmostEqual(np.std(noise), .1, delta=.01)
            if name == "GL":
                self.assertEqual(np.count_nonzero(W), 10 * m)
            elif name == "MeTaG":
                self.assertEqual(np.unique(W, axis=1).shape[1], 3)
                self.assertEqual(np.count_nonzero(W[:, 16] - W[:, 0]), 20)
                self.assertEqual(np.count_nonzero(W[:, 24] - W[:, 0]), 20)
            elif name == "rMTFL":
                self.assertEqual(np.count_nonzero(W), 20 * 20 + 200 * 10)
            scores = evaluate(name, W, W, active, seed=3)
            self.assertAlmostEqual(scores["row_ap"], 1)
            if name != "GL":
                self.assertAlmostEqual(scores["task_ap"], 1)

    def test_tied_ranking(self):
        ap, recall = ranking(np.array([1, 0, 1, 0], dtype=bool), np.ones(4))
        self.assertAlmostEqual(ap, .5)
        self.assertAlmostEqual(recall, .5)

    def test_exact_support(self):
        truth = np.array([[2., 1.], [0., 0.]])
        coef = np.array([[2., 0.], [0., 1e-15]])
        stats = support_stats(coef, truth, [0])
        self.assertEqual(stats["zero_rows"], 0)
        self.assertEqual(stats["row_precision"], .5)
        self.assertEqual(stats["row_recall"], 1)
        self.assertEqual(stats["entry_precision"], .5)
        self.assertEqual(stats["entry_recall"], .5)
        self.assertEqual(stats["exact_zero_fraction"], .5)

    def test_grouped_baseline(self):
        # W_ls = [[3, 4], [0, 0]]. GL shrinkage at lambda=1 is 4/5.
        X = np.repeat(np.sqrt(2) * np.eye(2)[None, :, :], 2, axis=0)
        y = np.array([[3., 0.], [4., 0.]]) * np.sqrt(2)
        W, _ = grouped_baseline(X, y, 1., 0., 500)
        np.testing.assert_allclose(W, [[2.4, 3.2], [0., 0.]], atol=1e-5)
        # At a very small column cost the row component vanishes.
        W, _ = grouped_baseline(X, y, 1., .25, 500)
        np.testing.assert_allclose(W, [[2.75, 3.75], [0., 0.]], atol=1e-5)

    def test_pair_baseline(self):
        # The prox shrinks the task difference by 2 lambda, preserving the mean.
        X = np.repeat(np.sqrt(2) * np.eye(2)[None, :, :], 2, axis=0)
        y = np.array([[3., 4.], [0., 0.]]) * np.sqrt(2)
        W, _ = pair_baseline(X, y, 1., 500)
        np.testing.assert_allclose(W, [[2.4, .6], [3.2, .8]], atol=1e-5)
        W, _ = pair_baseline(X, y, 3., 500)
        np.testing.assert_allclose(W, [[1.5, 1.5], [2., 2.]], atol=1e-5)


if __name__ == "__main__":
    unittest.main()
