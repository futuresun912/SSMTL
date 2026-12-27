"""Safeguards for COVER terrain features and matched evaluation designs."""
import unittest

import numpy as np
from scipy.spatial.distance import cdist
import torch

from experiments.v2_cover import (DESIGNS, calibrate, choose_support, indices,
                                  nearest, project, transform)
from ssmtl.deep import SoftSharingMLP, scores


class CoverTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(27)
        self.x = rng.uniform(0., 5., (42, 54))
        self.y = np.arange(42) % 7
        torch.manual_seed(27)

    def test_nearest_excludes_own_training_row(self):
        tr, va = self.x[:35], self.x[35:]
        y = self.y[:35]
        mapped = nearest([tr, va], y)
        full = cdist(self.x, tr)
        np.fill_diagonal(full, np.inf)
        expected = np.column_stack([full[:, y == k].min(axis=1) for k in range(7)])
        np.testing.assert_allclose(np.vstack(mapped), expected)
        with self.assertRaises(ValueError):
            nearest([self.x[:7]], self.y[:7])

    def test_train_only_transform(self):
        x, y = self.x, self.y
        a = transform([x[:21], x[21:35], x[35:]], y[:21])
        b = transform([x[:21], x[21:35], x[35:]+30.], y[:21])
        self.assertEqual(a[0].shape, (21, 54))
        np.testing.assert_array_equal(a[0], b[0])
        np.testing.assert_array_equal(a[1], b[1])
        self.assertFalse(np.array_equal(a[2], b[2]))

    def test_training_budget_and_no_overlap(self):
        y = np.arange(14000) % 7
        original, va, te = indices(y, 2023, "paired")
        for design in DESIGNS:
            tr, v, t = indices(y, 2023, design)
            self.assertEqual(len(tr), 6000 if design == "extra" else 1200)
            self.assertEqual(len(np.unique(np.r_[tr, v, t])), len(tr)+800)
            np.testing.assert_array_equal(va, v)
            np.testing.assert_array_equal(te, t)
            if design == "balanced":
                self.assertLessEqual(np.ptp(np.bincount(y[tr])), 1)
            if design == "extra":
                self.assertTrue(np.isin(original, tr).all())

    def test_support_path_is_nested_and_nonmutating(self):
        model = SoftSharingMLP(54, 7)
        prev = [w.detach().clone() for w in model.weights]
        low, high = project(model, .025), project(model, .05)
        for i, w in enumerate(model.weights):
            torch.testing.assert_close(w, prev[i])
            self.assertTrue(((low.weights[i] != 0) | (high.weights[i] == 0)).all())

    def test_calibration_matches_weighted_probability_normalization(self):
        logits = torch.randn(8, 7)
        weight = torch.linspace(.5, 3., 7)
        prior = torch.linspace(-1., 2., 7)
        odds = logits.exp() / weight
        expected = odds / (1. + odds) * prior.exp()
        expected = expected / expected.sum(1, keepdim=True)
        actual = calibrate(logits, weight, prior)
        torch.testing.assert_close(actual.exp() / 2, expected)
        self.assertTrue(torch.equal(actual > 0, expected > .5))

    def test_both_validation_guards(self):
        model = SoftSharingMLP(54, 7)
        weight, prior = torch.ones(7), torch.zeros(7)
        x = self.x.astype("float32")
        sparse, _ = choose_support(model, weight, prior, x, self.y)
        with torch.no_grad():
            base, selected = [scores(self.y, calibrate(m(torch.as_tensor(x)), weight, prior).numpy())
                              for m in (model, sparse)]
        for key in ("acc", "auc"):
            self.assertGreaterEqual(selected[key], base[key]-.001)


if __name__ == "__main__":
    unittest.main()
