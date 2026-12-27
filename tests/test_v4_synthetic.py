"""Check finite graph penalties, controls, and the adaptive GenGL archive."""
import csv
from pathlib import Path
import unittest

import numpy as np

from experiments.v4_synthetic import SEEDS, summarize
from ssmtl.adaptive import AdaptivePenalty, _solve, fit_adaptive
from ssmtl.shallow import Model


class AdaptiveTests(unittest.TestCase):
    def test_graph_fusion_is_finite(self):
        # The two data gradients at consensus are -1 and +1. A unit
        # subgradient suffices for consensus, while .25 cannot sustain it.
        x = np.ones((2, 1, 1))
        y = np.array([[2.], [0.]])
        for strength, expect, fallback in [(1.5, [1., 1.], 0), (.25, [1.75, .25], 1),
                                            (0., [2., 0.], 0)]:
            reg = AdaptivePenalty(np.zeros(2, int), np.zeros(2, bool), np.zeros((1, 2)),
                                  np.zeros(1), np.zeros((1, 2)), strength, 0.)
            w, info = _solve(x, y, reg, 1.e-10, 2000)
            self.assertTrue(info['converged'])
            self.assertEqual(info['fallback'], fallback)
            np.testing.assert_allclose(w[0], expect, atol=1.e-8)

    def test_weighted_orthogonal_solution(self):
        x = np.repeat((np.eye(3)*np.sqrt(3.))[None], 2, axis=0)
        w0 = np.array([[2., -.8], [.3, -.09], [.6, 3.]])
        y = x[0] @ w0
        entry = np.array([[.25, .15], [.1, .1], [.9, .1]])
        row = np.array([.4, .4, .2])
        reg = AdaptivePenalty(np.arange(2), np.zeros(2, bool), entry, row,
                              np.zeros_like(entry), 0., 0.)
        z = np.sign(w0)*np.maximum(np.abs(w0)-entry, 0.)
        expected = z*np.maximum(1-row/np.linalg.norm(z, axis=1), 0.)[:, None]
        w, log = _solve(x, y.T, reg, 1.e-10, 500)
        self.assertTrue(log['converged'])
        np.testing.assert_allclose(w, expected, atol=1.e-8)
        np.testing.assert_array_equal(w == 0, expected == 0)

    def test_zero_pilot_cannot_exclude_an_active_feature(self):
        x = np.eye(3)[None]*np.sqrt(3)
        y = np.array([[0., 0., 1.]])*np.sqrt(3)
        pilot = Model(np.zeros((1, 3, 1)), np.zeros(1), 0, 0., True)
        fit, reg, log = fit_adaptive(x, y, initial=pilot)
        self.assertTrue(log['converged'])
        self.assertTrue((reg.entry > 0).all() and (reg.row > 0).all())
        self.assertGreater(fit.coef_[2, 0], .5)
        self.assertTrue((fit.coef_[:2] == 0).all())

    def test_permutation_equivariance(self):
        rng = np.random.default_rng(412)
        x = rng.normal(size=(5, 40, 7))
        signal = rng.normal(size=(5, 7))
        signal[2] = signal[0]
        y = (x @ signal[:, :, None])[:, :, 0] + rng.normal(0., .01, (5, 40))
        a, _, _ = fit_adaptive(x, y)
        tasks = rng.permutation(len(x))
        cols = rng.permutation(x.shape[-1])
        b, _, _ = fit_adaptive(x[tasks][:, :, cols], y[tasks])
        np.testing.assert_allclose(a.coef_[cols][:, tasks], b.coef_, atol=1.e-8)
        np.testing.assert_array_equal(a.coef_[:, 0], a.coef_[:, 2])

    def test_bad_data(self):
        for x, y in [(np.ones((2, 4, 5)), np.ones(2)),
                     (np.ones((2, 4, 5)), np.full((2, 4), np.inf)),
                     (np.ones((2, 0, 3)), np.ones((2, 0)))]:
            with self.assertRaises(ValueError):
                fit_adaptive(x, y)
        with self.assertRaises(ValueError):
            fit_adaptive(np.ones((2, 3, 4)), np.ones((2, 3)), max_iter=0)


class ArchiveTests(unittest.TestCase):
    def test_paired_reconstruction(self):
        path = Path(__file__).resolve().parents[1]/'results'
        with (path/'v4_synthetic.csv').open() as f:
            rows = list(csv.DictReader(f))
        with (path/'v4_synthetic_summary.csv').open() as f:
            summary = list(csv.DictReader(f))
        for actual, expected in zip(summarize(rows, SEEDS), summary, strict=True):
            self.assertEqual(set(actual), set(expected))
            for key, value in actual.items():
                if isinstance(value, str):
                    self.assertEqual(value, expected[key])
                else:
                    self.assertAlmostEqual(value, float(expected[key]))
        with self.assertRaises(ValueError):
            list(summarize(rows[:-1]+rows[:1], SEEDS))
