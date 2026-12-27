"""Unit tests for training-only noise adaptation and paired simulation archives."""
import csv
from pathlib import Path
import unittest

import numpy as np

from experiments.v5_synthetic import SEEDS, GRAPH_SEEDS, perturb
from experiments.v5_synthetic_summary import summarize
from ssmtl.robust import _pilot_rho, _refine, _residual_scales, fit_robust, robust_pilot
from ssmtl.shallow import Model


class RobustTests(unittest.TestCase):
    def test_noise_and_ridge_in_primal_coordinates(self):
        rng = np.random.default_rng(33)
        x = rng.normal(size=(3, 14, 7))
        y = rng.normal(size=(3, 14))
        v = rng.uniform(.001, 1., size=(7, 3))
        scales, coef = _residual_scales(x, y, v)
        for j, a in enumerate(x):
            projection = np.linalg.solve(a.T @ a + .1*np.diag(1/v[:, j]), a.T)
            residual = np.eye(len(a)) - a @ projection
            np.testing.assert_allclose(coef[:, j], projection @ y[j], atol=1.e-10)
            ref = np.linalg.norm(residual @ y[j])/np.linalg.norm(residual)
            self.assertAlmostEqual(scales[j], ref)

    def test_pilot_alignment(self):
        x = np.ones((4, 12, 2))
        y = np.ones((4, 12))
        self.assertAlmostEqual(_pilot_rho(x, y), .05)
        y[2:] *= -1
        self.assertAlmostEqual(_pilot_rho(x, y), .1)
        self.assertAlmostEqual(_pilot_rho(x, y*0.), .1)

    def test_no_implicit_mask_from_pilot(self):
        x = np.eye(3)[None]*np.sqrt(3)
        y = np.array([[0., 0., 1.]])*np.sqrt(3)
        init = Model(np.zeros((1, 3, 1)), np.zeros(1), 1, 0., True)
        fit, reg, _ = fit_robust(x, y, initial=init, calibrate=False)
        self.assertTrue(fit.converged_)
        self.assertTrue((reg.entry > 0).all() and (reg.row > 0).all())
        self.assertGreater(fit.coef_[2, 0], .5)
        np.testing.assert_array_equal(fit.coef_[:2], 0.)

    def test_graph_attachment_is_predictive_and_unambiguous(self):
        rng = np.random.default_rng(18)
        x = rng.normal(size=(6, 40, 4))
        y = x[:, :, 0].copy()
        y[2:4] = 3*x[2:4, :, 1]
        y[5] = x[5, :, 3]
        labels = np.array([0, 0, 1, 1, 2, 3])
        diffuse = np.zeros(6, bool)
        z = _refine(x, y, labels, diffuse, .1)
        np.testing.assert_array_equal(z, [0, 0, 1, 1, 0, 3])
        diffuse[4] = True
        np.testing.assert_array_equal(_refine(x, y, labels, diffuse, .1), labels)
        diffuse[4] = False
        y[2:4] = x[2:4, :, 0]
        np.testing.assert_array_equal(_refine(x, y, labels, diffuse, .1), labels)

    def test_noise_level_only_changes_entry_weights(self):
        rng = np.random.default_rng(15)
        x = rng.normal(size=(4, 40, 6))
        y = x[:, :, 2]*2 + rng.normal(size=(4, 40))
        initial = robust_pilot(x, y)
        _, a, log = fit_robust(x, y, initial=initial)
        _, b, fixed = fit_robust(x, y, initial=initial, calibrate=False)
        self.assertGreater(log['level'], fixed['level'])
        self.assertTrue((a.entry >= b.entry).all())
        for key in ('row', 'ridge', 'fusion', 'labels', 'diffuse'):
            np.testing.assert_array_equal(getattr(a, key), getattr(b, key))

    def test_equivariance_and_permutation(self):
        rng = np.random.default_rng(441)
        x = rng.normal(size=(5, 35, 6))
        w = rng.normal(size=(5, 6))
        w[:2] = w[2]
        y = (x @ w[..., None])[..., 0]+rng.normal(0., .015, (5, 35))
        a, _, ia = fit_robust(x, y, refine=True)
        order, cols = rng.permutation(5), rng.permutation(6)
        b, _, ib = fit_robust(x[order][:, :, cols], y[order], refine=True)
        np.testing.assert_allclose(a.coef_[cols][:, order], b.coef_, atol=1.e-7)
        self.assertAlmostEqual(ia['sigma'], ib['sigma'])
        c, d, inv = perturb(x, y, 21, .3)
        np.testing.assert_array_equal(c[inv], x)
        self.assertGreater(np.linalg.norm(d[inv]-y), 0.)
        with self.assertRaises(ValueError):
            perturb(x, y, 21, .01)

    def test_input_validation(self):
        x = np.ones((2, 4, 3))
        y = np.zeros((2, 4))
        for kw in (dict(fusion=-.1), dict(strength=0.), dict(tol=0.),
                   dict(max_iter=0), dict(quadratic=np.nan)):
            with self.assertRaises(ValueError):
                fit_robust(x, y, **kw)
        with self.assertRaises(ValueError):
            fit_robust(x, y.T)
        with self.assertRaises(ValueError):
            fit_robust(x, y*np.nan)
        fit, _, info = fit_robust(x, y, refine=True)
        np.testing.assert_array_equal(fit.coef_, 0.)
        self.assertEqual(info['sigma'], 0.)


class ArchiveTests(unittest.TestCase):
    def test_grouped_statistics_and_controls(self):
        base = Path(__file__).resolve().parents[1]/'results'
        self.assertFalse(set(SEEDS).intersection(GRAPH_SEEDS))
        for suffix, seeds in (('', SEEDS), ('_graph', GRAPH_SEEDS)):
            with (base/f'v5_synthetic{suffix}.csv').open() as f:
                rows = list(csv.DictReader(f))
            with (base/f'v5_synthetic{suffix}_summary.csv').open() as f:
                expected = list(csv.DictReader(f))
            actual = list(summarize(rows, seeds, refine=bool(suffix)))
            for ref, r in zip(expected, actual, strict=True):
                self.assertEqual(ref.keys(), r.keys())
                for k, value in r.items():
                    if isinstance(value, str):
                        self.assertEqual(value, ref[k])
                    else:
                        self.assertAlmostEqual(value, float(ref[k]), places=10)
            with self.assertRaises(ValueError):
                list(summarize(rows[:-1]+rows[:1], seeds, refine=bool(suffix)))
            bad = [dict(r) for r in rows]
            row = next(r for r in bad if r['method'] in ('v5_graph', 'v5_fixed_entry'))
            row['pilot_steps'] = '-1'
            with self.assertRaises(ValueError):
                list(summarize(bad, seeds, refine=bool(suffix)))
