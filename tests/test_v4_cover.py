"""Numerical and isolation checks for the task-aligned COVER extension."""
import unittest

import numpy as np
from scipy.spatial.distance import cdist
import torch

from experiments.v4_cover import (ARMS, SCALES, fit, normalized, ridge_features,
                                  terrain_distances, terrain_features, transform)
from ssmtl.deep import scores


class TerrainTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(88)
        self.y = np.tile(np.arange(7), 4)
        self.x = rng.normal(size=(42, 54))
        self.x[:, :10] *= [110, 100, 15, 300, 30, 1400, 20, 20, 20, 1000]
        self.x[:, 10:14] = np.eye(4)[rng.integers(4, size=len(self.x))]
        self.x[:, 14:] = np.eye(40)[rng.integers(40, size=len(self.x))]
        # Two tied observations, distinct labels.
        self.x[0] = self.x[1]
        self.parts = self.x[:28], self.x[28:35], self.x[35:]

    def test_metric_matches_explicit_one_hot(self):
        for scale in SCALES:
            e, h, v, sun, slope, area, soil, road, fire = scale
            f = [e, 0., slope, h, v, road, sun, sun, sun, fire] + [area]*4 + [soil]*40
            coords = self.x * f
            reference = cdist(coords, coords[:28])
            np.testing.assert_allclose(terrain_distances(self.x, 28, scale), reference)

    def test_every_channel_excludes_own_label(self):
        base, density = terrain_features(self.x, self.y)
        self.assertEqual(base.shape, (42, 7, 42))
        np.testing.assert_allclose(density.sum(1), 1.)
        for i in (0, 4, 18, 27):
            changed = self.y.copy()
            changed[i] = (changed[i]+3) % 7
            alt, kde = terrain_features(self.x, changed)
            np.testing.assert_allclose(alt[i], base[i], atol=1e-11)
            np.testing.assert_allclose(kde[i], density[i], atol=1e-11)
            # Refit every channel from scratch with row i left out.
            features, kernel = terrain_features(np.vstack((np.delete(self.x, i, axis=0),
                                                          self.x[i:i+1])), np.delete(self.y, i))
            np.testing.assert_allclose(features[-1], base[i], atol=1e-10)
            np.testing.assert_allclose(kernel[-1], density[i], atol=1e-11)

    def test_analytic_kernel_map_against_explicit_solve(self):
        dist = terrain_distances(self.x, 28, SCALES[0])
        y = np.eye(7)[self.y]
        prob = ridge_features(dist, y)
        kernel = np.exp(-dist/1700.)
        for i in (0, 1, 6, 25, 29, 40):
            active = np.arange(28) != i
            k = kernel[:28][active][:, active]
            expected = kernel[i, active] @ np.linalg.solve(k+.09*np.eye(len(k)), y[active])
            np.testing.assert_allclose(prob[i], expected, atol=1e-12)

    def test_no_query_statistics_and_task_alignment(self):
        (z, v, t), _ = transform(self.parts, self.y)
        self.assertEqual(z.shape, (7, 28, 54))
        alt, _ = transform((self.parts[0], self.parts[1]), self.y)
        for a, b in zip((z, v), alt):
            np.testing.assert_allclose(a, b)
        order = np.random.default_rng(27).permutation(7)
        views, _ = transform(self.parts, order[self.y])
        for a, b in zip((z, v, t), views):
            np.testing.assert_allclose(a, b[order], atol=1e-6)
        with self.assertRaises(ValueError):
            transform(self.parts, self.y[1:])
        with self.assertRaises(ValueError):
            terrain_features(self.x, self.y[:7])
        with self.assertRaises(ValueError):
            x = self.x.copy()
            x[0, 10:14] = 0
            terrain_features(x, self.y)

    def test_selected_checkpoint_matches_validation(self):
        (z, v, _), _ = transform(self.parts, self.y)
        state = torch.get_rng_state()
        model, wt, log = fit(z, self.y, v, np.arange(7), 64, ARMS['full'], epochs=5)
        self.assertTrue(torch.equal(torch.get_rng_state(), state))
        self.assertEqual(log['best_epoch'], max(log['history'], key=lambda h: h['auc'])['epoch'])
        with torch.no_grad():
            values = normalized(model(torch.as_tensor(v)), wt)
        np.testing.assert_allclose((values.exp()/2).sum(1).numpy(), 1., atol=1e-6)
        self.assertAlmostEqual(scores(np.arange(7), values.numpy())['auc'], log['val_auc'])

    def test_frozen_records(self):
        import csv
        import json
        from pathlib import Path
        from experiments.v4_cover_summary import audit

        root = Path(__file__).resolve().parents[1] / 'results'
        with (root/'v4_cover.jsonl').open() as f:
            rows = list(map(json.loads, f))
        with (root/'v4_cover_summary.csv').open() as f:
            saved = list(csv.DictReader(f))
        for observed, expected in zip(audit(rows), saved, strict=True):
            self.assertEqual(observed.keys(), expected.keys())
            for key, value in observed.items():
                if isinstance(value, str):
                    self.assertEqual(value, expected[key])
                else:
                    self.assertAlmostEqual(value, float(expected[key]))
        with self.assertRaises(ValueError):
            audit(rows[:-1])
        with self.assertRaises(ValueError):
            audit([dict(rows[0], best_epoch=-1), *rows[1:]])
        with self.assertRaises(ValueError):
            audit([dict(rows[0], auc=0.), *rows[1:]])

    def test_cache_matches_joint_path_without_new_solves(self):
        from unittest.mock import patch
        from experiments.v4_cover import TerrainMap
        ref, prob = transform(self.parts, self.y)
        cache = TerrainMap()
        with self.assertRaises(RuntimeError):
            cache.transform(self.parts[-1])
        train, labels = self.parts[0].copy(), self.y.copy()
        z, density = cache.fit_transform(train, labels)
        np.testing.assert_array_equal(z, ref[0])
        np.testing.assert_allclose(density, prob[0], atol=1e-14)
        # Neither later edits by the caller nor the query batch alter the cache.
        train.fill(0.)
        labels.fill(0)
        with patch('experiments.v4_cover.solve', side_effect=AssertionError('Repeated solve')):
            for chunk in (1, 4, 256):
                for k in (1, 2):
                    view, kde = cache.transform(self.parts[k], chunk_size=chunk)
                    np.testing.assert_array_equal(view, ref[k])
                    np.testing.assert_allclose(kde, prob[k], atol=1e-14)
            with self.assertRaises(ValueError):
                cache.transform(self.parts[1], chunk_size=0)

    def test_cached_training_duplicates_treated_as_queries(self):
        from experiments.v4_cover import TerrainMap
        cache = TerrainMap()
        z, _ = cache.fit_transform(self.parts[0], self.y)
        query = self.parts[0][:3]
        expected, _ = transform([self.parts[0], query], self.y)
        observed, _ = cache.transform(query)
        np.testing.assert_array_equal(observed, expected[1])
        self.assertFalse(np.array_equal(observed, z[:, :3]))
