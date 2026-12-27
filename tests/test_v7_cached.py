"""The optional V7 query cache must preserve scoring and training semantics."""
import unittest

import numpy as np
from threadpoolctl import threadpool_limits
import torch

from experiments import v7_benchmark
from experiments.v2_summary import ROOT, read
from experiments.v7_cached import CachedPredictor, Predictor, TOL, ratios
from experiments.v7_map import TerrainEvidence


def rows(rng, n, areas):
    raw = rng.uniform(0., 500., (n, 10))
    raw[:, 0] += 2000.
    raw[:, 4] -= 100.
    return np.column_stack((raw, np.eye(4)[rng.integers(areas, size=n)],
                            np.eye(40)[rng.integers(40, size=n)]))


class Query(unittest.TestCase):
    def test_maps_and_probabilities(self):
        rng = np.random.default_rng(88)
        train, query = rows(rng, 70, 3), rows(rng, 91, 4)
        labels = np.arange(len(train)) % 7
        prior_counts = np.arange(2, 9)
        with threadpool_limits(limits=1), torch.random.fork_rng(devices=[]):
            base = Predictor.train(train, labels, 17, target_counts=prior_counts)
            fast = CachedPredictor.from_predictor(base)
            self.assertIs(fast.packed, base.packed)
            self.assertIsInstance(base.mapping, TerrainEvidence)
            self.assertIs(CachedPredictor.from_predictor(fast), fast)
            self.assertTrue(np.any(query[:, 13]))
            views, teacher = base.mapping.transform(query)
            actual, soft = fast.mapping.transform(query)
            np.testing.assert_allclose(soft, teacher, atol=1.e-12, rtol=0.)
            np.testing.assert_allclose(actual, views, atol=2.e-6, rtol=0.)
            expected = base.predict_proba(query)
            for chunk in (1, 32, 512):
                np.testing.assert_allclose(fast.predict_proba(query, chunk=chunk),
                                           expected, atol=TOL, rtol=0.)
            fresh = CachedPredictor.train(train, labels, 17, target_counts=prior_counts)
            np.testing.assert_allclose(fresh.predict_proba(query), expected, atol=TOL, rtol=0.)
            self.assertEqual(fast.predict_proba(query[:0]).shape, (0, 7))
            with self.assertRaises(ValueError):
                fast.predict_proba(query, chunk=0)
            invalid = query.copy()
            invalid[:, 14:] = 0.
            with self.assertRaises(ValueError):
                fast.predict_proba(invalid)

    def test_direct_v6_comparison(self):
        source = read(ROOT/'results/v7_fast.csv')
        self.assertTrue(all(r['predictor'] == 'cached' for r in source))
        summary = v7_benchmark.ratios(source)
        self.assertEqual([(r['n'], r['pairs']) for r in summary],
                         [(1200, 3), (1, 15), (32, 15), (400, 15)])
        for row in summary:
            block = [r for r in source if int(r['n']) == row['n']]
            for clock in ('cpu', 'wall'):
                matched = [float(r['v6_'+clock])/float(r['v7_'+clock]) for r in block]
                self.assertAlmostEqual(row[clock], sorted(matched)[len(block)//2])

    def test_archive(self):
        source = read(ROOT/'results/v7_cached.csv')
        self.assertEqual([(r['n'], r['pairs']) for r in ratios(source)],
                         [(1, 15), (32, 15), (400, 15)])
        for rows in (source[1:], source+[source[0]]):
            with self.assertRaises(ValueError):
                ratios(rows)
        for key, value in (('max_error', 1.e-4), ('batch_error', np.nan),
                           ('reference_error', -1.e-3), ('first', 'invalid'),
                           ('cached_cpu', 0.), ('regular_wall', np.inf)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                ratios([{**source[0], key:value}]+source[1:])
