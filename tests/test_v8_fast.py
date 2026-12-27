"""Compare V8 query cache, ordinary inference and archived paired timings."""
import unittest

import numpy as np
from threadpoolctl import threadpool_limits
import torch

from experiments.v2_summary import ROOT, read
from experiments.v8_fast import FastPredictor, Predictor, ratios
from experiments.v8_speed import TOL
from tests.test_v7_cached import rows


class CachedQueries(unittest.TestCase):
    def test_maps_and_probabilities(self):
        rng = np.random.default_rng(381)
        train, query = rows(rng, 112, 3), rows(rng, 91, 4)
        labels = np.arange(len(train)) % 7
        prior_counts = np.arange(2, 9)
        with threadpool_limits(limits=1), torch.random.fork_rng(devices=[]):
            base = Predictor.train(train, labels, 17, target_counts=prior_counts)
            fast = FastPredictor.from_predictor(base)
            self.assertIs(fast.packed, base.packed)
            self.assertIs(fast.mapping.source, base.mapping)
            self.assertIs(FastPredictor.from_predictor(fast), fast)
            self.assertTrue(np.any(query[:, 13]))
            views, teacher = base.mapping.transform(query)
            actual, soft = fast.mapping.transform(query)
            np.testing.assert_allclose(soft, teacher, atol=1.e-12, rtol=0.)
            np.testing.assert_allclose(actual, views, atol=TOL, rtol=0.)
            expected = base.predict_proba(query)
            individual = np.vstack([fast.predict_proba(q[None, :]) for q in query])
            np.testing.assert_allclose(individual, expected, atol=TOL, rtol=0.)
            np.testing.assert_allclose(individual.sum(1), 1., atol=TOL, rtol=0.)
            self.assertEqual(individual.dtype, expected.dtype)
            for chunk in (1, 32, 512):
                np.testing.assert_allclose(fast.predict_proba(query, chunk=chunk),
                                           expected, atol=TOL, rtol=0.)
            fresh = FastPredictor.train(train, labels, 17, target_counts=prior_counts)
            np.testing.assert_allclose(fresh.predict_proba(query), expected, atol=TOL, rtol=0.)
            self.assertEqual(fast.predict_proba(query[:0]).shape, (0, 7))
            with self.assertRaises(ValueError):
                fast.predict_proba(query, chunk=0)
            for col, val in [(14, .2), (11, np.nan), (3, -1), (5, -1), (9, -1)]:
                bad = query.copy()
                bad[0, col] = val
                with self.assertRaises(ValueError):
                    fast.predict_proba(bad)
                with self.assertRaises(ValueError):
                    fast.predict_proba(bad[:1])
            with self.assertRaises(TypeError):
                FastPredictor.from_predictor(None)

    def test_archive(self):
        data = read(ROOT/'results/v8_fast.csv')
        summary = ratios(data)
        self.assertEqual([(r['n'], r['pairs']) for r in summary], [(1200, 3), (1, 15), (32, 15), (400, 15)])
        for row in summary:
            block = [r for r in data if int(r['n']) == row['n']]
            for clock in ('cpu', 'wall'):
                matched = [float(r['v7_'+clock])/float(r['v8_'+clock]) for r in block]
                self.assertAlmostEqual(row[clock], sorted(matched)[len(block)//2])
        for bad in (data[:-1], [{**data[0], 'reference_error': 1.e-4}]+data[1:]):
            with self.assertRaises(ValueError):
                ratios(bad)
