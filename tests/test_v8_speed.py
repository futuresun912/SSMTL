"""Protocol and numerical checks without a wall-clock threshold."""
from statistics import median
import unittest

import numpy as np
from threadpoolctl import threadpool_limits
import torch

from experiments.v2_summary import ROOT, read
from experiments import v8_speed as speed


class Speed(unittest.TestCase):
    def test_both_orders(self):
        calls = []
        jobs = {v: (lambda key=v: calls.append(key)) for v in ('v7', 'v8')}
        for i, order in enumerate((['v7', 'v8'], ['v8', 'v7'])):
            calls.clear()
            row, _ = speed.pair(jobs, 13101, 'predict', 1, i)
            self.assertEqual(calls, order)
            self.assertEqual(row['first'], order[0])

    def test_probabilities(self):
        rng = np.random.default_rng(80)
        x = np.column_stack((rng.uniform(0., 100., (120, 10)),
                             np.eye(4)[rng.integers(4, size=120)],
                             np.eye(40)[rng.integers(40, size=120)]))
        train, query = x[:70], x[70:]
        y = np.arange(70) % 7
        with threadpool_limits(limits=1), torch.random.fork_rng(devices=[]):
            model = speed.Predictor.train(train, y, 18)
            reference = speed.dense_reference(train, y, 18, query)
            errors = speed.verify(model, query, reference)
            self.assertLessEqual(max(errors.values()), speed.TOL)

    def test_archive(self):
        rows = read(ROOT/'results/v8_speed.csv')
        table = speed.ratios(rows)
        self.assertEqual([(r['n'], r['pairs']) for r in table],
                         [(1200, 3), (1, 15), (32, 15), (400, 15)])
        for item in table:
            for clock in ('cpu', 'wall'):
                ratio = median(float(x['v7_'+clock])/float(x['v8_'+clock]) for x in rows
                               if int(x['n']) == item['n'])
                self.assertAlmostEqual(ratio, item[clock])
        for broken in (rows[:-1], rows[1:]+rows[-1:], rows+rows[1:2]):
            with self.assertRaises(ValueError):
                speed.ratios(broken)
        for key, bad in (('reference_error', 1.), ('batch_error', -1.), ('first', 'v8'),
                         ('v7_cpu', np.nan), ('v8_wall', 0.), ('batch_error', 1.1e-6)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                speed.ratios([dict(rows[0], **{key:bad})]+rows[1:])
