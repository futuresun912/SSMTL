"""Check the timing protocol separately from any observed speedup."""
from statistics import median
import unittest

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from experiments.v2_summary import ROOT, read
from experiments import v7_benchmark as bench


class Timing(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = read(ROOT / 'results' / 'v7_benchmark.csv')

    def test_order(self):
        calls = []
        jobs = {tag: (lambda key=tag: calls.append(key)) for tag in ('v6', 'v7')}
        for i, order in enumerate((['v6', 'v7'], ['v7', 'v6'])):
            calls.clear()
            row, _ = bench.paired(jobs, 11101, 'predict', 32, i)
            self.assertEqual(calls, order)
            self.assertEqual(row['first'], order[0])

    def test_archive(self):
        summary = bench.ratios(self.rows)
        self.assertEqual([(r['n'], r['pairs']) for r in summary],
                         [(1200, 3), (1, 15), (32, 15), (400, 15)])
        for entry in summary:
            for clock in ('wall', 'cpu'):
                expected = median(float(r['v6_'+clock]) / float(r['v7_'+clock])
                                  for r in self.rows if int(r['n']) == entry['n'])
                self.assertAlmostEqual(entry[clock], expected)

    def test_invalid_pairs(self):
        for rows in (self.rows[1:], self.rows + self.rows[:1], self.rows[1:] + self.rows[1:2]):
            with self.assertRaises(ValueError):
                bench.ratios(rows)
        for key, value in (('first', 'invalid'), ('reference_error', 1.),
                           ('batch_error', -1.), ('v7_cpu', np.nan), ('v6_wall', 0.)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                bench.ratios([{**self.rows[0], key:value}] + self.rows[1:])


class Probabilities(unittest.TestCase):
    def test_pipeline(self):
        rng = np.random.default_rng(7)
        x = np.column_stack((rng.uniform(0., 100., (120, 10)),
                             np.eye(4)[rng.integers(4, size=120)],
                             np.eye(40)[rng.integers(40, size=120)]))
        train, query = x[:70], x[70:]
        y = np.arange(70) % 7
        with threadpool_limits(limits=1), torch.random.fork_rng(devices=[]):
            model = bench.Predictor.train(train, y, 47)
            reference = bench.dense_reference(train, y, 47, query)
            errors = bench.verify(model, query, reference)
            self.assertLessEqual(max(errors.values()), bench.TOL)

    def test_reject_bad_predictions(self):
        ref = np.broadcast_to(np.arange(1., 8.) / 28., (400, 7))

        class Incorrect:
            def predict_proba(self, query, *, chunk=512):
                return ref[:len(query), ::-1] if chunk == 37 else ref[:len(query)]

        with self.assertRaisesRegex(ValueError, 'differs'):
            bench.verify(Incorrect(), np.zeros((400, 54)), ref)
        with self.assertRaisesRegex(ValueError, 'Invalid COVER'):
            bench.verify(Incorrect(), np.zeros((400, 54)), ref * 2.)
