"""Checks for one-batch acquisition from COVER covariates."""
from copy import deepcopy
import unittest
from unittest.mock import patch

import numpy as np

from experiments import v8_active as active
from experiments.v2_summary import ROOT, read
from tests.test_v7_active import terrain


class SingleBatch(unittest.TestCase):
    def test_members_nearest_to_cell_means(self):
        # With 12 centers the shortlist contains all centers. A direct one-hot
        # implementation should agree with the reduced categorical calculation.
        rng = np.random.default_rng(521)
        z = rng.normal(0, 400, size=(124, 4))
        soil = rng.integers(0, 40, len(z))
        centers = np.arange(active.SHORTLIST)
        dense = np.column_stack((z, active.SOIL*np.eye(40)[soil]))
        d = ((dense[:, None]-dense[centers])**2).sum(2)
        groups = d.argmin(1)
        expected = []
        for j in centers:
            idx = np.flatnonzero(groups == j)
            points = dense[idx]
            expected.append(idx[((points-points.mean(0))**2).sum(1).argmin()])
        np.testing.assert_array_equal(active._centers(z, soil, centers), expected)

    def test_single_batch_does_not_depend_on_labels(self):
        x = terrain(1600)
        y = np.arange(len(x)) % 7
        requests = []

        def reveal(ids):
            requests.append(ids)
            return y[ids]

        tr, labels = active.acquire(x, reveal, 13101)
        self.assertEqual(len(requests), 1)
        self.assertEqual(len(np.unique(requests[0])), 1200)
        np.testing.assert_array_equal(requests[0], tr)
        np.testing.assert_array_equal(labels, y[tr])
        other, alt = active.acquire(x, lambda ids: (y[ids]+2)%7, 13101)
        np.testing.assert_array_equal(tr, other)
        np.testing.assert_array_equal(alt, (labels+2)%7)
        identical = np.broadcast_to(x[:1], x.shape)
        self.assertEqual(len(np.unique(active.representatives(identical, 7))), 1200)

    def test_separate_budget(self):
        x = terrain(2000)
        original = active.representatives(x, 11)
        np.testing.assert_array_equal(original, active.representatives(x, 11, budget=1200))
        larger = active.representatives(x, 11, budget=1600)
        self.assertEqual(len(larger), 1600)
        self.assertEqual(len(np.unique(larger)), 1600)
        self.assertTrue(((larger >= 0) & (larger < len(x))).all())
        for invalid in [1200., '1600', 1750, -2]:
            with self.assertRaises(ValueError):
                active.representatives(x, 11, budget=invalid)
        with self.assertRaises(ValueError):
            active.representatives(x[:1500], 11, budget=1600)

    def test_invalid_oracle(self):
        x = terrain(1200)
        for labels in (np.zeros(1200, float), np.full(1200, 7), np.zeros(999, int)):
            with self.assertRaises(ValueError):
                active.acquire(x, lambda ids: labels, 13)
        with self.assertRaises(ValueError):
            active.acquire(x[:-1], lambda ids: self.fail('premature query'), 13)

    def test_failure_kept_and_holdouts_excluded(self):
        n = active.POOL+800
        x, y = terrain(n), np.zeros(n, dtype=int)
        va, te = np.arange(400), np.arange(400, 800)
        y[:800] = np.arange(800)%7
        with patch.object(active, 'draw', return_value=(None, va, te)), patch.object(active, 'fit') as fit:
            row = active.record(x, y, 13101)
            fit.assert_not_called()
            self.assertEqual(row['status'], 'insufficient_class_support')
            self.assertEqual(row['requests'], [1200])
            self.assertEqual(row['counts'], [1200]+[0]*6)
            self.assertNotIn('auc', row)
            tr, v, t = active.select(x, y, 13101)
            self.assertFalse(np.intersect1d(tr, np.r_[va, te]).size)
            np.testing.assert_array_equal(v, va)
            np.testing.assert_array_equal(t, te)


class OneBatchArchive(unittest.TestCase):
    def test_panel(self):
        folder = ROOT/'results'
        dev = read(folder/'v8_active_dev.jsonl')
        test = read(folder/'v8_active.jsonl')
        summary = active.summarize(dev, dev=True)+active.summarize(test)
        actual = read(folder/'v8_active_summary.csv')
        self.assertEqual(len(summary), len(actual))
        for row, stored in zip(summary, actual):
            self.assertEqual(set(row), set(stored))
            for field, value in row.items():
                if isinstance(value, str):
                    self.assertEqual(value, stored[field])
                else:
                    self.assertAlmostEqual(value, float(stored[field]), places=10)
        for bad in (test[1:], [test[1]]+test[1:], dev):
            with self.assertRaises(ValueError):
                active.summarize(bad)
        for key, value in [('status', 'insufficient_class_support'), ('rounds', 0),
                           ('pool_size', 1199), ('requests', [700, 500]), ('prior', [1.]*7)]:
            panel = deepcopy(test)
            panel[0][key] = value
            with self.assertRaises(ValueError):
                active.summarize(panel)
