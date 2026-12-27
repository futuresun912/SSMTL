"""Label access, reproducibility and matched V7 active COVER comparisons."""
from copy import deepcopy
import unittest
from unittest.mock import patch

import numpy as np

from experiments import v7_active as active
from experiments.v2_summary import ROOT, read


def terrain(n):
    rng = np.random.default_rng(37)
    x = rng.integers(50, 4000, size=(n, 54))
    x[:, 10:14] = np.eye(4)[rng.integers(4, size=n)]
    x[:, 14:] = np.eye(40)[rng.integers(40, size=n)]
    return x


class LabelBudget(unittest.TestCase):
    def test_only_revealed_labels(self):
        x = terrain(1600)
        labels = np.arange(len(x)) % 7
        requests = []

        def reveal(ids):
            requests.append(ids)
            return labels[ids]

        tr, y = active.acquire(x, reveal, 11101)
        self.assertEqual([len(ix) for ix in requests], [700, 500])
        np.testing.assert_array_equal(tr, np.concatenate(requests))
        np.testing.assert_array_equal(y, labels[tr])
        self.assertEqual(len(np.unique(tr)), 1200)
        # Even wholesale changes to labels outside the first round cannot change acquisition.
        other = (labels+2) % 7
        other[requests[0]] = labels[requests[0]]
        replay, y2 = active.acquire(x, lambda ids: other[ids], 11101)
        np.testing.assert_array_equal(replay, tr)
        np.testing.assert_array_equal(y2, other[tr])

    def test_holdouts_excluded_and_failed_fit_retained(self):
        n = active.POOL + 800
        va, te = np.arange(400), np.arange(400, 800)
        frame = active.pool_indices(n, va, te, 11101)
        self.assertEqual(len(np.unique(frame)), active.POOL)
        self.assertEqual(np.intersect1d(frame, np.r_[va, te]).size, 0)
        # A single-class frame cannot fit V7. Check that there is no replacement draw.
        x, labels = terrain(n), np.zeros(n, dtype=int)
        labels[:800] = np.arange(800) % 7
        with patch.object(active, 'draw', return_value=(None, va, te)) as draw, \
                patch.object(active, 'fit') as fit:
            row = active.record(x, labels, 11101)
            draw.assert_called_once()
            fit.assert_not_called()
        self.assertEqual(row['status'], 'insufficient_class_support')
        self.assertEqual(row['counts'], [1200] + [0]*6)
        self.assertNotIn('auc', row)

    def test_invalid_query_or_frame(self):
        x = terrain(1200)
        with self.assertRaises(ValueError):
            active.acquire(x[:-1], lambda i: self.fail('premature label request'), 1)
        for bad in [np.ones(699, int), np.full(700, 7), np.ones(700, float)]:
            with self.assertRaises(ValueError):
                active.acquire(x, lambda i: bad, 1)


class ActiveArchive(unittest.TestCase):
    def test_paired_summary(self):
        folder = ROOT/'results'
        rows = read(folder/'v7_active.jsonl')
        natural = read(folder/'v7_cover_natural.jsonl')
        expected = read(folder/'v7_active_summary.csv')
        actual = active.compare(rows, natural)
        self.assertEqual(len(actual), len(expected))
        for r, e in zip(actual, expected):
            self.assertEqual(r.keys(), e.keys())
            self.assertEqual(r['metric'], e['metric'])
            for k in set(r) - {'metric'}:
                self.assertAlmostEqual(r[k], float(e[k]), places=12)
        dev = read(folder/'v7_active_dev.jsonl')
        self.assertEqual(tuple(row['seed'] for row in dev), active.DEV)
        self.assertTrue(all(row['split']=='validation' and row['status']=='ok' and
                            sum(row['counts'])==1200 and row['prior']==[0.]*7 for row in dev))
        for bad in (rows[:-1], [rows[1]]+rows[1:], dev):
            with self.assertRaises(ValueError):
                active.compare(bad, natural)
        for key, val in [('prior', [1.]*7), ('pool_size', 24001), ('initial_counts', [1000]*7),
                         ('eval_counts', [400]), ('status', 'insufficient_class_support')]:
            bad = deepcopy(rows)
            bad[0][key] = val
            with self.assertRaises(ValueError):
                active.compare(bad, natural)
