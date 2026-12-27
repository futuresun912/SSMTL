"""Tests that reconstruct the V4 claims from individual measurements."""
import unittest

import numpy as np

from experiments.v4_audit import ROOT, SEEDS, read, check, values, summarize
from experiments.v4_budget import nested
from experiments.deep import split_indices

RESULTS = ROOT / "results"


class Archive(unittest.TestCase):
    def test_regenerate_summaries(self):
        tables = summarize(RESULTS)
        names = ('comparison', 'ablation_summary', 'baseline_summary', 'budget_summary', 'deep_summary')
        self.assertEqual(len(tables), len(names))
        for key, rows in zip(names, tables):
            stored = read(RESULTS / f'v4_{key}.csv')
            self.assertEqual(len(stored), len(rows))
            for got, ref in zip(rows, stored):
                self.assertEqual(got.keys(), ref.keys())
                for field, value in got.items():
                    if isinstance(value, str):
                        self.assertEqual(value, ref[field])
                    else:
                        self.assertAlmostEqual(value, float(ref[field]), places=11)
        metrics, _, paired, curve, deep = tables
        self.assertEqual([r['full_wins_auc'] for r in deep if r['variant'] == 'none'], [3, 6, 10])
        self.assertEqual([(r['dataset'], r['metric']) for r in metrics if not r['meets']],
                         [('cover', 'auc')])
        self.assertEqual(sum(r['path_converged'] for r in paired), 480)
        self.assertEqual([r['auc_splits_met'] for r in curve], [0, 5, 8])

    def test_nested_training_and_unchanged_holdouts(self):
        y = np.repeat(np.arange(7), np.arange(1, 8)*250)
        for seed in SEEDS:
            t, v, s = split_indices(y, 2000, seed)
            expanded, val, test = nested(y, seed)
            self.assertEqual(len(expanded), 3600)
            np.testing.assert_array_equal(t, expanded[:1200])
            np.testing.assert_array_equal(v, val)
            np.testing.assert_array_equal(s, test)
            self.assertEqual(np.unique(np.concatenate((expanded, val, test))).size, 4400)

    def test_benchmark_numerics(self):
        runs = check(read(RESULTS / 'v4_speed.csv'), SEEDS)
        for method in ('hybrid', 'admm'):
            self.assertTrue((values(runs, method + '_converged') == 1).all())
            self.assertTrue((values(runs, method + '_wall') > 0.).all())
        self.assertTrue((values(runs, 'smooth_pairs') == 0).all())
        a, b = [values(runs, k + '_objective') for k in ('admm', 'hybrid')]
        np.testing.assert_allclose(np.abs(a - b)/a, values(runs, 'rel_gap'))
        self.assertLess(values(runs, 'rel_gap').max(), 1.e-8)
        self.assertLess(values(runs, 'max_delta').max(), 5.e-5)
        packed = read(RESULTS / 'v4_pack.csv')
        self.assertEqual(len(packed), 9)
        for name in ('cover', 'mnist', 'ssd'):
            rows = check([r for r in packed if r['dataset'] == name], SEEDS[:3])
            self.assertLess(values(rows, 'error').max(), 2.e-5)
            self.assertTrue((values(rows, 'original_params') > values(rows, 'packed_params')).all())
