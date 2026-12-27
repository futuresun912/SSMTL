"""Ensure V7 replays use earlier settings and compare matched studies only."""
from copy import deepcopy
import unittest

import numpy as np

from ssmtl import Problem
from ssmtl.shallow import penalty
from experiments.v2_summary import ROOT, read
from experiments import v7_base as replay

OUT = ROOT / 'results'


class MatrixStart(unittest.TestCase):
    def test_shared_design_mean(self):
        rng = np.random.default_rng(503)
        x = rng.normal(size=(80, 6))
        y = rng.normal(size=(80, 4))
        problem = Problem([x]*4, y.T)
        w = replay.common_start(problem, 2)
        self.assertEqual(w.shape, (2,6,4))
        self.assertAlmostEqual(penalty(w, .002, .005, 2., mode='task'), 0.)
        expected = np.linalg.lstsq(x-x.mean(0), (y-y.mean(0)).mean(1), rcond=None)[0]
        np.testing.assert_allclose(w.sum(0).mean(1), expected, atol=1.e-10)
        args = dict(gamma1=.002, gamma2=.005, mode='task', tol=1.e-8, max_iter=10000)
        warm, cold = problem.fit(init=w, **args), problem.fit(**args)
        self.assertTrue(warm.converged_ and cold.converged_)
        np.testing.assert_allclose(warm.coef_, cold.coef_, atol=1.e-6)

    def test_distinct_designs(self):
        rng = np.random.default_rng(504)
        x = [rng.normal(size=(n,8)) for n in (10,12,14)]
        y = [rng.normal(size=len(a)) for a in x]
        problem = Problem(x, y)
        common = replay.common_start(problem, 2).sum(0)
        diff = sum(a.T @ (a @ common[:,k] - b) for k,(a,b) in enumerate(problem.data))
        np.testing.assert_allclose(diff, np.zeros(8), atol=1.e-10)


class Archive(unittest.TestCase):
    def test_artifacts(self):
        all_models = replay.full_models(OUT)
        self.assertEqual(set(all_models), set(replay.DATASETS))
        for rows in all_models.values():
            self.assertEqual(tuple(row['seed'] for row in rows), replay.SEEDS)
            self.assertTrue(all(row['variant']=='full' for row in rows))
        tables = replay.summarize(OUT)
        for name, table in zip(('summary','ablation'), tables):
            expected = read(OUT/f'v7_base_{name}.csv')
            self.assertEqual(len(table), len(expected))
            for actual, stored in zip(table, expected):
                self.assertEqual(actual.keys(), stored.keys())
                for key, value in actual.items():
                    if isinstance(value, str):
                        self.assertEqual(value, stored[key])
                    else:
                        self.assertAlmostEqual(value, float(stored[key]), places=11)

    def test_matched_deltas(self):
        _, paired = replay.summarize(OUT)
        self.assertEqual(len(paired), len(replay.REGRESSION)*(1+len(replay.CONTROLS)))
        for row in paired:
            runs = read(replay.path(OUT, row['dataset']))
            table = {(r['seed'], r['variant']): r['nmse'] for r in runs}
            diffs = [table[s,row['variant']] - table[s,'full'] for s in replay.PAIRED]
            self.assertEqual(row['runs'], len(diffs))
            self.assertAlmostEqual(row['variant_minus_full_nmse'], np.mean(diffs))
            self.assertEqual(row['full_wins'], sum(d > 1.e-5 for d in diffs))
            self.assertEqual(row['full_losses'], sum(d < -1.e-5 for d in diffs))
            self.assertEqual(row['ties'], sum(abs(d) <= 1.e-5 for d in diffs))

    def test_unmatched_or_invalid_rows(self):
        for name in replay.REGRESSION:
            original = read(replay.path(OUT, name))[0]
            config = replay.preset(name)
            for key, value in [('mode','task'),('gamma2',.8),('n_train',11),('converged',0),
                               ('row_zero',-1.),('nmse',np.nan),('common_start',True)]:
                with self.subTest(dataset=name, key=key), self.assertRaises(ValueError):
                    replay.validate_matrix({**original, key:value}, name, config, 'full')
        for name in replay.DEEP:
            original = read(replay.path(OUT, name))[0]
            row = deepcopy(original)
            row['epoch'] += 1
            with self.assertRaises(ValueError):
                replay.validate_deep(row, name)
