"""Numerics, leakage guards, stationary fusion and complete V5 matrix archives."""
import unittest
import numpy as np

from ssmtl import Problem
from experiments.v2_summary import ROOT, check, read, values
from experiments.v5_shallow import (DATASETS, DEV, SEEDS, calibrated, candidates, config_of, evidence,
                                    geometry, paths, press, reliability, select, voice)
from experiments.v5_shallow_fusion import fit_fusion
from experiments.v5_shallow_refit import merge, summarize as refit_summary
from experiments.v5_shallow_stability import summarize as stability_summary
from experiments.v5_shallow_summary import summarize

RESULTS = ROOT/'results'


class AdaptiveDesignTests(unittest.TestCase):
    def test_press_with_unpenalized_intercept(self):
        rng = np.random.default_rng(321)
        x = rng.normal(size=(22, 11)) + 4.
        y = rng.normal(size=22) - 2.
        ridge = .008
        errors = []
        for i in range(len(y)):
            train = np.arange(len(y)) != i
            u, v = x[train], y[train]
            uc = u-u.mean(0)
            coef = np.linalg.solve(uc.T@uc+len(y)*ridge*np.eye(x.shape[1]), uc.T@(v-v.mean()))
            errors.append(y[i]-v.mean()-(x[i]-u.mean(0))@coef)
        self.assertAlmostEqual(press(x, y), np.mean(np.square(errors)), places=10)
        with self.assertRaises(ValueError):
            press(x[:1], y[:1])

    def test_design_uses_training_only(self):
        rng = np.random.default_rng(174)
        for name, p in [('rf1',64), ('sarcos',21), ('isolet',9), ('parkinsons',16)]:
            def draw(n):
                xs = [rng.lognormal(size=(n, p)) for _ in range(3)]
                if name in ('rf1', 'sarcos'):
                    xs = [xs[0]]*3
                return xs, [rng.normal(size=n) for _ in xs]

            def transform(raw):
                if name == 'parkinsons':
                    return reliability(*voice(raw), 1.6)
                return calibrated(*geometry(name, raw), 2.)

            raw = [draw(24), draw(12)]
            train, val = transform(raw)
            extra = transform(raw+[draw(9)])
            for a, b in zip((train, val), extra):
                for z1, z2 in zip(a[0], b[0]):
                    np.testing.assert_allclose(z1, z2, rtol=1.e-9, atol=1.e-10)

    def test_positive_gain_and_ridge_score(self):
        rng = np.random.default_rng(164)
        x, y = rng.normal(size=(30, 7)), rng.normal(size=(30, 2))
        ridge = .1
        w = np.linalg.solve(x.T@x+len(x)*ridge*np.eye(7), x.T)
        var = ((w*w).sum(1)[:,None])*np.var(y-x@w@y, axis=0)
        expected = np.sqrt(((w@y)**2 / var).mean(1))
        np.testing.assert_allclose(evidence(x, y, ridge), expected)
        part = [np.ones((2, 7))], [np.ones(2)]
        changed = calibrated([part], np.arange(7), 3.)[0][0][0][0]
        self.assertEqual(changed[0], .025)
        self.assertTrue(np.all(changed[3:] == 1.))
        self.assertTrue(np.all(np.diff(changed) >= 0.))
        with self.assertRaises(ValueError):
            calibrated([part], np.arange(7), 0.)

    def test_refit_keeps_test_and_every_original_row_once(self):
        raw = [([np.full((n, 3), n), np.full((n+1,3),n)],
                [np.full(n, n), np.full(n+1, n)]) for n in (17, 8, 9)]
        joined, test = merge(raw)
        self.assertIs(test, raw[2])
        for i in range(2):
            self.assertEqual(len(joined[0][i]), 25+2*i)
            np.testing.assert_array_equal(joined[0][i][:,0], joined[1][i])
            np.testing.assert_array_equal(joined[1][i], np.repeat([17,8],[17+i,8+i]))


class FusionTests(unittest.TestCase):
    def test_orthogonal_case_and_rejected_fusion(self):
        x = [np.eye(3)*np.sqrt(3.)]*3
        a = np.array([[1., 1.1, 1.05], [-1.4,-1.2,-1.], [.02,.01,.03]])
        problem = Problem(x, list(a.T*np.sqrt(3.)), intercept=False)
        model, info = fit_fusion(problem, 1., .1)
        self.assertEqual(info['certified'], 1)
        threshold = .1*(2/np.sqrt(3)+.5)
        b = a.mean(1)
        oracle = np.sign(b)*np.maximum(0., np.abs(b)-threshold)
        np.testing.assert_allclose(model.coef_, np.repeat(oracle[:,None], 3, axis=1))
        ref = problem.fit(gamma1=1., gamma2=.1, tol=1.e-9, max_iter=6000)
        np.testing.assert_allclose(model.coef_, ref.coef_, atol=1.e-7)
        unfused, log = fit_fusion(problem, 0., .1, certificate_steps=3)
        self.assertEqual(log['certified'], 0)
        self.assertGreater(np.ptp(unfused.coef_[0]), .01)
        np.testing.assert_allclose(unfused.coef_, problem.fit(gamma1=0., gamma2=.1).coef_)
        with self.assertRaises(ValueError):
            fit_fusion(problem, 1., .1, certificate_steps=0)
        with self.assertRaises(ValueError):
            fit_fusion(problem, 1., .1, difference='absolute')

    def test_single_task_and_exact_zero_penalty(self):
        x = np.arange(12.)[:, None]
        p = Problem([x], [2*x[:,0]+3])
        model, log = fit_fusion(p, 0., 0.)
        self.assertTrue(log['certified'])
        np.testing.assert_allclose(model.predict([x])[0], 2*x[:,0]+3)


class ShallowArchiveTests(unittest.TestCase):
    def test_regenerate_primary_and_secondary(self):
        for fn, file in [(summarize,'summary'), (stability_summary, 'stability_summary'),
                         (refit_summary, 'refit_summary')]:
            rows = fn(RESULTS)
            archive = read(RESULTS/f'v5_shallow_{file}.csv')
            self.assertEqual(len(rows), len(archive))
            for row, saved in zip(rows, archive):
                self.assertEqual(row.keys(), saved.keys())
                for key, value in row.items():
                    if isinstance(value, str):
                        self.assertEqual(value, saved[key])
                    else:
                        self.assertAlmostEqual(value, float(saved[key]), places=11)

    def test_development_and_confirmation_are_separate(self):
        self.assertFalse(set(DEV) & set(SEEDS))
        for name in DATASETS:
            dev, _ = paths(RESULTS, name)
            rows = read(dev)
            self.assertIn(select(name, rows), list(candidates(name)))
            with self.assertRaises(ValueError):
                select(name, rows[1:]+rows[1:2])
            rows[0]['nmse'] = .1
            with self.assertRaises(ValueError):
                select(name, rows)

    def test_other_refits_kept_presets(self):
        rows = read(RESULTS/'v5_shallow_refit_others.csv')
        self.assertEqual(len(rows), 30)
        for name in ('isolet', 'sarcos', 'rf1'):
            dev, _ = paths(RESULTS, name)
            preset = select(name, read(dev))
            block = check([r for r in rows if r['dataset'] == name], SEEDS)
            for row in block:
                self.assertEqual(config_of(row), preset)
                self.assertEqual((int(row['n_train']), int(row['n_test'])), (800, 200))
                self.assertEqual((row['variant'], row['converged']), ('full', '1'))

    def test_timing_replays_and_certificates(self):
        runs = check(read(RESULTS/'v5_shallow_fusion.csv'), SEEDS)
        _, test = paths(RESULTS, 'isolet')
        full = check([r for r in read(test) if r['variant'] == 'full'], SEEDS)
        np.testing.assert_allclose(values(full,'nmse'), values(runs,'admm_nmse'), atol=1.e-10)
        for row in runs:
            self.assertEqual(int(row['certified']), 1)
            self.assertLessEqual(float(row['candidate_residual']), 1.e-8)
            self.assertEqual(float(row['fusion_max_column_difference']), 0.)
            self.assertLessEqual(float(row['fusion_objective']), float(row['admm_objective'])+1.e-8)
            self.assertLess(abs(float(row['admm_nmse'])-float(row['fusion_nmse'])), 5.e-5)
