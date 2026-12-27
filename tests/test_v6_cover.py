"""COVER sampling, label isolation, trajectory selection and refit safeguards."""
import unittest
from unittest.mock import patch

import numpy as np
from sklearn.metrics import roc_auc_score
import torch

from experiments import v6_cover as cover
from experiments import v6_extensions as extras
from experiments import v6_sampling as sampling


def terrain_rows(n, seed=345):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0., 100., (n, 54))
    x[:, 0] = rng.uniform(2000., 3500., n)
    x[:, 10:14] = np.eye(4)[rng.integers(4, size=n)]
    x[:, 14:] = np.eye(40)[rng.integers(40, size=n)]
    return x


def history():
    return [dict(epoch=e, val_auc=.75, trends=0) for e in cover.CHECKS]


class Sampling(unittest.TestCase):
    def test_split_isolation_and_class_quotas(self):
        y = np.repeat(np.arange(7), [2100, 1700, 1100, 800, 650, 400, 250])
        x = terrain_rows(len(y))
        seed = 52
        natural, va, te = sampling.draw(y, seed, 'natural')
        mass = np.bincount(y[natural])**.5
        quota = np.rint(1200*mass/mass.sum()).astype(int)
        quota[mass.argmax()] += 1200 - quota.sum()
        with patch.object(sampling, 'POOL', 4000):
            pool = sampling.pool_indices(len(y), va, te, seed)
            self.assertEqual(len(np.unique(np.r_[pool, va, te])), 4800)
            for design in sampling.DESIGNS:
                with self.subTest(design=design):
                    tr, val, test = sampling.sample(x, y, seed, design)
                    np.testing.assert_array_equal(val, va)
                    np.testing.assert_array_equal(test, te)
                    self.assertEqual((len(tr), len(val), len(test)), (1200, 400, 400))
                    self.assertEqual(len(np.unique(np.r_[tr, val, test])), 2000)
                    if design not in ('natural', 'sqrt'):
                        self.assertTrue(np.isin(tr, pool).all())
                    if design in ('classmed', 'classrand', 'sqrt'):
                        np.testing.assert_array_equal(np.bincount(y[tr]), quota)
                    if design == 'natural':
                        np.testing.assert_array_equal(tr, natural)
        with self.assertRaises(ValueError):
            sampling.sample(x, y, seed, 'unknown')

    def test_representative_centers_and_ties(self):
        rng = np.random.default_rng(103)
        z = np.array([[999., 0.], [1., 1.], [2., 1.], [3., 1.],
                      [101., 0.], [102., 0.], [103., 0.]])
        ids = np.array([5, 3, 1, 4, 2, 6])
        original = ids.copy()
        chosen = sampling.representatives(z, ids, 2, rng)
        np.testing.assert_array_equal(np.sort(chosen), [2, 5])
        np.testing.assert_array_equal(ids, original)
        # Equal-valued features still produce disjoint leaves, including odd quotas.
        for center in (True, False):
            for n in (1, 3, 5, len(ids)):
                a, b = [sampling.representatives(np.zeros_like(z), ids, n,
                                                 np.random.default_rng(8), center=center)
                        for _ in range(2)]
                self.assertEqual(len(np.unique(a)), n)
                self.assertTrue(np.isin(a, ids).all())
                np.testing.assert_array_equal(a, b)
        for n in (0, len(ids)+1):
            with self.assertRaises(ValueError):
                sampling.representatives(z, ids, n, rng)


class CoverPolicies(unittest.TestCase):
    def test_band_boundary_and_earliest_ties(self):
        h = history()
        cutoff = .9 - cover.BAND
        h[0].update(val_auc=.9, trends=1)
        h[1].update(val_auc=.9, trends=1)
        h[2].update(val_auc=np.nextafter(cutoff, 0.), trends=4)
        h[3].update(val_auc=cutoff, trends=3)
        h[4].update(val_auc=cutoff, trends=3)
        self.assertEqual(cover.choose(h), dict(fixed=cover.FIXED,
                                              validation=h[0]['epoch'], joint=h[3]['epoch']))
        h[4]['val_auc'] = .9 - cover.BAND/2
        self.assertEqual(cover.choose(h)['joint'], h[4]['epoch'])

    def test_reject_bad_histories(self):
        h = history()
        for bad in ([], h[:-1], list(reversed(h)), [h[0], *h[:-1]]):
            with self.assertRaises(ValueError):
                cover.choose(bad)
        for key, val in [('val_auc', np.nan), ('val_auc', 1.1), ('val_auc', -.2),
                         ('trends', -1), ('trends', 5), ('trends', np.nan)]:
            with self.assertRaises(ValueError):
                cover.choose([{**h[0], key: val}, *h[1:]])

    def test_strict_layer_comparisons(self):
        layers = [dict(neuron_zero=.1+i*.1, weight_zero=.6-i*.1,
                       net_r=-.3+i*.1, unit_r=.7-i*.1) for i in range(3)]
        self.assertEqual(cover.directions(layers), dict.fromkeys(layers[0], True))
        for key in layers[0]:
            for i in (0, 1):
                tied = [row.copy() for row in layers]
                tied[i][key] = tied[i+1][key]
                expected = dict.fromkeys(layers[0], True)
                expected[key] = False
                self.assertEqual(cover.directions(tied), expected)
        for bad in (layers[:2], layers+layers[:1], [dict(layers[0], unit_r=None), *layers[1:]],
                    [dict(layers[0], net_r=np.inf), *layers[1:]]):
            with self.assertRaises(ValueError):
                cover.directions(bad)

    def test_tied_binary_auc_matches_sklearn(self):
        y = np.repeat(np.arange(7), np.arange(1, 8))
        pred = np.random.default_rng(80).integers(4, size=(len(y), 7)).astype(float)
        pred[:, 3] = .5
        ref = roc_auc_score(np.eye(7)[y], pred, average='macro')
        self.assertAlmostEqual(cover.macro_auc(y, pred), ref, places=13)
        self.assertEqual(cover.macro_auc(y, np.ones_like(pred)), .5)
        for labels, scores in [(y[:-1], pred), (y*0, pred), (y, np.full_like(pred, np.nan))]:
            with self.assertRaises(ValueError):
                cover.macro_auc(labels, scores)


class CoverTraining(unittest.TestCase):
    def setUp(self):
        self.x = terrain_rows(21)
        self.y = np.arange(len(self.x)) % 7
        self.train = np.random.default_rng(41).normal(size=(7, 21, 54)).astype(np.float32)
        self.prior = torch.zeros(7)

    def test_neighborhood_targets_exclude_own_label(self):
        first = extras.neighbor_targets(self.x, self.y)
        self.assertEqual(first.shape, (len(self.y), 7))
        torch.testing.assert_close(first.sum(1), torch.ones(len(first)))
        for i in (0, 7, 20):
            y = self.y.copy()
            y[i] = (y[i]+1) % 7
            other = extras.neighbor_targets(self.x, y)
            torch.testing.assert_close(other[i], first[i], atol=0., rtol=0.)
            self.assertFalse(torch.equal(first, other))
        # With only two examples each row must receive exactly the other's class.
        pair = extras.neighbor_targets(self.x[:2], self.y[:2])
        torch.testing.assert_close(pair, torch.eye(7)[[1, 0]])
        with self.assertRaises(ValueError):
            extras.neighbor_targets(self.x, self.y[:-1])
        with self.assertRaises(ValueError):
            extras.neighbor_targets(self.x[:1], self.y[:1])

    def test_malformed_training_data(self):
        teacher = torch.eye(7)[self.y]
        bad_sign = teacher.clone()
        bad_sign[0, :2] = torch.tensor([1.25, -.25])
        args = (self.train, self.y, self.train, self.y, 10, 'full', self.prior)
        for bad in (teacher[:-1], teacher[:, :-1], teacher*.9, bad_sign,
                    torch.full_like(teacher, float('nan'))):
            with self.assertRaises(ValueError):
                cover.fit(*args, teacher=bad)
        for x, y in [(self.train[:6], self.y), (self.train, self.y[:-1]),
                     (self.train, self.y % 6), (self.train[:, :, :53], self.y)]:
            with self.assertRaises(ValueError):
                cover.fit(x, y, *args[2:])

    def test_refit_checks_and_no_validation_scoring(self):
        x, y = self.train, self.y
        epoch = cover.CHECKS[0]
        for val, labels, duration in ((x, y, epoch), (x, None, epoch), (None, y, epoch),
                                      (None, None, 0), (None, None, max(cover.CHECKS)+1),
                                      (None, None, None), (x[:, :-1], y, None)):
            with self.assertRaises(ValueError):
                cover.fit(x, y, val, labels, 29, 'full', self.prior, refit_epochs=duration)
        with patch.object(cover, 'macro_auc', side_effect=AssertionError), \
                patch.object(cover, 'choose', side_effect=AssertionError):
            model, weight = cover.fit(x, y, None, None, 29, 'full', self.prior,
                                      refit_epochs=epoch, teacher=torch.eye(7)[y])
        self.assertFalse(model.training)
        torch.testing.assert_close(weight, torch.full_like(weight, np.sqrt(6.)))

    def test_refit_rejects_wrong_source_or_epoch(self):
        h = history()
        row = dict(history=h, seed=29, design='classmed', selection=cover.choose(h))
        with patch.object(extras, 'sample', side_effect=AssertionError):
            for change in (dict(seed=91), dict(design='natural'),
                           dict(selection={**row['selection'], 'joint': cover.CHECKS[-1]})):
                with self.assertRaises(ValueError):
                    extras.refit(self.x, self.y, 29, 'classmed', {**row, **change})
