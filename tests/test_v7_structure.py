"""Four-term raw COVER optimizer settings and matched depth diagnostics."""
from copy import deepcopy
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import torch

from experiments import v7_structure as raw


RESULTS = Path(__file__).resolve().parents[1] / 'results'


class FourTermStructure(unittest.TestCase):
    def test_controls(self):
        for schedule in raw.ARMS.values():
            self.assertEqual(len(schedule), 4)
            self.assertTrue(all(p.direction == 0 for p in schedule))
        for i, p in enumerate(raw.FULL):
            self.assertTrue(min(p.network, p.neuron, p.row, p.entry) > 0)
            self.assertEqual(raw.ARMS['task'][i], raw.replace(p, row=0., entry=0.))
            self.assertEqual(raw.ARMS['feature'][i], raw.replace(p, network=0., neuron=0.))
        self.assertEqual(raw.ARMS['table'], tuple(raw.v5_structure.ARMS['table']))
        seed = raw.SEEDS[0]
        settings = raw.config('full', seed)
        self.assertEqual(raw.config('varied', seed), dict(settings, start=seed))
        self.assertEqual(raw.config('no_gain', seed), dict(settings, scale_steps=False))
        self.assertEqual(raw.config('diagonal', seed),
                         dict(settings, scale_steps=False, modes=['diagonal'] * 4))

    def test_initial_state_and_step_multipliers(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(raw.START)
            net, gains = raw.initialize()
        self.assertEqual([tuple(w.shape) for w in net.weights],
                         [(7, 50, 54), (7, 50, 50), (7, 25, 50), (7, 1, 25)])
        for w, g in zip(net.weights[:2], gains[:2]):
            self.assertTrue((g > 0).all())
            self.assertAlmostEqual(float(g.square().mean()), 1., places=5)
            direction = w / g
            torch.testing.assert_close(direction, direction[:1].expand_as(direction))
        self.assertEqual(gains[2:], (None, None))
        self.assertFalse(torch.equal(net.weights[-1][0], net.weights[-1][1]))
        a, b, c = raw.measure(net)
        for layer in (a, b, c):
            self.assertEqual(layer['weight_zero'], 0.)
            self.assertAlmostEqual(layer['unit_r'], 1., places=10)
        self.assertGreater(b['net_r'], c['net_r'])

    def test_shuffle_is_independent_of_start(self):
        x = np.random.default_rng(91).normal(size=(511, 54)).astype('float32')
        y = np.arange(len(x)) % 7
        before = torch.get_rng_state()
        with patch.object(raw, 'EPOCHS', 1):
            a, a0 = raw.fit(x, y, 101, 'full')
            b, b0 = raw.fit(x, y, 102, 'full')
            c, c0 = raw.fit(x, y, 101, 'no_gain')
            d, _ = raw.fit(x, y, 101, 'full')
            _, e0 = raw.fit(x, y, 101, 'varied')
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        self.assertEqual(a0, b0)
        self.assertEqual(a0, c0)
        self.assertNotEqual(a0, e0)
        self.assertFalse(torch.equal(a.weights[0], b.weights[0]))
        self.assertFalse(torch.equal(a.weights[0], c.weights[0]))
        for w, v in zip(a.parameters(), d.parameters()):
            self.assertTrue(torch.equal(w, v))

    def test_paired_archives(self):
        for name, dev in [('v7_structure_dev', True), ('v7_structure', False)]:
            rows = raw.read(RESULTS / (name + '.jsonl'))
            ref = raw.read(RESULTS / (name + '_summary.csv'))
            args = raw.cases(dev)
            stats = raw.summarize(rows, *args, dev)
            self.assertEqual(len(stats), len(ref))
            for a, b in zip(stats, ref):
                self.assertEqual(a.keys(), b.keys())
                self.assertEqual(a['variant'], b['variant'])
                for k in set(a) - {'variant'}:
                    self.assertAlmostEqual(a[k], float(b[k]), places=10)
                passed = 0
                for r in rows:
                    if r['variant'] == a['variant']:
                        x, y, z = r['layers']
                        passed += int(all(x[k]*d < y[k]*d < z[k]*d
                                          for k, d in raw.DIRECTIONS.items()))
                self.assertEqual(a['all_strict'], passed)
            with self.assertRaises(ValueError):
                raw.summarize(rows[:-1], *args, dev)
            with self.assertRaises(ValueError):
                raw.summarize([rows[1], *rows[1:]], *args, dev)
            if dev:
                with self.assertRaises(ValueError):
                    raw.summarize([dict(rows[0], auc=.9), *rows[1:]], *args, dev)

    def test_tie_fails_and_malformed_records_are_rejected(self):
        rows = raw.read(RESULTS / 'v7_structure_dev.jsonl')
        args = (*raw.cases(True), True)
        tally = raw.summarize(rows, *args)[0]
        tied = deepcopy(rows)
        a, b, _ = tied[0]['layers']
        b['unit_r'] = a['unit_r']
        actual = raw.summarize(tied, *args)[0]
        self.assertEqual(actual['all_strict'], tally['all_strict'] - 1)
        self.assertEqual(actual['unit_r_strict'], tally['unit_r_strict'] - 1)
        for bad in (dict(net_r=np.nan), dict(unit_r=1.1), dict(unit_count=0),
                    dict(weight_zero=.999), dict(net_between=4)):
            malformed = deepcopy(rows)
            malformed[0]['layers'][0].update(bad)
            with self.assertRaises(ValueError):
                raw.summarize(malformed, *args)
        wrong = deepcopy(rows)
        wrong[0]['settings']['penalties'][0]['direction'] = .001
        with self.assertRaises(ValueError):
            raw.summarize(wrong, *args)
