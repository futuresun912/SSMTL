"""Initializer, geometric weights and matched panel checks for V8."""
from copy import deepcopy
import unittest

import numpy as np
import torch

from experiments.v2_summary import ROOT, read
from experiments.v7_geometric import figure_settings
from experiments.v8_depth import DEV, SEEDS, STARTS, config, initialize, summarize
from ssmtl.deep import Penalty
from ssmtl.depth import LayerPenalty, layer_penalty


class VariedDepth(unittest.TestCase):
    def test_seed_and_quantiles(self):
        before = torch.random.get_rng_state()
        cfg = config(17)
        args = (cfg['sd'], cfg['exponent'])
        net, gains = initialize(17, *args)
        repeat, _ = initialize(17, *args)
        other, _ = initialize(18, *args)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        for w, same, different in zip(net.weights, repeat.weights, other.weights):
            self.assertTrue(torch.equal(w, same))
            self.assertFalse(torch.equal(w, different))
        for j, w in enumerate(net.weights[:-1]):
            sizes = w.norm(dim=-1, keepdim=True)
            directions = w / sizes
            torch.testing.assert_close(directions, directions[:1].expand_as(directions))
            frame = directions[0]
            torch.testing.assert_close(frame @ frame.T, torch.eye(len(frame)), atol=2e-6, rtol=1e-5)
            levels = sizes.sort(dim=0).values
            torch.testing.assert_close(levels, levels[:, :1].expand_as(levels))
            self.assertTrue((levels.diff(dim=0) > 0.).all())
            if cfg['exponent'][j]:
                torch.testing.assert_close(gains[j], (sizes * np.sqrt(3.)) ** cfg['exponent'][j])
            else:
                self.assertIsNone(gains[j])
        self.assertIsNone(gains[-1])

    def test_coefficients(self):
        cfg = config(17)
        self.assertEqual(cfg['penalties'], figure_settings(17, 'full')['penalties'])
        self.assertEqual(config(17, 'v7'), figure_settings(17, 'varied'))
        self.assertAlmostEqual(np.prod(cfg['scale']), 1.)
        net, _ = initialize(17, cfg['sd'], cfg['exponent'])
        for arm, g1, g2 in [('full', 1e-6, 1e-5), ('feature', 0., 1e-5),
                            ('task', 1e-6, 0.), ('none', 0., 0.)]:
            settings = config(17, arm)
            terms = settings.pop('penalties')
            total = sum(layer_penalty(w, LayerPenalty(**p)) for w, p in zip(net.weights, terms))
            torch.testing.assert_close(total, net.penalty(Penalty(g1, g2, 2.)))
            self.assertEqual(settings['init'], 17)
            for key in ('sd', 'exponent', 'scale', 'biases', 'rates', 'epochs', 'alpha'):
                self.assertEqual(settings[key], cfg[key])
        with self.assertRaises(ValueError):
            config(17, 'unknown')

    def test_rebuild(self):
        out = ROOT / 'results'
        rows, starts = read(out/'v8_depth.jsonl'), read(out/'v8_depth_starts.jsonl')
        table, effects = summarize(rows, starts)
        for name, computed in [('summary', table), ('effects', effects)]:
            old = read(out/f'v8_depth_{name}.csv')
            self.assertEqual(len(old), len(computed))
            for expected, item in zip(old, computed):
                self.assertEqual(expected.keys(), item.keys())
                for k, v in item.items():
                    if isinstance(v, str):
                        self.assertEqual(v, expected[k])
                    else:
                        self.assertAlmostEqual(v, float(expected[k]), places=10)
        sizes = {x['cohort']: x['runs'] for x in table if x['arm'] == 'full'}
        self.assertEqual(sizes, dict(development=len(DEV), combined=len(SEEDS),
                                     matched=10, independent_starts=len(STARTS)))
        for panel, independent in ((rows[:-1], starts), (rows, starts[:-1]+starts[1:2])):
            with self.assertRaises(ValueError):
                summarize(panel, independent)
        for key, value in [('seed', SEEDS[1]), ('split', 'validation'), ('prior', [1.]*7)]:
            bad = deepcopy(starts)
            bad[0][key] = value
            with self.assertRaises(ValueError):
                summarize(rows, bad)
        bad = deepcopy(rows)
        next(x for x in bad if x['arm'] == 'feature')['initial'][0]['net_r'] = .1
        with self.assertRaises(ValueError):
            summarize(bad, starts)
