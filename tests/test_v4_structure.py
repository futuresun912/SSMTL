"""Check diagonal Newton solves, optimizer updates and raw structure records."""
from pathlib import Path
import json
import unittest

import numpy as np
import torch
import torch.nn.functional as F

from experiments.v2_deep_structure import diagonal_group_prox
from experiments.v4_structure import ARMS, SEEDS, fit, measure, prepare
from ssmtl.deep import Penalty, SoftSharingMLP
from ssmtl.proximal import ProximalAdam, diagonal_prox


class ProximalTests(unittest.TestCase):
    def test_agrees_with_independent_bisection(self):
        rng = np.random.default_rng(82)
        weights = torch.tensor(rng.normal(size=(7, 14, 23)))
        metric = torch.tensor(np.exp(rng.uniform(-6., 6., size=weights.shape)))
        weights[0, :2] = 0.
        for l1, group in [(0., 0.), (2., 0.), (.05, 3.), (.4, 50.), (0., .1)]:
            ref = diagonal_group_prox(weights, metric, l1, group, steps=72)
            for dtype, tol in [(torch.float64, 1.e-11), (torch.float32, 1.e-5)]:
                out = diagonal_prox(weights.to(dtype), metric.to(dtype), l1, group)
                torch.testing.assert_close(out.double(), ref, atol=tol, rtol=tol)
                self.assertTrue(torch.equal(out == 0., ref == 0.))

    def test_bound_and_kkt(self):
        x = torch.tensor([[4., 4., 1.], [4., 4.1, .5], [-4., 6., -1.]], dtype=torch.float64)
        h = torch.ones_like(x)
        h[2] = torch.tensor([.3, 4., .5])
        l1, group = 1., np.sqrt(18.)
        out = diagonal_prox(x, h, l1, group)
        self.assertTrue(out[0].eq(0.).all())
        self.assertGreater(float(out[1].norm()), 0.)
        grad = (h*(out-x))[1:] + group*F.normalize(out[1:], dim=-1)
        nz = out[1:] != 0.
        torch.testing.assert_close(grad[nz], -l1*out[1:][nz].sign())
        self.assertTrue((grad[~nz].abs() <= l1).all())

    def test_first_steps_match_adam_with_literal_prox(self):
        rng = torch.Generator().manual_seed(813)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(71)
            model = SoftSharingMLP(5, 3, (4, 4)).double()
            ref = SoftSharingMLP(5, 3, (4, 4)).double()
            ref.load_state_dict(model.state_dict())
        reg = Penalty(.002, .001)
        opt = ProximalAdam(model, reg)
        expected = torch.optim.Adam(ref.parameters(), lr=.001)
        for step in (1, 2, 3):
            data = torch.randn(6, 5, generator=rng, dtype=torch.float64)
            opt.zero_grad(set_to_none=True)
            expected.zero_grad(set_to_none=True)
            (model(data).square().mean() + opt.task_penalty()).backward()
            (ref(data).square().mean() + ref.penalty(Penalty(reg.gamma1, 0.))).backward()
            opt.step()
            expected.step()
            with torch.no_grad():
                for layer, w in enumerate(ref.weights, 1):
                    v = expected.state[w]['exp_avg_sq']
                    h = ((v/(1-.999**step)).sqrt()+1.e-8)/.001
                    w.copy_(diagonal_group_prox(w, h, reg.gamma2/2**layer,
                                               reg.gamma2*2**layer, steps=60))
            torch.testing.assert_close(model.state_dict(), ref.state_dict(), atol=1.e-11, rtol=1.e-10)

    def test_invalid_metric(self):
        x = torch.ones(4, 3)
        for metric in (torch.zeros_like(x), -x, x[:2], x*torch.nan):
            with self.assertRaises(ValueError):
                diagonal_prox(x, metric, 0., 1.)
        with self.assertRaises(ValueError):
            diagonal_prox(x, x, 1., -1.)

    def test_data_and_seed_isolation(self):
        rng = np.random.default_rng(83)
        x = rng.normal(size=(84, 54))
        x[:, 10:] = x[:, 10:] > 0.
        ix = [np.arange(i, i+28) for i in (0, 28, 56)]
        train, val, test = prepare(x, ix)
        np.testing.assert_allclose(train[:, :10].mean(0), 0., atol=1.e-6)
        np.testing.assert_array_equal(val[:, 10:], x[ix[1], 10:])
        y = np.arange(28) % 7
        state = torch.get_rng_state()
        a = fit(train, y, 16, ARMS['full'], epochs=2)
        b = fit(train, y, 16, ARMS['full'], epochs=2)
        torch.testing.assert_close(a.state_dict(), b.state_dict())
        self.assertTrue(torch.equal(torch.get_rng_state(), state))
        stats = measure(a)
        self.assertEqual(len(stats), 3)
        for row in stats:
            p = row['neuron_zero']
            self.assertAlmostEqual(p + (1-p)*row['active_weight_zero'], row['weight_zero'])

    def test_matched_schedule_directions_and_counterexample(self):
        x = torch.tensor([[3., 0.] + [0.]*6, [6., .35] + [0.]*6,
                          [10., .35] + [.20]*6], dtype=torch.float64)
        fits = [diagonal_prox(x, torch.ones_like(x), 1/s, s) for s in (2., 4., 8.)]
        self.assertEqual([int(a.eq(0).all(-1).sum()) for a in fits], [0, 1, 2])
        self.assertEqual([int(a.count_nonzero()) for a in fits], [3, 4, 8])
        self.assertFalse(fits[0][0].eq(0).all())
        self.assertTrue(fits[1][0].eq(0).all())

    def test_matched_row_and_live_coordinate_inclusion(self):
        gen = torch.Generator().manual_seed(9)
        for width in (50, 54):
            x = torch.randn((512, width), generator=gen, dtype=torch.float64)
            h = torch.rand(x.shape, generator=gen, dtype=torch.float64) + .1
            for s, t in [(2., 4.), (4., 8.)]:
                left = diagonal_prox(x, h, 1/s, s).ne(0.)
                right = diagonal_prox(x, h, 1/t, t).ne(0.)
                active = right.any(-1)
                self.assertFalse((active & ~left.any(-1)).any())
                self.assertFalse((left[active] & ~right[active]).any())

    def test_archive_integrity_and_paired_controls(self):
        import csv
        from experiments.v4_structure_summary import aggregate
        results = Path(__file__).resolve().parents[1] / 'results'
        with (results/'v4_structure.jsonl').open() as f:
            rows = list(map(json.loads, f))
        summary = aggregate(rows)
        with (results/'v4_structure_summary.csv').open() as f:
            archived = list(csv.DictReader(f))
        self.assertEqual(len(rows), len(ARMS)*len(SEEDS))
        self.assertEqual(len(archived), len(summary))
        for actual, expected in zip(summary, archived):
            self.assertEqual(actual.keys(), expected.keys())
            for key in actual:
                if key == 'variant':
                    self.assertEqual(actual[key], expected[key])
                else:
                    self.assertAlmostEqual(actual[key], float(expected[key]))
        with self.assertRaises(ValueError):
            aggregate(rows[1:])
        with self.assertRaises(ValueError):
            aggregate([rows[0]]+rows)
        with self.assertRaises(ValueError):
            aggregate([{**rows[0], 'origin': 0}]+rows[1:])
