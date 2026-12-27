import unittest

import torch

from experiments.v2_deep import masked_refit, sparse_candidate, structure, predict, select_sparse
from experiments.v2_deep_compact import compact
from experiments.v2_deep_structure import diagonal_group_prox, task_penalty
from experiments.v2_deep_summary import trend_counts
from ssmtl.deep import Penalty, SoftSharingMLP, sparse_group_prox_


class SparseDeepTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(941)

    def test_prox_diagonal_optimality(self):
        x = torch.randn(3, 5, 12, dtype=torch.float64)
        metric = torch.rand_like(x) + .05
        x[0, 0] = 0.
        dest = diagonal_group_prox(x, metric, .1, .35, steps=45)
        nz = dest.norm(dim=2) > 0
        self.assertTrue(nz.any() and (~nz).any())
        r = dest[nz].norm(dim=1, keepdim=True)
        grad = (metric*(dest-x))[nz] + .35*dest[nz]/r
        support = dest[nz].ne(0)
        self.assertLessEqual(grad[~support].abs().max().item(), .10000001)
        torch.testing.assert_close(grad[support], -.1*dest[nz][support].sign())
        inactive = (x*metric)[~nz].abs().sub(.1).clamp_min(0.)
        self.assertLessEqual(inactive.norm(dim=-1).max().item(), .35)

    def test_prox_scalar_agreement(self):
        x = torch.randn(2, 3, 7, dtype=torch.float64)
        metric = torch.full_like(x, 5.)
        dest = diagonal_group_prox(x, metric, .1, .5, steps=45)
        ref = x.clone()
        sparse_group_prox_(ref, .2, .1, .5)
        torch.testing.assert_close(ref, dest)

    def test_exact_masked_solve(self):
        x = torch.randn(3, 40, 5, dtype=torch.float64)
        w = torch.randn(3, 6, 5, dtype=torch.float64)
        target = torch.randn(3, 40, 6, dtype=torch.float64)
        mask = torch.rand_like(w) > .3
        mask[0, 0] = False
        z, b = masked_refit(x, target, w, mask)
        self.assertEqual(z[~mask].count_nonzero().item(), 0)
        self.assertEqual(b[0, 0, 0].item(), 0)
        residual = x @ z.transpose(1, 2) + b - target
        reg = .02*x.var(1, unbiased=False).mean(1)[:, None, None]
        grad = residual.transpose(1, 2) @ x / 40 + reg*(z-w)
        torch.testing.assert_close(grad[mask], torch.zeros_like(grad[mask]), atol=1.e-9, rtol=0)

    def test_no_disconnected_hidden_units(self):
        m = SoftSharingMLP(12, 3, (10, 7, 5))
        data = torch.randn(128, 12)
        net = sparse_candidate(m, data, .12)
        self.assertGreater(structure(net)['weight_zero'], 0)
        for i in range(3):
            absent = net.weights[i].eq(0).all(2)
            self.assertTrue(torch.equal(absent, net.weights[i+1].eq(0).all(1)))
            self.assertEqual(net.biases[i].squeeze(1)[absent].count_nonzero(), 0)
        torch.testing.assert_close(sparse_candidate(m, data, 0.)(data), m(data))
        with self.assertRaises(ValueError):
            sparse_candidate(m, data, -.1)

    def test_compact_equivalence(self):
        net = SoftSharingMLP(8, 3, (9, 7, 4)).double()
        x = torch.randn(3, 19, 8, dtype=torch.float64)
        with torch.no_grad():
            net.weights[0][0, :2] = 0.
            net.biases[0][0, 0, 0] = 0.
            net.weights[2][1, :, :3] = 0.
            net.weights[1][2] = 0.
            net.biases[1][2] = 0.
        state = torch.get_rng_state()
        smaller = compact(net)
        full = compact(net, drop_empty=False)
        torch.testing.assert_close(full(x), net(x))
        self.assertEqual(sum(p.numel() for p in full.parameters()),
                         sum(p.numel() for p in net.parameters()))
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertLess(sum(p.numel() for p in smaller.parameters()),
                        sum(p.numel() for p in net.parameters()))
        torch.testing.assert_close(smaller(x), net(x))
        torch.testing.assert_close(smaller(x[0]), net(x[0]))

    def test_paired_validation_guards(self):
        m = SoftSharingMLP(8, 3, (9, 7, 4))
        train, val = torch.randn(84, 8), torch.randn(60, 8)
        y = (torch.arange(len(val)) % 3).numpy()
        model, status = select_sparse(m, train, val, y, 'ssd', strengths=(0., .01, .05))
        self.assertTrue(status['guard_pass'])
        eligible = [c for c in status['path']
                    if c['acc'] >= status['before_val_acc']-.001
                    and c['auc'] >= status['before_val_auc']-.0005]
        self.assertEqual(structure(model)['weight_zero'], max(c['sparsity'] for c in eligible))
        with self.assertRaises(ValueError):
            select_sparse(m, train, val, y, 'ssd', strengths=(1.e4,))

    def test_strict_trend_counts(self):
        def stats(x):
            return dict(neuron_zero=x, weight_zero=1-x, net_r=x, unit_r=1-x)

        rows = [dict(layers=[stats(0), stats(.5), stats(1)]),
                dict(layers=[stats(0), stats(.5), stats(.5)])]
        self.assertEqual(trend_counts(rows), dict(neuron_zero_increases=1, weight_zero_decreases=1,
                                                  net_r_increases=1, unit_r_decreases=1))
        rows[0]['layers'][1]['net_r'] = None
        with self.assertRaises(ValueError):
            trend_counts(rows)

    def test_views_and_task_penalty(self):
        m = SoftSharingMLP(12, 3, (10, 7, 5))
        data = torch.randn(5, 17, 12)
        out = predict(m, data, 'mnist')
        torch.testing.assert_close((out.exp()*.5).sum(1), torch.ones(17))
        for origin in (0, 1):
            reg = Penalty(.005, 0., 2.)
            expected = 0.
            for k, w in enumerate(m.weights, origin):
                for i in range(m.tasks):
                    for j in range(i):
                        diff = w[i]-w[j]
                        expected += .005 * (diff.norm() / 2**k + 2**k * diff.norm(dim=1).sum())
            torch.testing.assert_close(task_penalty(m, reg, origin), expected)


if __name__ == '__main__':
    unittest.main()
