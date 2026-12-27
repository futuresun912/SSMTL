import itertools
import unittest

import numpy as np
import torch

from experiments.deep_structure import diagnostics
from experiments.v3_structure import ARMS, SEEDS, layer_diagnostics
from experiments.v3_structure_summary import CONFIGS, aggregate
from ssmtl.deep import SoftSharingMLP


class LayerDiagnosticsTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(98)

    def test_pearson_agreement_and_decomposition(self):
        w = self.rng.normal(size=(5, 7, 8))
        w[0, 1] = 0.
        w[1, 0] = 2.
        vals = layer_diagnostics(w, fixed_inputs=True)
        for k, v in diagnostics(w).items():
            self.assertAlmostEqual(vals[k], v)
        self.assertAlmostEqual(vals['net_r'], vals['net_within'] + vals['net_between'])
        self.assertEqual(vals['unit_count'], sum(vals['valid_pairs_per_unit']))
        # Include task 0 as well. Only task 1 is constant at this index.
        r = np.corrcoef(w[[0, 2, 3, 4], 0])
        self.assertAlmostEqual(vals['unit0_r'], r[np.triu_indices(4, 1)].mean())
        self.assertAlmostEqual(vals['unit0_r'], vals['unit_profile'][0])

    def test_operator_sums_match_literal_incoming_rows(self):
        w = self.rng.normal(size=(3, 4, 6))
        stats = layer_diagnostics(w, fixed_inputs=True)
        pairs = [(a, b) for a, b in itertools.combinations(w, 2)]
        self.assertAlmostEqual(stats['net_difference_sum'],
                               sum(np.linalg.norm(a-b) for a, b in pairs))
        self.assertAlmostEqual(stats['neuron_difference_sum'],
                               sum(np.linalg.norm(x-y) for a, b in pairs for x, y in zip(a, b)))
        self.assertAlmostEqual(stats['neuron_norm_sum'],
                               sum(np.linalg.norm(row) for a in w for row in a))
        self.assertAlmostEqual(stats['weight_norm_sum'], np.abs(w).sum())
        scaled = layer_diagnostics(3*w, fixed_inputs=True)
        for key in ('relative_net_difference', 'relative_neuron_difference'):
            self.assertAlmostEqual(scaled[key], stats[key])
            self.assertLessEqual(stats[key], 1.)

    def test_norm_weighted_and_unweighted_can_disagree(self):
        # Row correlations +1 and -1 with a 100:1 ratio of norm products.
        a = np.array([[10., -10.], [1., -1.]])
        b = np.array([[10., -10.], [-1., 1.]])
        result = layer_diagnostics(np.stack([a, b]), fixed_inputs=False)
        self.assertAlmostEqual(result['unit_r'], 0.)
        self.assertAlmostEqual(result['norm_weighted_unit_r'], 99/101)
        self.assertAlmostEqual(result['net_r'], 99/101)
        self.assertEqual(result['net_between'], 0.)

    def test_exact_permutation_expectation(self):
        a, b = self.rng.normal(size=(2, 3, 4))
        for fixed in (True, False):
            stat = layer_diagnostics(np.stack([a, b]), fixed_inputs=fixed)
            columns = [np.arange(4)] if fixed else list(itertools.permutations(range(4)))
            values = [np.corrcoef(a.ravel(), b[np.ix_(p, q)].ravel())[0, 1]
                      for p in itertools.permutations(range(3)) for q in columns]
            self.assertAlmostEqual(stat['permuted_net_r'], np.mean(values))
            self.assertAlmostEqual(stat['net_r']-stat['permuted_net_r'], stat['excess_net_r'])

    def test_permutation_preserves_network_function(self):
        torch.manual_seed(123)
        model = SoftSharingMLP(4, 3, (7, 5, 6)).double()
        x = torch.randn((37, 4), dtype=torch.float64)
        with torch.no_grad():
            expected = model(x)
            for l, w in enumerate(list(model.weights)[:-1]):
                for t in range(model.tasks):
                    p = torch.randperm(w.size(1))
                    w[t].copy_(w[t, p])
                    model.biases[l][t].copy_(model.biases[l][t, :, p])
                    downstream = model.weights[l+1]
                    downstream[t].copy_(downstream[t][:, p])
            torch.testing.assert_close(expected, model(x))

    def test_single_term_task_gradients(self):
        from experiments.v2_deep_structure import task_penalty
        from ssmtl.deep import Penalty
        from ssmtl.gengl import ssmtl_terms
        from ssmtl.gengl_torch import tensor_penalty
        m = SoftSharingMLP(5, 3, (3, 2)).double()
        task = Penalty(.01, 0., 2.)
        for origin in (0, 1):
            for drop, retained in (('net_diff', 1), ('neuron_diff', 0)):
                loss = task_penalty(m, task, origin, drop)
                ref = sum(tensor_penalty(w.permute(2, 1, 0),
                                         [ssmtl_terms(3, .01, 0., 2., level)[retained]])
                          for level, w in enumerate(m.weights, origin))
                torch.testing.assert_close(loss, ref)
                torch.testing.assert_close(torch.autograd.grad(loss, tuple(m.weights)),
                                           torch.autograd.grad(ref, tuple(m.weights)))

    def test_single_term_prox(self):
        from experiments.v2_deep_structure import epoch_prox
        from ssmtl.deep import Penalty
        from unittest.mock import patch
        m = SoftSharingMLP(5, 3, (3, 2)).double()
        opt = torch.optim.Adam(m.parameters(), lr=.001)
        m(torch.randn(5, 5).double()).sum().backward()
        opt.step()
        for drop in ('weight', 'neuron'):
            with patch('experiments.v2_deep_structure.diagonal_group_prox',
                       side_effect=lambda x, *_: x.clone()) as prox:
                epoch_prox(m, opt, Penalty(0., .01), 1, drop=drop)
                self.assertEqual(len(prox.call_args_list), len(m.weights))
                for level, call in enumerate(prox.call_args_list, 1):
                    self.assertEqual(call.args[2:], (0. if drop == 'weight' else .01/2**level,
                                                     0. if drop == 'neuron' else .01*2**level))

    def test_constants_and_validation(self):
        x = np.full((4, 6, 7), .1)
        vals = layer_diagnostics(x, fixed_inputs=True)
        for key in ('net_r', 'unit_r', 'unit0_r', 'norm_weighted_unit_r', 'excess_net_r'):
            self.assertIsNone(vals[key])
        self.assertEqual(vals['unit_count'], 0)
        x[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            layer_diagnostics(x, fixed_inputs=True)

    def test_paired_summary_requires_unique_complete_runs(self):
        x = self.rng.normal(size=(3, 3, 4))
        layer = layer_diagnostics(x, fixed_inputs=False)
        records = [dict(shared=s, origin=o, variant=arm, seed=seed, acc=.9, auc=.8,
                        top1=.7, seconds=1., layers=[layer]*3)
                   for s, o in CONFIGS for arm in ARMS for seed in SEEDS]
        summary = aggregate(records)
        self.assertEqual(len(summary['layers']), 36)
        self.assertEqual(len(summary['penalties']), 48)
        self.assertEqual(len(summary['pairs']), 108)
        self.assertTrue(all(r['full_over_control'] == 1 for r in summary['penalties']))
        self.assertTrue(all(r['strict_runs'] == 0 for r in summary['trends']))
        self.assertTrue(all(r['full_minus_baseline'] == 0 for r in summary['contrasts']))
        with self.assertRaises(ValueError):
            aggregate(records[:-1])
        with self.assertRaises(ValueError):
            aggregate(records+[records[-1]])


if __name__ == '__main__':
    unittest.main()
