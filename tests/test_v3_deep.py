"""End-to-end checks for the Table 1 trainer independent of the large datasets."""
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from experiments.deep_benchmark import loop_penalty
from experiments.v3_deep_summary import CONFIG, check
from ssmtl.deep import Penalty, SoftSharingMLP, scores
from ssmtl.gengl_torch import deep_penalty
from ssmtl.training import fit_ssmtlt


class TrainingTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(20)
        self.x = rng.normal(size=(24, 4)).astype(np.float32)
        self.y = np.arange(24) % 3
        self.v = rng.normal(size=(12, 4)).astype(np.float32)
        self.z = np.arange(12) % 3
        self.data = self.x, self.y, self.v, self.z
        self.options = dict(hidden=(4, 3), batch_size=7, seed=27)

    def test_penalty_and_gradient_against_literal_sum(self):
        model = SoftSharingMLP(4, 3, (4, 3)).double()
        for gamma1, gamma2, phi in ((.012, .003, 2.), (0., .12, 5.), (.03, 0., 2.)):
            literal = loop_penalty(model, Penalty(gamma1, gamma2, phi))
            fused = deep_penalty(model.weights, gamma1, gamma2, phi)
            torch.testing.assert_close(fused, literal)
            grad = torch.autograd.grad(fused, list(model.weights))
            ref = torch.autograd.grad(literal, list(model.weights))
            torch.testing.assert_close(grad, ref)

    def test_single_epoch_adam_matches_independent_reference(self):
        # Includes an uneven final minibatch and all four penalty terms.
        reg = Penalty(.001, .0001, 2.)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(self.options['seed'])
            ref = SoftSharingMLP(4, 3, self.options['hidden'])
            opt = torch.optim.Adam(ref.parameters(), lr=.001)
            target = F.one_hot(torch.as_tensor(self.y), 3).float()
            for idx in torch.randperm(len(self.y)).split(self.options['batch_size']):
                opt.zero_grad(set_to_none=True)
                z = ref(torch.as_tensor(self.x)[idx])
                loss = F.binary_cross_entropy_with_logits(z, target[idx])
                (loss + loop_penalty(ref, reg)).backward()
                opt.step()
        state = torch.get_rng_state()
        model, log = fit_ssmtlt(*self.data, epochs=1, **self.options, **vars(reg))
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertFalse(model.training)
        for actual, expected in zip(model.parameters(), ref.parameters()):
            torch.testing.assert_close(actual, expected, rtol=1.e-5, atol=1.e-7)
        self.assertEqual(log['best_epoch'], 1)
        with torch.no_grad():
            s = scores(self.z, model(torch.as_tensor(self.v)).numpy())
        self.assertEqual(log['val_acc'], s['acc'])
        self.assertAlmostEqual(log['val_auc'], s['auc'])

    def test_analytic_first_epoch_matches_autograd(self):
        opts = dict(self.options, gamma1=.001, gamma2=.0001, epochs=1)
        ref, _ = fit_ssmtlt(*self.data, **opts)
        fast, _ = fit_ssmtlt(*self.data, analytic=True, **opts)
        torch.testing.assert_close(fast.state_dict(), ref.state_dict(), rtol=1e-5, atol=1e-7)

    def test_restores_first_best_and_stops(self):
        options = dict(self.options, validate_every=2, patience=4)
        with patch('ssmtl.training.roc_auc_score', side_effect=[1., 0., 0.]):
            chosen, log = fit_ssmtlt(*self.data, epochs=20, **options)
        ref, _ = fit_ssmtlt(*self.data, epochs=2, **options)
        self.assertEqual((log['best_epoch'], log['epochs']), (2, 6))
        self.assertEqual([h['epoch'] for h in log['history']], [2, 4, 6])
        torch.testing.assert_close(chosen.state_dict(), ref.state_dict())

    def test_shared_features_and_task_views_are_equivalent(self):
        options = dict(self.options, origin=0, mode='task', mu=.005, epochs=2)
        shared, _ = fit_ssmtlt(*self.data, **options)
        x, v = (np.stack([a]*3) for a in (self.x, self.v))
        taskwise, _ = fit_ssmtlt(x, np.eye(3)[self.y], v, np.eye(3)[self.z], **options)
        torch.testing.assert_close(shared.state_dict(), taskwise.state_dict())

    def test_overlapping_binary_labels(self):
        y = np.column_stack([self.y == 0, self.y != 1])
        v = np.column_stack([self.z == 0, self.z != 1])
        model, log = fit_ssmtlt(self.x, y, self.v, v, **self.options, epochs=1)
        self.assertEqual(model.tasks, 2)
        self.assertTrue(0 <= log['val_auc'] <= 1)

    def test_summary_checks_selection_and_macro_auc(self):
        history = [dict(epoch=e, acc=.9, auc=.8) for e in range(5, 46, 5)]
        layer = dict(neuron_zero=0., weight_zero=.1, net_r=.2, unit_r=.3)
        row = dict(dataset='cover', n_train=1200, n_val=400, n_test=400, tasks=7,
                   hidden=[50, 50, 25], batch_size=128, epoch_cap=200, input_dim=54,
                   best_epoch=5, epochs=45, val_acc=.9, val_auc=.8, history=history,
                   task_auc=[.85]*7, acc=.9, auc=.85, top1=.7, layers=[layer]*3, **CONFIG)
        check(row, 'cover')
        for changes in (dict(best_epoch=10), dict(auc=.9), dict(history=history[:-1]),
                        dict(layers=[dict(layer, neuron_zero=.4)]*3),
                        dict(epochs=40, history=history[:-1])):
            with self.assertRaises(ValueError):
                check(dict(row, **changes), 'cover')

    def test_bad_dimensions_and_targets(self):
        for vals in [(self.x[:-1], self.y, self.v, self.z),
                     (self.x, self.y+1, self.v, self.z),
                     (self.x, self.y, self.v, self.z % 2),
                     (self.x, self.y, self.v[:, :-1], self.z),
                     (self.x, self.y, np.full_like(self.v, np.nan), self.z),
                     (self.x, np.zeros((24, 3)), self.v, self.z)]:
            with self.assertRaises(ValueError):
                fit_ssmtlt(*vals, epochs=1, **self.options)
        for options in (dict(validate_every=0), dict(epochs=-1), dict(batch_size=0),
                        dict(lr=0.), dict(hidden=(2, 0)), dict(seed=-1)):
            with self.assertRaises(ValueError):
                fit_ssmtlt(*self.data, **options)


if __name__ == '__main__':
    unittest.main()
